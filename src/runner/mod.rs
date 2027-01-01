pub mod llamacpp;
pub mod ollama;

use anyhow::Result;
use async_trait::async_trait;
use tokio::sync::{mpsc, watch};

/// Maximum buffered record/line size (4 MiB) across all streaming NDJSON/SSE readers.
pub const MAX_STREAM_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[allow(dead_code)]
    pub thinking: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GenerationOptions {
    pub model: String,
    pub think: bool,
    pub num_ctx: u32,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub keep_alive: String,
    pub n_predict: i32,
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub parameter_size: String,
    pub quantization: String,
    #[allow(dead_code)]
    pub family: String,
    pub disk_size: u64,
    pub loaded: bool,
    pub size_vram: u64,
    pub size_total: u64,
    pub context_length: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct RunningModel {
    pub name: String,
    pub size: u64,
    pub size_vram: u64,
    pub context_length: Option<u32>,
    #[allow(dead_code)]
    pub expires_at: Option<String>,
}

impl RunningModel {
    pub fn is_split(&self) -> bool {
        self.size > 0 && self.size_vram < self.size
    }

    pub fn gpu_percent(&self) -> u32 {
        if self.size == 0 {
            0
        } else {
            ((self.size_vram as f64 / self.size as f64) * 100.0).round() as u32
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelDetails {
    pub name: String,
    pub family: String,
    pub format: String,
    pub parameter_size: String,
    pub quantization: String,
    pub context_length: Option<u32>,
    pub capabilities: Vec<String>,
    pub parameters: String,
    pub template: String,
    pub system: String,
}

#[derive(Debug, Clone)]
pub struct PullProgress {
    pub model: String,
    pub status: String,
    pub completed: u64,
    pub total: u64,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub eval_count: u64,
    pub eval_duration_ns: u64,
    pub prompt_eval_count: u64,
    pub prompt_eval_duration_ns: u64,
    pub tok_per_sec_override: Option<f64>,
}

impl GenerationStats {
    pub fn eval_tok_per_sec(&self) -> f64 {
        if let Some(direct) = self.tok_per_sec_override {
            if direct > 0.0 {
                return direct;
            }
        }
        if self.eval_duration_ns == 0 {
            0.0
        } else {
            self.eval_count as f64 / (self.eval_duration_ns as f64 / 1_000_000_000.0)
        }
    }

    #[allow(dead_code)]
    pub fn prompt_tok_per_sec(&self) -> f64 {
        if self.prompt_eval_duration_ns == 0 {
            0.0
        } else {
            self.prompt_eval_count as f64 / (self.prompt_eval_duration_ns as f64 / 1_000_000_000.0)
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    ThinkingDelta(String),
    ContentDelta(String),
    LiveSpeed(f64),
    Done(GenerationStats),
    Error(String),
}

pub const BENCH_PROMPT: &str =
    "Write a concise Rust function fn is_prime(n: u64) -> bool with no markdown commentary.";

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub model: String,
    pub load_ms: f64,
    pub ttft_ms: f64,
    pub prompt_tps: f64,
    pub gen_tps: f64,
    pub eval_count: u64,
    pub vram_bytes: u64,
    pub total_bytes: u64,
    pub gpu_pct: u32,
    pub is_split: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub enum BenchEvent {
    Started {
        index: usize,
        total: usize,
        model: String,
    },
    Finished(BenchResult),
    AllDone {
        cancelled: bool,
    },
}

#[async_trait]
pub trait RunnerAdapter: Send + Sync {
    fn name(&self) -> &'static str;
    #[allow(dead_code)]
    fn base_url(&self) -> &str;

    async fn health(&self) -> Result<String>;
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;
    async fn list_running(&self) -> Result<Vec<RunningModel>>;
    async fn unload_model(&self, model: &str) -> Result<()>;

    /// Exact server-side tokenization when supported (e.g. llama.cpp /tokenize).
    async fn count_tokens(&self, _text: &str) -> Result<Option<usize>> {
        Ok(None)
    }

    async fn pull_model(
        &self,
        model: &str,
        tx: mpsc::UnboundedSender<PullProgress>,
        cancel: watch::Receiver<bool>,
    ) -> Result<()>;

    async fn delete_model(&self, model: &str) -> Result<()>;
    async fn show_model(&self, model: &str) -> Result<ModelDetails>;

    async fn chat_stream(
        &self,
        messages: Vec<ChatMessage>,
        options: GenerationOptions,
        tx: mpsc::UnboundedSender<StreamEvent>,
        cancel: watch::Receiver<bool>,
    ) -> Result<()>;
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.1}G", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.0}M", bytes as f64 / MIB)
    } else if bytes > 0 {
        format!("{}K", bytes / 1024)
    } else {
        "0B".to_string()
    }
}
