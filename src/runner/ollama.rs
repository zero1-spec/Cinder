use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, watch};

use crate::runner::{
    BenchResult, ChatMessage, GenerationOptions, GenerationStats, ModelDetails, ModelInfo,
    PullProgress, RunnerAdapter, RunningModel, StreamEvent, BENCH_PROMPT, MAX_STREAM_LINE_BYTES,
};

pub struct OllamaAdapter {
    base_url: String,
    client: Client,
}

impl OllamaAdapter {
    pub fn new(base_url: impl Into<String>) -> Result<Self> {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(4))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            client,
        })
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    /// Runs a tiny fixed deterministic prompt against native `POST /api/generate`,
    /// recording load time, TTFT, prompt eval tok/s, generation tok/s, and `/api/ps` VRAM split.
    pub async fn benchmark_model(
        &self,
        model: &str,
        cancel: &mut watch::Receiver<bool>,
    ) -> BenchResult {
        let mut res = BenchResult {
            model: model.to_string(),
            load_ms: 0.0,
            ttft_ms: 0.0,
            prompt_tps: 0.0,
            gen_tps: 0.0,
            eval_count: 0,
            vram_bytes: 0,
            total_bytes: 0,
            gpu_pct: 0,
            is_split: false,
            error: None,
        };

        let mut payload = OllamaGenerateRequest {
            model,
            prompt: BENCH_PROMPT,
            stream: true,
            think: Some(false),
            options: OllamaGenerateOptions {
                num_ctx: 2048,
                temperature: 0.0,
                num_predict: 96,
            },
        };

        let start = Instant::now();
        let resp = loop {
            let send_fut = self
                .client
                .post(self.endpoint("/api/generate"))
                .timeout(Duration::from_secs(120))
                .json(&payload)
                .send();
            tokio::pin!(send_fut);

            let resp = loop {
                tokio::select! {
                    changed = cancel.changed() => {
                        match changed {
                            Ok(()) if *cancel.borrow() => {
                                res.error = Some("Cancelled".to_string());
                                return res;
                            }
                            Err(_) => {
                                res.error = Some("Cancelled (cancel channel closed)".to_string());
                                return res;
                            }
                            Ok(()) => {}
                        }
                    }
                    sent = &mut send_fut => {
                        match sent {
                            Ok(r) => break r,
                            Err(err) => {
                                res.error = Some(format!("connect error: {err}"));
                                return res;
                            }
                        }
                    }
                }
            };

            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if payload.think.is_some() && is_think_unsupported_err(status, &body) {
                    payload.think = None;
                    continue;
                }
                let short: String = body.chars().take(120).collect();
                res.error = Some(format!("HTTP {status}: {short}"));
                return res;
            }
            break resp;
        };

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::with_capacity(2048);
        let mut saw_first_token = false;

        loop {
            tokio::select! {
                changed = cancel.changed() => {
                    match changed {
                        Ok(()) if *cancel.borrow() => {
                            res.error = Some("Cancelled".to_string());
                            return res;
                        }
                        Err(_) => {
                            res.error = Some("Cancelled (cancel channel closed)".to_string());
                            return res;
                        }
                        Ok(()) => {}
                    }
                }
                next_item = byte_stream.next() => {
                    match next_item {
                        Some(Ok(chunk)) => {
                            let lines = match push_ndjson_chunk(
                                &mut line_buf,
                                &chunk,
                                MAX_STREAM_LINE_BYTES,
                            ) {
                                Ok(lines) => lines,
                                Err(err) => {
                                    res.error = Some(err.to_string());
                                    return res;
                                }
                            };
                            for trimmed in lines {
                                if apply_bench_ndjson_line(&trimmed, &start, &mut saw_first_token, &mut res) {
                                    if res.error.is_none() {
                                        if let Ok(running) = self.list_running().await {
                                            if let Some(rm) = running.iter().find(|r| r.name == model) {
                                                res.vram_bytes = rm.size_vram;
                                                res.total_bytes = rm.size;
                                                res.gpu_pct = rm.gpu_percent();
                                                res.is_split = rm.is_split();
                                            }
                                        }
                                    }
                                    return res;
                                }
                            }
                        }
                        Some(Err(err)) => {
                            res.error = Some(format!("stream error: {err}"));
                            return res;
                        }
                        None => {
                            if !line_buf.is_empty() {
                                let trimmed = String::from_utf8_lossy(&line_buf).trim().to_string();
                                if !trimmed.is_empty()
                                    && apply_bench_ndjson_line(
                                        &trimmed,
                                        &start,
                                        &mut saw_first_token,
                                        &mut res,
                                    )
                                {
                                    if res.error.is_none() {
                                        if let Ok(running) = self.list_running().await {
                                            if let Some(rm) =
                                                running.iter().find(|r| r.name == model)
                                            {
                                                res.vram_bytes = rm.size_vram;
                                                res.total_bytes = rm.size;
                                                res.gpu_pct = rm.gpu_percent();
                                                res.is_split = rm.is_split();
                                            }
                                        }
                                    }
                                    return res;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
        if res.error.is_none() {
            res.error = Some("Benchmark stream ended before receiving completion marker (done: true).".to_string());
        }
        res
    }
}

fn apply_bench_ndjson_line(
    trimmed: &str,
    start: &Instant,
    saw_first_token: &mut bool,
    res: &mut BenchResult,
) -> bool {
    let parsed: OllamaGenerateChunk = match serde_json::from_str(trimmed) {
        Ok(c) => c,
        Err(err) => {
            res.error = Some(format!("invalid JSON: {err}"));
            return true;
        }
    };
    if let Some(err) = parsed.error {
        res.error = Some(err);
        return true;
    }
    if !*saw_first_token && !parsed.response.is_empty() {
        *saw_first_token = true;
        res.ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
    }
    if parsed.done {
        res.load_ms = parsed.load_duration.unwrap_or(0) as f64 / 1_000_000.0;
        if !*saw_first_token {
            res.ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
        }
        let p_cnt = parsed.prompt_eval_count.unwrap_or(0);
        let p_ns = parsed.prompt_eval_duration.unwrap_or(0);
        if p_ns > 0 {
            res.prompt_tps = p_cnt as f64 / (p_ns as f64 / 1_000_000_000.0);
        }
        let e_cnt = parsed.eval_count.unwrap_or(0);
        let e_ns = parsed.eval_duration.unwrap_or(0);
        res.eval_count = e_cnt;
        if e_ns > 0 {
            res.gen_tps = e_cnt as f64 / (e_ns as f64 / 1_000_000_000.0);
        }
        return true;
    }
    false
}

fn encode_keep_alive(raw: &str) -> Value {
    let trimmed = raw.trim();
    if let Ok(secs) = trimmed.parse::<i64>() {
        Value::from(secs)
    } else if trimmed.is_empty() {
        Value::from("5m")
    } else {
        Value::from(trimmed)
    }
}

fn is_think_unsupported_err(status: StatusCode, body: &str) -> bool {
    status == StatusCode::BAD_REQUEST && body.to_lowercase().contains("does not support thinking")
}

#[derive(Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: Vec<OllamaOutMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    keep_alive: Value,
    options: OllamaRequestOptions,
}

#[derive(Serialize)]
struct OllamaOutMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct OllamaRequestOptions {
    num_ctx: u32,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
}

#[derive(Serialize)]
struct OllamaUnloadRequest<'a> {
    model: &'a str,
    keep_alive: i32,
    stream: bool,
}

#[derive(Serialize)]
struct OllamaPullRequest<'a> {
    model: &'a str,
    stream: bool,
}

#[derive(Serialize)]
struct OllamaModelRequest<'a> {
    model: &'a str,
}

#[derive(Serialize)]
struct OllamaGenerateRequest<'a> {
    model: &'a str,
    prompt: &'a str,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<bool>,
    options: OllamaGenerateOptions,
}

#[derive(Serialize)]
struct OllamaGenerateOptions {
    num_ctx: u32,
    temperature: f32,
    num_predict: i32,
}

#[derive(Deserialize)]
struct OllamaGenerateChunk {
    #[serde(default)]
    response: String,
    #[serde(default)]
    done: bool,
    load_duration: Option<u64>,
    eval_count: Option<u64>,
    eval_duration: Option<u64>,
    prompt_eval_count: Option<u64>,
    prompt_eval_duration: Option<u64>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OllamaVersionResponse {
    #[serde(default)]
    version: String,
}

#[derive(Deserialize)]
struct OllamaChatChunk {
    message: Option<OllamaInMessage>,
    #[serde(default)]
    done: bool,
    eval_count: Option<u64>,
    eval_duration: Option<u64>,
    prompt_eval_count: Option<u64>,
    prompt_eval_duration: Option<u64>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct OllamaInMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    thinking: Option<String>,
}

#[derive(Deserialize)]
struct OllamaPullChunk {
    #[serde(default)]
    status: String,
    #[serde(default)]
    total: Option<u64>,
    #[serde(default)]
    completed: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct OllamaTagsResponse {
    #[serde(default)]
    models: Vec<OllamaTagModel>,
}

#[derive(Deserialize)]
struct OllamaTagModel {
    name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    details: Option<OllamaTagDetails>,
}

#[derive(Deserialize)]
struct OllamaTagDetails {
    #[serde(default)]
    parameter_size: String,
    #[serde(default)]
    quantization_level: String,
    #[serde(default)]
    family: String,
    #[serde(default)]
    format: String,
}

#[derive(Deserialize)]
struct OllamaPsResponse {
    #[serde(default)]
    models: Vec<OllamaPsModel>,
}

#[derive(Deserialize)]
struct OllamaPsModel {
    name: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    size_vram: u64,
    context_length: Option<u32>,
    expires_at: Option<String>,
}

#[derive(Deserialize)]
struct OllamaShowResponse {
    #[serde(default)]
    parameters: String,
    #[serde(default)]
    template: String,
    #[serde(default)]
    system: String,
    #[serde(default)]
    details: Option<OllamaTagDetails>,
    #[serde(default)]
    capabilities: Vec<String>,
    #[serde(default)]
    model_info: BTreeMap<String, Value>,
}

#[async_trait]
impl RunnerAdapter for OllamaAdapter {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn health(&self) -> Result<String> {
        let resp = self
            .client
            .get(self.endpoint("/api/version"))
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .with_context(|| {
                format!(
                    "Cannot reach Ollama at {}. Is ollama running? (systemctl start ollama)",
                    self.base_url
                )
            })?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "Ollama health check returned HTTP {}",
                resp.status()
            ));
        }
        let body = resp
            .text()
            .await
            .context("Failed to read Ollama /api/version response body")?;
        parse_ollama_health_json(&body)
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let resp = self
            .client
            .get(self.endpoint("/api/tags"))
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .with_context(|| format!("Failed to reach Ollama at {}", self.base_url))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("GET /api/tags failed ({status}): {body}"));
        }

        let tags: OllamaTagsResponse = resp
            .json()
            .await
            .context("Failed to parse /api/tags JSON response")?;

        let running = self.list_running().await.unwrap_or_default();

        let mut models: Vec<ModelInfo> = tags
            .models
            .into_iter()
            .map(|m| {
                let ps_match = running.iter().find(|r| r.name == m.name);
                let details = m.details.unwrap_or(OllamaTagDetails {
                    parameter_size: String::new(),
                    quantization_level: String::new(),
                    family: String::new(),
                    format: String::new(),
                });
                ModelInfo {
                    name: m.name,
                    parameter_size: details.parameter_size,
                    quantization: details.quantization_level,
                    family: details.family,
                    disk_size: m.size,
                    loaded: ps_match.is_some(),
                    size_vram: ps_match.map(|r| r.size_vram).unwrap_or(0),
                    size_total: ps_match.map(|r| r.size).unwrap_or(0),
                    context_length: ps_match.and_then(|r| r.context_length),
                }
            })
            .collect();

        models.sort_by(|a, b| b.loaded.cmp(&a.loaded).then_with(|| a.name.cmp(&b.name)));
        Ok(models)
    }

    async fn list_running(&self) -> Result<Vec<RunningModel>> {
        let resp = self
            .client
            .get(self.endpoint("/api/ps"))
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .with_context(|| format!("Failed to query /api/ps at {}", self.base_url))?;

        if !resp.status().is_success() {
            return Err(anyhow!("GET /api/ps failed ({})", resp.status()));
        }

        let ps: OllamaPsResponse = resp
            .json()
            .await
            .context("Failed to parse /api/ps JSON response")?;

        Ok(ps
            .models
            .into_iter()
            .map(|m| RunningModel {
                name: m.name,
                size: m.size,
                size_vram: m.size_vram,
                context_length: m.context_length,
                expires_at: m.expires_at,
            })
            .collect())
    }

    async fn unload_model(&self, model: &str) -> Result<()> {
        if model.trim().is_empty() {
            return Err(anyhow!("No active model selected to unload"));
        }
        let body = OllamaUnloadRequest {
            model,
            keep_alive: 0,
            stream: false,
        };
        let resp = self
            .client
            .post(self.endpoint("/api/generate"))
            .timeout(Duration::from_secs(8))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("Failed to unload model '{model}'"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("Unload failed ({status}): {text}"));
        }
        Ok(())
    }

    async fn pull_model(
        &self,
        model: &str,
        tx: mpsc::UnboundedSender<PullProgress>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        let target = model.trim().to_string();
        if target.is_empty() {
            return Err(anyhow!("Model name cannot be empty"));
        }

        let resp = self
            .client
            .post(self.endpoint("/api/pull"))
            .json(&OllamaPullRequest {
                model: &target,
                stream: true,
            })
            .send()
            .await
            .with_context(|| format!("Failed to start pull for '{target}'"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let msg = format!("POST /api/pull failed ({status}): {text}");
            let _ = tx.send(PullProgress {
                model: target,
                status: "failed".to_string(),
                completed: 0,
                total: 0,
                done: true,
                error: Some(msg.clone()),
            });
            return Err(anyhow!(msg));
        }

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::with_capacity(2048);

        loop {
            tokio::select! {
                changed = cancel.changed() => {
                    match changed {
                        Ok(()) if *cancel.borrow() => {
                            let _ = tx.send(PullProgress {
                                model: target,
                                status: "cancelled".to_string(),
                                completed: 0,
                                total: 0,
                                done: true,
                                error: Some("Pull cancelled by user.".to_string()),
                            });
                            return Ok(());
                        }
                        Err(_) => {
                            let msg = "Pull aborted: cancel channel closed.".to_string();
                            let _ = tx.send(PullProgress {
                                model: target,
                                status: "cancelled".to_string(),
                                completed: 0,
                                total: 0,
                                done: true,
                                error: Some(msg.clone()),
                            });
                            return Err(anyhow!(msg));
                        }
                        Ok(()) => {}
                    }
                }
                next_item = byte_stream.next() => {
                    match next_item {
                        Some(Ok(chunk)) => {
                            let lines = match push_ndjson_chunk(
                                &mut line_buf,
                                &chunk,
                                MAX_STREAM_LINE_BYTES,
                            ) {
                                Ok(lines) => lines,
                                Err(err) => {
                                    let msg = err.to_string();
                                    let _ = tx.send(PullProgress {
                                        model: target.clone(),
                                        status: "error".to_string(),
                                        completed: 0,
                                        total: 0,
                                        done: true,
                                        error: Some(msg.clone()),
                                    });
                                    return Err(err);
                                }
                            };
                            for trimmed in lines {
                                match parse_pull_line(&trimmed, &target) {
                                    Ok(progress) => {
                                        let is_done = progress.done;
                                        let _ = tx.send(progress);
                                        if is_done {
                                            return Ok(());
                                        }
                                    }
                                    Err(err) => {
                                        let msg = err.to_string();
                                        let _ = tx.send(PullProgress {
                                            model: target.clone(),
                                            status: "error".to_string(),
                                            completed: 0,
                                            total: 0,
                                            done: true,
                                            error: Some(msg.clone()),
                                        });
                                        return Err(err);
                                    }
                                }
                            }
                        }
                        Some(Err(err)) => {
                            let msg = format!("Pull stream error: {err}");
                            let _ = tx.send(PullProgress {
                                model: target,
                                status: "error".to_string(),
                                completed: 0,
                                total: 0,
                                done: true,
                                error: Some(msg.clone()),
                            });
                            return Err(anyhow!(msg));
                        }
                        None => {
                            // Returning early on "success" above means saw_success is false at EOF.
                            match finalize_pull_eof(&mut line_buf, &target, false) {
                                Ok(Some(progress)) => {
                                    let _ = tx.send(progress);
                                    return Ok(());
                                }
                                Ok(None) => return Ok(()),
                                Err(err) => {
                                    let msg = err.to_string();
                                    let _ = tx.send(PullProgress {
                                        model: target,
                                        status: "error".to_string(),
                                        completed: 0,
                                        total: 0,
                                        done: true,
                                        error: Some(msg.clone()),
                                    });
                                    return Err(err);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    async fn delete_model(&self, model: &str) -> Result<()> {
        let target = model.trim();
        if target.is_empty() {
            return Err(anyhow!("No model specified to delete"));
        }

        let resp = self
            .client
            .delete(self.endpoint("/api/delete"))
            .timeout(Duration::from_secs(10))
            .json(&OllamaModelRequest { model: target })
            .send()
            .await
            .with_context(|| format!("Failed to call DELETE /api/delete for '{target}'"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("DELETE /api/delete failed ({status}): {text}"));
        }
        Ok(())
    }

    async fn show_model(&self, model: &str) -> Result<ModelDetails> {
        let target = model.trim();
        if target.is_empty() {
            return Err(anyhow!("No model selected to inspect"));
        }

        let resp = self
            .client
            .post(self.endpoint("/api/show"))
            .timeout(Duration::from_secs(6))
            .json(&OllamaModelRequest { model: target })
            .send()
            .await
            .with_context(|| format!("Failed to call POST /api/show for '{target}'"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("POST /api/show failed ({status}): {text}"));
        }

        let info: OllamaShowResponse = resp
            .json()
            .await
            .context("Failed to parse /api/show JSON response")?;

        let ctx_len = info.model_info.iter().find_map(|(k, v)| {
            if k.ends_with(".context_length") {
                v.as_u64().map(|n| n as u32)
            } else {
                None
            }
        });

        let details = info.details.unwrap_or(OllamaTagDetails {
            parameter_size: String::new(),
            quantization_level: String::new(),
            family: String::new(),
            format: String::new(),
        });

        Ok(ModelDetails {
            name: target.to_string(),
            family: details.family,
            format: details.format,
            parameter_size: details.parameter_size,
            quantization: details.quantization_level,
            context_length: ctx_len,
            capabilities: info.capabilities,
            parameters: info.parameters,
            template: info.template,
            system: info.system,
        })
    }

    async fn chat_stream(
        &self,
        messages: Vec<ChatMessage>,
        options: GenerationOptions,
        tx: mpsc::UnboundedSender<StreamEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        let out_messages: Vec<OllamaOutMessage<'_>> = messages
            .iter()
            .map(|m| OllamaOutMessage {
                role: m.role.as_str(),
                content: m.content.as_str(),
            })
            .collect();

        let mut payload = OllamaChatRequest {
            model: &options.model,
            messages: out_messages,
            stream: true,
            think: Some(options.think),
            keep_alive: encode_keep_alive(&options.keep_alive),
            options: OllamaRequestOptions {
                num_ctx: options.num_ctx,
                temperature: options.temperature,
                top_p: options.top_p,
            },
        };

        let resp = loop {
            let resp = self
                .client
                .post(self.endpoint("/api/chat"))
                .json(&payload)
                .send()
                .await
                .with_context(|| {
                    format!(
                        "Cannot connect to Ollama at {}. Start it with 'ollama serve' or 'systemctl start ollama'.",
                        self.base_url
                    )
                })?;

            if !resp.status().is_success() {
                let status = resp.status();
                let err_text = resp.text().await.unwrap_or_default();
                if payload.think.is_some() && is_think_unsupported_err(status, &err_text) {
                    payload.think = None;
                    continue;
                }
                return Err(anyhow!(
                    "Ollama /api/chat returned HTTP {status}: {err_text}"
                ));
            }
            break resp;
        };

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf: Vec<u8> = Vec::with_capacity(4096);
        let mut final_stats = GenerationStats::default();
        let mut saw_done = false;

        loop {
            tokio::select! {
                changed = cancel.changed() => {
                    match changed {
                        Ok(()) if *cancel.borrow() => {
                            let _ = tx.send(StreamEvent::Done(final_stats));
                            return Ok(());
                        }
                        Err(_) => {
                            return Err(anyhow!("Ollama stream aborted: cancel channel closed."));
                        }
                        Ok(()) => {}
                    }
                }
                next_item = byte_stream.next() => {
                    match next_item {
                        Some(Ok(chunk)) => {
                            let lines = push_ndjson_chunk(
                                &mut line_buf,
                                &chunk,
                                MAX_STREAM_LINE_BYTES,
                            )?;
                            for trimmed in lines {
                                if let Some(stats) = handle_ndjson_line(&trimmed, &tx)? {
                                    final_stats = stats;
                                    let _ = tx.send(StreamEvent::Done(final_stats));
                                    return Ok(());
                                }
                            }
                        }
                        Some(Err(err)) => {
                            return Err(anyhow!("Stream read error from Ollama: {err}"));
                        }
                        None => {
                            if !line_buf.is_empty() {
                                let trimmed = String::from_utf8_lossy(&line_buf).trim().to_string();
                                if !trimmed.is_empty() {
                                    if let Some(stats) = handle_ndjson_line(&trimmed, &tx)? {
                                        final_stats = stats;
                                        saw_done = true;
                                    }
                                }
                            }
                            let stats = finalize_ollama_chat_eof(saw_done, final_stats)?;
                            let _ = tx.send(StreamEvent::Done(stats));
                            return Ok(());
                        }
                    }
                }
            }
        }
    }
}

fn handle_ndjson_line(
    line: &str,
    tx: &mpsc::UnboundedSender<StreamEvent>,
) -> Result<Option<GenerationStats>> {
    let chunk: OllamaChatChunk = serde_json::from_str(line)
        .with_context(|| format!("Invalid NDJSON line from Ollama: {line}"))?;

    if let Some(err) = chunk.error {
        return Err(anyhow!(err));
    }

    if let Some(msg) = chunk.message {
        if let Some(thinking) = msg.thinking {
            if !thinking.is_empty() {
                let _ = tx.send(StreamEvent::ThinkingDelta(thinking));
            }
        }
        if !msg.content.is_empty() {
            let _ = tx.send(StreamEvent::ContentDelta(msg.content));
        }
    }

    if chunk.done {
        return Ok(Some(GenerationStats {
            eval_count: chunk.eval_count.unwrap_or(0),
            eval_duration_ns: chunk.eval_duration.unwrap_or(0),
            prompt_eval_count: chunk.prompt_eval_count.unwrap_or(0),
            prompt_eval_duration_ns: chunk.prompt_eval_duration.unwrap_or(0),
            tok_per_sec_override: None,
        }));
    }

    Ok(None)
}

/// Appends stream bytes to `buf`, extracts complete newline-delimited non-empty lines,
/// and enforces `max_bytes` on any single buffered line to prevent unbounded memory growth.
pub(crate) fn push_ndjson_chunk(
    buf: &mut Vec<u8>,
    chunk: &[u8],
    max_bytes: usize,
) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    while let Some(rel_pos) = chunk[start..].iter().position(|&b| b == b'\n') {
        let end = start + rel_pos;
        let segment = &chunk[start..end];
        if buf.len().saturating_add(segment.len()) > max_bytes {
            buf.clear();
            return Err(anyhow!(
                "Stream line exceeded maximum buffer size ({max_bytes} bytes)."
            ));
        }
        buf.extend_from_slice(segment);
        let trimmed = String::from_utf8_lossy(buf).trim().to_string();
        buf.clear();
        if !trimmed.is_empty() {
            lines.push(trimmed);
        }
        start = end + 1;
    }
    let remainder = &chunk[start..];
    if buf.len().saturating_add(remainder.len()) > max_bytes {
        buf.clear();
        return Err(anyhow!(
            "Stream line exceeded maximum buffer size ({max_bytes} bytes)."
        ));
    }
    buf.extend_from_slice(remainder);
    Ok(lines)
}

fn parse_pull_line(line: &str, model: &str) -> Result<PullProgress> {
    let parsed: OllamaPullChunk = serde_json::from_str(line)
        .with_context(|| format!("Invalid /api/pull NDJSON: {line}"))?;
    if let Some(err) = parsed.error {
        return Err(anyhow!(err));
    }
    let is_done = parsed.status.eq_ignore_ascii_case("success");
    Ok(PullProgress {
        model: model.to_string(),
        status: parsed.status,
        completed: parsed.completed.unwrap_or(0),
        total: parsed.total.unwrap_or(0),
        done: is_done,
        error: None,
    })
}

/// Flushes any residual NDJSON bytes at EOF (without a trailing newline) and rejects
/// streams that contain an error payload or terminate without a `"success"` status.
fn finalize_pull_eof(
    line_buf: &mut Vec<u8>,
    model: &str,
    saw_success: bool,
) -> Result<Option<PullProgress>> {
    if !line_buf.is_empty() {
        let trimmed = String::from_utf8_lossy(line_buf).trim().to_string();
        line_buf.clear();
        if !trimmed.is_empty() {
            let progress = parse_pull_line(&trimmed, model)?;
            if progress.done {
                return Ok(Some(progress));
            }
            return Err(anyhow!(
                "Pull stream for '{model}' ended unexpectedly (last status: '{}').",
                progress.status
            ));
        }
    }
    if saw_success {
        return Ok(None);
    }
    Err(anyhow!(
        "Pull stream for '{model}' ended before reporting completion status 'success'."
    ))
}

fn parse_ollama_health_json(body: &str) -> Result<String> {
    let parsed: OllamaVersionResponse = serde_json::from_str(body)
        .with_context(|| "Ollama /api/version returned invalid JSON")?;
    if parsed.version.trim().is_empty() {
        Ok("ok".to_string())
    } else {
        Ok(format!("v{}", parsed.version.trim()))
    }
}

fn finalize_ollama_chat_eof(
    saw_done: bool,
    final_stats: GenerationStats,
) -> Result<GenerationStats> {
    if saw_done {
        Ok(final_stats)
    } else {
        Err(anyhow!(
            "Ollama chat stream ended before receiving completion marker (done: true)."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pull_eof_parses_residual_success_and_rejects_errors_or_truncation() {
        // Residual JSON line without trailing newline reporting success -> Ok(Some(done=true))
        let mut ok_buf = b"{\"status\":\"success\"}".to_vec();
        let res = finalize_pull_eof(&mut ok_buf, "qwen3:8b", false).unwrap();
        let progress = res.expect("expected final success progress");
        assert!(progress.done);
        assert_eq!(progress.status, "success");

        // Residual JSON line with error field -> Err
        let mut err_buf = b"{\"error\":\"manifest not found\"}".to_vec();
        let err = finalize_pull_eof(&mut err_buf, "qwen3:8b", false).unwrap_err();
        assert!(err.to_string().contains("manifest not found"));

        // Residual non-success status at EOF -> Err
        let mut partial_buf = b"{\"status\":\"pulling digest\",\"completed\":10,\"total\":100}".to_vec();
        let err = finalize_pull_eof(&mut partial_buf, "qwen3:8b", false).unwrap_err();
        assert!(err.to_string().contains("ended unexpectedly"));

        // Empty EOF without prior success -> Err
        let mut empty_buf = Vec::new();
        let err = finalize_pull_eof(&mut empty_buf, "qwen3:8b", false).unwrap_err();
        assert!(err.to_string().contains("success"));
    }

    #[test]
    fn ndjson_buffer_rejects_oversized_line() {
        let mut buf = Vec::new();
        let oversized = vec![b'x'; 128];
        let err = push_ndjson_chunk(&mut buf, &oversized, 64).unwrap_err();
        assert!(err.to_string().contains("maximum buffer size"));
        assert!(buf.is_empty());

        // Multiple short lines below the limit succeed even when total chunk > limit.
        let combined = b"{\"a\":1}\n{\"b\":2}\n{\"c\":3}\n";
        let lines = push_ndjson_chunk(&mut buf, combined, 12).unwrap();
        assert_eq!(lines.len(), 3);
    }

    #[test]
    fn health_json_rejects_malformed_body() {
        assert_eq!(parse_ollama_health_json("{\"version\":\"0.6.5\"}").unwrap(), "v0.6.5");
        assert_eq!(parse_ollama_health_json("{}").unwrap(), "ok");
        assert!(parse_ollama_health_json("not valid json").is_err());
        assert!(parse_ollama_health_json("<html>proxy error</html>").is_err());
    }

    #[test]
    fn chat_stream_eof_requires_done_marker() {
        assert!(finalize_ollama_chat_eof(true, GenerationStats::default()).is_ok());
        let err = finalize_ollama_chat_eof(false, GenerationStats::default()).unwrap_err();
        assert!(err.to_string().contains("done: true"));
    }

    #[test]
    fn think_none_is_omitted_and_unsupported_error_requires_matching_bad_request() {
        let generate_payload = OllamaGenerateRequest {
            model: "model",
            prompt: "prompt",
            stream: true,
            think: None,
            options: OllamaGenerateOptions {
                num_ctx: 2048,
                temperature: 0.0,
                num_predict: 96,
            },
        };
        let generate_json = serde_json::to_value(generate_payload).unwrap();
        assert!(generate_json.get("think").is_none());

        let chat_payload = OllamaChatRequest {
            model: "model",
            messages: Vec::new(),
            stream: true,
            think: None,
            keep_alive: Value::from("5m"),
            options: OllamaRequestOptions {
                num_ctx: 2048,
                temperature: 0.0,
                top_p: None,
            },
        };
        let chat_json = serde_json::to_value(chat_payload).unwrap();
        assert!(chat_json.get("think").is_none());

        assert!(is_think_unsupported_err(
            StatusCode::BAD_REQUEST,
            "This model DOES NOT SUPPORT THINKING"
        ));
        assert!(!is_think_unsupported_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "This model does not support thinking"
        ));
        assert!(!is_think_unsupported_err(
            StatusCode::BAD_REQUEST,
            "invalid model option"
        ));
    }

    #[test]
    fn closed_cancel_channel_exits_immediately() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(async {
            let (tx, mut rx) = watch::channel(false);
            drop(tx);
            let res = tokio::time::timeout(Duration::from_millis(250), rx.changed())
                .await
                .expect("watch::changed must not hang after sender is dropped");
            assert!(res.is_err());
        });
    }
}
