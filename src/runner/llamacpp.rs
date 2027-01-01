use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, watch};

use crate::runner::{
    ChatMessage, GenerationOptions, GenerationStats, ModelDetails, ModelInfo, PullProgress,
    RunnerAdapter, RunningModel, StreamEvent, MAX_STREAM_LINE_BYTES,
};

pub struct LlamaCppAdapter {
    base_url: String,
    client: Client,
}

impl LlamaCppAdapter {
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

    fn format_prompt(messages: &[ChatMessage]) -> String {
        let mut out = String::new();
        for msg in messages {
            out.push_str("<|im_start|>");
            out.push_str(&msg.role);
            out.push('\n');
            out.push_str(&msg.content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        out
    }

    async fn apply_template(&self, messages: &[ChatMessage]) -> Option<String> {
        let req_msgs: Vec<LlamaTemplateMessage<'_>> = messages
            .iter()
            .map(|m| LlamaTemplateMessage {
                role: m.role.as_str(),
                content: m.content.as_str(),
            })
            .collect();
        let resp = self
            .client
            .post(self.endpoint("/apply-template"))
            .timeout(Duration::from_secs(3))
            .json(&LlamaApplyTemplateRequest { messages: req_msgs })
            .send()
            .await
            .ok()?;
        let code = resp.status().as_u16();
        if matches!(code, 404 | 405 | 501) || !resp.status().is_success() {
            return None;
        }
        let parsed: LlamaApplyTemplateResponse = resp.json().await.ok()?;
        if parsed.prompt.is_empty() {
            None
        } else {
            Some(parsed.prompt)
        }
    }
}

#[derive(Serialize)]
struct LlamaTemplateMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct LlamaApplyTemplateRequest<'a> {
    messages: Vec<LlamaTemplateMessage<'a>>,
}

#[derive(Deserialize)]
struct LlamaApplyTemplateResponse {
    #[serde(default)]
    prompt: String,
}

struct SseEventParser {
    buf: Vec<u8>,
    data_lines: Vec<String>,
    data_bytes: usize,
    max_bytes: usize,
}

impl Default for SseEventParser {
    fn default() -> Self {
        Self::with_max_bytes(MAX_STREAM_LINE_BYTES)
    }
}

impl SseEventParser {
    fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            buf: Vec::new(),
            data_lines: Vec::new(),
            data_bytes: 0,
            max_bytes,
        }
    }

    fn push_chunk(&mut self, bytes: &[u8]) -> Result<Vec<String>> {
        let mut events = Vec::new();
        let mut start = 0usize;
        while let Some(rel_pos) = bytes[start..].iter().position(|&b| b == b'\n') {
            let end = start + rel_pos;
            let segment = &bytes[start..end];
            if self.buf.len().saturating_add(segment.len()) > self.max_bytes {
                self.buf.clear();
                self.data_lines.clear();
                self.data_bytes = 0;
                return Err(anyhow!(
                    "SSE line exceeded maximum buffer size ({} bytes).",
                    self.max_bytes
                ));
            }
            self.buf.extend_from_slice(segment);
            let line = String::from_utf8_lossy(&self.buf);
            let line = line.trim_end_matches('\n').trim_end_matches('\r').to_string();
            self.buf.clear();
            self.process_line(&line, &mut events)?;
            start = end + 1;
        }
        let remainder = &bytes[start..];
        if self.buf.len().saturating_add(remainder.len()) > self.max_bytes {
            self.buf.clear();
            self.data_lines.clear();
            self.data_bytes = 0;
            return Err(anyhow!(
                "SSE line exceeded maximum buffer size ({} bytes).",
                self.max_bytes
            ));
        }
        self.buf.extend_from_slice(remainder);
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<String>> {
        let mut events = Vec::new();
        if !self.buf.is_empty() {
            let raw: Vec<u8> = std::mem::take(&mut self.buf);
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim_end_matches('\n').trim_end_matches('\r');
            self.process_line(line, &mut events)?;
        }
        self.flush_event(&mut events);
        Ok(events)
    }

    fn process_line(&mut self, line: &str, events: &mut Vec<String>) -> Result<()> {
        if line.is_empty() {
            self.flush_event(events);
            return Ok(());
        }
        if line.starts_with(':') {
            return Ok(());
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let val = rest.strip_prefix(' ').unwrap_or(rest);
            let sep = usize::from(!self.data_lines.is_empty());
            let next_bytes = self.data_bytes.saturating_add(sep).saturating_add(val.len());
            if next_bytes > self.max_bytes {
                self.data_lines.clear();
                self.data_bytes = 0;
                return Err(anyhow!(
                    "SSE event payload exceeded maximum buffer size ({} bytes).",
                    self.max_bytes
                ));
            }
            self.data_bytes = next_bytes;
            self.data_lines.push(val.to_string());
        }
        Ok(())
    }

    fn flush_event(&mut self, events: &mut Vec<String>) {
        if !self.data_lines.is_empty() {
            events.push(self.data_lines.join("\n"));
            self.data_lines.clear();
            self.data_bytes = 0;
        }
    }
}

#[derive(Deserialize)]
struct LlamaHealthResponse {
    #[serde(default)]
    status: String,
}

#[derive(Deserialize)]
struct LlamaPropsResponse {
    model_path: Option<String>,
    total_slots: Option<u32>,
    chat_template: Option<String>,
    default_generation_settings: Option<LlamaGenSettings>,
}

#[derive(Deserialize)]
struct LlamaGenSettings {
    n_ctx: Option<u32>,
    #[serde(default)]
    params: Option<LlamaGenParams>,
}

#[derive(Deserialize)]
struct LlamaGenParams {
    temperature: Option<f32>,
    n_predict: Option<i32>,
}

#[derive(Serialize)]
struct LlamaTokenizeRequest<'a> {
    content: &'a str,
}

#[derive(Deserialize)]
struct LlamaTokenizeResponse {
    #[serde(default)]
    tokens: Vec<i64>,
}

#[derive(Serialize)]
struct LlamaCompletionRequest<'a> {
    prompt: &'a str,
    stream: bool,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    n_predict: i32,
    stop: [&'a str; 5],
    cache_prompt: bool,
}

#[derive(Debug, Deserialize)]
struct LlamaCompletionChunk {
    #[serde(default)]
    content: String,
    #[serde(default)]
    stop: bool,
    tokens_evaluated: Option<u64>,
    tokens_predicted: Option<u64>,
    timings: Option<LlamaTimings>,
}

#[derive(Debug, Deserialize)]
struct LlamaTimings {
    prompt_ms: Option<f64>,
    predicted_ms: Option<f64>,
    predicted_n: Option<u64>,
    prompt_n: Option<u64>,
    predicted_per_second: Option<f64>,
}

fn stats_from_chunk(parsed: &LlamaCompletionChunk) -> GenerationStats {
    let mut stats = GenerationStats::default();
    if let Some(t) = &parsed.timings {
        stats.eval_count = t.predicted_n.or(parsed.tokens_predicted).unwrap_or(0);
        stats.eval_duration_ns = (t.predicted_ms.unwrap_or(0.0) * 1_000_000.0) as u64;
        stats.prompt_eval_count = t.prompt_n.or(parsed.tokens_evaluated).unwrap_or(0);
        stats.prompt_eval_duration_ns = (t.prompt_ms.unwrap_or(0.0) * 1_000_000.0) as u64;
        if let Some(pps) = t.predicted_per_second {
            if pps.is_finite() && pps > 0.0 {
                stats.tok_per_sec_override = Some(pps);
            }
        }
    } else {
        stats.eval_count = parsed.tokens_predicted.unwrap_or(0);
        stats.prompt_eval_count = parsed.tokens_evaluated.unwrap_or(0);
    }
    stats
}

#[async_trait]
impl RunnerAdapter for LlamaCppAdapter {
    fn name(&self) -> &'static str {
        "llamacpp"
    }

    fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn health(&self) -> Result<String> {
        let resp = self
            .client
            .get(self.endpoint("/health"))
            .timeout(Duration::from_secs(3))
            .send()
            .await
            .with_context(|| {
                format!(
                    "Cannot reach llama.cpp server at {}. Launch llama-server first.",
                    self.base_url
                )
            })?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if status.as_u16() == 503 {
            return Err(anyhow!("llama.cpp server is loading model (HTTP 503)"));
        }
        if !status.is_success() {
            return Err(anyhow!("GET /health returned HTTP {status}: {body}"));
        }
        if let Ok(parsed) = serde_json::from_str::<LlamaHealthResponse>(&body) {
            if !parsed.status.is_empty() {
                return Ok(parsed.status);
            }
        }
        Ok("ok".to_string())
    }

    async fn count_tokens(&self, text: &str) -> Result<Option<usize>> {
        if text.is_empty() {
            return Ok(Some(0));
        }
        let resp = self
            .client
            .post(self.endpoint("/tokenize"))
            .timeout(Duration::from_secs(3))
            .json(&LlamaTokenizeRequest { content: text })
            .send()
            .await
            .with_context(|| format!("Failed to reach /tokenize at {}", self.base_url))?;
        if !resp.status().is_success() {
            return Ok(None);
        }
        let parsed: LlamaTokenizeResponse = resp
            .json()
            .await
            .context("Failed to parse llama.cpp /tokenize response")?;
        Ok(Some(parsed.tokens.len()))
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let resp = self
            .client
            .get(self.endpoint("/props"))
            .timeout(Duration::from_secs(4))
            .send()
            .await
            .with_context(|| format!("Failed to reach /props at {}", self.base_url))?;

        if !resp.status().is_success() {
            return Err(anyhow!("GET /props returned HTTP {}", resp.status()));
        }

        let props: LlamaPropsResponse = resp
            .json()
            .await
            .context("Failed to parse llama.cpp /props response")?;

        let name = props
            .model_path
            .and_then(|p| p.rsplit(['/', '\\']).next().map(|s| s.to_string()))
            .unwrap_or_else(|| "llama-server-model".to_string());

        let n_ctx = props
            .default_generation_settings
            .and_then(|s| s.n_ctx);

        let quant = name
            .split(['-', '_', '.'])
            .find(|tok| {
                let up = tok.to_ascii_uppercase();
                up.starts_with('Q') && up.chars().nth(1).is_some_and(|c| c.is_ascii_digit())
            })
            .unwrap_or("gguf")
            .to_ascii_uppercase();

        Ok(vec![ModelInfo {
            name,
            parameter_size: "active".to_string(),
            quantization: quant,
            family: "llama.cpp".to_string(),
            disk_size: 0,
            loaded: true,
            size_vram: 0,
            size_total: 0,
            context_length: n_ctx,
        }])
    }

    async fn list_running(&self) -> Result<Vec<RunningModel>> {
        let models = self.list_models().await?;
        Ok(models
            .into_iter()
            .map(|m| RunningModel {
                name: m.name,
                size: 0,
                size_vram: 0,
                context_length: m.context_length,
                expires_at: None,
            })
            .collect())
    }

    async fn unload_model(&self, _model: &str) -> Result<()> {
        Err(anyhow!(
            "llama.cpp keeps its loaded GGUF pinned per process; restart llama-server to swap or unload."
        ))
    }

    async fn pull_model(
        &self,
        model: &str,
        tx: mpsc::UnboundedSender<PullProgress>,
        _cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        let msg = "Model pulling is supported on native Ollama only; download GGUF files externally for llama.cpp.".to_string();
        let _ = tx.send(PullProgress {
            model: model.to_string(),
            status: "unsupported".to_string(),
            completed: 0,
            total: 0,
            done: true,
            error: Some(msg.clone()),
        });
        Err(anyhow!(msg))
    }

    async fn delete_model(&self, _model: &str) -> Result<()> {
        Err(anyhow!(
            "Model deletion is supported on native Ollama only; remove local GGUF files manually."
        ))
    }

    async fn show_model(&self, model: &str) -> Result<ModelDetails> {
        let resp = self
            .client
            .get(self.endpoint("/props"))
            .timeout(Duration::from_secs(4))
            .send()
            .await
            .with_context(|| format!("Failed to reach /props at {}", self.base_url))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("GET /props returned HTTP {status}: {body}"));
        }
        let props: LlamaPropsResponse = resp
            .json()
            .await
            .context("Failed to parse /props response")?;

        let name = props
            .model_path
            .clone()
            .and_then(|p| p.rsplit(['/', '\\']).next().map(|s| s.to_string()))
            .unwrap_or_else(|| model.to_string());

        let n_ctx = props.default_generation_settings.as_ref().and_then(|s| s.n_ctx);
        let mut params_lines = Vec::new();
        if let Some(slots) = props.total_slots {
            params_lines.push(format!("total_slots: {slots}"));
        }
        if let Some(settings) = &props.default_generation_settings {
            if let Some(p) = &settings.params {
                if let Some(t) = p.temperature {
                    params_lines.push(format!("default_temperature: {t:.2}"));
                }
                if let Some(np) = p.n_predict {
                    params_lines.push(format!("default_n_predict: {np}"));
                }
            }
        }
        if let Some(full) = props.model_path {
            params_lines.push(format!("path: {full}"));
        }

        Ok(ModelDetails {
            name,
            family: "llama.cpp".to_string(),
            format: "gguf".to_string(),
            parameter_size: "active".to_string(),
            quantization: "gguf".to_string(),
            context_length: n_ctx,
            capabilities: vec!["completion".to_string(), "tokenize".to_string()],
            parameters: params_lines.join("\n"),
            template: props
                .chat_template
                .unwrap_or_else(|| "<|im_start|>{role}\n{content}<|im_end|>".to_string()),
            system: String::new(),
        })
    }

    async fn chat_stream(
        &self,
        messages: Vec<ChatMessage>,
        options: GenerationOptions,
        tx: mpsc::UnboundedSender<StreamEvent>,
        mut cancel: watch::Receiver<bool>,
    ) -> Result<()> {
        let prompt = match self.apply_template(&messages).await {
            Some(rendered) => rendered,
            None => Self::format_prompt(&messages),
        };
        let req = LlamaCompletionRequest {
            prompt: &prompt,
            stream: true,
            temperature: options.temperature,
            top_p: options.top_p,
            n_predict: options.n_predict,
            stop: ["<|im_end|>", "</s>", "<|eot_id|>", "<|end|>", "<end_of_turn>"],
            cache_prompt: true,
        };

        let resp = self
            .client
            .post(self.endpoint("/completion"))
            .json(&req)
            .send()
            .await
            .with_context(|| {
                format!(
                    "Cannot reach llama.cpp /completion at {}. Start llama-server first.",
                    self.base_url
                )
            })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("llama.cpp /completion returned HTTP {status}: {body}"));
        }

        let mut byte_stream = resp.bytes_stream();
        let mut parser = SseEventParser::default();
        let mut stats = GenerationStats::default();
        let mut saw_terminal = false;

        loop {
            tokio::select! {
                changed = cancel.changed() => {
                    match changed {
                        Ok(()) if *cancel.borrow() => {
                            let _ = tx.send(StreamEvent::Done(stats));
                            return Ok(());
                        }
                        Err(_) => {
                            return Err(anyhow!("llama.cpp stream aborted: cancel channel closed."));
                        }
                        Ok(()) => {}
                    }
                }
                next_item = byte_stream.next() => {
                    match next_item {
                        Some(Ok(chunk)) => {
                            let events = parser.push_chunk(&chunk)?;
                            for data in events {
                                if handle_llamacpp_sse_event(
                                    &data,
                                    &tx,
                                    &mut stats,
                                    &mut saw_terminal,
                                )? {
                                    let _ = tx.send(StreamEvent::Done(stats));
                                    return Ok(());
                                }
                            }
                        }
                        Some(Err(err)) => {
                            return Err(anyhow!("llama.cpp stream error: {err}"));
                        }
                        None => {
                            let events = parser.finish()?;
                            for data in events {
                                if handle_llamacpp_sse_event(
                                    &data,
                                    &tx,
                                    &mut stats,
                                    &mut saw_terminal,
                                )? {
                                    let _ = tx.send(StreamEvent::Done(stats));
                                    return Ok(());
                                }
                            }
                            let final_stats = finalize_llamacpp_chat_eof(saw_terminal, stats)?;
                            let _ = tx.send(StreamEvent::Done(final_stats));
                            return Ok(());
                        }
                    }
                }
            }
        }
    }
}

fn handle_llamacpp_sse_event(
    data: &str,
    tx: &mpsc::UnboundedSender<StreamEvent>,
    stats: &mut GenerationStats,
    saw_terminal: &mut bool,
) -> Result<bool> {
    let json_str = data.trim();
    if json_str.is_empty() {
        return Ok(false);
    }
    if json_str == "[DONE]" {
        *saw_terminal = true;
        return Ok(false);
    }
    let parsed: LlamaCompletionChunk = serde_json::from_str(json_str)
        .with_context(|| format!("Invalid SSE JSON: {json_str}"))?;
    if !parsed.content.is_empty() {
        let _ = tx.send(StreamEvent::ContentDelta(parsed.content.clone()));
    }
    if let Some(t) = &parsed.timings {
        if let Some(pps) = t.predicted_per_second {
            if pps.is_finite() && pps > 0.0 {
                let _ = tx.send(StreamEvent::LiveSpeed(pps));
            }
        }
    }
    if parsed.stop {
        *stats = stats_from_chunk(&parsed);
        *saw_terminal = true;
        return Ok(true);
    }
    Ok(false)
}

fn finalize_llamacpp_chat_eof(
    saw_terminal: bool,
    stats: GenerationStats,
) -> Result<GenerationStats> {
    if saw_terminal {
        Ok(stats)
    } else {
        Err(anyhow!(
            "llama.cpp stream ended before receiving completion marker (stop: true or [DONE])."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llamacpp_timings_into_tok_per_sec() {
        let json = r#"{
            "content": "",
            "stop": true,
            "tokens_evaluated": 120,
            "tokens_predicted": 48,
            "timings": {
                "prompt_n": 120,
                "prompt_ms": 300.0,
                "predicted_n": 48,
                "predicted_ms": 1500.0,
                "predicted_per_second": 32.0
            }
        }"#;
        let parsed: LlamaCompletionChunk = serde_json::from_str(json).expect("valid chunk");
        let stats = stats_from_chunk(&parsed);
        assert_eq!(stats.eval_count, 48);
        assert_eq!(stats.prompt_eval_count, 120);
        assert!((stats.eval_tok_per_sec() - 32.0).abs() < 0.01);
    }

    #[test]
    fn formats_chatml_prompt_with_stop_boundary() {
        let msgs = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Be concise.".to_string(),
                thinking: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
                thinking: None,
            },
        ];
        let prompt = LlamaCppAdapter::format_prompt(&msgs);
        assert!(prompt.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn parses_sse_split_across_arbitrary_byte_boundaries() {
        let stream = b": keepalive\r\ndata: {\"content\":\"he\"}\r\n\r\ndata: {\"content\":\"llo\",\"stop\":true}\r\n\r\n";
        for split in 1..stream.len() {
            let mut parser = SseEventParser::default();
            let mut events = parser.push_chunk(&stream[..split]).unwrap();
            events.extend(parser.push_chunk(&stream[split..]).unwrap());
            events.extend(parser.finish().unwrap());
            assert_eq!(
                events,
                vec![
                    "{\"content\":\"he\"}".to_string(),
                    "{\"content\":\"llo\",\"stop\":true}".to_string(),
                ]
            );
        }
    }

    #[test]
    fn handles_multiline_sse_data_with_crlf_and_eof_flush() {
        let mut parser = SseEventParser::default();
        let mut events = parser.push_chunk(b"data: {\"content\":\r\ndata: \"hi\"}\r\n\r\n").unwrap();
        events.extend(parser.push_chunk(b": ping\ndata: [DONE]").unwrap());
        events.extend(parser.finish().unwrap());
        assert_eq!(
            events,
            vec![
                "{\"content\":\n\"hi\"}".to_string(),
                "[DONE]".to_string(),
            ]
        );
    }

    #[test]
    fn sse_parser_rejects_oversized_line_and_event() {
        let mut parser = SseEventParser::with_max_bytes(64);
        let big_line = vec![b'a'; 80];
        let err = parser.push_chunk(&big_line).unwrap_err();
        assert!(err.to_string().contains("maximum buffer size"));

        // Two 35-byte data lines join to 71 bytes (> 64) and must be rejected immediately.
        let mut parser = SseEventParser::with_max_bytes(64);
        let err = parser
            .push_chunk(
                b"data: 12345678901234567890123456789012345\ndata: 12345678901234567890123456789012345\n",
            )
            .unwrap_err();
        assert!(err.to_string().contains("maximum buffer size"));

        // Exact 64-byte joined event succeeds, while 65 bytes fails.
        let mut parser = SseEventParser::with_max_bytes(64);
        let ok_64 = format!("data: {}\ndata: {}\n\n", "a".repeat(32), "b".repeat(31));
        let events = parser.push_chunk(ok_64.as_bytes()).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].len(), 64);

        let mut parser = SseEventParser::with_max_bytes(64);
        let over_65 = format!("data: {}\ndata: {}\n\n", "a".repeat(32), "b".repeat(32));
        let err = parser.push_chunk(over_65.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("maximum buffer size"));
    }

    #[test]
    fn llamacpp_chat_stream_eof_requires_terminal_marker() {
        assert!(finalize_llamacpp_chat_eof(true, GenerationStats::default()).is_ok());
        let err = finalize_llamacpp_chat_eof(false, GenerationStats::default()).unwrap_err();
        assert!(err.to_string().contains("[DONE]"));
    }
}
