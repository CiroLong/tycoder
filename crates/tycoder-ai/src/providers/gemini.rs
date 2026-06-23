//! Google Gemini API provider。
//!
//! 使用 Gemini 的 `streamGenerateContent` SSE 端点。
//! Gemini 的 SSE 格式为纯 `data:` 行（无 `event:` 行），
//! 且内容是累积的——需做 diff 提取增量。

use std::collections::BTreeMap;

use serde_json::Value;
use tokio::sync::mpsc;
use tycoder_core::{
    llm::{LlmContent, LlmError, LlmEvent, LlmMessage, LlmProvider, LlmRole, ModelLimits},
    tool::ToolDefinition,
};

use crate::{
    http::{build_client, stream_sse},
    providers::StreamEventParser,
    retry::RetryPolicy,
    serialization::ContentMapper,
    sse_decoder::SseEvent,
};

// ─── Gemini 消息映射 ────────────────────────────────────────────────────

struct GeminiContentMapper;

impl ContentMapper for GeminiContentMapper {
    fn text(text: &str) -> Value {
        serde_json::json!({"text": text})
    }

    fn image(base64: &str, media_type: &str) -> Value {
        serde_json::json!({
            "inline_data": {
                "mime_type": media_type,
                "data": base64
            }
        })
    }

    fn tool_call(_call_id: &str, name: &str, arguments: &Value) -> Value {
        serde_json::json!({
            "function_call": {
                "name": name,
                "args": arguments
            }
        })
    }

    fn tool_result(id: &str, content: &str, _is_error: bool) -> Option<Value> {
        Some(serde_json::json!({
            "function_response": {
                "name": id,
                "response": {"content": content}
            }
        }))
    }

    fn empty() -> Value {
        serde_json::json!({"text": ""})
    }

    fn wrap_user(parts: Vec<Value>) -> Value {
        serde_json::json!({"role": "user", "parts": parts})
    }

    fn wrap_assistant(parts: Vec<Value>) -> Value {
        serde_json::json!({"role": "model", "parts": parts})
    }
}

// ─── 请求构造 ───────────────────────────────────────────────────────────

fn extract_system_parts(messages: &[LlmMessage]) -> Vec<Value> {
    messages
        .iter()
        .filter(|m| matches!(m.role, LlmRole::System))
        .flat_map(|m| m.content.iter())
        .filter_map(|c| match c {
            LlmContent::Text { text } => Some(serde_json::json!({"text": text})),
            _ => None,
        })
        .collect()
}

fn gemini_message_to_json(message: &LlmMessage) -> Option<Value> {
    match message.role {
        LlmRole::System => None,
        LlmRole::User => Some(GeminiContentMapper::map_user(message)),
        LlmRole::Assistant => Some(GeminiContentMapper::map_assistant(message)),
        LlmRole::Tool => {
            let parts: Vec<Value> = message
                .content
                .iter()
                .filter_map(|c| match c {
                    LlmContent::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                    } => GeminiContentMapper::tool_result(tool_call_id, content, *is_error),
                    _ => None,
                })
                .collect();
            Some(serde_json::json!({"role": "tool", "parts": parts}))
        }
    }
}

fn gemini_tools_json(tools: &[ToolDefinition]) -> Value {
    let declarations: Vec<Value> = tools
        .iter()
        .map(|t| {
            serde_json::json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            })
        })
        .collect();
    serde_json::json!([{"function_declarations": declarations}])
}

fn build_gemini_request_body(
    _model_id: &str,
    messages: &[LlmMessage],
    tools: &[ToolDefinition],
    max_tokens: u32,
) -> Value {
    let system_parts = extract_system_parts(messages);
    let contents: Vec<Value> = messages.iter().filter_map(gemini_message_to_json).collect();

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_tokens,
        },
    });

    if !system_parts.is_empty() {
        body["system_instruction"] = serde_json::json!({
            "parts": system_parts,
        });
    }

    if !tools.is_empty() {
        body["tools"] = gemini_tools_json(tools);
    }

    body
}

// ─── GeminiStreamParser ──────────────────────────────────────────────────

/// 累积文本内容，追踪已发增量长度。
struct TextAccumulator {
    full_text: String,
    emitted_len: usize,
}

/// 追踪单个 function call 的累积参数 JSON。
struct FunctionCallState {
    #[allow(dead_code)]
    name: Option<String>,
    args_json: String,
    emitted_len: usize,
    started: bool,
}

/// Gemini SSE 事件 → [`LlmEvent`] 的解析器。
///
/// Gemini 的流式响应内容以累积方式发送（每个 chunk 包含全部已生成内容），
/// 因此需要 diff 来提取增量。
pub struct GeminiStreamParser {
    text_accum: TextAccumulator,
    /// 当前候选中的 function call，按索引区分。
    function_calls: BTreeMap<usize, FunctionCallState>,
    done_sent: bool,
    #[allow(dead_code)]
    /// 累积的 thinking 文本（TODO: 实现 thinking 事件提取）。
    thinking_accum: TextAccumulator,
}

impl Default for GeminiStreamParser {
    fn default() -> Self {
        Self {
            text_accum: TextAccumulator {
                full_text: String::new(),
                emitted_len: 0,
            },
            function_calls: BTreeMap::new(),
            done_sent: false,
            thinking_accum: TextAccumulator {
                full_text: String::new(),
                emitted_len: 0,
            },
        }
    }
}

impl GeminiStreamParser {
    fn emit_text_delta(&mut self, new_full_text: &str, tx: &mpsc::UnboundedSender<LlmEvent>) {
        let delta = &new_full_text[self.text_accum.emitted_len.min(new_full_text.len())..];
        if !delta.is_empty() {
            let _ = tx.send(LlmEvent::ContentDelta {
                delta: delta.to_string(),
            });
        }
        self.text_accum.full_text = new_full_text.to_string();
        self.text_accum.emitted_len = new_full_text.len();
    }
}

impl StreamEventParser for GeminiStreamParser {
    fn ingest_event(&mut self, event: SseEvent, tx: &mpsc::UnboundedSender<LlmEvent>) {
        let data = event.data.trim();
        if data.is_empty() {
            return;
        }

        let value = match serde_json::from_str::<Value>(data) {
            Ok(v) => v,
            Err(_) => {
                tracing::warn!(
                    "Failed to parse Gemini SSE data: {:?}",
                    &data[..data.len().min(80)]
                );
                return;
            }
        };

        // Check for error
        if let Some(error) = value.get("error") {
            self.done_sent = true;
            let message = error["message"]
                .as_str()
                .unwrap_or("Gemini error")
                .to_string();
            let _ = tx.send(LlmEvent::Error { message });
            return;
        }

        // Process candidates
        let Some(candidates) = value["candidates"].as_array() else {
            return;
        };

        for (idx, candidate) in candidates.iter().enumerate() {
            let content = &candidate["content"];
            let parts = match content["parts"].as_array() {
                Some(p) => p,
                None => continue,
            };

            for part in parts {
                if let Some(text) = part["text"].as_str() {
                    self.emit_text_delta(text, tx);
                } else if let Some(fc) = part.get("functionCall") {
                    let name = fc["name"].as_str().unwrap_or_default().to_string();
                    // args may be an object; serialize back to JSON string
                    let args_str = fc["args"].to_string();

                    let state =
                        self.function_calls
                            .entry(idx)
                            .or_insert_with(|| FunctionCallState {
                                name: Some(name.clone()),
                                args_json: String::new(),
                                emitted_len: 0,
                                started: false,
                            });

                    if !state.started {
                        state.started = true;
                        let call_id = format!("call_{idx}");
                        let _ = tx.send(LlmEvent::ToolCallStart {
                            call_id: call_id.clone(),
                            name,
                            arguments: String::new(),
                        });
                    }

                    // Diff the accumulated args
                    let delta = &args_str[state.emitted_len.min(args_str.len())..];
                    if !delta.is_empty() {
                        let call_id = format!("call_{idx}");
                        let _ = tx.send(LlmEvent::ToolCallDelta {
                            call_id,
                            delta: delta.to_string(),
                        });
                    }
                    let args_len = args_str.len();
                    state.args_json = args_str;
                    state.emitted_len = args_len;
                }
            }

            // Check finish reason
            if let Some(reason) = candidate["finishReason"].as_str()
                && !self.done_sent
            {
                self.done_sent = true;
                let _ = tx.send(LlmEvent::Done {
                    finish_reason: reason.to_string(),
                });
            }

            // Safety ratings are informational, skip
        }
    }

    fn stream_ended(&mut self, tx: &mpsc::UnboundedSender<LlmEvent>) {
        if !self.done_sent {
            self.done_sent = true;
            let _ = tx.send(LlmEvent::Done {
                finish_reason: "STOP".into(),
            });
        }
    }
}

// ─── GeminiProvider ──────────────────────────────────────────────────────

/// Google Gemini API 的 [`LlmProvider`] 实现。
pub struct GeminiProvider {
    config: tycoder_core::llm::LlmClientConfig,
    model_limits_val: ModelLimits,
    client: reqwest::Client,
}

impl GeminiProvider {
    pub fn new(config: tycoder_core::llm::LlmClientConfig) -> Self {
        let client = build_client(&config);
        let model_limits_val = ModelLimits {
            max_input_tokens: config.context_limit.unwrap_or(1_000_000),
            max_output_tokens: config.max_tokens.unwrap_or(8192) as usize,
        };
        Self {
            config,
            model_limits_val,
            client,
        }
    }

    fn endpoint(&self) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        let key = &self.config.api_key;
        format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse&key={key}",
            base, self.config.model_id,
        )
    }

    fn build_headers(&self) -> Vec<(String, String)> {
        let mut headers: Vec<(String, String)> =
            vec![("content-type".into(), "application/json".into())];
        for (k, v) in &self.config.extra_headers {
            headers.push((k.clone(), v.clone()));
        }
        headers
    }
}

#[async_trait::async_trait]
impl LlmProvider for GeminiProvider {
    async fn generate(
        &self,
        messages: Vec<LlmMessage>,
        tools: Vec<ToolDefinition>,
    ) -> Result<mpsc::UnboundedReceiver<LlmEvent>, LlmError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let body = build_gemini_request_body(
            &self.config.model_id,
            &messages,
            &tools,
            self.config.max_tokens.unwrap_or(8192),
        );

        let client = self.client.clone();
        let endpoint = self.endpoint();
        let headers = self.build_headers();
        let retry = RetryPolicy {
            max_retries: self.config.max_retries,
            base_delay_ms: self.config.retry_base_delay_ms,
            max_transport_retries: self.config.max_retries,
        };

        tokio::spawn(async move {
            let mut parser = GeminiStreamParser::default();
            let result = stream_sse(
                client,
                endpoint,
                headers,
                body,
                retry,
                tx.clone(),
                &mut parser,
            )
            .await;
            if let Err(e) = result {
                let _ = tx.send(LlmEvent::Error {
                    message: e.to_string(),
                });
            }
        });

        Ok(rx)
    }

    fn model_limits(&self) -> ModelLimits {
        self.model_limits_val.clone()
    }

    fn provider_name(&self) -> &'static str {
        "gemini"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(rx: &mut mpsc::UnboundedReceiver<LlmEvent>) -> Vec<LlmEvent> {
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        events
    }

    fn sse_event(data: &str) -> SseEvent {
        SseEvent {
            event_type: String::new(),
            data: data.into(),
        }
    }

    #[test]
    fn cumulative_text_diff() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = GeminiStreamParser::default();

        parser.ingest_event(
            sse_event(
                r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello"}]}}]}"#,
            ),
            &tx,
        );
        parser.ingest_event(
            sse_event(
                r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello world"}]}}]}"#,
            ),
            &tx,
        );
        parser.ingest_event(
            sse_event(
                r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Hello world!"}]},"finishReason":"STOP"}]}"#,
            ),
            &tx,
        );

        let events = drain(&mut rx);
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                LlmEvent::ContentDelta { delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Hello world!");

        assert!(
            events
                .iter()
                .any(|e| matches!(e, LlmEvent::Done { finish_reason } if finish_reason == "STOP"))
        );
    }

    #[test]
    fn error_event() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = GeminiStreamParser::default();

        parser.ingest_event(
            sse_event(r#"{"error":{"code":400,"message":"Invalid request"}}"#),
            &tx,
        );

        let events = drain(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::Error { message } if message == "Invalid request"
        )));
    }

    #[test]
    fn stream_ended_emits_done() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = GeminiStreamParser::default();

        parser.stream_ended(&tx);

        let events = drain(&mut rx);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], LlmEvent::Done { finish_reason } if finish_reason == "STOP"));
    }
}
