//! Anthropic Messages API provider。
//!
//! 实现 Anthropic 的流式 SSE 协议（`event:` + `data:` 行格式），
//! 通过 [`StreamEventParser`] 将 SSE 事件映射为 [`LlmEvent`]。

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

// ─── Anthropic 消息映射 ─────────────────────────────────────────────────

struct AnthropicContentMapper;

impl ContentMapper for AnthropicContentMapper {
    fn text(text: &str) -> Value {
        serde_json::json!({"type": "text", "text": text})
    }

    fn image(base64: &str, media_type: &str) -> Value {
        serde_json::json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": base64
            }
        })
    }

    fn tool_call(call_id: &str, name: &str, arguments: &Value) -> Value {
        serde_json::json!({
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": arguments
        })
    }

    fn tool_result(id: &str, content: &str, is_error: bool) -> Option<Value> {
        Some(serde_json::json!({
            "type": "tool_result",
            "tool_use_id": id,
            "content": content,
            "is_error": is_error
        }))
    }

    fn empty() -> Value {
        serde_json::json!({"type": "text", "text": ""})
    }

    fn wrap_user(parts: Vec<Value>) -> Value {
        serde_json::json!({"role": "user", "content": parts})
    }

    fn wrap_assistant(parts: Vec<Value>) -> Value {
        serde_json::json!({"role": "assistant", "content": parts})
    }
}

// ─── 请求构造 ───────────────────────────────────────────────────────────

fn extract_system_text(messages: &[LlmMessage]) -> String {
    messages
        .iter()
        .filter(|m| matches!(m.role, LlmRole::System))
        .flat_map(|m| m.content.iter())
        .filter_map(|c| match c {
            LlmContent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn anthropic_message_to_json(message: &LlmMessage) -> Option<Value> {
    match message.role {
        LlmRole::System => None, // handled separately
        LlmRole::User => Some(AnthropicContentMapper::map_user(message)),
        LlmRole::Assistant => Some(AnthropicContentMapper::map_assistant(message)),
        LlmRole::Tool => {
            // Anthropic expects tool_result as user-turn content
            let parts: Vec<Value> = message
                .content
                .iter()
                .filter_map(|c| match c {
                    LlmContent::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                    } => AnthropicContentMapper::tool_result(
                        tool_call_id,
                        content,
                        *is_error,
                    ),
                    _ => None,
                })
                .collect();
            Some(serde_json::json!({"role": "user", "content": parts}))
        }
    }
}

fn anthropic_tools_json(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                })
            })
            .collect(),
    )
}

fn build_anthropic_request_body(
    model_id: &str,
    messages: &[LlmMessage],
    tools: &[ToolDefinition],
    max_tokens: u32,
    thinking_budget_tokens: Option<u32>,
) -> Value {
    let system_text = extract_system_text(messages);
    let msgs: Vec<Value> = messages
        .iter()
        .filter_map(anthropic_message_to_json)
        .collect();

    let mut body = serde_json::json!({
        "model": model_id,
        "messages": msgs,
        "max_tokens": max_tokens,
        "stream": true,
    });

    if !system_text.is_empty() {
        // Anthropic accepts system as a string or array of text blocks.
        // For simplicity, use a single text block.
        body["system"] = serde_json::json!([{
            "type": "text",
            "text": system_text,
        }]);
    }

    if !tools.is_empty() {
        body["tools"] = anthropic_tools_json(tools);
    }

    if let Some(budget) = thinking_budget_tokens {
        body["thinking"] = serde_json::json!({
            "type": "enabled",
            "budget_tokens": budget,
        });
    }

    body
}

// ─── AnthropicStreamParser ───────────────────────────────────────────────

#[derive(Default)]
struct ToolUseState {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    started: bool,
}

/// Anthropic SSE 事件 → [`LlmEvent`] 的解析器。
#[derive(Default)]
pub struct AnthropicStreamParser {
    tool_uses: BTreeMap<u64, ToolUseState>,
    done_sent: bool,
    stop_reason: Option<String>,
}

impl AnthropicStreamParser {
    fn tool_call_id(&self, index: u64) -> String {
        self.tool_uses
            .get(&index)
            .and_then(|s| s.id.clone())
            .unwrap_or_else(|| format!("toolu_{index}"))
    }
}

impl StreamEventParser for AnthropicStreamParser {
    fn ingest_event(&mut self, event: SseEvent, tx: &mpsc::UnboundedSender<LlmEvent>) {
        let data = event.data.trim();
        if data.is_empty() {
            return;
        }

        let value = match serde_json::from_str::<Value>(data) {
            Ok(v) => v,
            Err(_) => {
                tracing::warn!("Failed to parse Anthropic SSE data: {:?}", &data[..data.len().min(80)]);
                return;
            }
        };

        match event.event_type.as_str() {
            "message_start" => {
                if let Some(usage) = value["message"].get("usage")
                    && let Some(input_tokens) = usage["input_tokens"].as_u64()
                {
                    let _ = tx.send(LlmEvent::Usage {
                        used_tokens: input_tokens as u32,
                    });
                }
            }

            "content_block_start" => {
                let block = &value["content_block"];
                let Some(block_type) = block["type"].as_str() else {
                    return;
                };
                if block_type != "tool_use" {
                    return;
                }
                let index = value["index"].as_u64().unwrap_or(0);
                let id = block["id"].as_str().unwrap_or_default().to_string();
                let name = block["name"].as_str().unwrap_or_default().to_string();

                let state = self.tool_uses.entry(index).or_default();
                state.id = Some(id.clone());
                state.name = Some(name.clone());
                state.started = true;
                let _ = tx.send(LlmEvent::ToolCallStart {
                    call_id: id,
                    name,
                    arguments: String::new(),
                });
            }

            "content_block_delta" => {
                let index = value["index"].as_u64().unwrap_or(0);
                let delta = &value["delta"];
                match delta["type"].as_str() {
                    Some("text_delta") => {
                        if let Some(text) = delta["text"].as_str() {
                            let _ = tx.send(LlmEvent::ContentDelta {
                                delta: text.to_string(),
                            });
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(thinking) = delta["thinking"].as_str() {
                            let _ = tx.send(LlmEvent::ThinkingDelta {
                                delta: thinking.to_string(),
                            });
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial) = delta["partial_json"].as_str() {
                            let call_id = self.tool_call_id(index);
                            let _ = tx.send(LlmEvent::ToolCallDelta {
                                call_id,
                                delta: partial.to_string(),
                            });
                            let state = self.tool_uses.entry(index).or_default();
                            state.arguments.push_str(partial);
                        }
                    }
                    _ => {}
                }
            }

            "content_block_stop" => {
                let index = value["index"].as_u64().unwrap_or(0);
                if let Some(state) = self.tool_uses.get(&index)
                    && state.started
                {
                    let call_id = state.id.clone().unwrap_or_else(|| format!("toolu_{index}"));
                    let name = state.name.clone().unwrap_or_default();
                    let arguments = state.arguments.clone();
                    let _ = tx.send(LlmEvent::ToolCallEnd {
                        call_id,
                        name,
                        arguments,
                    });
                }
            }

            "message_delta" => {
                self.stop_reason = value["delta"]["stop_reason"]
                    .as_str()
                    .map(str::to_string);
                if let Some(usage) = value.get("usage")
                    && let Some(output_tokens) = usage["output_tokens"].as_u64()
                {
                    let _ = tx.send(LlmEvent::Usage {
                        used_tokens: output_tokens as u32,
                    });
                }
            }

            "message_stop" => {
                if !self.done_sent {
                    self.done_sent = true;
                    let finish_reason = self
                        .stop_reason
                        .clone()
                        .unwrap_or_else(|| "end_turn".into());
                    let _ = tx.send(LlmEvent::Done { finish_reason });
                }
            }

            "ping" => {
                // Keep-alive, no action needed.
            }

            "error" => {
                self.done_sent = true;
                let message = value["error"]["message"]
                    .as_str()
                    .unwrap_or("Anthropic error")
                    .to_string();
                let _ = tx.send(LlmEvent::Error { message });
            }

            _ => {
                tracing::debug!("Unknown Anthropic event type: {}", event.event_type);
            }
        }
    }

    fn stream_ended(&mut self, tx: &mpsc::UnboundedSender<LlmEvent>) {
        if !self.done_sent {
            self.done_sent = true;
            let _ = tx.send(LlmEvent::Done {
                finish_reason: "stop".into(),
            });
        }
    }
}

// ─── AnthropicProvider ────────────────────────────────────────────────────

/// Anthropic Messages API 的 [`LlmProvider`] 实现。
pub struct AnthropicProvider {
    config: tycoder_core::llm::LlmClientConfig,
    model_limits_val: ModelLimits,
    client: reqwest::Client,
    anthropic_version: String,
    thinking_budget_tokens: Option<u32>,
}

impl AnthropicProvider {
    pub fn new(config: tycoder_core::llm::LlmClientConfig) -> Self {
        let anthropic_version = config
            .extras
            .get("anthropic_version")
            .and_then(|v| v.as_str())
            .unwrap_or("2023-06-01")
            .to_string();
        let thinking_budget_tokens = config
            .extras
            .get("thinking_budget_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32);
        let client = build_client(&config);
        let model_limits_val = ModelLimits {
            max_input_tokens: config.context_limit.unwrap_or(200_000),
            max_output_tokens: config.max_tokens.unwrap_or(8192) as usize,
        };
        Self {
            config,
            model_limits_val,
            client,
            anthropic_version,
            thinking_budget_tokens,
        }
    }

    fn endpoint(&self) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        if base.ends_with("/v1/messages") {
            base.to_string()
        } else {
            format!("{}/v1/messages", base)
        }
    }

    fn build_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![
            ("x-api-key".into(), self.config.api_key.clone()),
            ("anthropic-version".into(), self.anthropic_version.clone()),
            ("content-type".into(), "application/json".into()),
        ];
        if self.thinking_budget_tokens.is_some() {
            headers.push(("anthropic-beta".into(), "thinking-2025-01-02".into()));
        }
        for (k, v) in &self.config.extra_headers {
            headers.push((k.clone(), v.clone()));
        }
        headers
    }
}

#[async_trait::async_trait]
impl LlmProvider for AnthropicProvider {
    async fn generate(
        &self,
        messages: Vec<LlmMessage>,
        tools: Vec<ToolDefinition>,
    ) -> Result<mpsc::UnboundedReceiver<LlmEvent>, LlmError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let body = build_anthropic_request_body(
            &self.config.model_id,
            &messages,
            &tools,
            self.config.max_tokens.unwrap_or(8192),
            self.thinking_budget_tokens,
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
            let mut parser = AnthropicStreamParser::default();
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
        "anthropic"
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

    fn sse_event(event_type: &str, data: &str) -> SseEvent {
        SseEvent {
            event_type: event_type.into(),
            data: data.into(),
        }
    }

    #[test]
    fn text_delta() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        parser.ingest_event(
            sse_event(
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            ),
            &tx,
        );
        parser.ingest_event(
            sse_event(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
            ),
            &tx,
        );
        parser.ingest_event(
            sse_event(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" world"}}"#,
            ),
            &tx,
        );
        parser.stream_ended(&tx);

        let events = drain(&mut rx);
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                LlmEvent::ContentDelta { delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Hello world");
        assert!(events.iter().any(|e| matches!(e, LlmEvent::Done { .. })));
    }

    #[test]
    fn thinking_delta() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        parser.ingest_event(
            sse_event(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me think..."}}"#,
            ),
            &tx,
        );
        parser.stream_ended(&tx);

        let events = drain(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ThinkingDelta { delta } if delta == "Let me think..."
        )));
    }

    #[test]
    fn tool_use_flow() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        // content_block_start (tool_use)
        parser.ingest_event(
            sse_event(
                "content_block_start",
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_01","name":"read"}}"#,
            ),
            &tx,
        );

        // input_json_delta x2
        parser.ingest_event(
            sse_event(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#,
            ),
            &tx,
        );
        parser.ingest_event(
            sse_event(
                "content_block_delta",
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"Cargo.toml\"}"}}"#,
            ),
            &tx,
        );

        // content_block_stop
        parser.ingest_event(
            sse_event(
                "content_block_stop",
                r#"{"type":"content_block_stop","index":0}"#,
            ),
            &tx,
        );

        parser.stream_ended(&tx);

        let events = drain(&mut rx);

        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, name, arguments }
            if call_id == "toolu_01" && name == "read" && arguments.is_empty()
        )));

        let deltas: String = events
            .iter()
            .filter_map(|e| match e {
                LlmEvent::ToolCallDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(deltas, r#"{"path":"Cargo.toml"}"#);

        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallEnd { call_id, name, arguments }
            if call_id == "toolu_01" && name == "read" && arguments == r#"{"path":"Cargo.toml"}"#
        )));
    }

    #[test]
    fn message_stop_with_stop_reason() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        parser.ingest_event(
            sse_event(
                "message_delta",
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":42}}"#,
            ),
            &tx,
        );
        parser.ingest_event(
            sse_event("message_stop", r#"{"type":"message_stop"}"#),
            &tx,
        );

        let events = drain(&mut rx);
        assert!(events.iter().any(|e| matches!(e, LlmEvent::Usage { .. })));
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::Done { finish_reason } if finish_reason == "end_turn"
        )));
    }

    #[test]
    fn error_event() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        parser.ingest_event(
            sse_event(
                "error",
                r#"{"type":"error","error":{"type":"overloaded_error","message":"Server overloaded"}}"#,
            ),
            &tx,
        );

        let events = drain(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::Error { message } if message == "Server overloaded"
        )));
    }

    #[test]
    fn ping_is_ignored() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        parser.ingest_event(sse_event("ping", "{}"), &tx);
        parser.stream_ended(&tx);

        let events = drain(&mut rx);
        // Only Done from stream_ended, nothing from ping
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], LlmEvent::Done { .. }));
    }

    #[test]
    fn empty_data_is_skipped() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        parser.ingest_event(sse_event("message_start", "  "), &tx);
        parser.stream_ended(&tx);

        let events = drain(&mut rx);
        assert_eq!(events.len(), 1); // only Done from stream_ended
    }

    #[test]
    fn stream_ended_without_explicit_stop() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut parser = AnthropicStreamParser::default();

        // No events, just stream_ended
        parser.stream_ended(&tx);

        let events = drain(&mut rx);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], LlmEvent::Done { finish_reason } if finish_reason == "stop"));
    }
}

