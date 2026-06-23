//! OpenAI 兼容的 Chat Completions / Responses 提供商。
//!
//! 泛型参数 `A` 为内容累积器，允许子提供商（如 Kimi）替换流解析逻辑，
//! 同时复用 HTTP 请求构造、SSE 传输、重试等基础设施。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tycoder_core::{llm::*, tool::ToolDefinition};

use crate::{
    http::{build_client, stream_sse},
    providers::StreamEventParser,
    retry::RetryPolicy,
    serialization::{stable_hash_hex, system_text},
    sse_decoder::{SseEvent, clean_json_fragment},
};

// ─── OpenAI 特有类型（从 tycoder-core 迁移） ──────────────────────────

/// OpenAI API 模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiMode {
    ChatCompletions,
    Responses,
}

/// OpenAI prompt cache retention 声明。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCacheRetention {
    /// 使用服务端默认的短期内存缓存。
    InMemory,
    /// 请求保留更长的 24 小时缓存。
    #[serde(rename = "24h")]
    TwentyFourHours,
}

impl PromptCacheRetention {
    /// 返回 OpenAI 兼容请求体中的 wire 值。
    #[allow(dead_code)]
    pub fn as_wire_value(self) -> &'static str {
        match self {
            Self::InMemory => "in_memory",
            Self::TwentyFourHours => "24h",
        }
    }
}

/// 将 `ThinkingLevel` 映射为 OpenAI Responses `reasoning.effort` wire 值。
pub fn thinking_level_wire_value(level: ThinkingLevel) -> &'static str {
    match level {
        ThinkingLevel::Off => "off",
        ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High => "high",
        ThinkingLevel::Max => "max",
    }
}

// ─── OpenAI 序列化 ─────────────────────────────────────────────────────

pub(crate) fn tools_to_json(tools: &[ToolDefinition]) -> serde_json::Value {
    serde_json::Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect(),
    )
}

pub(crate) fn responses_tools_json(tools: &[ToolDefinition]) -> serde_json::Value {
    serde_json::Value::Array(
        tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": false,
                })
            })
            .collect(),
    )
}

pub(crate) fn chat_message_to_json(message: &LlmMessage) -> serde_json::Value {
    match message.role {
        LlmRole::Tool => {
            let Some(LlmContent::ToolResult {
                tool_call_id,
                content,
                ..
            }) = message.content.first()
            else {
                return serde_json::json!({"role": "tool", "tool_call_id": "", "content": ""});
            };
            serde_json::json!({"role": "tool", "tool_call_id": tool_call_id, "content": content})
        }
        LlmRole::Assistant
            if message
                .content
                .iter()
                .any(|c| matches!(c, LlmContent::ToolCall { .. })) =>
        {
            let tool_calls: Vec<serde_json::Value> = message
                .content
                .iter()
                .filter_map(|content| match content {
                    LlmContent::ToolCall {
                        call_id,
                        name,
                        arguments,
                    } => Some(serde_json::json!({
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments.to_string()
                        }
                    })),
                    _ => None,
                })
                .collect();
            let mut obj = serde_json::json!({
                "role": "assistant",
                "content": chat_content_to_json(&message.content),
                "tool_calls": tool_calls
            });
            set_reasoning_content(&mut obj, &message.reasoning_content);
            obj
        }
        _ => {
            let role = match message.role {
                LlmRole::System => "system",
                LlmRole::User => "user",
                LlmRole::Assistant => "assistant",
                LlmRole::Tool => "tool",
            };
            let mut obj = serde_json::json!({
                "role": role,
                "content": chat_content_to_json(&message.content),
            });
            if matches!(message.role, LlmRole::Assistant) {
                set_reasoning_content(&mut obj, &message.reasoning_content);
            }
            if matches!(message.role, LlmRole::Tool)
                && let Some(ref name) = message.name
            {
                obj["name"] = serde_json::json!(name);
            }
            obj
        }
    }
}

fn set_reasoning_content(obj: &mut serde_json::Value, reasoning_content: &Option<String>) {
    if let Some(rc) = reasoning_content {
        obj["reasoning_content"] = serde_json::json!(rc);
    }
}

fn chat_content_to_json(content: &[LlmContent]) -> serde_json::Value {
    let has_image = content
        .iter()
        .any(|p| matches!(p, LlmContent::Image { .. }));
    if !has_image {
        let text = content
            .iter()
            .filter_map(|p| match p {
                LlmContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        return serde_json::json!(text);
    }
    serde_json::Value::Array(
        content
            .iter()
            .filter_map(|p| match p {
                LlmContent::Text { text } => {
                    Some(serde_json::json!({"type": "text", "text": text}))
                }
                LlmContent::Image { base64, media_type } => Some(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:{};base64,{}", media_type, base64)}
                })),
                _ => None,
            })
            .collect(),
    )
}

pub(crate) fn responses_input_items(message: &LlmMessage) -> Vec<serde_json::Value> {
    match message.role {
        LlmRole::User => vec![serde_json::json!({
            "role": "user",
            "content": responses_message_content(&message.content, true)
        })],
        LlmRole::Assistant => {
            let mut items = Vec::new();
            let text_content = responses_message_content(&message.content, false);
            if text_content.as_array().is_some_and(|c| !c.is_empty()) {
                items.push(serde_json::json!({"role": "assistant", "content": text_content}));
            }
            for content in &message.content {
                if let LlmContent::ToolCall {
                    call_id,
                    name,
                    arguments,
                } = content
                {
                    items.push(serde_json::json!({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": arguments.to_string()
                    }));
                }
            }
            items
        }
        LlmRole::Tool => message
            .content
            .iter()
            .filter_map(|c| match c {
                LlmContent::ToolResult {
                    tool_call_id,
                    content,
                    ..
                } => Some(serde_json::json!({
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": content
                })),
                _ => None,
            })
            .collect(),
        LlmRole::System => Vec::new(),
    }
}

fn responses_message_content(content: &[LlmContent], input: bool) -> serde_json::Value {
    serde_json::Value::Array(
        content
            .iter()
            .filter_map(|p| match p {
                LlmContent::Text { text } => {
                    let kind = if input { "input_text" } else { "output_text" };
                    Some(serde_json::json!({"type": kind, "text": text}))
                }
                LlmContent::Image { base64, media_type } if input => Some(serde_json::json!({
                    "type": "input_image",
                    "image_url": format!("data:{};base64,{}", media_type, base64)
                })),
                _ => None,
            })
            .collect(),
    )
}

pub(crate) fn prompt_cache_retention_wire_value(
    api_mode: OpenAiApiMode,
    retention: PromptCacheRetention,
) -> &'static str {
    match (api_mode, retention) {
        (_, PromptCacheRetention::TwentyFourHours) => "24h",
        (OpenAiApiMode::ChatCompletions, PromptCacheRetention::InMemory) => "in_memory",
        (OpenAiApiMode::Responses, PromptCacheRetention::InMemory) => "in-memory",
    }
}

// ─── ChatAccumulator trait ──────────────────────────────────────────────

/// Chat Completions / Responses 流的内容累积器。
///
/// 每个提供商可以实现自己的累积策略（标准 OpenAI、Kimi 内联令牌等），
/// HTTP/SSE 基础设施通过此 trait 做静态分发。
pub trait ChatAccumulator: Default + Send + Sync + 'static {
    fn ingest_chat_completion(
        &mut self,
        event: &serde_json::Value,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    );
    fn ingest_responses(&mut self, event: &serde_json::Value, tx: &mpsc::UnboundedSender<LlmEvent>);
    fn done_sent(&self) -> bool;
    fn mark_done(&mut self);
}

// ─── StandardAccumulator ────────────────────────────────────────────────

#[derive(Debug, Default)]
struct ToolCallPartial {
    id: Option<String>,
    emitted_call_id: Option<String>,
    name: Option<String>,
    started: bool,
    pending_arguments: String,
    arguments: String,
}

#[derive(Debug, Default)]
struct ResponseToolCallPartial {
    call_id: Option<String>,
    name: Option<String>,
    started: bool,
    arguments_delta_seen: bool,
    pending_arguments: String,
    arguments: String,
}

/// 标准 OpenAI 格式的流累积器。
#[derive(Default)]
pub struct StandardAccumulator {
    text: String,
    tool_calls: BTreeMap<u64, ToolCallPartial>,
    response_tool_items: BTreeMap<String, ResponseToolCallPartial>,
    done_sent: bool,
    cache_usage_reported: bool,
    /// 累计的 reasoning 文本，用于 diff 提取增量。
    reasoning_accumulated: String,
}

impl StandardAccumulator {
    #[allow(dead_code)]
    pub fn text(&self) -> &str {
        &self.text
    }

    fn ingest_tool_call_like_delta(
        &mut self,
        index: u64,
        id: Option<&str>,
        fallback_id: Option<&str>,
        function: &serde_json::Value,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) {
        let partial = self.tool_calls.entry(index).or_default();
        if let Some(id) = id {
            partial.id = Some(id.to_string());
        } else if partial.id.is_none()
            && let Some(fallback) = fallback_id
        {
            partial.id = Some(fallback.to_string());
        }
        if let Some(name) = function["name"].as_str() {
            partial.name = Some(name.to_string());
        }

        let arguments = function.get("arguments").and_then(json_argument_fragment);
        if !partial.started
            && let Some(name) = partial.name.clone()
        {
            let call_id = chat_tool_call_id(index, partial);
            partial.emitted_call_id = Some(call_id.clone());
            partial.started = true;
            let _ = tx.send(LlmEvent::ToolCallStart {
                call_id: call_id.clone(),
                name,
                arguments: String::new(),
            });
            if !partial.pending_arguments.is_empty() {
                let delta = std::mem::take(&mut partial.pending_arguments);
                let _ = tx.send(LlmEvent::ToolCallDelta {
                    call_id: call_id.clone(),
                    delta,
                });
            }
        }

        if let Some(arguments) = arguments {
            if arguments.is_empty() {
                return;
            }
            partial.arguments.push_str(&arguments);
            if partial.started {
                let _ = tx.send(LlmEvent::ToolCallDelta {
                    call_id: chat_tool_call_id(index, partial),
                    delta: arguments,
                });
            } else {
                partial.pending_arguments.push_str(&arguments);
            }
        }
    }

    fn emit_chat_tool_call_ends(&self, tx: &mpsc::UnboundedSender<LlmEvent>) {
        for (index, partial) in &self.tool_calls {
            if !partial.started {
                continue;
            }
            let name = partial.name.clone().unwrap_or_default();
            let _ = tx.send(LlmEvent::ToolCallEnd {
                call_id: chat_tool_call_id(*index, partial),
                name,
                arguments: partial.arguments.clone(),
            });
        }
    }
    fn ingest_chat_tool_call_delta(
        &mut self,
        index: u64,
        tool_call: &serde_json::Value,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) {
        let id = tool_call["id"].as_str();
        let Some(function) = tool_call.get("function") else {
            return;
        };
        self.ingest_tool_call_like_delta(index, id, None, function, tx);
    }

    fn ingest_legacy_function_call_delta(
        &mut self,
        function_call: &serde_json::Value,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) {
        self.ingest_tool_call_like_delta(0, None, Some("function_call"), function_call, tx);
    }

    fn emit_response_tool_start(
        &mut self,
        item_id: &str,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) -> Option<String> {
        let partial = self
            .response_tool_items
            .entry(item_id.to_string())
            .or_default();
        if partial.started {
            return partial.call_id.clone();
        }
        let name = partial.name.clone()?;
        let call_id = partial
            .call_id
            .clone()
            .unwrap_or_else(|| item_id.to_string());
        partial.started = true;
        let _ = tx.send(LlmEvent::ToolCallStart {
            call_id: call_id.clone(),
            name,
            arguments: String::new(),
        });
        if !partial.pending_arguments.is_empty() {
            let delta = std::mem::take(&mut partial.pending_arguments);
            let _ = tx.send(LlmEvent::ToolCallDelta {
                call_id: call_id.clone(),
                delta,
            });
        }
        Some(call_id)
    }

    fn emit_response_tool_end(
        &self,
        item_id: &str,
        call_id: String,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) {
        let Some(partial) = self.response_tool_items.get(item_id) else {
            return;
        };
        if !partial.started {
            return;
        }
        let name = partial.name.clone().unwrap_or_default();
        let _ = tx.send(LlmEvent::ToolCallEnd {
            call_id,
            name,
            arguments: partial.arguments.clone(),
        });
    }
}

impl ChatAccumulator for StandardAccumulator {
    fn ingest_chat_completion(
        &mut self,
        event: &serde_json::Value,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) {
        if !self.cache_usage_reported {
            trace_prompt_cache_usage(event);
            self.cache_usage_reported = true;
        }
        if let Some(choices) = event["choices"].as_array() {
            for choice in choices {
                if let Some(delta) = choice.get("delta") {
                    if let Some(content) = delta["content"].as_str() {
                        self.text.push_str(content);
                        let _ = tx.send(LlmEvent::ContentDelta {
                            delta: content.to_string(),
                        });
                    }
                    if let Some(reasoning) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .or_else(|| delta.get("thinking"))
                        .and_then(|value| value.as_str())
                    {
                        let _ = tx.send(LlmEvent::ThinkingDelta {
                            delta: reasoning.to_string(),
                        });
                    }
                    // Some providers emit cumulative reasoning_details[].text.
                    if let Some(details) = delta.get("reasoning_details").and_then(|v| v.as_array())
                    {
                        let latest = details
                            .iter()
                            .filter_map(|d| d.get("text").and_then(|t| t.as_str()))
                            .collect::<Vec<_>>()
                            .join("");
                        if latest.len() > self.reasoning_accumulated.len() {
                            let incremental = &latest[self.reasoning_accumulated.len()..];
                            if !incremental.is_empty() {
                                let _ = tx.send(LlmEvent::ThinkingDelta {
                                    delta: incremental.to_string(),
                                });
                            }
                            self.reasoning_accumulated = latest;
                        }
                    }
                    if let Some(tool_calls) = delta["tool_calls"].as_array() {
                        for tc in tool_calls {
                            let idx = tc["index"].as_u64().unwrap_or(0);
                            self.ingest_chat_tool_call_delta(idx, tc, tx);
                        }
                    }
                    if let Some(function_call) = delta.get("function_call") {
                        self.ingest_legacy_function_call_delta(function_call, tx);
                    }
                }
                if let Some(finish) = choice["finish_reason"].as_str()
                    && !self.done_sent
                {
                    self.emit_chat_tool_call_ends(tx);
                    self.done_sent = true;
                    let _ = tx.send(LlmEvent::Done {
                        finish_reason: finish.to_string(),
                    });
                }
            }
        }
    }

    fn ingest_responses(
        &mut self,
        event: &serde_json::Value,
        tx: &mpsc::UnboundedSender<LlmEvent>,
    ) {
        if !self.cache_usage_reported {
            trace_prompt_cache_usage(event);
            self.cache_usage_reported = true;
        }
        let Some(event_type) = event["type"].as_str() else {
            return;
        };
        match event_type {
            "response.output_text.delta" => {
                if let Some(delta) = event["delta"].as_str() {
                    let _ = tx.send(LlmEvent::ContentDelta {
                        delta: delta.to_string(),
                    });
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(delta) = event["delta"].as_str() {
                    let _ = tx.send(LlmEvent::ThinkingDelta {
                        delta: delta.to_string(),
                    });
                }
            }
            "response.output_item.added" => {
                let Some(item) = event["item"].as_object() else {
                    return;
                };
                if item.get("type").and_then(|v| v.as_str()) != Some("function_call") {
                    return;
                }
                let item_id = item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .or_else(|| event["item_id"].as_str())
                    .unwrap_or_default()
                    .to_string();
                let call_id = item
                    .get("call_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or(item_id.as_str())
                    .to_string();
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                let partial = self.response_tool_items.entry(item_id.clone()).or_default();
                partial.call_id = Some(call_id);
                partial.name = Some(name);
                let item_arguments = item.get("arguments").and_then(json_argument_fragment);
                let started_call_id = self.emit_response_tool_start(&item_id, tx);
                if let (Some(call_id), Some(arguments)) = (started_call_id, item_arguments)
                    && !arguments.is_empty()
                {
                    let partial = self.response_tool_items.entry(item_id.clone()).or_default();
                    partial.arguments_delta_seen = true;
                    partial.arguments.push_str(&arguments);
                    let _ = tx.send(LlmEvent::ToolCallDelta {
                        call_id,
                        delta: arguments,
                    });
                }
            }
            "response.function_call_arguments.delta" => {
                let item_id = event["item_id"].as_str().unwrap_or_default();
                if let Some(delta) = event.get("delta").and_then(json_argument_fragment) {
                    if delta.is_empty() {
                        return;
                    }
                    let call_id = self
                        .response_tool_items
                        .get(item_id)
                        .and_then(|p| p.call_id.clone())
                        .unwrap_or_else(|| item_id.to_string());
                    let partial = self
                        .response_tool_items
                        .entry(item_id.to_string())
                        .or_default();
                    partial.arguments_delta_seen = true;
                    partial.arguments.push_str(&delta);
                    if partial.started {
                        let _ = tx.send(LlmEvent::ToolCallDelta { call_id, delta });
                    } else {
                        partial.pending_arguments.push_str(&delta);
                    }
                }
            }
            "response.function_call_arguments.done" => {
                let item_id = event["item_id"].as_str().unwrap_or_default().to_string();
                let partial = self.response_tool_items.entry(item_id.clone()).or_default();
                if let Some(call_id) = event["call_id"].as_str() {
                    partial.call_id = Some(call_id.to_string());
                }
                if let Some(name) = event["name"].as_str() {
                    partial.name = Some(name.to_string());
                }
                let fallback_call_id = partial.call_id.clone().unwrap_or_else(|| item_id.clone());
                let call_id = if partial.started {
                    fallback_call_id
                } else {
                    self.emit_response_tool_start(&item_id, tx)
                        .unwrap_or(fallback_call_id)
                };
                let partial = self.response_tool_items.entry(item_id.clone()).or_default();
                if !partial.arguments_delta_seen
                    && let Some(arguments) = event.get("arguments").and_then(json_argument_fragment)
                    && !arguments.is_empty()
                {
                    partial.arguments.push_str(&arguments);
                    let _ = tx.send(LlmEvent::ToolCallDelta {
                        call_id: call_id.clone(),
                        delta: arguments,
                    });
                }
                self.emit_response_tool_end(&item_id, call_id, tx);
            }
            "response.completed" if !self.done_sent => {
                self.done_sent = true;
                let _ = tx.send(LlmEvent::Done {
                    finish_reason: "stop".into(),
                });
            }
            _ => {}
        }
    }

    fn done_sent(&self) -> bool {
        self.done_sent
    }

    fn mark_done(&mut self) {
        self.done_sent = true;
    }
}

// ─── OpenAiStreamParser (Layer 2) ────────────────────────────────────────

/// OpenAI 兼容的 [`StreamEventParser`] 实现。
///
/// 将 [`SseEvent`] 的 JSON 载荷解析后委派给内部的 [`ChatAccumulator`]。
struct OpenAiStreamParser<A: ChatAccumulator> {
    accumulator: A,
    api_mode: OpenAiApiMode,
}

impl<A: ChatAccumulator> OpenAiStreamParser<A> {
    fn new(api_mode: OpenAiApiMode) -> Self {
        Self {
            accumulator: A::default(),
            api_mode,
        }
    }
}

impl<A: ChatAccumulator> StreamEventParser for OpenAiStreamParser<A> {
    fn ingest_event(&mut self, event: SseEvent, tx: &mpsc::UnboundedSender<LlmEvent>) {
        let data = event.data.trim();

        // Handle [DONE] sentinel
        if data == "[DONE]" {
            emit_done_once(&mut self.accumulator, tx);
            return;
        }

        // Parse JSON
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(data) {
            ingest_sse_event(&value, &mut self.accumulator, self.api_mode, tx);
            return;
        }

        // Retry with control-character cleanup
        let cleaned = clean_json_fragment(data);
        if cleaned != data
            && let Ok(value) = serde_json::from_str::<serde_json::Value>(&cleaned)
        {
            ingest_sse_event(&value, &mut self.accumulator, self.api_mode, tx);
            return;
        }

        let api_mode_name = match self.api_mode {
            OpenAiApiMode::ChatCompletions => "Chat Completions",
            OpenAiApiMode::Responses => "Responses",
        };
        tracing::warn!(
            "Failed to parse {} SSE data: {} bytes, preview: {:?}",
            api_mode_name,
            data.len(),
            &data[..data.len().min(80)]
        );
    }

    fn stream_ended(&mut self, tx: &mpsc::UnboundedSender<LlmEvent>) {
        if !self.accumulator.done_sent() {
            self.accumulator.mark_done();
            let _ = tx.send(LlmEvent::Done {
                finish_reason: "stop".into(),
            });
        }
    }
}

// ─── OpenAiProvider ─────────────────────────────────────────────────────

pub struct OpenAiProvider<A: ChatAccumulator = StandardAccumulator> {
    config: LlmClientConfig,
    api_mode: OpenAiApiMode,
    model_limits_val: ModelLimits,
    client: reqwest::Client,
    supports_prompt_cache_key: bool,
    prompt_cache_retention: Option<PromptCacheRetention>,
    thinking_level: Option<ThinkingLevel>,
    _phantom: std::marker::PhantomData<A>,
}

impl<A: ChatAccumulator> OpenAiProvider<A> {
    pub fn new(config: LlmClientConfig, api_mode: OpenAiApiMode) -> Self {
        let supports_prompt_cache_key = config
            .extras
            .get("supports_prompt_cache_key")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let prompt_cache_retention = config
            .extras
            .get("prompt_cache_retention")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let thinking_level = config
            .extras
            .get("thinking_level")
            .and_then(|v| serde_json::from_value(v.clone()).ok());
        let client = build_client(&config);
        let model_limits_val = ModelLimits {
            max_input_tokens: config.context_limit.unwrap_or(65536),
            max_output_tokens: config.max_tokens.unwrap_or(8192) as usize,
        };
        Self {
            config,
            api_mode,
            model_limits_val,
            client,
            supports_prompt_cache_key,
            prompt_cache_retention,
            thinking_level,
            _phantom: std::marker::PhantomData,
        }
    }

    fn endpoint(&self) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        match self.api_mode {
            OpenAiApiMode::ChatCompletions => {
                if base.ends_with("/chat/completions") {
                    base.to_string()
                } else {
                    format!("{}/chat/completions", base)
                }
            }
            OpenAiApiMode::Responses => {
                if base.ends_with("/responses") {
                    base.to_string()
                } else {
                    format!("{}/responses", base)
                }
            }
        }
    }

    fn is_official_openai(&self) -> bool {
        reqwest::Url::parse(&self.config.base_url)
            .ok()
            .and_then(|url| {
                url.host_str()
                    .map(|host| host.eq_ignore_ascii_case("api.openai.com"))
            })
            .unwrap_or(false)
    }

    fn build_request_body(
        &self,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
    ) -> serde_json::Value {
        match self.api_mode {
            OpenAiApiMode::ChatCompletions => self.build_chat_request_body(messages, tools),
            OpenAiApiMode::Responses => self.build_responses_request_body(messages, tools),
        }
    }

    fn build_chat_request_body(
        &self,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
    ) -> serde_json::Value {
        let messages_json: Vec<serde_json::Value> =
            messages.iter().map(chat_message_to_json).collect();

        let mut body = serde_json::json!({
            "model": self.config.model_id,
            "messages": messages_json,
            "max_tokens": self.model_limits_val.max_output_tokens,
            "stream": true,
        });
        if self.is_official_openai() {
            body["stream_options"] = serde_json::json!({ "include_usage": true });
        }

        if !tools.is_empty() {
            body["tools"] = tools_to_json(tools);
            body["tool_choice"] = serde_json::json!("auto");
        }
        self.apply_prompt_cache_fields(&mut body, messages, tools);
        body
    }

    fn build_responses_request_body(
        &self,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
    ) -> serde_json::Value {
        let instructions = messages
            .iter()
            .filter(|m| matches!(m.role, LlmRole::System))
            .flat_map(|m| m.content.iter())
            .filter_map(|c| match c {
                LlmContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");

        let input: Vec<serde_json::Value> = messages
            .iter()
            .filter(|m| !matches!(m.role, LlmRole::System))
            .flat_map(responses_input_items)
            .collect();

        let mut body = serde_json::json!({
            "model": self.config.model_id,
            "instructions": instructions,
            "input": input,
            "max_output_tokens": self.model_limits_val.max_output_tokens,
            "stream": true,
        });

        if !tools.is_empty() {
            body["parallel_tool_calls"] = serde_json::json!(true);
            body["tools"] = responses_tools_json(tools);
        }
        if let Some(level) = self.thinking_level {
            body["reasoning"] = serde_json::json!({
                "effort": thinking_level_wire_value(level)
            });
        }
        self.apply_prompt_cache_fields(&mut body, messages, tools);

        body
    }

    fn apply_prompt_cache_fields(
        &self,
        body: &mut serde_json::Value,
        messages: &[LlmMessage],
        tools: &[ToolDefinition],
    ) {
        if !self.supports_prompt_cache_key {
            return;
        }

        body["prompt_cache_key"] = serde_json::json!(self.prompt_cache_key(messages, tools));
        if let Some(retention) = self.prompt_cache_retention {
            body["prompt_cache_retention"] =
                serde_json::json!(prompt_cache_retention_wire_value(self.api_mode, retention));
        }
    }

    fn prompt_cache_key(&self, messages: &[LlmMessage], tools: &[ToolDefinition]) -> String {
        let sys = system_text(messages);
        let tools_json = match self.api_mode {
            OpenAiApiMode::ChatCompletions => tools_to_json(tools),
            OpenAiApiMode::Responses => responses_tools_json(tools),
        };
        let tools_text = serde_json::to_string(&tools_json).unwrap_or_default();
        format!(
            "tycoder-{}",
            stable_hash_hex(&[
                self.config.model_id.as_str(),
                sys.as_str(),
                tools_text.as_str()
            ])
        )
    }

    // ─── HTTP / SSE ─────────────────────────────────────────────────

    /// 构建 Authorization + extra_headers 列表。
    fn build_headers(&self) -> Vec<(String, String)> {
        let mut headers = vec![(
            "Authorization".into(),
            format!("Bearer {}", self.config.api_key),
        )];
        for (k, v) in &self.config.extra_headers {
            headers.push((k.clone(), v.clone()));
        }
        headers
    }
}

// ─── LlmProvider impl ──────────────────────────────────────────────────

#[async_trait::async_trait]
impl<A: ChatAccumulator> LlmProvider for OpenAiProvider<A> {
    async fn generate(
        &self,
        messages: Vec<LlmMessage>,
        tools: Vec<ToolDefinition>,
    ) -> Result<mpsc::UnboundedReceiver<LlmEvent>, LlmError> {
        let (tx, rx) = mpsc::unbounded_channel();
        let body = self.build_request_body(&messages, &tools);

        let client = self.client.clone();
        let endpoint = self.endpoint();
        let headers = self.build_headers();
        let api_mode = self.api_mode;
        let retry = RetryPolicy {
            max_retries: self.config.max_retries,
            base_delay_ms: self.config.retry_base_delay_ms,
            max_transport_retries: self.config.max_retries,
        };

        tokio::spawn(async move {
            let mut parser = OpenAiStreamParser::<A>::new(api_mode);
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
        match self.api_mode {
            OpenAiApiMode::ChatCompletions => "openai",
            OpenAiApiMode::Responses => "openai-responses",
        }
    }
}

// ─── SSE 行处理 ─────────────────────────────────────────────────────────

#[cfg(test)]
fn process_sse_line(
    line: &str,
    accumulator: &mut impl ChatAccumulator,
    api_mode: OpenAiApiMode,
    tx: &mpsc::UnboundedSender<LlmEvent>,
) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }
    let Some(after_prefix) = trimmed.strip_prefix("data:") else {
        return;
    };
    let data = after_prefix.trim_start();
    if data == "[DONE]" {
        emit_done_once(accumulator, tx);
        return;
    }

    process_sse_data(data, accumulator, api_mode, tx);
}

fn emit_done_once(accumulator: &mut impl ChatAccumulator, tx: &mpsc::UnboundedSender<LlmEvent>) {
    if accumulator.done_sent() {
        return;
    }
    accumulator.mark_done();
    let _ = tx.send(LlmEvent::Done {
        finish_reason: "stop".into(),
    });
}

#[cfg(test)]
fn process_sse_data(
    data: &str,
    accumulator: &mut impl ChatAccumulator,
    api_mode: OpenAiApiMode,
    tx: &mpsc::UnboundedSender<LlmEvent>,
) {
    if let Ok(event) = serde_json::from_str::<serde_json::Value>(data) {
        ingest_sse_event(&event, accumulator, api_mode, tx);
        return;
    }

    let cleaned: String = data
        .chars()
        .filter(|c| !c.is_control() || c.is_whitespace())
        .collect();
    if cleaned != data
        && let Ok(event) = serde_json::from_str::<serde_json::Value>(&cleaned)
    {
        ingest_sse_event(&event, accumulator, api_mode, tx);
        return;
    }

    let api_mode_name = match api_mode {
        OpenAiApiMode::ChatCompletions => "Chat Completions",
        OpenAiApiMode::Responses => "Responses",
    };
    tracing::warn!(
        "Failed to parse {} SSE data: {} bytes, preview: {:?}",
        api_mode_name,
        data.len(),
        &data[..data.len().min(80)]
    );
}

fn ingest_sse_event(
    event: &serde_json::Value,
    accumulator: &mut impl ChatAccumulator,
    api_mode: OpenAiApiMode,
    tx: &mpsc::UnboundedSender<LlmEvent>,
) {
    if emit_stream_error(event, accumulator, tx) {
        return;
    }
    match api_mode {
        OpenAiApiMode::ChatCompletions => accumulator.ingest_chat_completion(event, tx),
        OpenAiApiMode::Responses => accumulator.ingest_responses(event, tx),
    }
}

// ─── 辅助函数 ──────────────────────────────────────────────────────────

fn emit_stream_error(
    event: &serde_json::Value,
    accumulator: &mut impl ChatAccumulator,
    tx: &mpsc::UnboundedSender<LlmEvent>,
) -> bool {
    if !is_stream_error_event(event) {
        return false;
    }

    accumulator.mark_done();
    let _ = tx.send(LlmEvent::Error {
        message: stream_error_message(event).unwrap_or_else(|| event.to_string()),
    });
    true
}

fn is_stream_error_event(event: &serde_json::Value) -> bool {
    event.get("error").is_some_and(|value| !value.is_null())
        || event
            .pointer("/response/error")
            .is_some_and(|value| !value.is_null())
        || event.get("type").and_then(|value| value.as_str()) == Some("error")
        || event.get("type").and_then(|value| value.as_str()) == Some("response.failed")
}

fn stream_error_message(event: &serde_json::Value) -> Option<String> {
    event
        .pointer("/error/message")
        .or_else(|| event.pointer("/response/error/message"))
        .or_else(|| event.get("message"))
        .and_then(|value| value.as_str())
        .map(str::to_string)
        .or_else(|| {
            event
                .get("error")
                .and_then(|value| value.as_str())
                .map(str::to_string)
        })
}

fn chat_tool_call_id(index: u64, partial: &ToolCallPartial) -> String {
    partial
        .emitted_call_id
        .clone()
        .or_else(|| partial.id.clone())
        .unwrap_or_else(|| index.to_string())
}

fn json_argument_fragment(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::Null => None,
        serde_json::Value::String(text) => Some(clean_json_fragment(text)),
        other => serde_json::to_string(other).ok(),
    }
}

fn trace_prompt_cache_usage(event: &serde_json::Value) {
    let usage = event
        .get("usage")
        .or_else(|| event.pointer("/response/usage"));
    let Some(usage) = usage else {
        return;
    };

    let prompt_tokens = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(|v| v.as_u64());
    let cached_tokens = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| usage.pointer("/input_tokens_details/cached_tokens"))
        .and_then(|v| v.as_u64());

    if prompt_tokens.is_some() || cached_tokens.is_some() {
        tracing::debug!(
            ?prompt_tokens,
            ?cached_tokens,
            "LLM prompt cache usage reported"
        );
    }
}

// ─── 便捷类型别名 ──────────────────────────────────────────────────────

/// 标准 OpenAI 提供商。
pub type StandardProvider = OpenAiProvider<StandardAccumulator>;

#[cfg(test)]
mod tests {
    use tycoder_core::{
        llm::*,
        tool::{ExecutionMode, ToolDefinition, ToolOrigin},
    };

    use super::*;

    #[test]
    fn chat_tool_call_message_preserves_content_and_reasoning_content() {
        use tycoder_core::llm::{LlmContent, LlmMessage, LlmRole};

        let message = LlmMessage {
            role: LlmRole::Assistant,
            content: vec![
                LlmContent::Text {
                    text: "checking".into(),
                },
                LlmContent::ToolCall {
                    call_id: "call_1".into(),
                    name: "read".into(),
                    arguments: serde_json::json!({"path": "a.rs"}),
                },
            ],
            name: None,
            reasoning_content: Some("private reasoning".into()),
        };

        let value = chat_message_to_json(&message);

        assert_eq!(value["role"], "assistant");
        assert_eq!(value["content"], "checking");
        assert_eq!(value["reasoning_content"], "private reasoning");
        assert_eq!(value["tool_calls"][0]["id"], "call_1");
    }

    fn drain_events(rx: &mut mpsc::UnboundedReceiver<LlmEvent>) -> Vec<LlmEvent> {
        let mut events = Vec::new();
        while let Ok(event) = rx.try_recv() {
            events.push(event);
        }
        events
    }

    fn provider(
        api_mode: OpenAiApiMode,
        supports_cache_key: bool,
        thinking_level: Option<ThinkingLevel>,
    ) -> StandardProvider {
        let extras = serde_json::json!({
            "supports_prompt_cache_key": supports_cache_key,
            "prompt_cache_retention": if supports_cache_key {
                PromptCacheRetention::TwentyFourHours
            } else {
                PromptCacheRetention::InMemory
            },
            "thinking_level": thinking_level,
        });
        let config = LlmClientConfig {
            base_url: "https://api.test/v1".into(),
            api_key: "sk-test".into(),
            model_id: "gpt-test".into(),
            max_tokens: Some(1024),
            context_limit: Some(8192),
            extras,
            ..LlmClientConfig::default()
        };
        StandardProvider::new(config, api_mode)
    }

    fn sample_tool() -> ToolDefinition {
        ToolDefinition {
            name: "read".into(),
            description: "Read a file".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
            origin: ToolOrigin::Builtin,
            execution_mode: ExecutionMode::Parallel,
        }
    }

    #[test]
    fn chat_request_includes_prompt_cache_key() {
        let p = provider(OpenAiApiMode::ChatCompletions, true, None);
        let body = p.build_request_body(
            &[LlmMessage::system("s"), LlmMessage::user("hi")],
            &[sample_tool()],
        );
        assert!(
            body["prompt_cache_key"]
                .as_str()
                .is_some_and(|k| k.starts_with("tycoder-"))
        );
        assert_eq!(body["prompt_cache_retention"], "24h");
    }

    #[test]
    fn request_omits_prompt_cache_fields_when_unsupported() {
        let p = provider(OpenAiApiMode::ChatCompletions, false, None);
        let body = p.build_request_body(&[LlmMessage::system("s"), LlmMessage::user("hi")], &[]);
        assert!(body.get("prompt_cache_key").is_none());
    }

    #[test]
    fn cache_key_identical_for_same_system() {
        let p = provider(OpenAiApiMode::Responses, true, None);
        let t = vec![sample_tool()];
        let a = p.build_request_body(&[LlmMessage::system("s"), LlmMessage::user("a")], &t);
        let b = p.build_request_body(
            &[
                LlmMessage::system("s"),
                LlmMessage::user("b"),
                LlmMessage::assistant("hist"),
            ],
            &t,
        );
        assert_eq!(a["prompt_cache_key"], b["prompt_cache_key"]);
    }

    #[test]
    fn cache_key_differs_when_tools_differ() {
        let p = provider(OpenAiApiMode::Responses, true, None);
        let messages = [LlmMessage::system("s"), LlmMessage::user("hi")];
        let mut other = sample_tool();
        other.name = "other".into();

        let a = p.build_request_body(&messages, &[sample_tool()]);
        let b = p.build_request_body(&messages, &[other]);
        assert_ne!(a["prompt_cache_key"], b["prompt_cache_key"]);
    }

    #[test]
    fn responses_request_includes_reasoning_effort_when_thinking_level_set() {
        let p = provider(OpenAiApiMode::Responses, false, Some(ThinkingLevel::High));
        let body = p.build_request_body(&[LlmMessage::system("s"), LlmMessage::user("hi")], &[]);
        assert_eq!(body["reasoning"]["effort"], "high");
    }

    #[test]
    fn chat_tool_call_buffers_arguments_until_name_arrives() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {"arguments": "{\"pattern\""}
                }]}}]
            }),
            &tx,
        );
        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"name": "find", "arguments": ":\"*.rs\"}"}
                }]}}]
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, name, arguments }
            if call_id == "call_1" && name == "find" && arguments.is_empty()
        )));
        let arguments = events
            .into_iter()
            .filter_map(|e| match e {
                LlmEvent::ToolCallDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(arguments, "{\"pattern\":\"*.rs\"}");
    }

    #[test]
    fn chat_tool_call_end_contains_full_arguments() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "get_weather", "arguments": "{\"location\""}
                }]}}]
            }),
            &tx,
        );
        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "function": {"arguments": ":\"Hangzhou\"}"}
                    }]},
                    "finish_reason": "tool_calls"
                }]
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallEnd { call_id, name, arguments }
            if call_id == "call_1"
                && name == "get_weather"
                && arguments == "{\"location\":\"Hangzhou\"}"
        )));
    }

    #[test]
    fn chat_tool_call_accepts_object_arguments_from_compat_providers() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "grep", "arguments": {"pattern": "agent"}}
                }]}}]
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { name, .. } if name == "grep"
        )));
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallDelta { delta, .. } if delta == "{\"pattern\":\"agent\"}"
        )));
    }

    #[test]
    fn chat_stream_accepts_reasoning_aliases_from_compat_providers() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"reasoning": "plan"}}]
            }),
            &tx,
        );
        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"thinking": " more"}}]
            }),
            &tx,
        );

        let reasoning = drain_events(&mut rx)
            .into_iter()
            .filter_map(|event| match event {
                LlmEvent::ThinkingDelta { delta } => Some(delta),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(reasoning, "plan more");
    }

    #[test]
    fn chat_tool_call_keeps_call_id_stable_if_provider_sends_id_late() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"name": "find"}
                }]}}]
            }),
            &tx,
        );
        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"tool_calls": [{
                    "index": 0,
                    "id": "late_id",
                    "function": {"arguments": "{\"pattern\":\"*.rs\"}"}
                }]}}]
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, .. } if call_id == "0"
        )));
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallDelta { call_id, delta }
            if call_id == "0" && delta == "{\"pattern\":\"*.rs\"}"
        )));
    }

    #[test]
    fn chat_legacy_function_call_streams_arguments() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_chat_completion(
            &serde_json::json!({
                "choices": [{"delta": {"function_call": {
                    "name": "find",
                    "arguments": "{\"pattern\":\"*.rs\"}"
                }}}]
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, name, arguments }
            if call_id == "function_call" && name == "find" && arguments.is_empty()
        )));
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallDelta { call_id, delta }
            if call_id == "function_call" && delta == "{\"pattern\":\"*.rs\"}"
        )));
    }

    #[test]
    fn streaming_error_payload_emits_error_without_done() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        process_sse_line(
            r#"data: {"error":{"message":"compat provider rejected request"}}"#,
            &mut acc,
            OpenAiApiMode::ChatCompletions,
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(matches!(
            events.as_slice(),
            [LlmEvent::Error { message }] if message == "compat provider rejected request"
        ));
        assert!(acc.done_sent());
    }

    #[test]
    fn streaming_null_error_payload_is_not_treated_as_error() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        process_sse_line(
            r#"data: {"error":null,"choices":[{"delta":{"content":"ok"}}]}"#,
            &mut acc,
            OpenAiApiMode::ChatCompletions,
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(matches!(
            events.as_slice(),
            [LlmEvent::ContentDelta { delta }] if delta == "ok"
        ));
        assert!(!acc.done_sent());
    }

    #[test]
    fn responses_delta_then_done_does_not_replay_arguments() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.output_item.added",
                "item": { "type": "function_call", "id": "i1", "call_id": "c1", "name": "r" }
            }),
            &tx,
        );
        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "i1", "delta": "{\"path\""
            }),
            &tx,
        );
        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.function_call_arguments.done",
                "item_id": "i1", "arguments": "{\"path\":\"Cargo.toml\"}"
            }),
            &tx,
        );

        let deltas: Vec<_> = drain_events(&mut rx)
            .into_iter()
            .filter_map(|e| match e {
                LlmEvent::ToolCallDelta { delta, .. } => Some(delta),
                _ => None,
            })
            .collect();
        assert_eq!(deltas, vec!["{\"path\""]);
    }

    #[test]
    fn responses_arguments_delta_before_item_start_is_not_lost() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "i1",
                "delta": "{\"path\":\"Cargo.toml\"}"
            }),
            &tx,
        );
        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "id": "i1",
                    "call_id": "c1",
                    "name": "read"
                }
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, name, .. }
            if call_id == "c1" && name == "read"
        )));
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallDelta { call_id, delta }
            if call_id == "c1" && delta == "{\"path\":\"Cargo.toml\"}"
        )));
    }

    #[test]
    fn responses_text_delta() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();
        acc.ingest_responses(
            &serde_json::json!({"type": "response.output_text.delta", "delta": "hi"}),
            &tx,
        );
        let events = drain_events(&mut rx);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, LlmEvent::ContentDelta { delta } if delta == "hi"))
        );
    }

    #[test]
    fn responses_stream_accepts_reasoning_delta_and_done_marker() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        process_sse_line(
            r#"data: {"type":"response.reasoning_summary_text.delta","delta":"thinking"}"#,
            &mut acc,
            OpenAiApiMode::Responses,
            &tx,
        );
        process_sse_line("data: [DONE]", &mut acc, OpenAiApiMode::Responses, &tx);

        let events = drain_events(&mut rx);
        assert!(matches!(
            events.as_slice(),
            [
                LlmEvent::ThinkingDelta { delta },
                LlmEvent::Done { finish_reason }
            ] if delta == "thinking" && finish_reason == "stop"
        ));
        assert!(acc.done_sent());
    }

    #[test]
    fn responses_done_without_deltas_still_emits_arguments() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();
        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.function_call_arguments.done",
                "item_id": "i1", "name": "read", "arguments": "{\"path\":\"Cargo.toml\"}"
            }),
            &tx,
        );
        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallStart { call_id, name, .. }
            if call_id == "i1" && name == "read"
        )));
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallDelta { call_id, delta }
            if call_id == "i1" && delta == "{\"path\":\"Cargo.toml\"}"
        )));
    }

    #[test]
    fn responses_done_emits_tool_call_end() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.function_call_arguments.done",
                "item_id": "i1",
                "call_id": "c1",
                "name": "get_weather",
                "arguments": "{\"location\":\"Hangzhou\"}"
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallEnd { call_id, name, arguments }
            if call_id == "c1"
                && name == "get_weather"
                && arguments == "{\"location\":\"Hangzhou\"}"
        )));
    }

    #[test]
    fn responses_done_accepts_object_arguments_from_compat_providers() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();

        acc.ingest_responses(
            &serde_json::json!({
                "type": "response.function_call_arguments.done",
                "item_id": "i1",
                "name": "read",
                "arguments": {"path": "Cargo.toml"}
            }),
            &tx,
        );

        let events = drain_events(&mut rx);
        assert!(events.iter().any(|e| matches!(
            e, LlmEvent::ToolCallDelta { delta, .. } if delta == "{\"path\":\"Cargo.toml\"}"
        )));
    }

    #[test]
    fn responses_completed_emits_done_once() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut acc = StandardAccumulator::default();
        let event = serde_json::json!({"type": "response.completed"});
        acc.ingest_responses(&event, &tx);
        acc.ingest_responses(&event, &tx);
        let count = drain_events(&mut rx)
            .into_iter()
            .filter(|e| matches!(e, LlmEvent::Done { .. }))
            .count();
        assert_eq!(count, 1);
        assert!(acc.done_sent());
    }
}
