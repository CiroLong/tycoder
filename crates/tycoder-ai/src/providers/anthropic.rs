use std::collections::BTreeMap;
use std::env;
use std::sync::Arc;

use serde_json::{Map, Value, json};
use tycoder_core::{
    ChatMessage, ChatMessageContent, ChatModel, ChatRequest, ChatResponse, ChatStreamEvent,
    FinishReason, MessageRole, Metadata, TokenUsage, ToolCall, ToolDefinition,
};

use crate::codec::{
    DecodeContext, EncodeContext, ProviderCodec, StreamDecode, WireRequest, WireResponse,
};
use crate::error::{AiError, AiErrorKind, AiResult};
use crate::http::ReqwestTransport;
use crate::provider::{
    AuthMaterial, BoxAiStream, BoxFuture, HeaderMap, ProviderAdapter, ProviderCapabilities,
    ProviderConfig, ProviderKind, ProviderRequest, SystemMessageMode, UsageStreamMode,
};
use crate::sse::SseEvent;

use super::common::{
    DecodedSseStream, apply_call_headers, encode_tool_parameters, insert_optional_f32,
    merge_default_headers, optional_u32, parse_json_event, selected_auth,
};

/// Anthropic Messages API provider adapter.
#[derive(Clone)]
pub struct AnthropicProvider {
    config: ProviderConfig,
    transport: ReqwestTransport,
    codec: Arc<AnthropicChatCodec>,
}

impl AnthropicProvider {
    /// Builds an Anthropic provider from `ANTHROPIC_API_KEY` and optional `ANTHROPIC_BASE_URL`.
    pub fn from_env() -> AiResult<Self> {
        Self::new(Self::config_from_env()?)
    }

    /// Builds Anthropic provider config from environment variables.
    pub fn config_from_env() -> AiResult<ProviderConfig> {
        let api_key = env_var("ANTHROPIC_API_KEY")?;
        let base_url = env::var("ANTHROPIC_BASE_URL")
            .unwrap_or_else(|_| "https://api.anthropic.com".to_owned());
        Ok(ProviderConfig::new(base_url, AuthMaterial::ApiKey(api_key)))
    }

    /// Creates an Anthropic provider adapter.
    pub fn new(config: ProviderConfig) -> AiResult<Self> {
        let transport = ReqwestTransport::new(&config.base_url, &config.timeout)?;
        Ok(Self {
            config,
            transport,
            codec: Arc::new(AnthropicChatCodec),
        })
    }

    fn prepare_wire_request(
        &self,
        mut request: WireRequest,
        auth: &AuthMaterial,
        headers: &HeaderMap,
    ) -> WireRequest {
        merge_default_headers(&mut request.headers, &self.config.default_headers);

        request
            .headers
            .entry("anthropic-version".to_owned())
            .or_insert_with(|| "2023-06-01".to_owned());

        apply_anthropic_auth(&mut request.headers, selected_auth(auth, &self.config.auth));
        apply_call_headers(&mut request.headers, headers);

        request
    }
}

fn env_var(name: &str) -> AiResult<String> {
    env::var(name).map_err(|_| AiError::auth(format!("{name} is not set")))
}

impl ProviderAdapter<ChatModel> for AnthropicProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Anthropic
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            chat: true,
            streaming: true,
            tools: true,
            parallel_tool_calls: true,
            structured_output: false,
            system_message: SystemMessageMode::TopLevelField,
            reasoning_effort: false,
            multimodal_input: true,
            usage_in_stream: UsageStreamMode::Incremental,
            native_sse_event_names: true,
        }
    }

    fn complete<'a>(
        &'a self,
        request: ProviderRequest<ChatModel>,
    ) -> BoxFuture<'a, AiResult<ChatResponse>> {
        Box::pin(async move {
            let ctx = EncodeContext {
                target: Some(request.target.clone()),
                metadata: BTreeMap::new(),
            };
            let wire = self
                .codec
                .encode_request(&request.target.model, &request.input, &ctx)?;
            let wire = self.prepare_wire_request(wire, &request.auth, &request.options.headers);
            let timeout = request
                .options
                .timeout
                .as_ref()
                .unwrap_or(&self.config.timeout);
            let retry = request.options.retry.as_ref().unwrap_or(&self.config.retry);
            let response = self
                .transport
                .send_json_with_policy(wire, Some(timeout), Some(retry))
                .await?;
            let decode_ctx = DecodeContext {
                target: Some(request.target),
                metadata: BTreeMap::new(),
            };
            self.codec.decode_response(response, &decode_ctx)
        })
    }

    fn stream<'a>(
        &'a self,
        request: ProviderRequest<ChatModel>,
    ) -> BoxFuture<'a, AiResult<BoxAiStream<ChatStreamEvent>>> {
        Box::pin(async move {
            let mut input = request.input;
            input.stream = true;
            let ctx = EncodeContext {
                target: Some(request.target.clone()),
                metadata: BTreeMap::new(),
            };
            let wire = self
                .codec
                .encode_request(&request.target.model, &input, &ctx)?;
            let wire = self.prepare_wire_request(wire, &request.auth, &request.options.headers);
            let timeout = request
                .options
                .timeout
                .as_ref()
                .unwrap_or(&self.config.timeout);
            let retry = request.options.retry.as_ref().unwrap_or(&self.config.retry);
            let raw_stream = self
                .transport
                .send_sse_with_policy(
                    wire,
                    Some(timeout),
                    Some(retry),
                    request.options.retry_stream_before_first_event,
                )
                .await?;
            let decode_ctx = DecodeContext {
                target: Some(request.target),
                metadata: BTreeMap::new(),
            };

            Ok(Box::new(DecodedSseStream::<ChatModel, _>::new(
                Box::new(raw_stream),
                Arc::clone(&self.codec),
                decode_ctx,
            )) as BoxAiStream<ChatStreamEvent>)
        })
    }
}

/// Codec for Anthropic Messages API request and response bodies.
#[derive(Clone, Debug, Default)]
pub struct AnthropicChatCodec;

impl ProviderCodec<ChatModel> for AnthropicChatCodec {
    fn encode_request(
        &self,
        model: &str,
        request: &ChatRequest,
        _ctx: &EncodeContext,
    ) -> AiResult<WireRequest> {
        let mut system = Vec::new();
        let mut messages = Vec::new();

        for message in &request.messages {
            match message.role {
                MessageRole::System | MessageRole::Developer => {
                    system.push(content_as_text(&message.content));
                }
                _ => messages.push(encode_anthropic_message(message)?),
            }
        }

        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(model.to_owned()));
        body.insert("messages".to_owned(), Value::Array(messages));
        body.insert(
            "max_tokens".to_owned(),
            json!(request.max_output_tokens.unwrap_or(1024)),
        );
        body.insert("stream".to_owned(), Value::Bool(request.stream));

        if !system.is_empty() {
            body.insert("system".to_owned(), Value::String(system.join("\n\n")));
        }

        if !request.tools.is_empty() {
            body.insert(
                "tools".to_owned(),
                Value::Array(request.tools.iter().map(encode_anthropic_tool).collect()),
            );
        }

        insert_optional_f32(&mut body, "temperature", request.temperature)?;
        insert_optional_f32(&mut body, "top_p", request.top_p)?;

        Ok(WireRequest::post_json("/v1/messages", Value::Object(body)).streaming(request.stream))
    }

    fn decode_response(
        &self,
        response: WireResponse,
        _ctx: &DecodeContext,
    ) -> AiResult<ChatResponse> {
        let content = response
            .body
            .get("content")
            .and_then(Value::as_array)
            .ok_or_else(|| AiError::protocol("Anthropic response has no content array"))?;
        let mut text = String::new();
        let mut tool_calls = Vec::new();

        for block in content {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(value) = block.get("text").and_then(Value::as_str) {
                        text.push_str(value);
                    }
                }
                Some("tool_use") => tool_calls.push(decode_anthropic_tool_use(block)?),
                _ => {}
            }
        }

        let message = ChatMessage::assistant(text).with_tool_calls(tool_calls);
        Ok(ChatResponse {
            message,
            finish_reason: response
                .body
                .get("stop_reason")
                .and_then(decode_stop_reason),
            usage: response.body.get("usage").map(decode_usage).transpose()?,
            raw_model: response
                .body
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned),
            metadata: Metadata::new(),
        })
    }

    fn decode_stream_event(
        &self,
        event: SseEvent,
        _ctx: &DecodeContext,
    ) -> AiResult<StreamDecode<ChatStreamEvent>> {
        if event.data.trim().is_empty() {
            return Ok(StreamDecode::Ignore);
        }

        let body = parse_json_event(&event.data, "Anthropic")?;
        let event_type = body
            .get("type")
            .and_then(Value::as_str)
            .or(event.event.as_deref());

        match event_type {
            Some("message_start") => Ok(StreamDecode::Event(ChatStreamEvent::MessageStart {
                role: MessageRole::Assistant,
            })),
            Some("content_block_start") => decode_content_block_start(&body),
            Some("content_block_delta") => decode_content_block_delta(&body),
            Some("message_delta") => decode_message_delta(&body),
            Some("message_stop") => Ok(StreamDecode::Done),
            Some("ping") => Ok(StreamDecode::Ignore),
            Some("error") => Err(decode_anthropic_stream_error(&body)),
            _ => Ok(StreamDecode::Ignore),
        }
    }
}

fn apply_anthropic_auth(headers: &mut HeaderMap, auth: &AuthMaterial) {
    match auth {
        AuthMaterial::ApiKey(key) => {
            headers.insert("x-api-key".to_owned(), key.clone());
        }
        AuthMaterial::Bearer(key) => {
            headers.insert("authorization".to_owned(), format!("Bearer {key}"));
        }
        AuthMaterial::Header { name, value } => {
            headers.insert(name.clone(), value.clone());
        }
        AuthMaterial::None => {}
    }
}

fn encode_anthropic_message(message: &ChatMessage) -> AiResult<Value> {
    let role = match message.role {
        MessageRole::Assistant => "assistant",
        MessageRole::Tool => "user",
        _ => "user",
    };
    let content = if message.role == MessageRole::Tool {
        let mut block = json!({
            "type": "tool_result",
            "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
            "content": content_as_text(&message.content),
        });
        if message
            .metadata
            .get("is_error")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            block["is_error"] = Value::Bool(true);
        }
        Value::Array(vec![block])
    } else if !message.tool_calls.is_empty() {
        let mut blocks = Vec::new();
        let text = content_as_text(&message.content);
        if !text.is_empty() {
            blocks.push(json!({ "type": "text", "text": text }));
        }
        for tool_call in &message.tool_calls {
            blocks.push(json!({
                "type": "tool_use",
                "id": tool_call.id,
                "name": tool_call.name,
                "input": tool_call.arguments,
            }));
        }
        Value::Array(blocks)
    } else {
        encode_anthropic_content(&message.content)
    };

    Ok(json!({ "role": role, "content": content }))
}

fn encode_anthropic_content(content: &ChatMessageContent) -> Value {
    match content {
        ChatMessageContent::Text(text) => Value::String(text.clone()),
        ChatMessageContent::Parts(parts) => Value::Array(parts.clone()),
    }
}

fn content_as_text(content: &ChatMessageContent) -> String {
    match content {
        ChatMessageContent::Text(text) => text.clone(),
        ChatMessageContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

fn encode_anthropic_tool(tool: &ToolDefinition) -> Value {
    json!({
        "name": tool.name,
        "description": tool.description,
        "input_schema": encode_tool_parameters(&tool.parameters),
    })
}

fn decode_anthropic_tool_use(block: &Value) -> AiResult<ToolCall> {
    Ok(ToolCall {
        id: block
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        name: block
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
    })
}

fn decode_stop_reason(value: &Value) -> Option<FinishReason> {
    match value.as_str()? {
        "end_turn" | "stop_sequence" => Some(FinishReason::Stop),
        "max_tokens" => Some(FinishReason::Length),
        "tool_use" => Some(FinishReason::ToolCalls),
        "refusal" => Some(FinishReason::ContentFilter),
        _ => Some(FinishReason::Other),
    }
}

fn decode_usage(value: &Value) -> AiResult<TokenUsage> {
    Ok(TokenUsage {
        input_tokens: optional_u32(value, "input_tokens", "Anthropic")?,
        output_tokens: optional_u32(value, "output_tokens", "Anthropic")?,
        total_tokens: None,
    })
}

fn decode_content_block_start(body: &Value) -> AiResult<StreamDecode<ChatStreamEvent>> {
    let block = body.get("content_block").unwrap_or(&Value::Null);
    if block.get("type").and_then(Value::as_str) == Some("tool_use") {
        let index = body
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0);
        return Ok(StreamDecode::Event(ChatStreamEvent::ToolCallDelta {
            index,
            id: block.get("id").and_then(Value::as_str).map(str::to_owned),
            name: block.get("name").and_then(Value::as_str).map(str::to_owned),
            arguments_delta: String::new(),
        }));
    }
    Ok(StreamDecode::Ignore)
}

fn decode_content_block_delta(body: &Value) -> AiResult<StreamDecode<ChatStreamEvent>> {
    let delta = body.get("delta").unwrap_or(&Value::Null);
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => Ok(StreamDecode::Event(ChatStreamEvent::ContentDelta {
            text: delta
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        })),
        Some("input_json_delta") => {
            let index = body
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0);
            Ok(StreamDecode::Event(ChatStreamEvent::ToolCallDelta {
                index,
                id: None,
                name: None,
                arguments_delta: delta
                    .get("partial_json")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            }))
        }
        _ => Ok(StreamDecode::Ignore),
    }
}

fn decode_message_delta(body: &Value) -> AiResult<StreamDecode<ChatStreamEvent>> {
    let delta = body.get("delta").unwrap_or(&Value::Null);
    if let Some(reason) = delta.get("stop_reason").and_then(decode_stop_reason) {
        return Ok(StreamDecode::Event(ChatStreamEvent::MessageStop {
            finish_reason: Some(reason),
        }));
    }
    if let Some(usage) = body.get("usage") {
        return Ok(StreamDecode::Event(ChatStreamEvent::Usage(decode_usage(
            usage,
        )?)));
    }
    Ok(StreamDecode::Ignore)
}

fn decode_anthropic_stream_error(body: &Value) -> AiError {
    let kind = match body
        .get("error")
        .and_then(|error| error.get("type"))
        .and_then(Value::as_str)
    {
        Some("overloaded_error") => AiErrorKind::Overloaded,
        Some("rate_limit_error") => AiErrorKind::RateLimited,
        Some("authentication_error") => AiErrorKind::Auth,
        Some("permission_error") => AiErrorKind::Permission,
        Some("invalid_request_error") => AiErrorKind::InvalidRequest,
        _ => AiErrorKind::Provider,
    };
    AiError::new(kind, "Anthropic stream returned an error event")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::common::test_support::{MockResponse, MockServer};
    use crate::{AiClient, CallOptions, ModelTarget};
    use tycoder_core::{ToolParameter, ToolParameterKind};

    #[test]
    fn encodes_anthropic_request() {
        let request = ChatRequest::new(vec![
            ChatMessage::system("Be brief"),
            ChatMessage::user("hello"),
        ])
        .with_tools(vec![
            ToolDefinition::new("lookup", "Lookup").with_parameters(vec![
                ToolParameter::new("query", ToolParameterKind::String).required(),
            ]),
        ]);
        let codec = AnthropicChatCodec;

        let wire = codec
            .encode_request("claude-test", &request, &EncodeContext::default())
            .expect("wire");
        let body = wire.body.expect("body");

        assert_eq!(wire.path, "/v1/messages");
        assert_eq!(body["model"], "claude-test");
        assert_eq!(body["system"], "Be brief");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["tools"][0]["name"], "lookup");
    }

    #[test]
    fn encodes_anthropic_error_tool_result() {
        let request = ChatRequest::new(vec![ChatMessage::tool_result(
            "toolu_1",
            "lookup failed",
            true,
        )]);
        let codec = AnthropicChatCodec;

        let wire = codec
            .encode_request("claude-test", &request, &EncodeContext::default())
            .expect("wire");
        let body = wire.body.expect("body");

        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"][0]["type"], "tool_result");
        assert_eq!(body["messages"][0]["content"][0]["tool_use_id"], "toolu_1");
        assert_eq!(body["messages"][0]["content"][0]["is_error"], true);
    }

    #[test]
    fn decodes_anthropic_response() {
        let codec = AnthropicChatCodec;
        let response = WireResponse {
            status: 200,
            headers: HeaderMap::new(),
            body: json!({
                "model": "claude-test",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"query": "rust"}}
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 2, "output_tokens": 3}
            }),
        };

        let decoded = codec
            .decode_response(response, &DecodeContext::default())
            .expect("decoded");

        assert_eq!(decoded.message.tool_calls[0].name, "lookup");
        assert_eq!(decoded.message.tool_calls[0].arguments["query"], "rust");
        assert_eq!(decoded.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(decoded.usage.expect("usage").output_tokens, Some(3));
    }

    #[test]
    fn decodes_anthropic_stream_delta() {
        let codec = AnthropicChatCodec;
        let event = codec
            .decode_stream_event(
                SseEvent {
                    event: Some("content_block_delta".to_owned()),
                    data: json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "hi"}
                    })
                    .to_string(),
                    id: None,
                    retry: None,
                },
                &DecodeContext::default(),
            )
            .expect("event");

        assert_eq!(
            event,
            StreamDecode::Event(ChatStreamEvent::ContentDelta {
                text: "hi".to_owned()
            })
        );
    }

    #[tokio::test]
    async fn adapter_complete_uses_mock_http_server() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::json(
            200,
            r#"{"model":"claude-test","content":[{"type":"text","text":"pong"}],"stop_reason":"end_turn"}"#,
        )]) else {
            return;
        };
        let provider =
            AnthropicProvider::new(ProviderConfig::new(server.url(), AuthMaterial::None))
                .expect("provider");
        let client = AiClient::<ChatModel>::builder().register(provider).build();

        let response = client
            .complete(
                ModelTarget::new(ProviderKind::Anthropic, "claude-test"),
                ChatRequest::user("ping"),
                CallOptions::default(),
            )
            .await
            .expect("response");

        assert_eq!(content_as_text(&response.message.content), "pong");
        assert_eq!(server.request_count(), 1);
    }
}
