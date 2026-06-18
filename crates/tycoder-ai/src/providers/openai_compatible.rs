use std::collections::BTreeMap;
use std::env;
use std::sync::Arc;

use serde_json::{Map, Value, json};
use tycoder_core::{
    ChatMessage, ChatMessageContent, ChatModel, ChatRequest, ChatResponse, ChatStreamEvent,
    FinishReason, JsonValue, MessageRole, Metadata, TokenUsage, ToolCall, ToolDefinition,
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
    DecodedSseStream, apply_bearer_auth, apply_call_headers, encode_tool_parameters,
    insert_optional_f32, merge_default_headers, optional_u32, parse_json_event, selected_auth,
};

/// OpenAI `/chat/completions` compatible provider adapter.
///
/// This adapter is suitable for OpenAI itself and providers that implement the
/// common OpenAI-compatible chat completions JSON/SSE shape.
#[derive(Clone)]
pub struct OpenAiCompatibleProvider {
    kind: ProviderKind,
    config: ProviderConfig,
    transport: ReqwestTransport,
    codec: Arc<OpenAiCompatibleChatCodec>,
}

impl OpenAiCompatibleProvider {
    /// Builds an OpenAI provider from `OPENAI_API_KEY` and optional `OPENAI_BASE_URL`.
    pub fn openai_from_env() -> AiResult<Self> {
        Self::openai(Self::openai_config_from_env()?)
    }

    /// Builds OpenAI provider config from `OPENAI_API_KEY` and optional `OPENAI_BASE_URL`.
    pub fn openai_config_from_env() -> AiResult<ProviderConfig> {
        let api_key = env_var("OPENAI_API_KEY")?;
        let base_url =
            env::var("OPENAI_BASE_URL").unwrap_or_else(|_| "https://api.openai.com/v1".to_owned());
        Ok(ProviderConfig::new(base_url, AuthMaterial::Bearer(api_key)))
    }

    /// Creates an adapter registered as [`ProviderKind::OpenAi`].
    pub fn openai(config: ProviderConfig) -> AiResult<Self> {
        Self::new(ProviderKind::OpenAi, config)
    }

    /// Creates an adapter registered as an OpenAI-compatible provider label.
    pub fn compatible(name: impl Into<String>, config: ProviderConfig) -> AiResult<Self> {
        Self::new(ProviderKind::OpenAiCompatible(name.into()), config)
    }

    /// Creates an adapter for an explicit provider kind.
    pub fn new(kind: ProviderKind, config: ProviderConfig) -> AiResult<Self> {
        let transport = ReqwestTransport::new(&config.base_url, &config.timeout)?;

        Ok(Self {
            kind,
            config,
            transport,
            codec: Arc::new(OpenAiCompatibleChatCodec),
        })
    }

    fn prepare_wire_request(
        &self,
        mut request: WireRequest,
        auth: &AuthMaterial,
        headers: &HeaderMap,
    ) -> WireRequest {
        merge_default_headers(&mut request.headers, &self.config.default_headers);
        apply_bearer_auth(&mut request.headers, selected_auth(auth, &self.config.auth));
        apply_call_headers(&mut request.headers, headers);

        request
    }
}

fn env_var(name: &str) -> AiResult<String> {
    env::var(name).map_err(|_| AiError::auth(format!("{name} is not set")))
}

impl ProviderAdapter<ChatModel> for OpenAiCompatibleProvider {
    fn kind(&self) -> ProviderKind {
        self.kind.clone()
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            chat: true,
            streaming: true,
            tools: true,
            parallel_tool_calls: true,
            structured_output: false,
            system_message: SystemMessageMode::NativeRole,
            reasoning_effort: false,
            multimodal_input: true,
            usage_in_stream: UsageStreamMode::FinalEvent,
            native_sse_event_names: false,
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

/// Codec for OpenAI-compatible `/chat/completions` request and response bodies.
#[derive(Clone, Debug, Default)]
pub struct OpenAiCompatibleChatCodec;

impl ProviderCodec<ChatModel> for OpenAiCompatibleChatCodec {
    fn encode_request(
        &self,
        model: &str,
        request: &ChatRequest,
        _ctx: &EncodeContext,
    ) -> AiResult<WireRequest> {
        let mut body = Map::new();
        body.insert("model".to_owned(), Value::String(model.to_owned()));
        body.insert(
            "messages".to_owned(),
            Value::Array(
                request
                    .messages
                    .iter()
                    .map(encode_message)
                    .collect::<AiResult<Vec<_>>>()?,
            ),
        );
        body.insert("stream".to_owned(), Value::Bool(request.stream));

        if !request.tools.is_empty() {
            body.insert(
                "tools".to_owned(),
                Value::Array(request.tools.iter().map(encode_tool).collect()),
            );
        }

        insert_optional_f32(&mut body, "temperature", request.temperature)?;
        insert_optional_f32(&mut body, "top_p", request.top_p)?;

        if let Some(max_output_tokens) = request.max_output_tokens {
            body.insert("max_tokens".to_owned(), json!(max_output_tokens));
        }

        Ok(
            WireRequest::post_json("/chat/completions", Value::Object(body))
                .streaming(request.stream),
        )
    }

    fn decode_response(
        &self,
        response: WireResponse,
        _ctx: &DecodeContext,
    ) -> AiResult<ChatResponse> {
        let choice = response
            .body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .ok_or_else(|| AiError::protocol("OpenAI-compatible response has no choices"))?;
        let message = choice
            .get("message")
            .ok_or_else(|| AiError::protocol("OpenAI-compatible choice has no message"))?;

        Ok(ChatResponse {
            message: decode_message(message)?,
            finish_reason: choice.get("finish_reason").and_then(decode_finish_reason),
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

        if event.data.trim() == "[DONE]" {
            return Ok(StreamDecode::Done);
        }

        let body = parse_json_event(&event.data, "OpenAI")?;

        if let Some(usage) = body.get("usage").filter(|usage| !usage.is_null()) {
            return Ok(StreamDecode::Event(ChatStreamEvent::Usage(decode_usage(
                usage,
            )?)));
        }

        let choice = body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first());
        let Some(choice) = choice else {
            return Ok(StreamDecode::Ignore);
        };

        if let Some(delta) = choice.get("delta") {
            if let Some(role) = delta
                .get("role")
                .and_then(Value::as_str)
                .and_then(decode_role)
            {
                return Ok(StreamDecode::Event(ChatStreamEvent::MessageStart { role }));
            }

            if let Some(content) = delta.get("content").and_then(Value::as_str)
                && !content.is_empty()
            {
                return Ok(StreamDecode::Event(ChatStreamEvent::ContentDelta {
                    text: content.to_owned(),
                }));
            }

            if let Some(tool_delta) = delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .and_then(|tool_calls| tool_calls.first())
            {
                return decode_tool_call_delta(tool_delta).map(StreamDecode::Event);
            }
        }

        if let Some(finish_reason) = choice.get("finish_reason").and_then(decode_finish_reason) {
            return Ok(StreamDecode::Event(ChatStreamEvent::MessageStop {
                finish_reason: Some(finish_reason),
            }));
        }

        Ok(StreamDecode::Ignore)
    }
}

fn encode_message(message: &ChatMessage) -> AiResult<Value> {
    let mut value = Map::new();
    value.insert("role".to_owned(), Value::String(message.role.to_string()));
    value.insert("content".to_owned(), encode_content(&message.content));

    if let Some(name) = &message.name {
        value.insert("name".to_owned(), Value::String(name.clone()));
    }

    if let Some(tool_call_id) = &message.tool_call_id {
        value.insert(
            "tool_call_id".to_owned(),
            Value::String(tool_call_id.clone()),
        );
    }

    if !message.tool_calls.is_empty() {
        value.insert(
            "tool_calls".to_owned(),
            Value::Array(
                message
                    .tool_calls
                    .iter()
                    .map(encode_tool_call)
                    .collect::<AiResult<Vec<_>>>()?,
            ),
        );
    }

    Ok(Value::Object(value))
}

fn encode_content(content: &ChatMessageContent) -> Value {
    match content {
        ChatMessageContent::Text(text) => Value::String(text.clone()),
        ChatMessageContent::Parts(parts) => Value::Array(parts.clone()),
    }
}

fn encode_tool_call(call: &ToolCall) -> AiResult<Value> {
    Ok(json!({
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": serde_json::to_string(&call.arguments).map_err(|error| {
                AiError::new(AiErrorKind::Serialization, "failed to encode tool call arguments")
                    .with_source(error)
            })?,
        },
    }))
}

fn encode_tool(tool: &ToolDefinition) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": encode_tool_parameters(&tool.parameters),
        },
    })
}

fn decode_message(value: &Value) -> AiResult<ChatMessage> {
    let role = value
        .get("role")
        .and_then(Value::as_str)
        .and_then(decode_role)
        .unwrap_or(MessageRole::Assistant);
    let content = value
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let mut message = ChatMessage::new(role, content);

    message.name = value.get("name").and_then(Value::as_str).map(str::to_owned);
    message.tool_call_id = value
        .get("tool_call_id")
        .and_then(Value::as_str)
        .map(str::to_owned);

    if let Some(tool_calls) = value.get("tool_calls").and_then(Value::as_array) {
        message.tool_calls = tool_calls
            .iter()
            .map(decode_tool_call)
            .collect::<AiResult<Vec<_>>>()?;
    }

    Ok(message)
}

fn decode_role(role: &str) -> Option<MessageRole> {
    match role {
        "system" => Some(MessageRole::System),
        "developer" => Some(MessageRole::Developer),
        "user" => Some(MessageRole::User),
        "assistant" => Some(MessageRole::Assistant),
        "tool" => Some(MessageRole::Tool),
        _ => None,
    }
}

fn decode_tool_call(value: &Value) -> AiResult<ToolCall> {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let function = value
        .get("function")
        .ok_or_else(|| AiError::protocol("OpenAI-compatible tool call has no function"))?;
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let arguments = decode_arguments(function.get("arguments"))?;

    Ok(ToolCall {
        id,
        name,
        arguments,
    })
}

fn decode_arguments(value: Option<&Value>) -> AiResult<JsonValue> {
    match value {
        Some(Value::String(arguments)) if !arguments.trim().is_empty() => {
            serde_json::from_str(arguments).map_err(|error| {
                AiError::new(
                    AiErrorKind::Serialization,
                    "failed to decode tool call arguments",
                )
                .with_source(error)
            })
        }
        Some(Value::String(_)) | None => Ok(Value::Object(Map::new())),
        Some(value) => Ok(value.clone()),
    }
}

fn decode_finish_reason(value: &Value) -> Option<FinishReason> {
    match value.as_str()? {
        "stop" => Some(FinishReason::Stop),
        "length" => Some(FinishReason::Length),
        "tool_calls" | "function_call" => Some(FinishReason::ToolCalls),
        "content_filter" => Some(FinishReason::ContentFilter),
        "cancelled" | "canceled" => Some(FinishReason::Canceled),
        "error" => Some(FinishReason::Error),
        _ => Some(FinishReason::Other),
    }
}

fn decode_usage(value: &Value) -> AiResult<TokenUsage> {
    Ok(TokenUsage {
        input_tokens: optional_u32(value, "prompt_tokens", "OpenAI-compatible")?,
        output_tokens: optional_u32(value, "completion_tokens", "OpenAI-compatible")?,
        total_tokens: optional_u32(value, "total_tokens", "OpenAI-compatible")?,
    })
}

fn decode_tool_call_delta(value: &Value) -> AiResult<ChatStreamEvent> {
    let index = value
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    let function = value.get("function");

    Ok(ChatStreamEvent::ToolCallDelta {
        index,
        id: value.get("id").and_then(Value::as_str).map(str::to_owned),
        name: function
            .and_then(|function| function.get("name"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        arguments_delta: function
            .and_then(|function| function.get("arguments"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::common::test_support::{MockResponse, MockServer};
    use crate::{AiClient, CallOptions, ModelTarget};
    use tycoder_core::{ToolParameter, ToolParameterKind};

    #[test]
    fn encodes_chat_completion_request() {
        let request = ChatRequest::user("hello").with_tools(vec![
            ToolDefinition::new("search", "Search docs").with_parameters(vec![
                ToolParameter::new("query", ToolParameterKind::String)
                    .required()
                    .describe("Search query"),
            ]),
        ]);
        let codec = OpenAiCompatibleChatCodec;

        let wire = codec
            .encode_request("gpt-test", &request, &EncodeContext::default())
            .expect("wire request");
        let body = wire.body.expect("json body");

        assert_eq!(wire.path, "/chat/completions");
        assert_eq!(body["model"], "gpt-test");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body["tools"][0]["function"]["name"], "search");
        assert_eq!(
            body["tools"][0]["function"]["parameters"]["required"][0],
            "query"
        );
    }

    #[test]
    fn encodes_tool_result_message() {
        let request = ChatRequest::new(vec![ChatMessage::tool("call_1", "result")]);
        let codec = OpenAiCompatibleChatCodec;

        let wire = codec
            .encode_request("gpt-test", &request, &EncodeContext::default())
            .expect("wire request");
        let body = wire.body.expect("json body");

        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][0]["tool_call_id"], "call_1");
        assert_eq!(body["messages"][0]["content"], "result");
    }

    #[test]
    fn decodes_chat_completion_response() {
        let codec = OpenAiCompatibleChatCodec;
        let response = WireResponse {
            status: 200,
            headers: HeaderMap::new(),
            body: json!({
                "model": "gpt-test",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "done",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "search",
                                "arguments": "{\"query\":\"rust\"}"
                            }
                        }]
                    },
                    "finish_reason": "tool_calls"
                }],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                    "total_tokens": 7
                }
            }),
        };

        let decoded = codec
            .decode_response(response, &DecodeContext::default())
            .expect("decoded response");

        assert_eq!(decoded.message.role, MessageRole::Assistant);
        assert_eq!(decoded.message.tool_calls[0].name, "search");
        assert_eq!(decoded.message.tool_calls[0].arguments["query"], "rust");
        assert_eq!(decoded.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(decoded.usage.expect("usage").total_tokens, Some(7));
    }

    #[test]
    fn decodes_stream_delta_events() {
        let codec = OpenAiCompatibleChatCodec;

        let event = codec
            .decode_stream_event(
                SseEvent {
                    event: None,
                    data: json!({
                        "choices": [{
                            "delta": { "content": "hel" },
                            "finish_reason": null
                        }]
                    })
                    .to_string(),
                    id: None,
                    retry: None,
                },
                &DecodeContext::default(),
            )
            .expect("stream event");

        assert_eq!(
            event,
            StreamDecode::Event(ChatStreamEvent::ContentDelta {
                text: "hel".to_owned()
            })
        );

        let done = codec
            .decode_stream_event(
                SseEvent {
                    event: None,
                    data: "[DONE]".to_owned(),
                    id: None,
                    retry: None,
                },
                &DecodeContext::default(),
            )
            .expect("done event");

        assert_eq!(done, StreamDecode::Done);
    }

    #[tokio::test]
    async fn adapter_complete_uses_mock_http_server() {
        let Some(server) = MockServer::start_or_skip(vec![MockResponse::json(
            200,
            r#"{"model":"gpt-test","choices":[{"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}"#,
        )]) else {
            return;
        };
        let provider =
            OpenAiCompatibleProvider::openai(ProviderConfig::new(server.url(), AuthMaterial::None))
                .expect("provider");
        let client = AiClient::<ChatModel>::builder().register(provider).build();

        let response = client
            .complete(
                ModelTarget::new(ProviderKind::OpenAi, "gpt-test"),
                ChatRequest::user("ping"),
                CallOptions::default(),
            )
            .await
            .expect("response");

        assert_eq!(
            response.message.content,
            ChatMessageContent::Text("pong".to_owned())
        );
        assert_eq!(server.request_count(), 1);
    }
}
