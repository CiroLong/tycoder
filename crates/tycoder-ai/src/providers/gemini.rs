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
use crate::error::{AiError, AiResult};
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

/// Google Gemini `generateContent` provider adapter.
#[derive(Clone)]
pub struct GeminiProvider {
    config: ProviderConfig,
    transport: ReqwestTransport,
    codec: Arc<GeminiChatCodec>,
}

impl GeminiProvider {
    /// Builds a Gemini provider from `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
    pub fn from_env() -> AiResult<Self> {
        Self::new(Self::config_from_env()?)
    }

    /// Builds Gemini provider config from environment variables.
    pub fn config_from_env() -> AiResult<ProviderConfig> {
        let api_key = env::var("GEMINI_API_KEY")
            .or_else(|_| env::var("GOOGLE_API_KEY"))
            .map_err(|_| AiError::auth("GEMINI_API_KEY or GOOGLE_API_KEY is not set"))?;
        let base_url = env::var("GEMINI_BASE_URL")
            .unwrap_or_else(|_| "https://generativelanguage.googleapis.com/v1beta".to_owned());
        Ok(ProviderConfig::new(base_url, AuthMaterial::ApiKey(api_key)))
    }

    /// Creates a Gemini provider adapter.
    pub fn new(config: ProviderConfig) -> AiResult<Self> {
        let transport = ReqwestTransport::new(&config.base_url, &config.timeout)?;
        Ok(Self {
            config,
            transport,
            codec: Arc::new(GeminiChatCodec),
        })
    }

    fn prepare_wire_request(
        &self,
        mut request: WireRequest,
        auth: &AuthMaterial,
        headers: &HeaderMap,
    ) -> WireRequest {
        merge_default_headers(&mut request.headers, &self.config.default_headers);
        apply_gemini_auth(&mut request, selected_auth(auth, &self.config.auth));
        apply_call_headers(&mut request.headers, headers);

        request
    }
}

impl ProviderAdapter<ChatModel> for GeminiProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Gemini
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

/// Codec for Gemini `generateContent` and `streamGenerateContent`.
#[derive(Clone, Debug, Default)]
pub struct GeminiChatCodec;

impl ProviderCodec<ChatModel> for GeminiChatCodec {
    fn encode_request(
        &self,
        model: &str,
        request: &ChatRequest,
        _ctx: &EncodeContext,
    ) -> AiResult<WireRequest> {
        let mut system_parts = Vec::new();
        let mut contents = Vec::new();

        for message in &request.messages {
            match message.role {
                MessageRole::System | MessageRole::Developer => {
                    let text = content_as_text(&message.content);
                    if !text.is_empty() {
                        system_parts.push(json!({ "text": text }));
                    }
                }
                _ => contents.push(encode_gemini_content(message)?),
            }
        }

        let mut body = Map::new();
        body.insert("contents".to_owned(), Value::Array(contents));

        if !system_parts.is_empty() {
            body.insert(
                "systemInstruction".to_owned(),
                json!({ "parts": system_parts }),
            );
        }

        if !request.tools.is_empty() {
            body.insert(
                "tools".to_owned(),
                Value::Array(vec![json!({
                    "functionDeclarations": request.tools.iter().map(encode_gemini_tool).collect::<Vec<_>>()
                })]),
            );
        }

        let generation_config = encode_generation_config(request)?;
        if !generation_config.is_empty() {
            body.insert(
                "generationConfig".to_owned(),
                Value::Object(generation_config),
            );
        }

        let path = if request.stream {
            format!("{}:streamGenerateContent", normalize_model_path(model))
        } else {
            format!("{}:generateContent", normalize_model_path(model))
        };
        let mut wire = WireRequest::post_json(path, Value::Object(body)).streaming(request.stream);
        if request.stream {
            wire.query.push(("alt".to_owned(), "sse".to_owned()));
        }
        Ok(wire)
    }

    fn decode_response(
        &self,
        response: WireResponse,
        _ctx: &DecodeContext,
    ) -> AiResult<ChatResponse> {
        decode_gemini_response_body(&response.body)
    }

    fn decode_stream_event(
        &self,
        event: SseEvent,
        _ctx: &DecodeContext,
    ) -> AiResult<StreamDecode<ChatStreamEvent>> {
        if event.data.trim().is_empty() {
            return Ok(StreamDecode::Ignore);
        }

        let body = parse_json_event(&event.data, "Gemini")?;

        if let Some(usage) = body.get("usageMetadata") {
            return Ok(StreamDecode::Event(ChatStreamEvent::Usage(decode_usage(
                usage,
            )?)));
        }

        let Some(candidate) = first_candidate(&body) else {
            return Ok(StreamDecode::Ignore);
        };

        if let Some(part) = candidate
            .get("content")
            .and_then(|content| content.get("parts"))
            .and_then(Value::as_array)
            .and_then(|parts| parts.first())
        {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                return Ok(StreamDecode::Event(ChatStreamEvent::ContentDelta {
                    text: text.to_owned(),
                }));
            }
            if let Some(function_call) = part.get("functionCall") {
                return decode_function_call_delta(function_call).map(StreamDecode::Event);
            }
        }

        if let Some(reason) = candidate.get("finishReason").and_then(decode_finish_reason) {
            return Ok(StreamDecode::Event(ChatStreamEvent::MessageStop {
                finish_reason: Some(reason),
            }));
        }

        Ok(StreamDecode::Ignore)
    }
}

fn apply_gemini_auth(request: &mut WireRequest, auth: &AuthMaterial) {
    match auth {
        AuthMaterial::ApiKey(key) => request.query.push(("key".to_owned(), key.clone())),
        AuthMaterial::Bearer(key) => {
            request
                .headers
                .insert("authorization".to_owned(), format!("Bearer {key}"));
        }
        AuthMaterial::Header { name, value } => {
            request.headers.insert(name.clone(), value.clone());
        }
        AuthMaterial::None => {}
    }
}

fn normalize_model_path(model: &str) -> String {
    if model.starts_with("models/") {
        model.to_owned()
    } else {
        format!("models/{model}")
    }
}

fn encode_gemini_content(message: &ChatMessage) -> AiResult<Value> {
    let role = match message.role {
        MessageRole::Assistant => "model",
        _ => "user",
    };
    let mut parts = if message.role == MessageRole::Tool {
        vec![json!({
            "functionResponse": {
                "name": message.name.clone().unwrap_or_else(|| {
                    message
                        .metadata
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned()
                }),
                "response": encode_tool_response(&message.content),
            }
        })]
    } else {
        encode_gemini_parts(&message.content)
    };

    for tool_call in &message.tool_calls {
        parts.push(json!({
            "functionCall": {
                "name": tool_call.name,
                "args": tool_call.arguments,
            }
        }));
    }

    Ok(json!({ "role": role, "parts": parts }))
}

fn encode_tool_response(content: &ChatMessageContent) -> Value {
    match content {
        ChatMessageContent::Text(text) => json!({ "content": text }),
        ChatMessageContent::Parts(parts) => json!({ "content": parts }),
    }
}

fn encode_gemini_parts(content: &ChatMessageContent) -> Vec<Value> {
    match content {
        ChatMessageContent::Text(text) => {
            if text.is_empty() {
                Vec::new()
            } else {
                vec![json!({ "text": text })]
            }
        }
        ChatMessageContent::Parts(parts) => parts.clone(),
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

fn encode_gemini_tool(tool: &ToolDefinition) -> Value {
    json!({
        "name": tool.name,
        "description": tool.description,
        "parameters": encode_tool_parameters(&tool.parameters),
    })
}

fn encode_generation_config(request: &ChatRequest) -> AiResult<Map<String, Value>> {
    let mut config = Map::new();
    insert_optional_f32(&mut config, "temperature", request.temperature)?;
    insert_optional_f32(&mut config, "topP", request.top_p)?;
    if let Some(max_output_tokens) = request.max_output_tokens {
        config.insert("maxOutputTokens".to_owned(), json!(max_output_tokens));
    }
    Ok(config)
}

fn decode_gemini_response_body(body: &Value) -> AiResult<ChatResponse> {
    let candidate = first_candidate(body)
        .ok_or_else(|| AiError::protocol("Gemini response has no candidates"))?;
    let mut text = String::new();
    let mut tool_calls = Vec::new();

    if let Some(parts) = candidate
        .get("content")
        .and_then(|content| content.get("parts"))
        .and_then(Value::as_array)
    {
        for part in parts {
            if let Some(value) = part.get("text").and_then(Value::as_str) {
                text.push_str(value);
            }
            if let Some(function_call) = part.get("functionCall") {
                tool_calls.push(decode_function_call(function_call)?);
            }
        }
    }

    Ok(ChatResponse {
        message: ChatMessage::assistant(text).with_tool_calls(tool_calls),
        finish_reason: candidate.get("finishReason").and_then(decode_finish_reason),
        usage: body.get("usageMetadata").map(decode_usage).transpose()?,
        raw_model: None,
        metadata: Metadata::new(),
    })
}

fn first_candidate(body: &Value) -> Option<&Value> {
    body.get("candidates")
        .and_then(Value::as_array)
        .and_then(|candidates| candidates.first())
}

fn decode_function_call(value: &Value) -> AiResult<ToolCall> {
    Ok(ToolCall {
        id: String::new(),
        name: value
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        arguments: value.get("args").cloned().unwrap_or_else(|| json!({})),
    })
}

fn decode_function_call_delta(value: &Value) -> AiResult<ChatStreamEvent> {
    Ok(ChatStreamEvent::ToolCallDelta {
        index: 0,
        id: None,
        name: value.get("name").and_then(Value::as_str).map(str::to_owned),
        arguments_delta: value.get("args").map(Value::to_string).unwrap_or_default(),
    })
}

fn decode_finish_reason(value: &Value) -> Option<FinishReason> {
    match value.as_str()? {
        "STOP" => Some(FinishReason::Stop),
        "MAX_TOKENS" => Some(FinishReason::Length),
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
            Some(FinishReason::ContentFilter)
        }
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" => Some(FinishReason::ToolCalls),
        _ => Some(FinishReason::Other),
    }
}

fn decode_usage(value: &Value) -> AiResult<TokenUsage> {
    Ok(TokenUsage {
        input_tokens: optional_u32(value, "promptTokenCount", "Gemini")?,
        output_tokens: optional_u32(value, "candidatesTokenCount", "Gemini")?,
        total_tokens: optional_u32(value, "totalTokenCount", "Gemini")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::common::test_support::{MockResponse, MockServer};
    use crate::{AiClient, CallOptions, ModelTarget};
    use tycoder_core::{ToolParameter, ToolParameterKind};

    #[test]
    fn encodes_gemini_request() {
        let request = ChatRequest::new(vec![
            ChatMessage::system("Be brief"),
            ChatMessage::user("hello"),
        ])
        .with_tools(vec![
            ToolDefinition::new("lookup", "Lookup").with_parameters(vec![
                ToolParameter::new("query", ToolParameterKind::String).required(),
            ]),
        ]);
        let codec = GeminiChatCodec;

        let wire = codec
            .encode_request("gemini-test", &request, &EncodeContext::default())
            .expect("wire");
        let body = wire.body.expect("body");

        assert_eq!(wire.path, "models/gemini-test:generateContent");
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be brief");
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][0]["parts"][0]["text"], "hello");
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            "lookup"
        );
    }

    #[test]
    fn encodes_gemini_tool_result_as_function_response() {
        let mut message = ChatMessage::tool("call_1", "lookup result");
        message.name = Some("lookup".to_owned());
        let request = ChatRequest::new(vec![message]);
        let codec = GeminiChatCodec;

        let wire = codec
            .encode_request("gemini-test", &request, &EncodeContext::default())
            .expect("wire");
        let body = wire.body.expect("body");

        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(
            body["contents"][0]["parts"][0]["functionResponse"]["name"],
            "lookup"
        );
        assert_eq!(
            body["contents"][0]["parts"][0]["functionResponse"]["response"]["content"],
            "lookup result"
        );
    }

    #[test]
    fn decodes_gemini_response() {
        let codec = GeminiChatCodec;
        let response = WireResponse {
            status: 200,
            headers: HeaderMap::new(),
            body: json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "hi"},
                            {"functionCall": {"name": "lookup", "args": {"query": "rust"}}}
                        ]
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 2,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 5
                }
            }),
        };

        let decoded = codec
            .decode_response(response, &DecodeContext::default())
            .expect("decoded");

        assert_eq!(decoded.message.tool_calls[0].name, "lookup");
        assert_eq!(decoded.message.tool_calls[0].arguments["query"], "rust");
        assert_eq!(decoded.finish_reason, Some(FinishReason::Stop));
        assert_eq!(decoded.usage.expect("usage").total_tokens, Some(5));
    }

    #[test]
    fn decodes_gemini_stream_delta() {
        let codec = GeminiChatCodec;
        let event = codec
            .decode_stream_event(
                SseEvent {
                    event: None,
                    data: json!({
                        "candidates": [{
                            "content": {"parts": [{"text": "hi"}]}
                        }]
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
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"pong"}]},"finishReason":"STOP"}]}"#,
        )]) else {
            return;
        };
        let provider = GeminiProvider::new(ProviderConfig::new(server.url(), AuthMaterial::None))
            .expect("provider");
        let client = AiClient::<ChatModel>::builder().register(provider).build();

        let response = client
            .complete(
                ModelTarget::new(ProviderKind::Gemini, "gemini-test"),
                ChatRequest::user("ping"),
                CallOptions::default(),
            )
            .await
            .expect("response");

        assert_eq!(content_as_text(&response.message.content), "pong");
        assert_eq!(server.request_count(), 1);
    }
}
