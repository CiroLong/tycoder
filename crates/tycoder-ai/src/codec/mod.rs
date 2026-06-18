use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tycoder_core::LlmModel;

use crate::error::AiResult;
use crate::provider::{HeaderMap, ModelTarget};
use crate::sse::SseEvent;

/// HTTP method used by provider wire requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WireMethod {
    Get,
    Post,
    Put,
    Patch,
    Delete,
}

/// Provider-facing request after a codec has encoded the high-level model input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireRequest {
    /// HTTP method.
    pub method: WireMethod,
    /// Path relative to the provider base URL.
    pub path: String,
    /// Query pairs appended to the request URL.
    pub query: Vec<(String, String)>,
    /// Headers specific to this request.
    pub headers: HeaderMap,
    /// JSON body for providers using JSON APIs.
    pub body: Option<Value>,
    /// Whether the request expects a streaming response.
    pub stream: bool,
}

impl WireRequest {
    /// Creates a POST JSON wire request with `content-type: application/json`.
    pub fn post_json(path: impl Into<String>, body: Value) -> Self {
        let mut headers = HeaderMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());

        Self {
            method: WireMethod::Post,
            path: path.into(),
            query: Vec::new(),
            headers,
            body: Some(body),
            stream: false,
        }
    }

    /// Marks whether this request expects a streaming response.
    pub fn streaming(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }
}

/// Provider-facing response before a codec decodes it into the high-level model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response headers normalized to strings.
    pub headers: HeaderMap,
    /// JSON body decoded by the transport.
    pub body: Value,
}

/// Context available while encoding a high-level model request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodeContext {
    /// Target selected by the caller, if available to this encode path.
    pub target: Option<ModelTarget>,
    /// Extra codec metadata.
    pub metadata: BTreeMap<String, String>,
}

/// Context available while decoding provider responses and stream events.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeContext {
    /// Target selected by the caller, if available to this decode path.
    pub target: Option<ModelTarget>,
    /// Extra codec metadata.
    pub metadata: BTreeMap<String, String>,
}

/// Result of decoding one SSE event into a model stream event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamDecode<E> {
    /// Emit this event to the caller.
    Event(E),
    /// Consume the provider event without emitting anything.
    Ignore,
    /// End the stream successfully.
    Done,
}

/// Converts between high-level model types and provider wire protocol values.
pub trait ProviderCodec<M: LlmModel>: Send + Sync {
    /// Encodes a model request into a provider-specific wire request.
    fn encode_request(
        &self,
        model: &str,
        request: &M::Request,
        ctx: &EncodeContext,
    ) -> AiResult<WireRequest>;

    /// Decodes a non-streaming provider response.
    fn decode_response(&self, response: WireResponse, ctx: &DecodeContext)
    -> AiResult<M::Response>;

    /// Decodes one parsed SSE event from a streaming response.
    fn decode_stream_event(
        &self,
        event: SseEvent,
        ctx: &DecodeContext,
    ) -> AiResult<StreamDecode<M::StreamEvent>>;
}
