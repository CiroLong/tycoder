mod error;
mod providers;
mod types;

use std::sync::Arc;

pub use error::AiError;
pub use types::{ChatMessage, ChatRequest, ChatResponse, Protocol, TokenUsage};

use futures_util::StreamExt;
use providers::Adapter;
use providers::anthropic::AnthropicAdapter;
use providers::gemini::GeminiAdapter;
use providers::openai::OpenAiAdapter;
use serde_json::Value;

use tycoder_core::llm::{LlmClientConfig, LlmProvider};

pub struct AiClient {
    adapter: Box<dyn Adapter>,
    http: reqwest::Client,
}

impl AiClient {
    pub fn new(
        protocol: Protocol,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        let base_url = base_url.into();
        let api_key = api_key.into();
        let adapter: Box<dyn Adapter> = match protocol {
            Protocol::OpenAI => Box::new(OpenAiAdapter::new(base_url, api_key)),
            Protocol::Anthropic => Box::new(AnthropicAdapter::new(base_url, api_key)),
            Protocol::Gemini => Box::new(GeminiAdapter::new(base_url, api_key)),
        };
        Self {
            adapter,
            http: reqwest::Client::new(),
        }
    }

    pub fn openai(api_key: impl Into<String>) -> Self {
        Self::new(
            Protocol::OpenAI,
            "https://api.openai.com/v1",
            api_key.into(),
        )
    }

    pub fn anthropic(api_key: impl Into<String>) -> Self {
        Self::new(
            Protocol::Anthropic,
            "https://api.anthropic.com/v1",
            api_key.into(),
        )
    }

    pub fn gemini(api_key: impl Into<String>) -> Self {
        Self::new(
            Protocol::Gemini,
            "https://generativelanguage.googleapis.com/v1beta",
            api_key.into(),
        )
    }

    pub fn deepseek(api_key: impl Into<String>) -> Self {
        Self::new(
            Protocol::OpenAI,
            "https://api.deepseek.com/v1",
            api_key.into(),
        )
    }

    pub fn ollama(base_url: impl Into<String>) -> Self {
        Self::new(Protocol::OpenAI, base_url.into(), String::new())
    }

    pub async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, AiError> {
        let response = self.adapter.to_request(&self.http, &req).send().await?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body: Value = response.json().await.unwrap_or_default();
            let message = body["error"]["message"]
                .as_str()
                .unwrap_or("unknown error")
                .to_string();
            return Err(AiError::Api { status, message });
        }

        let json: Value = response.json().await?;
        self.adapter.parse_response(json)
    }

    pub async fn chat_stream(
        &self,
        req: ChatRequest,
    ) -> Result<impl futures_util::Stream<Item = Result<String, AiError>> + '_, AiError> {
        let response = self
            .adapter
            .to_stream_request(&self.http, &req)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body: Value = response.json().await.unwrap_or_default();
            let message = body["error"]["message"]
                .as_str()
                .unwrap_or("unknown error")
                .to_string();
            return Err(AiError::Api { status, message });
        }

        use eventsource_stream::Eventsource;
        let stream = response.bytes_stream().eventsource().filter_map(|ev| {
            let result = match ev {
                Ok(e) => match self.adapter.parse_stream_chunk(&e.data) {
                    Ok(Some(text)) => Some(Ok(text)),
                    Ok(None) => None,
                    Err(e) => Some(Err(e)),
                },
                Err(e) => Some(Err(AiError::Stream(e.to_string()))),
            };
            futures_util::future::ready(result)
        });

        Ok(stream)
    }
}
