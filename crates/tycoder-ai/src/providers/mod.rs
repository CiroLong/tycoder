use crate::error::AiError;
use crate::types::{ChatRequest, ChatResponse};

pub trait Adapter: Send + Sync {
    fn to_request(&self, client: &reqwest::Client, req: &ChatRequest) -> reqwest::RequestBuilder;

    fn to_stream_request(
        &self,
        client: &reqwest::Client,
        req: &ChatRequest,
    ) -> reqwest::RequestBuilder {
        self.to_request(client, req)
    }

    fn parse_response(&self, raw: serde_json::Value) -> Result<ChatResponse, AiError>;

    fn parse_stream_chunk(&self, data: &str) -> Result<Option<String>, AiError>;
}

pub mod anthropic;
pub mod gemini;
pub mod openai;
