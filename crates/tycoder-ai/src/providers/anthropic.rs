use crate::error::AiError;
use crate::providers::Adapter;
use crate::types::{ChatMessage, ChatRequest, ChatResponse, TokenUsage};
use serde_json::Value;

pub struct AnthropicAdapter {
    api_key: String,
    base_url: String,
}

impl AnthropicAdapter {
    pub fn new(base_url: String, api_key: String) -> Self {
        Self { api_key, base_url }
    }
}

impl Adapter for AnthropicAdapter {
    fn to_request(&self, client: &reqwest::Client, req: &ChatRequest) -> reqwest::RequestBuilder {
        let url = format!("{}/messages", self.base_url.trim_end_matches('/'));

        let system = req
            .messages
            .iter()
            .find(|m| m.role == "system")
            .map(|m| m.content.clone());

        let messages: Vec<&ChatMessage> =
            req.messages.iter().filter(|m| m.role != "system").collect();

        let max_tokens = req.max_tokens.unwrap_or(1024);

        let mut body = serde_json::json!({
            "model": req.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": false,
        });

        if let Some(s) = system {
            body["system"] = Value::String(s);
        }
        if let Some(t) = req.temperature {
            body["temperature"] = Value::from(t);
        }

        client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
    }

    fn to_stream_request(
        &self,
        client: &reqwest::Client,
        req: &ChatRequest,
    ) -> reqwest::RequestBuilder {
        let url = format!("{}/messages", self.base_url.trim_end_matches('/'));

        let system = req
            .messages
            .iter()
            .find(|m| m.role == "system")
            .map(|m| m.content.clone());

        let messages: Vec<&ChatMessage> =
            req.messages.iter().filter(|m| m.role != "system").collect();

        let max_tokens = req.max_tokens.unwrap_or(1024);

        let mut body = serde_json::json!({
            "model": req.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": true,
        });

        if let Some(s) = system {
            body["system"] = Value::String(s);
        }
        if let Some(t) = req.temperature {
            body["temperature"] = Value::from(t);
        }

        client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
    }

    fn parse_response(&self, raw: Value) -> Result<ChatResponse, AiError> {
        let content = raw["content"]
            .as_array()
            .and_then(|blocks| {
                blocks
                    .iter()
                    .find(|b| b["type"].as_str() == Some("text"))
                    .and_then(|b| b["text"].as_str())
            })
            .unwrap_or("")
            .to_string();

        let usage = match (
            raw["usage"]["input_tokens"].as_u64(),
            raw["usage"]["output_tokens"].as_u64(),
        ) {
            (Some(input), Some(output)) => Some(TokenUsage {
                input_tokens: input as u32,
                output_tokens: output as u32,
            }),
            _ => None,
        };

        Ok(ChatResponse { content, usage })
    }

    fn parse_stream_chunk(&self, data: &str) -> Result<Option<String>, AiError> {
        let value: Value = serde_json::from_str(data)?;

        let ev_type = value["type"].as_str().unwrap_or("");

        // content_block_delta with text_delta is the only event that carries content
        if ev_type == "content_block_delta" && value["delta"]["type"].as_str() == Some("text_delta")
        {
            let text = value["delta"]["text"].as_str().unwrap_or("");
            return Ok(Some(text.to_string()));
        }

        Ok(None)
    }
}
