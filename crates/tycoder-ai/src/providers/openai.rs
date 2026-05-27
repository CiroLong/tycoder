use crate::error::AiError;
use crate::providers::Adapter;
use crate::types::{ChatRequest, ChatResponse, TokenUsage};
use serde_json::Value;

pub struct OpenAiAdapter {
    api_key: String,
    base_url: String,
}

impl OpenAiAdapter {
    pub fn new(base_url: String, api_key: String) -> Self {
        Self { api_key, base_url }
    }
}

impl Adapter for OpenAiAdapter {
    fn to_request(&self, client: &reqwest::Client, req: &ChatRequest) -> reqwest::RequestBuilder {
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let mut body = serde_json::json!({
            "model": req.model,
            "messages": req.messages,
            "stream": false,
        });

        if let Some(t) = req.temperature {
            body["temperature"] = Value::from(t);
        }
        if let Some(n) = req.max_tokens {
            body["max_tokens"] = Value::from(n);
        }

        client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .json(&body)
    }

    fn to_stream_request(
        &self,
        client: &reqwest::Client,
        req: &ChatRequest,
    ) -> reqwest::RequestBuilder {
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let mut body = serde_json::json!({
            "model": req.model,
            "messages": req.messages,
            "stream": true,
        });

        if let Some(t) = req.temperature {
            body["temperature"] = Value::from(t);
        }
        if let Some(n) = req.max_tokens {
            body["max_tokens"] = Value::from(n);
        }

        client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .json(&body)
    }

    fn parse_response(&self, raw: Value) -> Result<ChatResponse, AiError> {
        let content = raw["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();

        let usage = match (
            raw["usage"]["prompt_tokens"].as_u64(),
            raw["usage"]["completion_tokens"].as_u64(),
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
        if data == "[DONE]" {
            return Ok(None);
        }

        let value: Value = serde_json::from_str(data)?;
        let delta = value["choices"][0]["delta"]["content"].as_str();
        match delta {
            Some(text) => Ok(Some(text.to_string())),
            None => Ok(None),
        }
    }
}
