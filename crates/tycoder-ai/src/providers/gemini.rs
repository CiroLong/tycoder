use crate::error::AiError;
use crate::providers::Adapter;
use crate::types::{ChatRequest, ChatResponse, TokenUsage};
use serde_json::Value;

pub struct GeminiAdapter {
    api_key: String,
    base_url: String,
}

impl GeminiAdapter {
    pub fn new(base_url: String, api_key: String) -> Self {
        Self { api_key, base_url }
    }
}

impl Adapter for GeminiAdapter {
    fn to_request(&self, client: &reqwest::Client, req: &ChatRequest) -> reqwest::RequestBuilder {
        let base = self.base_url.trim_end_matches('/');
        let url = format!(
            "{}/models/{}:generateContent?key={}",
            base, req.model, self.api_key
        );

        let contents: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let role = if m.role == "system" { "user" } else { &m.role };
                let text = if m.role == "system" {
                    format!("[System] {}", m.content)
                } else {
                    m.content.clone()
                };
                serde_json::json!({
                    "role": role,
                    "parts": [{"text": text}]
                })
            })
            .collect();

        let mut body = serde_json::json!({
            "contents": contents,
        });

        if req.temperature.is_some() || req.max_tokens.is_some() {
            let mut config = serde_json::json!({});
            if let Some(t) = req.temperature {
                config["temperature"] = Value::from(t);
            }
            if let Some(n) = req.max_tokens {
                config["maxOutputTokens"] = Value::from(n);
            }
            body["generationConfig"] = config;
        }

        client.post(&url).json(&body)
    }

    fn to_stream_request(
        &self,
        client: &reqwest::Client,
        req: &ChatRequest,
    ) -> reqwest::RequestBuilder {
        let base = self.base_url.trim_end_matches('/');
        let url = format!(
            "{}/models/{}:streamGenerateContent?key={}&alt=sse",
            base, req.model, self.api_key
        );

        let contents: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let role = if m.role == "system" { "user" } else { &m.role };
                let text = if m.role == "system" {
                    format!("[System] {}", m.content)
                } else {
                    m.content.clone()
                };
                serde_json::json!({
                    "role": role,
                    "parts": [{"text": text}]
                })
            })
            .collect();

        let mut body = serde_json::json!({
            "contents": contents,
        });

        if req.temperature.is_some() || req.max_tokens.is_some() {
            let mut config = serde_json::json!({});
            if let Some(t) = req.temperature {
                config["temperature"] = Value::from(t);
            }
            if let Some(n) = req.max_tokens {
                config["maxOutputTokens"] = Value::from(n);
            }
            body["generationConfig"] = config;
        }

        client.post(&url).json(&body)
    }

    fn parse_response(&self, raw: Value) -> Result<ChatResponse, AiError> {
        let content = raw["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string();

        let usage = match (
            raw["usageMetadata"]["promptTokenCount"].as_u64(),
            raw["usageMetadata"]["candidatesTokenCount"].as_u64(),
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

        let finish_reason = value["candidates"][0]["finishReason"].as_str();
        if finish_reason.is_some() {
            return Ok(None);
        }

        let text = value["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .unwrap_or("");
        if text.is_empty() {
            Ok(None)
        } else {
            Ok(Some(text.to_string()))
        }
    }
}
