//! tycoder-ai：LLM 提供商抽象层。
//!
//! 支持 OpenAI 兼容、Anthropic、Google Gemini 的 API 客户端。
//! 提供 SSE 流式响应、指数退避重试、多字节安全 UTF-8 解码，
//! 以及可替换的内容累积器 trait（[`ChatAccumulator`]）。

mod error;
mod http;
mod retry;
mod serialization;
mod sse_decoder;

pub mod providers;

use std::sync::Arc;

use providers::anthropic::AnthropicProvider;
use providers::gemini::GeminiProvider;
use providers::openai::{OpenAiApiMode, StandardProvider};
use tycoder_core::llm::{LlmClientConfig, LlmProvider};

/// 根据 `provider_kind` 创建 LLM provider。
///
/// `api_mode` 从 `config.extras.api_mode` 解析，缺省为 `ChatCompletions`。
/// 未知 `provider_kind` 默认走 OpenAI 兼容路径。
pub fn create_provider(
    provider_kind: &str,
    config: LlmClientConfig,
) -> Arc<dyn LlmProvider> {
    match provider_kind {
        "anthropic" => Arc::new(AnthropicProvider::new(config)),
        "gemini" => Arc::new(GeminiProvider::new(config)),
        _ => {
            let api_mode = config
                .extras
                .get("api_mode")
                .and_then(|v| serde_json::from_value::<OpenAiApiMode>(v.clone()).ok())
                .unwrap_or(OpenAiApiMode::ChatCompletions);
            Arc::new(StandardProvider::new(config, api_mode))
        }
    }
}
