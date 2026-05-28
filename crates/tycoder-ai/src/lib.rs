//! tycoder-ai：LLM 提供商抽象层。
//!
//! 支持 OpenAI 兼容、Anthropic、Google Gemini 的 API 客户端。
//! 提供 SSE 流式响应、指数退避重试、多字节安全 UTF-8 解码，
//! 以及可替换的内容累积器 trait（[`ChatAccumulator`]）。

mod error;
mod http;
mod providers;
mod retry;
mod serialization;
mod sse_decoder;

use std::sync::Arc;

use providers::openai::StandardProvider;
use tycoder_core::{
    config::OpenAiApiMode,
    llm::{LlmClientConfig, LlmProvider},
};

/// 根据 `provider_kind`、`base_url` 和 `model_id` 创建 LLM provider。
///
/// 未知 `provider_kind` 默认走 OpenAI 兼容路径。
pub fn create_provider(
    provider_kind: &str,
    config: LlmClientConfig,
    api_mode: OpenAiApiMode,
    model_id: String,
    max_tokens: Option<u32>,
    context_limit: Option<usize>,
) -> Arc<dyn LlmProvider> {
    match provider_kind {
        _ => Arc::new(StandardProvider::new(
            config,
            api_mode,
            model_id,
            max_tokens,
            context_limit,
        )),
    }
}
