//! 配置系统
//! 这里定义了core读取 config 的模式
//!
//!

use serde::{Deserialize, Serialize};

/// OpenAI API 的调用模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiMode {
    /// 使用 Chat Completions API。
    ChatCompletions,
    /// 使用 Responses API。
    Responses,
}
