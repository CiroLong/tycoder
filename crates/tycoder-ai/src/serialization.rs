//! Provider-agnostic 序列化辅助。
//!
//! 本模块只保留跨 provider 共享的工具函数和 trait：
//! - [`ContentMapper`]：将 [`LlmMessage`] / [`LlmContent`] 映射为 provider 特有的 JSON 结构
//! - `system_text()`：提取系统消息文本
//! - `stable_hash_hex()`：FNV-1a 哈希，用于 prompt cache key

use tycoder_core::llm::{LlmContent, LlmMessage, LlmRole};

// ─── 系统消息提取 ───────────────────────────────────────────────────────

pub(crate) fn system_text(messages: &[LlmMessage]) -> String {
    messages
        .iter()
        .filter(|m| matches!(m.role, LlmRole::System))
        .flat_map(|m| m.content.iter())
        .filter_map(|c| match c {
            LlmContent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

// ─── FNV-1a 哈希 ────────────────────────────────────────────────────────

pub(crate) fn stable_hash_hex(parts: &[&str]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for part in parts {
        for byte in part.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

// ─── Provider-agnostic content mapping ──────────────────────────────────

/// 将 `LlmContent` 枚举映射为 provider 特有的 JSON 结构。
///
/// Anthropic 和 Gemini 的消息转换都遵循"遍历 content 数组 → 按 variant 分发 → 收集 parts"模式，
/// 只是字段名和输出结构不同。此 trait 将公共遍历逻辑与 provider 特有的字段映射解耦。
pub trait ContentMapper {
    fn text(text: &str) -> serde_json::Value;
    fn image(base64: &str, media_type: &str) -> serde_json::Value;
    fn tool_call(call_id: &str, name: &str, arguments: &serde_json::Value) -> serde_json::Value;
    /// 返回 `None` 表示此 provider 不在用户消息内联 ToolResult。
    fn tool_result(id: &str, content: &str, is_error: bool) -> Option<serde_json::Value>;
    fn empty() -> serde_json::Value;
    fn wrap_user(parts: Vec<serde_json::Value>) -> serde_json::Value;
    fn wrap_assistant(parts: Vec<serde_json::Value>) -> serde_json::Value;

    fn map_user(msg: &LlmMessage) -> serde_json::Value {
        let mut parts: Vec<serde_json::Value> = msg
            .content
            .iter()
            .filter_map(|c| match c {
                LlmContent::Text { text } => Some(Self::text(text)),
                LlmContent::Image { base64, media_type } => Some(Self::image(base64, media_type)),
                LlmContent::ToolResult {
                    tool_call_id,
                    content,
                    is_error,
                } => Self::tool_result(tool_call_id, content, *is_error),
                _ => None,
            })
            .collect();
        if parts.is_empty() {
            parts.push(Self::empty());
        }
        Self::wrap_user(parts)
    }

    fn map_assistant(msg: &LlmMessage) -> serde_json::Value {
        let mut parts: Vec<serde_json::Value> = msg
            .content
            .iter()
            .filter_map(|c| match c {
                LlmContent::Text { text } => Some(Self::text(text)),
                LlmContent::ToolCall {
                    call_id,
                    name,
                    arguments,
                } => Some(Self::tool_call(call_id, name, arguments)),
                _ => None,
            })
            .collect();
        if parts.is_empty() {
            parts.push(Self::empty());
        }
        Self::wrap_assistant(parts)
    }
}
