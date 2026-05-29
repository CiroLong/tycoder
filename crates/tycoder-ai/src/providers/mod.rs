use tokio::sync::mpsc;

use crate::sse_decoder::SseEvent;
use tycoder_core::llm::LlmEvent;

pub mod anthropic;
pub mod gemini;
pub mod openai;

/// Provider 特定的 SSE 内容解析器（Layer 2）。
///
/// 每个 provider 实现此 trait，将 [`SseEvent`] 转换为 [`LlmEvent`]
/// 并发送到通道。
pub trait StreamEventParser: Send + 'static {
    /// 处理一条完整的 SSE 事件。
    fn ingest_event(&mut self, event: SseEvent, tx: &mpsc::UnboundedSender<LlmEvent>);

    /// 流结束时调用，应发送 `LlmEvent::Done`（如果尚未发送）。
    fn stream_ended(&mut self, tx: &mpsc::UnboundedSender<LlmEvent>);
}
