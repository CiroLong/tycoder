use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::llm::{ChatStreamEvent, FinishReason, TokenUsage};
use crate::tool::ToolCall;

/// Accumulates normalized chat stream events into final text and tool calls.
#[derive(Clone, Debug, Default)]
pub struct ChatStreamAccumulator {
    text: String,
    tool_calls: BTreeMap<usize, PartialToolCall>,
    usage: Option<TokenUsage>,
    finish_reason: Option<FinishReason>,
}

impl ChatStreamAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Applies one stream event to the accumulator.
    pub fn push(&mut self, event: ChatStreamEvent) {
        match event {
            ChatStreamEvent::MessageStart { .. } => {}
            ChatStreamEvent::ContentDelta { text } => self.text.push_str(&text),
            ChatStreamEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                let tool_call = self.tool_calls.entry(index).or_default();
                if let Some(id) = id {
                    tool_call.id = Some(id);
                }
                if let Some(name) = name {
                    tool_call.name = Some(name);
                }
                tool_call.arguments.push_str(&arguments_delta);
            }
            ChatStreamEvent::Usage(usage) => self.usage = Some(usage),
            ChatStreamEvent::MessageStop { finish_reason } => {
                self.finish_reason = finish_reason;
            }
        }
    }

    /// Returns the accumulated snapshot without consuming the accumulator.
    pub fn snapshot(&self) -> AccumulatedChatStream {
        AccumulatedChatStream {
            text: self.text.clone(),
            tool_calls: self
                .tool_calls
                .values()
                .map(PartialToolCall::to_tool_call)
                .collect(),
            usage: self.usage,
            finish_reason: self.finish_reason,
        }
    }

    /// Consumes the accumulator and returns the final snapshot.
    pub fn finish(self) -> AccumulatedChatStream {
        self.snapshot()
    }
}

/// Final accumulated chat stream state.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AccumulatedChatStream {
    /// Concatenated assistant text.
    pub text: String,
    /// Tool calls assembled from stream deltas.
    pub tool_calls: Vec<ToolCall>,
    /// Latest usage event, if any.
    pub usage: Option<TokenUsage>,
    /// Final finish reason, if any.
    pub finish_reason: Option<FinishReason>,
}

#[derive(Clone, Debug, Default)]
struct PartialToolCall {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl PartialToolCall {
    fn to_tool_call(&self) -> ToolCall {
        ToolCall {
            id: self.id.clone().unwrap_or_default(),
            name: self.name.clone().unwrap_or_default(),
            arguments: parse_arguments(&self.arguments),
        }
    }
}

fn parse_arguments(arguments: &str) -> Value {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        Value::Object(Default::default())
    } else {
        serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(arguments.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_text_and_tool_calls() {
        let mut accumulator = ChatStreamAccumulator::new();
        accumulator.push(ChatStreamEvent::ContentDelta {
            text: "hel".to_owned(),
        });
        accumulator.push(ChatStreamEvent::ContentDelta {
            text: "lo".to_owned(),
        });
        accumulator.push(ChatStreamEvent::ToolCallDelta {
            index: 0,
            id: Some("call_1".to_owned()),
            name: Some("lookup".to_owned()),
            arguments_delta: "{\"query\"".to_owned(),
        });
        accumulator.push(ChatStreamEvent::ToolCallDelta {
            index: 0,
            id: None,
            name: None,
            arguments_delta: ":\"rust\"}".to_owned(),
        });

        let accumulated = accumulator.finish();

        assert_eq!(accumulated.text, "hello");
        assert_eq!(accumulated.tool_calls[0].id, "call_1");
        assert_eq!(accumulated.tool_calls[0].name, "lookup");
        assert_eq!(accumulated.tool_calls[0].arguments["query"], "rust");
    }
}
