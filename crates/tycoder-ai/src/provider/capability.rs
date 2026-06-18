use serde::{Deserialize, Serialize};

/// How a provider accepts system/developer instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemMessageMode {
    NativeRole,
    TopLevelField,
    FirstUserPrefix,
    Unsupported,
}

/// How usage information appears in a streaming response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageStreamMode {
    None,
    FinalEvent,
    Incremental,
}

/// Capability flags exposed by a provider adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCapabilities {
    /// Supports chat/message requests.
    pub chat: bool,
    /// Supports streaming responses.
    pub streaming: bool,
    /// Supports tool/function calling.
    pub tools: bool,
    /// Supports multiple tool calls in one assistant turn.
    pub parallel_tool_calls: bool,
    /// Supports structured output or JSON schema output modes.
    pub structured_output: bool,
    /// System message handling strategy.
    pub system_message: SystemMessageMode,
    /// Supports provider-native reasoning effort controls.
    pub reasoning_effort: bool,
    /// Supports non-text input parts.
    pub multimodal_input: bool,
    /// Usage reporting behavior during streams.
    pub usage_in_stream: UsageStreamMode,
    /// Uses meaningful native SSE event names.
    pub native_sse_event_names: bool,
}

impl Default for ProviderCapabilities {
    fn default() -> Self {
        Self {
            chat: true,
            streaming: false,
            tools: false,
            parallel_tool_calls: false,
            structured_output: false,
            system_message: SystemMessageMode::NativeRole,
            reasoning_effort: false,
            multimodal_input: false,
            usage_in_stream: UsageStreamMode::None,
            native_sse_event_names: false,
        }
    }
}
