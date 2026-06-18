use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::tool::{ToolCall, ToolDefinition};

/// Extension metadata carried by core model values.
///
/// This is intentionally JSON-shaped so provider codecs can preserve provider
/// specific details without forcing them into the stable core schema too early.
pub type Metadata = BTreeMap<String, JsonValue>;

/// JSON value used by tool arguments, multimodal parts, and provider metadata.
pub type JsonValue = serde_json::Value;

/// Identifies a model independently from any provider-specific request format.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Logical provider name, such as `openai`, `anthropic`, or a custom label.
    pub provider: String,
    /// Provider model identifier.
    pub name: String,
    /// Optional model family or protocol family hint.
    pub family: Option<String>,
}

impl ModelSpec {
    /// Creates a model spec with no family hint.
    pub fn new(provider: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            name: name.into(),
            family: None,
        }
    }

    /// Adds a family hint while preserving builder-style chaining.
    pub fn with_family(mut self, family: impl Into<String>) -> Self {
        self.family = Some(family.into());
        self
    }
}

/// Normalized message role used by the higher-level chat model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl fmt::Display for MessageRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let role = match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        };
        f.write_str(role)
    }
}

/// Message content in either simple text form or provider/model-specific parts.
///
/// `Parts` is intentionally left as JSON values so multimodal and provider
/// native content can be represented before a richer typed model is needed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatMessageContent {
    Text(String),
    Parts(Vec<JsonValue>),
}

impl From<&str> for ChatMessageContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_owned())
    }
}

impl From<String> for ChatMessageContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

/// A single message in a chat request or response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Conversation role for this message.
    pub role: MessageRole,
    /// Text or structured content for the role.
    pub content: ChatMessageContent,
    /// Optional participant name for providers that support named messages.
    pub name: Option<String>,
    /// Tool call id when this message is a tool result.
    pub tool_call_id: Option<String>,
    /// Tool calls requested by an assistant message.
    pub tool_calls: Vec<ToolCall>,
    /// Extra information retained for higher layers or provider codecs.
    pub metadata: Metadata,
}

impl ChatMessage {
    /// Creates a message with the supplied role and content.
    pub fn new(role: MessageRole, content: impl Into<ChatMessageContent>) -> Self {
        Self {
            role,
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
            metadata: Metadata::new(),
        }
    }

    /// Creates a system message.
    pub fn system(content: impl Into<ChatMessageContent>) -> Self {
        Self::new(MessageRole::System, content)
    }

    /// Creates a user message.
    pub fn user(content: impl Into<ChatMessageContent>) -> Self {
        Self::new(MessageRole::User, content)
    }

    /// Creates an assistant message.
    pub fn assistant(content: impl Into<ChatMessageContent>) -> Self {
        Self::new(MessageRole::Assistant, content)
    }

    /// Creates a tool result message bound to a provider/tool call id.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<ChatMessageContent>) -> Self {
        let mut message = Self::new(MessageRole::Tool, content);
        message.tool_call_id = Some(tool_call_id.into());
        message
    }

    /// Creates a tool result message and records whether the tool failed.
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        content: impl Into<ChatMessageContent>,
        is_error: bool,
    ) -> Self {
        let mut message = Self::tool(tool_call_id, content);
        message
            .metadata
            .insert("is_error".to_owned(), JsonValue::Bool(is_error));
        message
    }

    /// Attaches assistant tool calls to this message.
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }
}

/// Provider-independent chat completion request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Ordered conversation messages.
    pub messages: Vec<ChatMessage>,
    /// Tools made available to the model for this request.
    pub tools: Vec<ToolDefinition>,
    /// Sampling temperature; provider codecs decide how to clamp or omit it.
    pub temperature: Option<f32>,
    /// Nucleus sampling value.
    pub top_p: Option<f32>,
    /// Optional cap for generated output tokens.
    pub max_output_tokens: Option<u32>,
    /// Whether the caller prefers streaming output.
    pub stream: bool,
    /// Request-level extension metadata.
    pub metadata: Metadata,
}

impl ChatRequest {
    /// Creates a chat request from prebuilt messages.
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            tools: Vec::new(),
            temperature: None,
            top_p: None,
            max_output_tokens: None,
            stream: false,
            metadata: Metadata::new(),
        }
    }

    /// Creates a one-message user request.
    pub fn user(content: impl Into<ChatMessageContent>) -> Self {
        Self::new(vec![ChatMessage::user(content)])
    }

    /// Replaces the available tools for this request.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Marks whether this request should be sent as a streaming request.
    pub fn streaming(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }
}

/// Normalized reason a model stopped producing output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Canceled,
    Error,
    Other,
}

/// Token accounting returned by providers when available.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Tokens consumed by input messages and tool definitions.
    pub input_tokens: Option<u32>,
    /// Tokens produced by the model.
    pub output_tokens: Option<u32>,
    /// Provider-reported total tokens.
    pub total_tokens: Option<u32>,
}

/// Provider-independent non-streaming chat response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatResponse {
    /// Assistant message returned by the model.
    pub message: ChatMessage,
    /// Stop reason when reported by the provider.
    pub finish_reason: Option<FinishReason>,
    /// Token usage when reported by the provider.
    pub usage: Option<TokenUsage>,
    /// Raw provider model id, useful when routing aliases or deployments.
    pub raw_model: Option<String>,
    /// Response-level extension metadata.
    pub metadata: Metadata,
}

impl ChatResponse {
    /// Creates a simple assistant text response.
    pub fn assistant_text(content: impl Into<String>) -> Self {
        Self {
            message: ChatMessage::assistant(content.into()),
            finish_reason: None,
            usage: None,
            raw_model: None,
            metadata: Metadata::new(),
        }
    }
}

/// Incremental stream event emitted by the normalized chat model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatStreamEvent {
    MessageStart {
        role: MessageRole,
    },
    ContentDelta {
        text: String,
    },
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: String,
    },
    Usage(TokenUsage),
    MessageStop {
        finish_reason: Option<FinishReason>,
    },
}

/// Associates a high-level model with request, response, and stream event types.
///
/// `tycoder-ai` depends on this trait instead of concrete chat structs, which
/// keeps provider/protocol logic separate from the domain model owned by
/// `tycoder-core` or a future higher-level crate.
pub trait LlmModel: Send + Sync + 'static {
    /// Input type accepted by the model.
    type Request: Send + Sync + 'static;
    /// Non-streaming output type returned by the model.
    type Response: Send + Sync + 'static;
    /// Streaming event type yielded by the model.
    type StreamEvent: Send + Sync + 'static;
}

/// Default chat model binding for the core chat types.
#[derive(Clone, Debug)]
pub struct ChatModel;

impl LlmModel for ChatModel {
    type Request = ChatRequest;
    type Response = ChatResponse;
    type StreamEvent = ChatStreamEvent;
}
