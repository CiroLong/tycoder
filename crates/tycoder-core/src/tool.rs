use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::llm::{JsonValue, Metadata};

/// JSON-schema-like primitive kind for a tool parameter.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolParameterKind {
    String,
    Number,
    Integer,
    Boolean,
    Array,
    Object,
}

/// Describes a single tool input parameter.
///
/// This model is intentionally close to JSON Schema while staying small enough
/// for first-phase provider codecs to translate into OpenAI, Anthropic, or
/// other provider-native formats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolParameter {
    /// Parameter name.
    pub name: String,
    /// Primitive or container kind.
    pub kind: ToolParameterKind,
    /// Human-readable description shown to the model.
    pub description: Option<String>,
    /// Whether callers should include this field in the required list.
    pub required: bool,
    /// Nested object properties when `kind` is `Object`.
    pub properties: BTreeMap<String, ToolParameter>,
    /// Array item schema when `kind` is `Array`.
    pub items: Option<Box<ToolParameter>>,
    /// Allowed string enum values.
    pub enum_values: Vec<String>,
}

impl ToolParameter {
    /// Creates an optional parameter with no nested schema.
    pub fn new(name: impl Into<String>, kind: ToolParameterKind) -> Self {
        Self {
            name: name.into(),
            kind,
            description: None,
            required: false,
            properties: BTreeMap::new(),
            items: None,
            enum_values: Vec::new(),
        }
    }

    /// Marks this parameter as required.
    pub fn required(mut self) -> Self {
        self.required = true;
        self
    }

    /// Adds a model-facing description.
    pub fn describe(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// Tool/function definition made available to an LLM request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Stable tool name used by model tool calls.
    pub name: String,
    /// Human-readable description of what the tool does.
    pub description: String,
    /// Input parameters accepted by the tool.
    pub parameters: Vec<ToolParameter>,
    /// Extra metadata for higher-level tool registries or provider codecs.
    pub metadata: Metadata,
}

impl ToolDefinition {
    /// Creates a tool definition with no parameters.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters: Vec::new(),
            metadata: Metadata::new(),
        }
    }

    /// Replaces this tool's input parameters.
    pub fn with_parameters(mut self, parameters: Vec<ToolParameter>) -> Self {
        self.parameters = parameters;
        self
    }
}

/// Tool call requested by a model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider/tool-call id used to correlate the later tool result.
    pub id: String,
    /// Tool name to execute.
    pub name: String,
    /// JSON arguments supplied by the model.
    pub arguments: JsonValue,
}

impl ToolCall {
    /// Creates a tool call with structured JSON arguments.
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: JsonValue) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }
}

/// Result returned by local tool execution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    /// Tool call id this result answers.
    pub tool_call_id: String,
    /// JSON result payload.
    pub content: JsonValue,
    /// Whether tool execution failed in a way the model should see.
    pub is_error: bool,
    /// Extra metadata for observability or higher-level orchestration.
    pub metadata: Metadata,
}

impl ToolResult {
    /// Creates a successful tool result.
    pub fn ok(tool_call_id: impl Into<String>, content: JsonValue) -> Self {
        Self {
            tool_call_id: tool_call_id.into(),
            content,
            is_error: false,
            metadata: Metadata::new(),
        }
    }

    /// Creates a failed tool result that can be sent back to the model.
    pub fn error(tool_call_id: impl Into<String>, content: JsonValue) -> Self {
        Self {
            tool_call_id: tool_call_id.into(),
            content,
            is_error: true,
            metadata: Metadata::new(),
        }
    }
}
