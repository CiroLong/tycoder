use serde::{Deserialize, Serialize};

/// 工具定义，作为函数调用 schema 发送给 LLM。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// 唯一工具名称（如 "read"、"shell"）。
    pub name: String,
    /// 工具功能的人类可读描述。
    pub description: String,
    /// 工具参数的 JSON Schema 定义。
    pub parameters: serde_json::Value,
    /// 工具来源。来源只影响诊断、策略和优先级，不创建额外执行路径。
    pub origin: ToolOrigin,
    /// 工具执行模式。运行时用它判断该工具能否和其他并行工具同批执行。
    #[serde(default)]
    pub execution_mode: ExecutionMode,
}

/// 工具的执行模式。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// 顺序执行——一次只执行一个工具。
    #[default]
    Sequential,
    /// 并行执行——与其他并行模式工具同时执行。
    Parallel,
}

/// 工具来源分类，影响诊断日志和策略优先级，不改变执行路径。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolOrigin {
    /// First-party core tools required by the coding runtime.
    Builtin,
    /// First-party tool packs shipped with the server but not fundamental to the tool trait.
    Bundled,
    /// Tools contributed by user or project extensions.
    Extension,
    /// Tools registered by a future SDK surface.
    Sdk,
}
