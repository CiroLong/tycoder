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
    // 工具来源。来源只影响诊断、策略和优先级，不创建额外执行路径。
    // pub origin: ToolOrigin,
    // 工具执行模式。运行时用它判断该工具能否和其他并行工具同批执行。
    //#[serde(default)]
    //pub execution_mode: ExecutionMode,
}
