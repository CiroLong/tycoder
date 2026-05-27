# tycoder-ai crate 执行方案

## 目标

实现一个最小可用的 Rust LLM client crate，支持 **OpenAI、Anthropic、Gemini 三种 API 格式**，对外暴露统一接口，屏蔽各格式的协议差异。

核心理念：按 **API 格式**而非供应商划分 adapter。例如任何兼容 OpenAI 协议的 API（OpenAI、DeepSeek、vLLM、Ollama 等）统一使用 `OpenAiAdapter`，通过 `base_url` 区分具体端点。

支持三种主流 API 协议格式：

- **OpenAI 格式**：OpenAI、DeepSeek、Groq、Together、Ollama、Azure OpenAI、任何 OpenAI-compatible 服务
- **Anthropic 格式**：Anthropic 及兼容其协议的服务
- **Gemini 格式**：Google Gemini 及兼容其协议的服务

调用方只需指定协议 + base_url + api_key，无需关心具体供应商

---

## 项目结构

```
tycoder-ai/
├── Cargo.toml
└── src/
    ├── lib.rs
    ├── types.rs
    ├── error.rs
    └── providers/
        ├── mod.rs
        ├── openai.rs      # OpenAI 格式（OpenAI / DeepSeek / vLLM / Ollama ...）
        ├── anthropic.rs   # Anthropic 格式
        └── gemini.rs      # Gemini 格式（Google Gemini 及兼容服务）
```

---

## Cargo.toml 依赖

使用 workspace 依赖：

```toml
[dependencies]
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
reqwest = { version = "0.12", features = ["json", "stream"] }
eventsource-stream = "0.2"
futures-util = "0.3"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
thiserror = "2"
```

## 各文件实现要求

### `src/types.rs`

定义以下公开类型，全部加 `pub`：

```rust
// 协议枚举，三个变体，代表三种 API 格式
pub enum Protocol { OpenAI, Anthropic, Gemini }

// 消息，role 为 "system" / "user" / "assistant"
// 需要实现 serde::Serialize + serde::Deserialize
pub struct ChatMessage { pub role: String, pub content: String }

// 三个静态构造方法
impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self
    pub fn user(content: impl Into<String>) -> Self
    pub fn assistant(content: impl Into<String>) -> Self
}

// 请求，builder 风格
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<ChatMessage>) -> Self
    pub fn temperature(mut self, t: f32) -> Self   // 消耗 self，返回 Self
    pub fn max_tokens(mut self, n: u32) -> Self
}

// 响应
pub struct ChatResponse {
    pub content: String,
    pub usage: Option<TokenUsage>,
}

pub struct TokenUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}
```

------

### `src/error.rs`

使用 `thiserror` 定义：

```rust
#[derive(Debug, thiserror::Error)]
pub enum AiError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("API error {status}: {message}")]
    Api { status: u16, message: String },

    #[error("Parse error: {0}")]
    Parse(#[from] serde_json::Error),

    #[error("Stream error: {0}")]
    Stream(String),
}
```

------

### `src/protocols/mod.rs`

定义 `Adapter` trait：

```rust
pub trait Adapter: Send + Sync {
    // 构建非流式 HTTP 请求（含 URL、headers、body）
    fn to_request(&self, client: &reqwest::Client, req: &ChatRequest) -> reqwest::RequestBuilder;

    // 构建流式 HTTP 请求
    // 默认实现：调用 to_request 后追加 stream: true（适用于 OpenAI/Anthropic）
    // Gemini 需重写此方法，因为流式 URL endpoint 不同
    fn to_stream_request(&self, client: &reqwest::Client, req: &ChatRequest) -> reqwest::RequestBuilder;

    // 解析非流式响应的 JSON 为 ChatResponse
    fn parse_response(&self, raw: serde_json::Value) -> Result<ChatResponse, AiError>;

    // 解析 SSE 流式单帧的 data 字段
    // 返回 Ok(Some(text)) = 有内容
    // 返回 Ok(None)       = 流结束（如 "[DONE]"）
    // 返回 Err(...)       = 解析失败
    fn parse_stream_chunk(&self, data: &str) -> Result<Option<String>, AiError>;
}
```

------

### `src/protocols/openai.rs`

实现 `OpenAiAdapter`，处理所有 OpenAI 格式兼容的服务：

```
结构体字段：
  api_key: String
  base_url: String   // 由调用方传入，无硬编码默认值

唯一构造方法：
  OpenAiAdapter::new(base_url: String, api_key: String) -> Self
```

`to_request` 实现要点：

- URL: `{base_url}/chat/completions`
- Header: `Authorization: Bearer {api_key}`（api_key 为空字符串时仍加此 header，Ollama 会忽略）
- Body 字段: `model`, `messages`（直接序列化 `Vec<ChatMessage>`），`stream: false`，按需加 `temperature`、`max_tokens`

`to_stream_request` 实现要点：

- 与 `to_request` 相同，但 body 中 `stream` 改为 `true`

`parse_response` 实现要点：

- 取 `raw["choices"][0]["message"]["content"]` 作为 content
- usage 从 `raw["usage"]["prompt_tokens"]` 和 `raw["usage"]["completion_tokens"]` 提取，两个字段都存在时才构建 `TokenUsage`

`parse_stream_chunk` 实现要点：

- data 为 `"[DONE]"` 时返回 `Ok(None)`
- 否则解析 JSON，取 `value["choices"][0]["delta"]["content"]`，为 null 时返回 `Ok(Some("".to_string()))`

------

### `src/protocols/anthropic.rs`

实现 `AnthropicAdapter`：

```
结构体字段：
  api_key: String
  base_url: String

唯一构造方法：
  AnthropicAdapter::new(base_url: String, api_key: String) -> Self
```

`to_request` 实现要点（与 OpenAI 格式的三处差异）：

- URL: `{base_url}/messages`
- Header: `x-api-key: {api_key}`（不是 Authorization Bearer）
- Header: `anthropic-version: 2023-06-01`
- **system 消息单独提取**：从 messages 中找 role == "system" 的项，取其 content 放到 body 顶层的 `"system"` 字段；其余消息放入 `"messages"` 数组
- `max_tokens` 必填，没有时默认 1024

`to_stream_request` 实现要点：

- 与 `to_request` 相同，但 body 中加入 `"stream": true`

`parse_response` 实现要点：

- 取 `raw["content"][0]["text"]` 作为 content
- usage 从 `raw["usage"]["input_tokens"]` 和 `raw["usage"]["output_tokens"]` 提取

`parse_stream_chunk` 实现要点：

- data JSON 中取 `value["delta"]["text"]`
- 解析到 `value["type"] == "message_stop"` 时返回 `Ok(None)`

------

### `src/protocols/gemini.rs`

实现 `GeminiAdapter`：

```
结构体字段：
  api_key: String
  base_url: String

唯一构造方法：
  GeminiAdapter::new(base_url: String, api_key: String) -> Self
```

`to_request` 实现要点（格式差异最大）：

- URL: 

  ```
  {base_url}/models/{model}:generateContent?key={api_key}
  ```

  - model 名从 `req.model` 取得，直接插入 URL

- Header: 仅需 `Content-Type: application/json`，认证通过 URL query 参数

- Body 格式：

  ```json
  {  "contents": [    { "role": "user", "parts": [{ "text": "..." }] }  ],  "generationConfig": {    "temperature": 0.7,    "maxOutputTokens": 1024  }}
  ```

- **消息转换**：将每条 ChatMessage 转为 `{"role": role, "parts": [{"text": content}]}`

- **system 消息处理**：Gemini 不支持 system role，将 system 消息转为第一条 user 消息，content 前加前缀 `"[System] "`

- `generationConfig` 字段：只有在 temperature 或 max_tokens 有值时才包含

`to_stream_request` 实现要点：

- **需重写**，URL endpoint 不同：`{base_url}/models/{model}:streamGenerateContent?key={api_key}&alt=sse`
- body 与 `to_request` 相同

`parse_response` 实现要点：

- 取 `raw["candidates"][0]["content"]["parts"][0]["text"]` 作为 content
- usage 从 `raw["usageMetadata"]["promptTokenCount"]` 和 `raw["usageMetadata"]["candidatesTokenCount"]` 提取

`parse_stream_chunk` 实现要点：

- Gemini 流式每帧是完整 JSON（非增量 delta），取 `value["candidates"][0]["content"]["parts"][0]["text"]`
- 若 `value["candidates"][0]["finishReason"]` 存在且不为 null，返回 `Ok(None)`

------

### `src/lib.rs`

实现 `AiClient` 结构体，提供底层构造方法和常用便利函数：

```rust
pub struct AiClient {
    adapter: Box<dyn Adapter>,
    http: reqwest::Client,
}

impl AiClient {

    // ── 底层构造：协议 + base_url + api_key，支持任意兼容服务 ──

    pub fn new(
        protocol: Protocol,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self
    // 根据 protocol 创建对应 adapter，base_url 和 api_key 原样传入


    // ── 便利函数：常用供应商预设 base_url ──

    pub fn openai(api_key: impl Into<String>) -> Self
    // → Protocol::OpenAI, base_url = "https://api.openai.com/v1"

    pub fn anthropic(api_key: impl Into<String>) -> Self
    // → Protocol::Anthropic, base_url = "https://api.anthropic.com/v1"

    pub fn gemini(api_key: impl Into<String>) -> Self
    // → Protocol::Gemini, base_url = "https://generativelanguage.googleapis.com/v1beta"

    pub fn deepseek(api_key: impl Into<String>) -> Self
    // → Protocol::OpenAI, base_url = "https://api.deepseek.com/v1"

    pub fn ollama(base_url: impl Into<String>) -> Self
    // → Protocol::OpenAI, api_key = ""（Ollama 无需认证）


    // ── 核心调用 ──

    pub async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, AiError>
    // 1. self.adapter.to_request(&self.http, &req).send().await?
    // 2. 检查 status().is_success()，否则提取 body 中的 error message 返回 AiError::Api
    // 3. 解析 JSON，调用 self.adapter.parse_response(json)

    pub async fn chat_stream(
        &self,
        req: ChatRequest,
    ) -> Result<impl futures_util::Stream<Item = Result<String, AiError>>, AiError>
    // 1. self.adapter.to_stream_request(&self.http, &req).send().await?
    // 2. 检查 status().is_success()
    // 3. 用 eventsource_stream::Eventsource 将 byte stream 转为 SSE 事件流
    // 4. 用 StreamExt::filter_map 对每个事件调用 self.adapter.parse_stream_chunk(&event.data)
    // 5. 返回 Stream<Item = Result<String, AiError>>
}
```

`lib.rs` 顶部重导出：

```rust
pub use types::{ChatMessage, ChatRequest, ChatResponse, Protocol, TokenUsage};
pub use error::AiError;
```

------

## 实现注意事项

1. **`Send + Sync` 约束**：`Box<dyn Adapter>` 要求 trait 声明 `Send + Sync`，所有 Adapter 实现的结构体字段不能包含非 Send 类型。
2. **错误体提取**：非 2xx 响应时，三种协议的错误字段路径均为 `error.message`，可以统一用 `body["error"]["message"].as_str()` 提取，提取失败则 fallback 为原始 body 字符串。
3. **Gemini model 名拼 URL**：直接使用用户传入的字符串，如 `"gemini-2.0-flash"` → URL 为 `.../models/gemini-2.0-flash:generateContent?key=...`，不做任何转换。
4. **Ollama 的 api_key**：传空字符串 `""`，`OpenAiAdapter` 仍会加 `Authorization: Bearer ` header，Ollama 会忽略它，行为正常。
5. **base_url 末尾斜杠**：各 Adapter 在拼接 URL 时统一用 `format!("{}/path", base_url.trim_end_matches('/'))` 避免双斜杠。
