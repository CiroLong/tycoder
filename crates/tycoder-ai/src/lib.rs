pub mod client;
pub mod codec;
pub mod error;
#[cfg(feature = "reqwest-transport")]
pub mod http;
pub mod provider;
pub mod providers;
pub mod retry;
pub mod sse;
pub mod timeout;

pub use client::{AiClient, AiClientBuilder};
pub use codec::{
    DecodeContext, EncodeContext, ProviderCodec, StreamDecode, WireMethod, WireRequest,
    WireResponse,
};
pub use error::{AiError, AiErrorKind, AiResult};
#[cfg(feature = "reqwest-transport")]
pub use http::ReqwestTransport;
pub use provider::{
    AuthMaterial, BoxAiStream, CallOptions, HeaderMap, InMemoryProviderRegistry, IteratorAiStream,
    ModelTarget, ProviderAdapter, ProviderCapabilities, ProviderConfig, ProviderKind,
    ProviderRegistry, ProviderRequest, SystemMessageMode, TraceContext, UsageStreamMode,
};
#[cfg(feature = "providers-anthropic")]
pub use providers::anthropic::{AnthropicChatCodec, AnthropicProvider};
#[cfg(feature = "providers-gemini")]
pub use providers::gemini::{GeminiChatCodec, GeminiProvider};
#[cfg(feature = "providers-openai")]
pub use providers::openai_compatible::{OpenAiCompatibleChatCodec, OpenAiCompatibleProvider};
pub use retry::{Jitter, RetryPolicy};
pub use timeout::TimeoutPolicy;
pub use tycoder_core::{ChatModel, LlmModel};
