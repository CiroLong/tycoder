use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;

use serde::{Deserialize, Serialize};
use tycoder_core::LlmModel;

use crate::error::{AiError, AiResult};
use crate::retry::RetryPolicy;
use crate::timeout::TimeoutPolicy;

use super::capability::ProviderCapabilities;

/// Simple string header map used at crate boundaries.
pub type HeaderMap = BTreeMap<String, String>;
/// Boxed future type used to keep provider traits object-safe without `async-trait`.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
/// Boxed stream abstraction returned by provider adapters.
pub type BoxAiStream<E> = Box<dyn AiEventStream<E> + Send>;

/// Logical provider identifier used for adapter lookup and error attribution.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenAi,
    OpenAiCompatible(String),
    AzureOpenAi,
    Anthropic,
    Gemini,
    Ollama,
    OpenRouter,
    Custom(String),
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenAi => f.write_str("openai"),
            Self::OpenAiCompatible(name) => write!(f, "openai-compatible:{name}"),
            Self::AzureOpenAi => f.write_str("azure-openai"),
            Self::Anthropic => f.write_str("anthropic"),
            Self::Gemini => f.write_str("gemini"),
            Self::Ollama => f.write_str("ollama"),
            Self::OpenRouter => f.write_str("openrouter"),
            Self::Custom(name) => write!(f, "custom:{name}"),
        }
    }
}

/// Concrete model routing target for one call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelTarget {
    /// Provider adapter to use.
    pub provider: ProviderKind,
    /// Model id passed to the provider codec/adapter.
    pub model: String,
    /// Optional endpoint override for custom deployments.
    pub endpoint: Option<String>,
    /// Optional deployment id, useful for Azure-style routing.
    pub deployment: Option<String>,
}

impl ModelTarget {
    /// Creates a target for a provider and model.
    pub fn new(provider: ProviderKind, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            endpoint: None,
            deployment: None,
        }
    }

    /// Adds a per-target endpoint override.
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }

    /// Adds a deployment identifier.
    pub fn with_deployment(mut self, deployment: impl Into<String>) -> Self {
        self.deployment = Some(deployment.into());
        self
    }
}

/// Authentication material passed to provider adapters.
///
/// Secrets are represented as strings for first-phase ergonomics; callers
/// should avoid logging or serializing this value in production paths.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthMaterial {
    ApiKey(String),
    Bearer(String),
    Header { name: String, value: String },
    None,
}

impl fmt::Debug for AuthMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey(_) => f.write_str("ApiKey(<redacted>)"),
            Self::Bearer(_) => f.write_str("Bearer(<redacted>)"),
            Self::Header { name, .. } => f
                .debug_struct("Header")
                .field("name", name)
                .field("value", &"<redacted>")
                .finish(),
            Self::None => f.write_str("None"),
        }
    }
}

impl AuthMaterial {
    /// Returns true when no authentication should be attached.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }
}

/// Trace and request metadata propagated through provider calls.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceContext {
    /// Caller trace id, if one exists.
    pub trace_id: Option<String>,
    /// Provider request id, when known before or after a call.
    pub request_id: Option<String>,
    /// Additional tracing dimensions.
    pub metadata: BTreeMap<String, String>,
}

/// Per-call overrides for reliability and transport behavior.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CallOptions {
    /// Optional timeout policy override.
    pub timeout: Option<TimeoutPolicy>,
    /// Optional retry policy override.
    pub retry: Option<RetryPolicy>,
    /// Extra headers applied to this call.
    pub headers: HeaderMap,
    /// Allows stream retry only before the first decoded event is emitted.
    pub retry_stream_before_first_event: bool,
}

/// Fully wrapped request handed to a provider adapter.
#[derive(Clone, Debug)]
pub struct ProviderRequest<M: LlmModel> {
    /// Model routing target.
    pub target: ModelTarget,
    /// High-level model input.
    pub input: M::Request,
    /// Authentication material selected for this call.
    pub auth: AuthMaterial,
    /// Per-call options.
    pub options: CallOptions,
    /// Trace context.
    pub trace: TraceContext,
}

/// Minimal async stream interface used by the first-phase API.
pub trait AiEventStream<E>: Send {
    /// Returns the next stream item, or `None` when the stream has ended.
    fn next<'a>(&'a mut self) -> BoxFuture<'a, Option<AiResult<E>>>;
}

/// Stream implementation backed by a normal iterator.
pub struct IteratorAiStream<I> {
    iter: I,
}

impl<I> IteratorAiStream<I> {
    /// Wraps an iterator as an [`AiEventStream`].
    pub fn new(iter: I) -> Self {
        Self { iter }
    }
}

impl<E, I> AiEventStream<E> for IteratorAiStream<I>
where
    E: Send + 'static,
    I: Iterator<Item = AiResult<E>> + Send,
{
    fn next<'a>(&'a mut self) -> BoxFuture<'a, Option<AiResult<E>>> {
        Box::pin(async move { self.iter.next() })
    }
}

/// Provider adapter interface implemented by concrete provider integrations.
pub trait ProviderAdapter<M: LlmModel>: Send + Sync {
    /// Returns the provider key used for registration and lookup.
    fn kind(&self) -> ProviderKind;

    /// Describes provider features available through this adapter.
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::default()
    }

    /// Executes a non-streaming request.
    fn complete<'a>(&'a self, request: ProviderRequest<M>) -> BoxFuture<'a, AiResult<M::Response>>;

    /// Executes a streaming request.
    fn stream<'a>(
        &'a self,
        _request: ProviderRequest<M>,
    ) -> BoxFuture<'a, AiResult<BoxAiStream<M::StreamEvent>>> {
        Box::pin(async {
            Err(AiError::unsupported(
                "streaming is not supported by this provider adapter",
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_material_debug_redacts_secret_values() {
        let api_key = format!("{:?}", AuthMaterial::ApiKey("secret-key".to_owned()));
        let bearer = format!("{:?}", AuthMaterial::Bearer("secret-token".to_owned()));
        let header = format!(
            "{:?}",
            AuthMaterial::Header {
                name: "x-api-key".to_owned(),
                value: "secret-header".to_owned(),
            }
        );

        assert!(!api_key.contains("secret-key"));
        assert!(!bearer.contains("secret-token"));
        assert!(!header.contains("secret-header"));
    }
}
