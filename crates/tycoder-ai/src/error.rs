use std::error::Error;
use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Result alias used throughout `tycoder-ai`.
pub type AiResult<T> = Result<T, AiError>;

/// Stable error classification exposed to higher-level agent logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiErrorKind {
    Auth,
    Permission,
    NotFound,
    InvalidRequest,
    RateLimited,
    Overloaded,
    Timeout,
    Canceled,
    Network,
    Protocol,
    Serialization,
    Provider,
    Unsupported,
    RetryExhausted,
}

/// Error type used by provider adapters, codecs, transports, and stream parsers.
///
/// Messages should be safe for logs by default. Provider raw bodies and prompts
/// should stay out of this value unless a future debug/redaction layer opts in.
#[derive(Debug)]
pub struct AiError {
    /// Stable category for programmatic handling.
    pub kind: AiErrorKind,
    /// Human-readable, redacted error message.
    pub message: String,
    /// Provider label when the source is known.
    pub provider: Option<String>,
    /// HTTP status when applicable.
    pub status: Option<u16>,
    /// Provider request id extracted from headers or response metadata.
    pub request_id: Option<String>,
    /// Retry delay suggested by the provider or retry layer.
    pub retry_after: Option<Duration>,
    source: Option<Box<dyn Error + Send + Sync>>,
}

impl AiError {
    /// Creates an error with a stable kind and redacted message.
    pub fn new(kind: AiErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            provider: None,
            status: None,
            request_id: None,
            retry_after: None,
            source: None,
        }
    }

    /// Adds provider attribution.
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// Adds an HTTP status code.
    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    /// Adds a provider request id.
    pub fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = Some(request_id.into());
        self
    }

    /// Adds provider retry timing.
    pub fn with_retry_after(mut self, retry_after: Duration) -> Self {
        self.retry_after = Some(retry_after);
        self
    }

    /// Attaches the underlying source error.
    pub fn with_source(mut self, source: impl Error + Send + Sync + 'static) -> Self {
        self.source = Some(Box::new(source));
        self
    }

    /// Creates an authentication error.
    pub fn auth(message: impl Into<String>) -> Self {
        Self::new(AiErrorKind::Auth, message)
    }

    /// Creates an invalid request error.
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(AiErrorKind::InvalidRequest, message)
    }

    /// Creates a protocol parsing error.
    pub fn protocol(message: impl Into<String>) -> Self {
        Self::new(AiErrorKind::Protocol, message)
    }

    /// Creates an unsupported feature or provider error.
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(AiErrorKind::Unsupported, message)
    }
}

impl fmt::Display for AiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

impl Error for AiError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.source
            .as_deref()
            .map(|source| source as &(dyn Error + 'static))
    }
}
