use serde::{Deserialize, Serialize};

use crate::retry::RetryPolicy;
use crate::timeout::TimeoutPolicy;

use super::{AuthMaterial, HeaderMap};

/// Provider-level configuration shared by adapters and transports.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProviderConfig {
    /// Base HTTP URL for this provider or deployment.
    pub base_url: String,
    /// Headers applied to all provider requests.
    pub default_headers: HeaderMap,
    /// Default authentication material.
    pub auth: AuthMaterial,
    /// Provider default timeout policy.
    pub timeout: TimeoutPolicy,
    /// Provider default retry policy.
    pub retry: RetryPolicy,
}

impl ProviderConfig {
    /// Creates provider config with default timeout and retry policies.
    pub fn new(base_url: impl Into<String>, auth: AuthMaterial) -> Self {
        Self {
            base_url: base_url.into(),
            default_headers: HeaderMap::new(),
            auth,
            timeout: TimeoutPolicy::default(),
            retry: RetryPolicy::default(),
        }
    }
}
