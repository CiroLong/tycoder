use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Timeout policy for provider calls.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeoutPolicy {
    /// TCP/TLS connection timeout.
    pub connect: Duration,
    /// Maximum duration for a single request attempt.
    pub per_attempt: Duration,
    /// Maximum duration across all attempts and backoff sleeps.
    pub overall: Duration,
    /// Maximum silence between stream events.
    pub read_idle: Option<Duration>,
}

impl TimeoutPolicy {
    /// Replaces this policy with an override when one exists.
    pub fn merge(self, override_policy: Option<Self>) -> Self {
        override_policy.unwrap_or(self)
    }
}

impl Default for TimeoutPolicy {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            per_attempt: Duration::from_secs(120),
            overall: Duration::from_secs(180),
            read_idle: Some(Duration::from_secs(60)),
        }
    }
}
