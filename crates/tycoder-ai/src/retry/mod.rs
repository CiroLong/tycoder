use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{AiError, AiErrorKind};

/// Jitter strategy applied to retry delays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Jitter {
    None,
    Full,
    Equal,
}

/// Retry policy used to classify retryable failures and compute backoff delays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetryPolicy {
    /// Maximum number of attempts including the first try.
    pub max_attempts: usize,
    /// Delay before the first retry.
    pub initial_delay: Duration,
    /// Upper bound for computed retry delays.
    pub max_delay: Duration,
    /// Exponential backoff multiplier.
    pub multiplier: f64,
    /// Jitter strategy to apply when an executor uses this policy.
    pub jitter: Jitter,
    /// Whether provider `Retry-After` hints should override computed backoff.
    pub respect_retry_after: bool,
}

impl RetryPolicy {
    /// Creates a policy that performs only the initial request.
    pub fn single_attempt() -> Self {
        Self {
            max_attempts: 1,
            ..Self::default()
        }
    }

    /// Returns true if the normalized error kind is retryable.
    pub fn should_retry_error(&self, error: &AiError) -> bool {
        matches!(
            error.kind,
            AiErrorKind::Network
                | AiErrorKind::Timeout
                | AiErrorKind::RateLimited
                | AiErrorKind::Overloaded
        )
    }

    /// Returns true if an HTTP status is usually safe to retry.
    pub fn should_retry_status(&self, status: u16) -> bool {
        matches!(status, 408 | 409 | 425 | 429 | 500 | 502 | 503 | 504)
    }

    /// Computes the backoff delay for a retry attempt.
    ///
    /// `attempt_index` is zero for the initial request and one for the first
    /// retry. Jitter is not applied here so tests and callers can keep this
    /// calculation deterministic.
    pub fn delay_for_attempt(&self, attempt_index: usize) -> Duration {
        if attempt_index == 0 {
            return Duration::ZERO;
        }

        let factor = self.multiplier.powi((attempt_index - 1) as i32);
        let delay = self.initial_delay.mul_f64(factor);
        delay.min(self.max_delay)
    }

    /// Computes delay while honoring provider retry hints when configured.
    pub fn delay_for_error(&self, attempt_index: usize, error: &AiError) -> Duration {
        if self.respect_retry_after
            && let Some(retry_after) = error.retry_after
        {
            return retry_after.min(self.max_delay);
        }

        self.apply_jitter(self.delay_for_attempt(attempt_index))
    }

    fn apply_jitter(&self, delay: Duration) -> Duration {
        if delay.is_zero() {
            return delay;
        }

        match self.jitter {
            Jitter::None => delay,
            Jitter::Full => delay.mul_f64(jitter_fraction()),
            Jitter::Equal => {
                let half = delay.div_f64(2.0);
                half + half.mul_f64(jitter_fraction())
            }
        }
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            initial_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(8),
            multiplier: 2.0,
            jitter: Jitter::Full,
            respect_retry_after: true,
        }
    }
}

fn jitter_fraction() -> f64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.subsec_nanos())
        .unwrap_or(0);
    f64::from(nanos % 1_000_000) / 1_000_000.0
}
