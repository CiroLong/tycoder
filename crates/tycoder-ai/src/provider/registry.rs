use std::collections::BTreeMap;
use std::sync::Arc;

use tycoder_core::LlmModel;

use crate::error::{AiError, AiResult};

use super::{ProviderAdapter, ProviderKind};

/// Adapter lookup abstraction used by [`crate::client::AiClient`].
pub trait ProviderRegistry<M: LlmModel>: Send + Sync {
    /// Returns a registered provider adapter.
    fn get(&self, provider: &ProviderKind) -> Option<Arc<dyn ProviderAdapter<M>>>;
}

/// Simple provider registry backed by a `BTreeMap`.
pub struct InMemoryProviderRegistry<M: LlmModel> {
    adapters: BTreeMap<ProviderKind, Arc<dyn ProviderAdapter<M>>>,
}

impl<M: LlmModel> InMemoryProviderRegistry<M> {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self {
            adapters: BTreeMap::new(),
        }
    }

    /// Registers or replaces an adapter by `adapter.kind()`.
    pub fn register<A>(&mut self, adapter: A)
    where
        A: ProviderAdapter<M> + 'static,
    {
        self.adapters.insert(adapter.kind(), Arc::new(adapter));
    }

    /// Registers an adapter and returns the registry for builder-style use.
    pub fn with<A>(mut self, adapter: A) -> Self
    where
        A: ProviderAdapter<M> + 'static,
    {
        self.register(adapter);
        self
    }

    /// Looks up a provider or returns a stable unsupported-provider error.
    pub fn require(&self, provider: &ProviderKind) -> AiResult<Arc<dyn ProviderAdapter<M>>> {
        self.get(provider).ok_or_else(|| {
            AiError::unsupported(format!("provider adapter is not registered: {provider}"))
        })
    }
}

impl<M: LlmModel> Default for InMemoryProviderRegistry<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: LlmModel> ProviderRegistry<M> for InMemoryProviderRegistry<M> {
    fn get(&self, provider: &ProviderKind) -> Option<Arc<dyn ProviderAdapter<M>>> {
        self.adapters.get(provider).cloned()
    }
}
