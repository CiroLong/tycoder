use std::sync::Arc;

use tycoder_core::LlmModel;

use crate::error::{AiError, AiResult};
use crate::provider::{
    AuthMaterial, BoxAiStream, CallOptions, InMemoryProviderRegistry, ModelTarget, ProviderAdapter,
    ProviderRegistry, ProviderRequest, TraceContext,
};

/// Facade used by higher layers to call registered provider adapters.
///
/// The client owns routing and common request wrapping, while individual
/// adapters own provider protocol details.
pub struct AiClient<M: LlmModel> {
    registry: Arc<dyn ProviderRegistry<M>>,
    default_auth: AuthMaterial,
}

impl<M: LlmModel> AiClient<M> {
    /// Starts a builder for an in-memory provider registry.
    pub fn builder() -> AiClientBuilder<M> {
        AiClientBuilder::new()
    }

    /// Creates a client from a custom provider registry.
    pub fn new(registry: impl ProviderRegistry<M> + 'static) -> Self {
        Self {
            registry: Arc::new(registry),
            default_auth: AuthMaterial::None,
        }
    }

    /// Performs a non-streaming model call.
    pub async fn complete(
        &self,
        target: ModelTarget,
        request: M::Request,
        options: CallOptions,
    ) -> AiResult<M::Response> {
        let adapter = self.adapter_for(&target)?;
        adapter
            .complete(ProviderRequest {
                target,
                input: request,
                auth: self.default_auth.clone(),
                options,
                trace: TraceContext::default(),
            })
            .await
    }

    /// Performs a streaming model call.
    pub async fn stream(
        &self,
        target: ModelTarget,
        request: M::Request,
        options: CallOptions,
    ) -> AiResult<BoxAiStream<M::StreamEvent>> {
        let adapter = self.adapter_for(&target)?;
        adapter
            .stream(ProviderRequest {
                target,
                input: request,
                auth: self.default_auth.clone(),
                options,
                trace: TraceContext::default(),
            })
            .await
    }

    fn adapter_for(&self, target: &ModelTarget) -> AiResult<Arc<dyn ProviderAdapter<M>>> {
        self.registry.get(&target.provider).ok_or_else(|| {
            AiError::unsupported(format!(
                "provider adapter is not registered: {}",
                target.provider
            ))
        })
    }
}

/// Builder for [`AiClient`] using the default in-memory registry.
pub struct AiClientBuilder<M: LlmModel> {
    registry: InMemoryProviderRegistry<M>,
    default_auth: AuthMaterial,
}

impl<M: LlmModel> AiClientBuilder<M> {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self {
            registry: InMemoryProviderRegistry::new(),
            default_auth: AuthMaterial::None,
        }
    }

    /// Registers a provider adapter by its [`crate::provider::ProviderKind`].
    pub fn register<A>(mut self, adapter: A) -> Self
    where
        A: ProviderAdapter<M> + 'static,
    {
        self.registry.register(adapter);
        self
    }

    /// Sets authentication material copied into each provider request.
    pub fn default_auth(mut self, auth: AuthMaterial) -> Self {
        self.default_auth = auth;
        self
    }

    /// Builds the client.
    pub fn build(self) -> AiClient<M> {
        AiClient {
            registry: Arc::new(self.registry),
            default_auth: self.default_auth,
        }
    }
}

impl<M: LlmModel> Default for AiClientBuilder<M> {
    fn default() -> Self {
        Self::new()
    }
}
