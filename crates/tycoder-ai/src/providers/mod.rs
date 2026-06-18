//! Provider adapter implementations.

#[cfg(feature = "providers-anthropic")]
pub mod anthropic;
#[cfg(any(
    feature = "providers-openai",
    feature = "providers-anthropic",
    feature = "providers-gemini"
))]
pub(crate) mod common;
#[cfg(feature = "providers-gemini")]
pub mod gemini;
#[cfg(feature = "providers-openai")]
pub mod openai_compatible;
