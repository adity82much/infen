//! A correctness-first inference engine for Qwen3.
//!
//! The initial implementation is intentionally small: validated model and tensor
//! metadata feed readable scalar kernels. Optimized backends can be added after
//! those boundaries have independent correctness evidence.

pub mod backend;
#[allow(dead_code)]
mod cache;
mod config;
// These internal slices are exercised directly by unit tests until the model
// construction path begins using them in normal library builds.
#[allow(dead_code)]
mod dtype;
mod engine;
mod error;
#[allow(dead_code, unused_imports)]
mod kernel;
#[allow(dead_code)]
mod loader;
#[allow(dead_code)]
mod model;
#[cfg(any(feature = "vulkan", test))]
mod packed;
mod sampler;
#[allow(dead_code)]
mod scratch;
mod session;
#[allow(dead_code)]
mod tensor;
mod tokenizer;

pub use config::ModelConfig;
pub use engine::{CpuDispatch, Engine, ExecutionDevice, LoadOptions, WeightRepresentation};
pub use error::{Error, Result};
pub use sampler::SamplingConfig;
pub use session::{GenerationConfig, Session, SessionOptions, SessionStats, SpeculativeNgramConfig, Step, StopReason};
pub use tokenizer::{
    AddedToken, ChatContent, ChatMessage, ChatTemplateError, ChatTemplateOptions, DecodeError,
    IncrementalDecoder, InvalidUtf8Policy, SpecialTokenPolicy, TokenId, Tokenizer,
    render_qwen3_chat,
};
