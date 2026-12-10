//! Numeric kernels used by the model implementation.
//!
//! The scalar implementation is the readable correctness baseline. Optimized
//! implementations should preserve these contracts and be tested against it.

mod scalar;
mod threaded;
pub(crate) mod prepared_rope;

/// Internal implementation selected for the projection-heavy CPU kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Dispatch {
    Scalar,
    Threaded,
    Optimized,
}

// This is the stable in-crate facade; consumers arrive in the next vertical
// slice, so the re-exports are intentionally unused during kernel bring-up.
#[allow(unused_imports)]
pub(crate) use scalar::{
    apply_rope, causal_gqa, dot, gemm, gemv, rms_norm, silu, softmax_in_place, swiglu,
};
pub(crate) use threaded::{gemm as threaded_gemm, gemv as threaded_gemv};
pub(crate) use threaded::{causal_gqa as threaded_causal_gqa, ATTENTION_WORKSPACES};
