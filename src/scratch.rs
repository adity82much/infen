//! Preallocated activation storage for Qwen3 forward passes.
//!
//! A [`Scratch`] belongs to one session. Ordinary forward buffers are allocated
//! at construction. Speculative verification grows one bounded logit tile on
//! first use, then reuses it for subsequent verification rounds.

use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::kernel::ATTENTION_WORKSPACES;

/// Reusable f32 workspaces for a chunked Qwen3 forward pass.
///
/// The buffers deliberately follow the names in the forward-pass design.  This
/// costs a little more memory than an aggressively aliased arena, but makes the
/// liveness of the residual and the two MLP branches explicit and keeps the
/// initial correctness-first implementation difficult to misuse.
#[derive(Debug)]
pub(crate) struct Scratch {
    max_chunk_len: usize,
    context_capacity: usize,
    hidden_size: usize,
    intermediate_size: usize,
    query_width: usize,
    key_value_width: usize,

    hidden: Vec<f32>,
    residual: Vec<f32>,
    normalized: Vec<f32>,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    attention: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
    verification_logits: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

/// Disjoint views needed by one forward invocation.
///
/// Every activation view is restricted to `chunk_len`; `scores` and `logits`
/// retain their full configured sizes.  Fields are crate-private so the model
/// can pass them directly to allocation-free scalar kernels.
pub(crate) struct ScratchBuffers<'a> {
    pub(crate) hidden: &'a mut [f32],
    pub(crate) residual: &'a mut [f32],
    pub(crate) normalized: &'a mut [f32],
    pub(crate) query: &'a mut [f32],
    pub(crate) key: &'a mut [f32],
    pub(crate) value: &'a mut [f32],
    pub(crate) attention: &'a mut [f32],
    pub(crate) gate: &'a mut [f32],
    pub(crate) up: &'a mut [f32],
    pub(crate) scores: &'a mut [f32],
    pub(crate) logits: &'a mut [f32],
    pub(crate) verification_logits: &'a mut Vec<f32>,
    pub(crate) rope_cos: &'a mut [f32],
    pub(crate) rope_sin: &'a mut [f32],
}

impl Scratch {
    /// Allocate all workspaces for a session.
    ///
    /// `max_chunk_len` is allowed to be smaller than `context_capacity`, but not
    /// larger: a chunk can never contain more positions than the cache that will
    /// receive it.  All shape products are checked before any allocation starts.
    pub(crate) fn new(
        config: &ModelConfig,
        max_chunk_len: usize,
        context_capacity: usize,
    ) -> Result<Self> {
        if max_chunk_len == 0 {
            return Err(Error::InvalidConfig(
                "scratch maximum chunk length must be nonzero".into(),
            ));
        }
        if context_capacity == 0 {
            return Err(Error::InvalidConfig(
                "scratch context capacity must be nonzero".into(),
            ));
        }
        if max_chunk_len > context_capacity {
            return Err(Error::CapacityExceeded {
                requested: max_chunk_len,
                available: context_capacity,
            });
        }

        let hidden_size = config.hidden_size();
        let intermediate_size = config.intermediate_size();
        let query_width = config.query_width();
        let key_value_width = config.key_value_width();

        let hidden_len = checked_product("hidden", max_chunk_len, hidden_size)?;
        let query_len = checked_product("query", max_chunk_len, query_width)?;
        let key_value_len =
            checked_product("key/value", max_chunk_len, key_value_width)?;
        let intermediate_len =
            checked_product("MLP", max_chunk_len, intermediate_size)?;
        let rope_len = checked_product("RoPE", max_chunk_len, config.head_dim() / 2)?;

        // Check the complete plan as well as each individual allocation.  This
        // prevents a wrapped accounting value even on platforms where each
        // separate buffer length would still be representable.
        let planned = hidden_len
            .checked_mul(3)
            .and_then(|n| query_len.checked_mul(2).and_then(|q| n.checked_add(q)))
            .and_then(|n| {
                key_value_len
                    .checked_mul(2)
                    .and_then(|kv| n.checked_add(kv))
            })
            .and_then(|n| {
                intermediate_len
                    .checked_mul(2)
                    .and_then(|mlp| n.checked_add(mlp))
            })
            .and_then(|n| context_capacity.checked_mul(ATTENTION_WORKSPACES).and_then(|s| n.checked_add(s)))
            .and_then(|n| n.checked_add(config.vocab_size()))
            .and_then(|n| rope_len.checked_mul(2).and_then(|rope| n.checked_add(rope)))
            .ok_or_else(|| overflow("total scratch plan"))?;
        let _planned_bytes = planned
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| overflow("scratch byte size"))?;

        Ok(Self {
            max_chunk_len,
            context_capacity,
            hidden_size,
            intermediate_size,
            query_width,
            key_value_width,
            hidden: zeroed(hidden_len, "hidden")?,
            residual: zeroed(hidden_len, "residual")?,
            normalized: zeroed(hidden_len, "normalized")?,
            query: zeroed(query_len, "query")?,
            key: zeroed(key_value_len, "key")?,
            value: zeroed(key_value_len, "value")?,
            attention: zeroed(query_len, "attention")?,
            gate: zeroed(intermediate_len, "MLP gate")?,
            up: zeroed(intermediate_len, "MLP up")?,
            scores: zeroed(context_capacity * ATTENTION_WORKSPACES, "attention scores")?,
            logits: zeroed(config.vocab_size(), "logits")?,
            // Allocated on first speculative verification and reused thereafter.
            verification_logits: Vec::new(),
            rope_cos: zeroed(rope_len, "RoPE cosine")?,
            rope_sin: zeroed(rope_len, "RoPE sine")?,
        })
    }

    pub(crate) fn max_chunk_len(&self) -> usize {
        self.max_chunk_len
    }

    pub(crate) fn context_capacity(&self) -> usize {
        self.context_capacity
    }

    pub(crate) fn logits_len(&self) -> usize {
        self.logits.len()
    }

    /// Return exactly-sized mutable views for `chunk_len` input positions.
    pub(crate) fn prepare(&mut self, chunk_len: usize) -> Result<ScratchBuffers<'_>> {
        if chunk_len == 0 {
            return Err(Error::InvalidTensor(
                "scratch cannot prepare an empty forward chunk".into(),
            ));
        }
        if chunk_len > self.max_chunk_len {
            return Err(Error::CapacityExceeded {
                requested: chunk_len,
                available: self.max_chunk_len,
            });
        }

        // These products cannot overflow: construction successfully allocated
        // the same widths for max_chunk_len >= chunk_len.
        let hidden_len = chunk_len * self.hidden_size;
        let query_len = chunk_len * self.query_width;
        let key_value_len = chunk_len * self.key_value_width;
        let intermediate_len = chunk_len * self.intermediate_size;
        let rope_len = chunk_len * (self.rope_cos.len() / self.max_chunk_len);

        Ok(ScratchBuffers {
            hidden: &mut self.hidden[..hidden_len],
            residual: &mut self.residual[..hidden_len],
            normalized: &mut self.normalized[..hidden_len],
            query: &mut self.query[..query_len],
            key: &mut self.key[..key_value_len],
            value: &mut self.value[..key_value_len],
            attention: &mut self.attention[..query_len],
            gate: &mut self.gate[..intermediate_len],
            up: &mut self.up[..intermediate_len],
            scores: &mut self.scores,
            logits: &mut self.logits,
            verification_logits: &mut self.verification_logits,
            rope_cos: &mut self.rope_cos[..rope_len],
            rope_sin: &mut self.rope_sin[..rope_len],
        })
    }

    /// Clear retained values without changing any allocation or capacity.
    ///
    /// Forward code overwrites its outputs and therefore does not need to call
    /// this between chunks.  It is provided for session reset and deterministic
    /// tests; this is not secure zeroization.
    pub(crate) fn reset(&mut self) {
        for buffer in [
            &mut self.hidden,
            &mut self.residual,
            &mut self.normalized,
            &mut self.query,
            &mut self.key,
            &mut self.value,
            &mut self.attention,
            &mut self.gate,
            &mut self.up,
            &mut self.scores,
            &mut self.logits,
            &mut self.verification_logits,
            &mut self.rope_cos,
            &mut self.rope_sin,
        ] {
            buffer.fill(0.0);
        }
    }

    #[cfg(test)]
    fn allocated_elements(&self) -> usize {
        self.hidden.len()
            + self.residual.len()
            + self.normalized.len()
            + self.query.len()
            + self.key.len()
            + self.value.len()
            + self.attention.len()
            + self.gate.len()
            + self.up.len()
            + self.scores.len()
            + self.logits.len()
            + self.verification_logits.len()
            + self.rope_cos.len()
            + self.rope_sin.len()
    }
}

fn checked_product(name: &str, left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| overflow(&format!("{name} element count")))
}

fn overflow(what: &str) -> Error {
    Error::InvalidConfig(format!("{what} overflows usize"))
}

fn zeroed(len: usize, name: &str) -> Result<Vec<f32>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|error| {
        Error::InvalidConfig(format!(
            "unable to allocate {len} f32 elements for scratch {name}: {error}"
        ))
    })?;
    buffer.resize(len, 0.0);
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ModelConfig {
        ModelConfig::from_json(
            br#"{
                "architectures": ["Qwen3ForCausalLM"],
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 0,
                "eos_token_id": 1,
                "head_dim": 4,
                "hidden_act": "silu",
                "hidden_size": 6,
                "intermediate_size": 10,
                "max_position_embeddings": 32,
                "model_type": "qwen3",
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "num_key_value_heads": 2,
                "rms_norm_eps": 0.000001,
                "rope_scaling": null,
                "rope_theta": 1000000.0,
                "sliding_window": null,
                "tie_word_embeddings": true,
                "torch_dtype": "bfloat16",
                "use_sliding_window": false,
                "vocab_size": 13
            }"#,
        )
        .unwrap()
    }

    fn qwen3_06b_config() -> ModelConfig {
        ModelConfig::from_json(
            br#"{
                "architectures": ["Qwen3ForCausalLM"],
                "attention_bias": false,
                "attention_dropout": 0.0,
                "bos_token_id": 151643,
                "eos_token_id": 151645,
                "head_dim": 128,
                "hidden_act": "silu",
                "hidden_size": 1024,
                "intermediate_size": 3072,
                "max_position_embeddings": 40960,
                "model_type": "qwen3",
                "num_attention_heads": 16,
                "num_hidden_layers": 28,
                "num_key_value_heads": 8,
                "rms_norm_eps": 0.000001,
                "rope_scaling": null,
                "rope_theta": 1000000.0,
                "sliding_window": null,
                "tie_word_embeddings": true,
                "torch_dtype": "bfloat16",
                "use_sliding_window": false,
                "vocab_size": 151936
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn sizes_follow_qwen_dimensions_including_wide_queries() {
        let mut scratch = Scratch::new(&config(), 3, 8).unwrap();
        assert_eq!(scratch.max_chunk_len(), 3);
        assert_eq!(scratch.context_capacity(), 8);
        assert_eq!(scratch.logits_len(), 13);

        let buffers = scratch.prepare(3).unwrap();
        assert_eq!(buffers.hidden.len(), 3 * 6);
        assert_eq!(buffers.residual.len(), 3 * 6);
        assert_eq!(buffers.normalized.len(), 3 * 6);
        assert_eq!(buffers.query.len(), 3 * 4 * 4);
        assert_eq!(buffers.key.len(), 3 * 2 * 4);
        assert_eq!(buffers.value.len(), 3 * 2 * 4);
        assert_eq!(buffers.attention.len(), 3 * 4 * 4);
        assert_eq!(buffers.gate.len(), 3 * 10);
        assert_eq!(buffers.up.len(), 3 * 10);
        assert_eq!(buffers.scores.len(), 8 * ATTENTION_WORKSPACES);
        assert_eq!(buffers.logits.len(), 13);
        assert_eq!(buffers.rope_cos.len(), 3 * 2);
        assert_eq!(buffers.rope_sin.len(), 3 * 2);

        let expected = 3 * (3 * 6 + 2 * 16 + 2 * 8 + 2 * 10 + 4) + 8 * ATTENTION_WORKSPACES + 13;
        assert_eq!(scratch.allocated_elements(), expected);
    }

    #[test]
    fn pinned_qwen3_06b_shapes_are_not_inferred_from_hidden_width() {
        let mut scratch = Scratch::new(&qwen3_06b_config(), 2, 7).unwrap();
        let buffers = scratch.prepare(2).unwrap();
        assert_eq!(buffers.hidden.len(), 2 * 1024);
        assert_eq!(buffers.query.len(), 2 * 16 * 128);
        assert_eq!(buffers.key.len(), 2 * 8 * 128);
        assert_eq!(buffers.value.len(), 2 * 8 * 128);
        assert_eq!(buffers.attention.len(), 2 * 16 * 128);
        assert_eq!(buffers.gate.len(), 2 * 3072);
        assert_eq!(buffers.up.len(), 2 * 3072);
        assert_eq!(buffers.scores.len(), 7 * ATTENTION_WORKSPACES);
        assert_eq!(buffers.logits.len(), 151936);
    }

    #[test]
    fn prepare_returns_chunk_sized_prefixes_and_full_shared_rows() {
        let mut scratch = Scratch::new(&config(), 4, 9).unwrap();
        let buffers = scratch.prepare(1).unwrap();
        assert_eq!(buffers.hidden.len(), 6);
        assert_eq!(buffers.query.len(), 16);
        assert_eq!(buffers.key.len(), 8);
        assert_eq!(buffers.gate.len(), 10);
        assert_eq!(buffers.scores.len(), 9 * ATTENTION_WORKSPACES);
        assert_eq!(buffers.logits.len(), 13);
    }

    #[test]
    fn rejects_zero_and_excess_capacities() {
        assert!(matches!(
            Scratch::new(&config(), 0, 8),
            Err(Error::InvalidConfig(message)) if message.contains("chunk")
        ));
        assert!(matches!(
            Scratch::new(&config(), 1, 0),
            Err(Error::InvalidConfig(message)) if message.contains("context")
        ));
        assert!(matches!(
            Scratch::new(&config(), 9, 8),
            Err(Error::CapacityExceeded { requested: 9, available: 8 })
        ));

        let mut scratch = Scratch::new(&config(), 3, 8).unwrap();
        assert!(matches!(
            scratch.prepare(0),
            Err(Error::InvalidTensor(message)) if message.contains("empty")
        ));
        assert!(matches!(
            scratch.prepare(4),
            Err(Error::CapacityExceeded { requested: 4, available: 3 })
        ));
    }

    #[test]
    fn arithmetic_overflow_is_reported_before_allocation() {
        let error = checked_product("test", usize::MAX, 2).unwrap_err();
        assert!(matches!(
            error,
            Error::InvalidConfig(message) if message.contains("overflows usize")
        ));

        // This reaches total-plan overflow even though every individual product
        // is representable, and therefore does not attempt a gigantic allocation.
        let error = Scratch::new(&config(), 1, usize::MAX).unwrap_err();
        assert!(matches!(
            error,
            Error::InvalidConfig(message) if message.contains("total scratch plan")
        ));
    }

    #[test]
    fn buffers_are_reused_and_reset_without_reallocation() {
        let mut scratch = Scratch::new(&config(), 2, 5).unwrap();
        let hidden_ptr = scratch.hidden.as_ptr();
        let scores_ptr = scratch.scores.as_ptr();
        let logits_ptr = scratch.logits.as_ptr();

        {
            let buffers = scratch.prepare(2).unwrap();
            buffers.hidden.fill(1.0);
            buffers.residual.fill(2.0);
            buffers.normalized.fill(3.0);
            buffers.query.fill(4.0);
            buffers.key.fill(5.0);
            buffers.value.fill(6.0);
            buffers.attention.fill(7.0);
            buffers.gate.fill(8.0);
            buffers.up.fill(9.0);
            buffers.scores.fill(10.0);
            buffers.logits.fill(11.0);
        }

        // Preparing a smaller chunk exposes the same backing allocation and
        // does not implicitly clear values needed within a forward pass.
        {
            let buffers = scratch.prepare(1).unwrap();
            assert_eq!(buffers.hidden[0], 1.0);
            assert_eq!(buffers.logits[0], 11.0);
        }
        assert_eq!(scratch.hidden.as_ptr(), hidden_ptr);
        assert_eq!(scratch.scores.as_ptr(), scores_ptr);
        assert_eq!(scratch.logits.as_ptr(), logits_ptr);

        scratch.reset();
        assert_eq!(scratch.hidden.as_ptr(), hidden_ptr);
        assert_eq!(scratch.scores.as_ptr(), scores_ptr);
        assert_eq!(scratch.logits.as_ptr(), logits_ptr);
        let buffers = scratch.prepare(2).unwrap();
        for buffer in [
            &*buffers.hidden,
            &*buffers.residual,
            &*buffers.normalized,
            &*buffers.query,
            &*buffers.key,
            &*buffers.value,
            &*buffers.attention,
            &*buffers.gate,
            &*buffers.up,
            &*buffers.scores,
            &*buffers.logits,
        ] {
            assert!(buffer.iter().all(|&value| value == 0.0));
        }
    }
}
