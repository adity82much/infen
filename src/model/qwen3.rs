//! Allocation-free scalar Qwen3 forward execution.

use crate::cache::KvCache;
use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::kernel::{
    Dispatch, apply_rope, causal_gqa, gemm, gemv, rms_norm, silu, threaded_gemm, threaded_gemv,
    threaded_causal_gqa,
};
use crate::kernel::prepared_rope;
use crate::scratch::{Scratch, ScratchBuffers};
use crate::sampler::SamplingConfig;
use crate::tensor::MatrixRef;
use rayon::ThreadPool;

use super::weights::{LayerWeights, QwenWeights};

/// Stable diagnostic boundaries in a Qwen3 forward pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ForwardPoint {
    Embedding,
    LayerOutput(usize),
    FinalNorm,
    Logits,
}

/// A checked, immutable view of one materialized Qwen3 model.
#[derive(Debug)]
pub(crate) struct Qwen3<'a> {
    config: &'a ModelConfig,
    weights: &'a QwenWeights,
    dispatch: Dispatch,
    pool: Option<&'a ThreadPool>,
}

impl<'a> Qwen3<'a> {
    /// Check the resolved weights once, before they can be used for inference.
    pub(crate) fn new(config: &'a ModelConfig, weights: &'a QwenWeights) -> Result<Self> {
        validate_weights(config, weights)?;
        Ok(Self {
            config,
            weights,
            dispatch: Dispatch::Scalar,
            pool: None,
        })
    }

    /// Check model weights and select the implementation used by projections.
    pub(crate) fn new_with_dispatch(
        config: &'a ModelConfig,
        weights: &'a QwenWeights,
        dispatch: Dispatch,
        pool: Option<&'a ThreadPool>,
    ) -> Result<Self> {
        validate_weights(config, weights)?;
        validate_pool(dispatch, pool)?;
        Ok(Self {
            config,
            weights,
            dispatch,
            pool,
        })
    }

    /// Build a view over parts that were already checked by [`Self::new`].
    ///
    /// Engine construction uses this after validating its immutable owned
    /// config and weights once. Revalidating on every session would scan every
    /// model weight and make otherwise cheap session construction proportional
    /// to checkpoint size.
    pub(crate) fn from_validated_parts(
        config: &'a ModelConfig,
        weights: &'a QwenWeights,
        dispatch: Dispatch,
        pool: Option<&'a ThreadPool>,
    ) -> Self {
        Self {
            config,
            weights,
            dispatch,
            pool,
        }
    }

    pub(crate) fn config(&self) -> &'a ModelConfig {
        self.config
    }

    /// Process a nonempty suffix and publish its K/V entries only after the
    /// complete forward pass, including the output projection, succeeds.
    pub(crate) fn prefill_chunk(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()> {
        self.forward(tokens, cache, scratch, logits, true, None, &mut |_, _| Ok(()))
    }

    /// Verify a whole candidate chunk and return the greedy next token after
    /// each position. Model layers run once on the full chunk; the tied output
    /// projection runs on reusable, bounded tiles of at most four positions.
    /// The last position's complete logits are also copied into `logits`.
    pub(crate) fn prefill_chunk_greedy_all(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
        predictions: &mut [u32],
    ) -> Result<()> {
        if predictions.len() != tokens.len() {
            return Err(Error::InvalidTensor(format!(
                "prediction output length is {}, expected {}",
                predictions.len(),
                tokens.len()
            )));
        }
        self.forward(tokens, cache, scratch, logits, true, Some(predictions), &mut |_, _| Ok(()))
    }

    /// Process a prompt chunk whose logits are not consumed by the caller.
    pub(crate) fn prefill_chunk_cache_only(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()> {
        self.forward(tokens, cache, scratch, logits, false, None, &mut |_, _| Ok(()))
    }

    /// Run prefill while exposing selected allocation-free diagnostic views.
    /// An observer error aborts the cache transaction.
    pub(crate) fn prefill_chunk_observed<F>(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
        observer: &mut F,
    ) -> Result<()>
    where
        F: FnMut(ForwardPoint, &[f32]) -> Result<()>,
    {
        self.forward(tokens, cache, scratch, logits, true, None, observer)
    }

    /// Process exactly one token at the current committed cache position.
    pub(crate) fn decode_one(
        &self,
        token: u32,
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
    ) -> Result<()> {
        self.forward(
            std::slice::from_ref(&token),
            cache,
            scratch,
            logits,
            true,
            None,
            &mut |_, _| Ok(()),
        )
    }

    fn forward<F>(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        scratch: &mut Scratch,
        logits: &mut [f32],
        compute_logits: bool,
        predictions: Option<&mut [u32]>,
        observer: &mut F,
    ) -> Result<()>
    where
        F: FnMut(ForwardPoint, &[f32]) -> Result<()>,
    {
        self.preflight(tokens, cache, scratch, logits)?;

        let config = self.config;
        let token_count = tokens.len();
        let hidden_size = config.hidden_size();
        let query_width = config.query_width();
        let key_value_width = config.key_value_width();
        let intermediate_size = config.intermediate_size();
        let buffers = scratch.prepare(token_count)?;
        preflight_buffers(config, token_count, cache.capacity(), &buffers)?;
        if predictions.is_some() {
            const HEAD_TILE: usize = 4;
            let tile_len = token_count.min(HEAD_TILE).checked_mul(config.vocab_size()).ok_or_else(|| {
                Error::InvalidTensor("verification head tile size overflows usize".into())
            })?;
            if buffers.verification_logits.len() < tile_len {
                buffers.verification_logits.try_reserve_exact(tile_len - buffers.verification_logits.len())
                    .map_err(|error| Error::InvalidConfig(format!(
                        "could not allocate verification logits: {error}"
                    )))?;
                buffers.verification_logits.resize(tile_len, 0.0);
            }
        }

        for (&token, row) in tokens
            .iter()
            .zip(buffers.hidden.chunks_exact_mut(hidden_size))
        {
            let token = token as usize;
            let start = token * hidden_size;
            row.copy_from_slice(&self.weights.embedding[start..start + hidden_size]);
        }
        observer(ForwardPoint::Embedding, buffers.hidden)?;

        let mut reservation = cache.reserve(token_count)?;
        let start_position = reservation.start_position();
        let end_position = reservation.end_position();
        if self.dispatch != Dispatch::Scalar {
            prepared_rope::prepare(
                start_position,
                config.head_dim(),
                config.rope_theta(),
                buffers.rope_cos,
                buffers.rope_sin,
            )?;
        }

        for (layer_index, layer) in self.weights.layers.iter().enumerate() {
            buffers.residual.copy_from_slice(buffers.hidden);
            rms_norm(
                buffers.hidden,
                &layer.input_norm,
                config.rms_norm_eps(),
                buffers.normalized,
            )?;

            project(
                self.dispatch,
                self.pool,
                buffers.normalized,
                token_count,
                hidden_size,
                &layer.query,
                query_width,
                buffers.query,
            )?;
            project(
                self.dispatch,
                self.pool,
                buffers.normalized,
                token_count,
                hidden_size,
                &layer.key,
                key_value_width,
                buffers.key,
            )?;
            project(
                self.dispatch,
                self.pool,
                buffers.normalized,
                token_count,
                hidden_size,
                &layer.value,
                key_value_width,
                buffers.value,
            )?;

            rms_norm(
                buffers.query,
                &layer.query_norm,
                config.rms_norm_eps(),
                buffers.attention,
            )?;
            buffers.query.copy_from_slice(buffers.attention);
            rms_norm(
                buffers.key,
                &layer.key_norm,
                config.rms_norm_eps(),
                &mut buffers.attention[..key_value_width * token_count],
            )?;
            buffers
                .key
                .copy_from_slice(&buffers.attention[..key_value_width * token_count]);

            if self.dispatch == Dispatch::Scalar {
                for token_index in 0..token_count {
                    let position = start_position + token_index;
                    let query_start = token_index * query_width;
                    let key_start = token_index * key_value_width;
                    apply_rope(
                        &mut buffers.query[query_start..query_start + query_width],
                        std::slice::from_ref(&position),
                        config.num_attention_heads(),
                        config.head_dim(),
                        config.rope_theta(),
                    )?;
                    apply_rope(
                        &mut buffers.key[key_start..key_start + key_value_width],
                        std::slice::from_ref(&position),
                        config.num_key_value_heads(),
                        config.head_dim(),
                        config.rope_theta(),
                    )?;
                }
            } else {
                prepared_rope::apply(
                    buffers.query,
                    config.num_attention_heads(),
                    config.head_dim(),
                    buffers.rope_cos,
                    buffers.rope_sin,
                )?;
                prepared_rope::apply(
                    buffers.key,
                    config.num_key_value_heads(),
                    config.head_dim(),
                    buffers.rope_cos,
                    buffers.rope_sin,
                )?;
            }

            {
                let (candidate_keys, candidate_values) =
                    reservation.layer_candidate_mut(layer_index)?;
                candidate_keys.copy_from_slice(buffers.key);
                candidate_values.copy_from_slice(buffers.value);
            }
            let attention = |query: &[f32], keys: &[f32], values: &[f32],
                             scores: &mut [f32], output: &mut [f32]| {
                if self.dispatch == Dispatch::Scalar {
                    causal_gqa(query, keys, values, token_count, end_position,
                        config.num_attention_heads(), config.num_key_value_heads(),
                        config.head_dim(), start_position, scores, output)
                } else {
                    threaded_causal_gqa(self.pool.expect("validated CPU pool"),
                        query, keys, values, token_count, end_position,
                        config.num_attention_heads(), config.num_key_value_heads(),
                        config.head_dim(), start_position, scores, output)
                }
            };
            attention(
                buffers.query,
                reservation.layer_keys(layer_index)?,
                reservation.layer_values(layer_index)?,
                buffers.scores,
                buffers.attention,
            )?;
            project(
                self.dispatch,
                self.pool,
                buffers.attention,
                token_count,
                query_width,
                &layer.output,
                hidden_size,
                buffers.normalized,
            )?;
            add_residual(buffers.residual, buffers.normalized, buffers.hidden)?;

            buffers.residual.copy_from_slice(buffers.hidden);
            rms_norm(
                buffers.hidden,
                &layer.post_attention_norm,
                config.rms_norm_eps(),
                buffers.normalized,
            )?;
            project(
                self.dispatch,
                self.pool,
                buffers.normalized,
                token_count,
                hidden_size,
                &layer.gate,
                intermediate_size,
                buffers.gate,
            )?;
            project(
                self.dispatch,
                self.pool,
                buffers.normalized,
                token_count,
                hidden_size,
                &layer.up,
                intermediate_size,
                buffers.up,
            )?;
            for (index, (gate, &up)) in buffers.gate.iter_mut().zip(&*buffers.up).enumerate() {
                *gate = silu(*gate) * up;
                if !gate.is_finite() {
                    return Err(Error::Numeric(format!(
                        "SwiGLU produced a non-finite value at element {index}"
                    )));
                }
            }
            project(
                self.dispatch,
                self.pool,
                buffers.gate,
                token_count,
                intermediate_size,
                &layer.down,
                hidden_size,
                buffers.normalized,
            )?;
            add_residual(buffers.residual, buffers.normalized, buffers.hidden)?;
            observer(ForwardPoint::LayerOutput(layer_index), buffers.hidden)?;
        }

        if !compute_logits {
            reservation.commit();
            return Ok(());
        }
        rms_norm(
            buffers.hidden,
            &self.weights.final_norm,
            config.rms_norm_eps(),
            buffers.normalized,
        )?;
        observer(ForwardPoint::FinalNorm, buffers.normalized)?;
        let embedding = MatrixRef::new(&self.weights.embedding, config.vocab_size(), hidden_size)?;
        if let Some(predictions) = predictions {
            const HEAD_TILE: usize = 4;
            for (tile_index, output_tokens) in predictions.chunks_mut(HEAD_TILE).enumerate() {
                let first = tile_index * HEAD_TILE;
                let count = output_tokens.len();
                let input = &buffers.normalized[first * hidden_size..(first + count) * hidden_size];
                let tile_logits = &mut buffers.verification_logits[..count * config.vocab_size()];
                project(self.dispatch, self.pool, input, count, hidden_size,
                    &self.weights.embedding, config.vocab_size(), tile_logits)?;
                for (token, row) in output_tokens.iter_mut().zip(tile_logits.chunks_exact(config.vocab_size())) {
                    *token = SamplingConfig::Greedy.sample(row)?;
                }
                if first + count == token_count {
                    buffers.logits.copy_from_slice(
                        &tile_logits[(count - 1) * config.vocab_size()..]
                    );
                }
            }
        } else {
            let final_hidden = &buffers.normalized[(token_count - 1) * hidden_size..];
            match self.dispatch {
                Dispatch::Scalar => gemv(embedding, final_hidden, buffers.logits)?,
                Dispatch::Threaded | Dispatch::Optimized => threaded_gemv(
                    self.pool.expect("parallel dispatch pool was validated"),
                    self.dispatch == Dispatch::Optimized,
                    embedding,
                    final_hidden,
                    buffers.logits,
                )?,
            }
        }
        if let Some(index) = buffers.logits.iter().position(|value| !value.is_finite()) {
            return Err(Error::Numeric(format!(
                "output projection produced a non-finite logit at token {index}"
            )));
        }
        observer(ForwardPoint::Logits, buffers.logits)?;
        logits.copy_from_slice(buffers.logits);
        reservation.commit();
        Ok(())
    }

    fn preflight(
        &self,
        tokens: &[u32],
        cache: &KvCache,
        scratch: &Scratch,
        logits: &[f32],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::InvalidToken("forward input must be nonempty".into()));
        }
        if let Some((index, token)) = tokens
            .iter()
            .copied()
            .enumerate()
            .find(|(_, token)| (*token as usize) >= self.config.vocab_size())
        {
            return Err(Error::InvalidToken(format!(
                "token ID {token} at input index {index} is outside vocabulary 0..{}",
                self.config.vocab_size()
            )));
        }
        if logits.len() != self.config.vocab_size() {
            return Err(Error::InvalidTensor(format!(
                "logit output length is {}, expected {}",
                logits.len(),
                self.config.vocab_size()
            )));
        }
        if cache.layers() != self.config.num_hidden_layers()
            || cache.kv_heads() != self.config.num_key_value_heads()
            || cache.head_dim() != self.config.head_dim()
        {
            return Err(Error::InvalidState(format!(
                "KV cache shape [{}, {}, {}] does not match model [{}, {}, {}]",
                cache.layers(),
                cache.kv_heads(),
                cache.head_dim(),
                self.config.num_hidden_layers(),
                self.config.num_key_value_heads(),
                self.config.head_dim()
            )));
        }
        if cache.capacity() > self.config.max_position_embeddings() {
            return Err(Error::InvalidState(format!(
                "KV cache capacity {} exceeds model position limit {}",
                cache.capacity(),
                self.config.max_position_embeddings()
            )));
        }
        if scratch.context_capacity() != cache.capacity() {
            return Err(Error::InvalidState(format!(
                "scratch context capacity {} does not match KV cache capacity {}",
                scratch.context_capacity(),
                cache.capacity()
            )));
        }
        if scratch.logits_len() != self.config.vocab_size() {
            return Err(Error::InvalidState(format!(
                "scratch logit width {} does not match vocabulary {}",
                scratch.logits_len(),
                self.config.vocab_size()
            )));
        }
        if tokens.len() > scratch.max_chunk_len() {
            return Err(Error::CapacityExceeded {
                requested: tokens.len(),
                available: scratch.max_chunk_len(),
            });
        }
        let end = cache
            .len()
            .checked_add(tokens.len())
            .ok_or(Error::CapacityExceeded {
                requested: usize::MAX,
                available: cache.capacity(),
            })?;
        if end > cache.capacity() {
            return Err(Error::CapacityExceeded {
                requested: end,
                available: cache.capacity(),
            });
        }
        Ok(())
    }
}

fn preflight_buffers(
    config: &ModelConfig,
    tokens: usize,
    context_capacity: usize,
    buffers: &ScratchBuffers<'_>,
) -> Result<()> {
    let expected = [
        (
            "hidden",
            buffers.hidden.len(),
            tokens * config.hidden_size(),
        ),
        (
            "residual",
            buffers.residual.len(),
            tokens * config.hidden_size(),
        ),
        (
            "normalized",
            buffers.normalized.len(),
            tokens * config.hidden_size(),
        ),
        ("query", buffers.query.len(), tokens * config.query_width()),
        ("key", buffers.key.len(), tokens * config.key_value_width()),
        (
            "value",
            buffers.value.len(),
            tokens * config.key_value_width(),
        ),
        (
            "attention",
            buffers.attention.len(),
            tokens * config.query_width(),
        ),
        (
            "gate",
            buffers.gate.len(),
            tokens * config.intermediate_size(),
        ),
        ("up", buffers.up.len(), tokens * config.intermediate_size()),
        ("RoPE cosine", buffers.rope_cos.len(), tokens * config.head_dim() / 2),
        ("RoPE sine", buffers.rope_sin.len(), tokens * config.head_dim() / 2),
    ];
    if let Some((name, actual, wanted)) = expected.into_iter().find(|(_, a, w)| a != w) {
        return Err(Error::InvalidState(format!(
            "scratch {name} length {actual} does not match required {wanted}"
        )));
    }
    if buffers.scores.len() < context_capacity {
        return Err(Error::InvalidState(format!(
            "scratch score length {} is smaller than context capacity {context_capacity}",
            buffers.scores.len()
        )));
    }
    if buffers.logits.len() != config.vocab_size() {
        return Err(Error::InvalidState(
            "scratch logits have the wrong width".into(),
        ));
    }
    Ok(())
}

fn project(
    dispatch: Dispatch,
    pool: Option<&ThreadPool>,
    input: &[f32],
    rows: usize,
    input_width: usize,
    weights: &[f32],
    output_width: usize,
    output: &mut [f32],
) -> Result<()> {
    let input = MatrixRef::new(input, rows, input_width)?;
    let weights = MatrixRef::new(weights, output_width, input_width)?;
    match dispatch {
        Dispatch::Scalar => gemm(input, weights, output),
        Dispatch::Threaded | Dispatch::Optimized => threaded_gemm(
            pool.expect("parallel dispatch pool was validated"),
            dispatch == Dispatch::Optimized,
            input,
            weights,
            output,
        ),
    }
}

fn validate_pool(dispatch: Dispatch, pool: Option<&ThreadPool>) -> Result<()> {
    if dispatch != Dispatch::Scalar && pool.is_none() {
        return Err(Error::InvalidConfig(
            "parallel CPU dispatch requires a worker pool".into(),
        ));
    }
    Ok(())
}

fn add_residual(residual: &[f32], branch: &[f32], output: &mut [f32]) -> Result<()> {
    if residual.len() != branch.len() || output.len() != residual.len() {
        return Err(Error::InvalidTensor(
            "residual addition shape mismatch".into(),
        ));
    }
    for (index, ((destination, &left), &right)) in
        output.iter_mut().zip(residual).zip(branch).enumerate()
    {
        let value = left + right;
        if !value.is_finite() {
            return Err(Error::Numeric(format!(
                "residual addition produced a non-finite value at element {index}"
            )));
        }
        *destination = value;
    }
    Ok(())
}

fn validate_weights(config: &ModelConfig, weights: &QwenWeights) -> Result<()> {
    require_weight(
        "embedding",
        &weights.embedding,
        weight_product("embedding", config.vocab_size(), config.hidden_size())?,
    )?;
    require_weight("final norm", &weights.final_norm, config.hidden_size())?;
    if weights.layers.len() != config.num_hidden_layers() {
        return Err(Error::InvalidTensor(format!(
            "model has {} weight layers, expected {}",
            weights.layers.len(),
            config.num_hidden_layers()
        )));
    }
    use rayon::prelude::*;
    weights.layers.par_iter().enumerate().try_for_each(|(index, layer)| validate_layer(config, index, layer))
}

fn validate_layer(config: &ModelConfig, index: usize, layer: &LayerWeights) -> Result<()> {
    let hidden = config.hidden_size();
    let query = config.query_width();
    let kv = config.key_value_width();
    let intermediate = config.intermediate_size();
    let query_projection = weight_product("query projection", query, hidden)?;
    let kv_projection = weight_product("key/value projection", kv, hidden)?;
    let output_projection = weight_product("attention output projection", hidden, query)?;
    let up_projection = weight_product("MLP up projection", intermediate, hidden)?;
    let down_projection = weight_product("MLP down projection", hidden, intermediate)?;
    for (name, values, expected) in [
        ("input norm", &layer.input_norm, hidden),
        ("query", &layer.query, query_projection),
        ("key", &layer.key, kv_projection),
        ("value", &layer.value, kv_projection),
        ("query norm", &layer.query_norm, config.head_dim()),
        ("key norm", &layer.key_norm, config.head_dim()),
        ("output", &layer.output, output_projection),
        ("post-attention norm", &layer.post_attention_norm, hidden),
        ("gate", &layer.gate, up_projection),
        ("up", &layer.up, up_projection),
        ("down", &layer.down, down_projection),
    ] {
        require_weight(&format!("layer {index} {name}"), values, expected)?;
    }
    Ok(())
}

fn weight_product(name: &str, left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| Error::InvalidTensor(format!("{name} element count overflows usize")))
}

fn require_weight(name: &str, values: &[f32], expected: usize) -> Result<()> {
    if values.len() != expected {
        return Err(Error::InvalidTensor(format!(
            "{name} has {} elements, expected {expected}",
            values.len()
        )));
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(Error::InvalidTensor(format!(
            "{name} contains a non-finite value at element {index}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> ModelConfig {
        ModelConfig::from_json(
            br#"{
                "architectures":["Qwen3ForCausalLM"],"attention_bias":false,
                "attention_dropout":0.0,"bos_token_id":0,"eos_token_id":1,
                "head_dim":2,"hidden_act":"silu","hidden_size":4,
                "intermediate_size":6,"max_position_embeddings":8,
                "model_type":"qwen3","num_attention_heads":2,
                "num_hidden_layers":1,"num_key_value_heads":1,
                "rms_norm_eps":0.000001,"rope_scaling":null,
                "rope_theta":10000.0,"sliding_window":null,
                "tie_word_embeddings":true,"torch_dtype":"bfloat16",
                "use_sliding_window":false,"vocab_size":8
            }"#,
        )
        .unwrap()
    }

    fn weights(config: &ModelConfig) -> QwenWeights {
        let hidden = config.hidden_size();
        let query = config.query_width();
        let kv = config.key_value_width();
        let intermediate = config.intermediate_size();
        let sequence = |len: usize, scale: f32| {
            (0..len)
                .map(|index| (index % 7 + 1) as f32 * scale)
                .collect::<Vec<_>>()
        };
        QwenWeights {
            embedding: sequence(config.vocab_size() * hidden, 0.025),
            layers: vec![LayerWeights {
                input_norm: vec![1.0; hidden],
                query: sequence(query * hidden, 0.012),
                key: sequence(kv * hidden, 0.014),
                value: sequence(kv * hidden, 0.016),
                query_norm: vec![1.0; config.head_dim()],
                key_norm: vec![1.0; config.head_dim()],
                output: sequence(hidden * query, 0.011),
                post_attention_norm: vec![1.0; hidden],
                gate: sequence(intermediate * hidden, 0.009),
                up: sequence(intermediate * hidden, 0.008),
                down: sequence(hidden * intermediate, 0.007),
            }],
            final_norm: vec![1.0; hidden],
        }
    }

    fn cache(config: &ModelConfig) -> KvCache {
        KvCache::new(
            config.num_hidden_layers(),
            8,
            config.num_key_value_heads(),
            config.head_dim(),
        )
        .unwrap()
    }

    #[test]
    fn executes_complete_forward_and_commits_cache() {
        let config = config();
        let weights = weights(&config);
        let model = Qwen3::new(&config, &weights).unwrap();
        let mut cache = cache(&config);
        let mut scratch = Scratch::new(&config, 3, 8).unwrap();
        let mut logits = vec![f32::NAN; config.vocab_size()];

        model
            .prefill_chunk(&[2, 3, 4], &mut cache, &mut scratch, &mut logits)
            .unwrap();

        assert_eq!(cache.len(), 3);
        let expected = [
            0.267_841_37,
            0.439_328_5,
            0.365_538_54,
            0.352_167_8,
            0.463_235_74,
            0.286_476_08,
            0.560_932_9,
            0.267_841_37,
        ];
        for (&actual, &expected) in logits.iter().zip(&expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert!(
            cache
                .layer_keys(0)
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
        assert!(
            cache
                .layer_values(0)
                .unwrap()
                .iter()
                .any(|value| *value != 0.0)
        );
    }

    #[test]
    fn chunked_prefill_matches_incremental_decode() {
        let config = config();
        let weights = weights(&config);
        let model = Qwen3::new(&config, &weights).unwrap();
        let mut chunk_cache = cache(&config);
        let mut step_cache = cache(&config);
        let mut chunk_scratch = Scratch::new(&config, 2, 8).unwrap();
        let mut step_scratch = Scratch::new(&config, 1, 8).unwrap();
        let mut chunk_logits = vec![0.0; config.vocab_size()];
        let mut step_logits = vec![0.0; config.vocab_size()];

        model
            .prefill_chunk(
                &[2, 5],
                &mut chunk_cache,
                &mut chunk_scratch,
                &mut chunk_logits,
            )
            .unwrap();
        model
            .decode_one(2, &mut step_cache, &mut step_scratch, &mut step_logits)
            .unwrap();
        model
            .decode_one(5, &mut step_cache, &mut step_scratch, &mut step_logits)
            .unwrap();

        for (&chunk, &step) in chunk_logits.iter().zip(&step_logits) {
            assert!((chunk - step).abs() < 1e-5, "{chunk} != {step}");
        }
        assert_eq!(
            chunk_cache.layer_keys(0).unwrap(),
            step_cache.layer_keys(0).unwrap()
        );
        assert_eq!(
            chunk_cache.layer_values(0).unwrap(),
            step_cache.layer_values(0).unwrap()
        );
    }

    #[test]
    fn batched_greedy_predictions_match_incremental_decode_with_existing_cache() {
        let config = config();
        let weights = weights(&config);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for dispatch in [Dispatch::Scalar, Dispatch::Threaded, Dispatch::Optimized] {
            let model = Qwen3::new_with_dispatch(
                &config, &weights, dispatch,
                (dispatch != Dispatch::Scalar).then_some(&pool),
            ).unwrap();
            let mut batched_cache = cache(&config);
            let mut step_cache = cache(&config);
            let mut batched_scratch = Scratch::new(&config, 5, 8).unwrap();
            let mut step_scratch = Scratch::new(&config, 1, 8).unwrap();
            let mut batched_logits = vec![0.0; config.vocab_size()];
            let mut step_logits = vec![0.0; config.vocab_size()];
            model.decode_one(2, &mut batched_cache, &mut batched_scratch, &mut batched_logits).unwrap();
            model.decode_one(2, &mut step_cache, &mut step_scratch, &mut step_logits).unwrap();
            let tokens = [3, 4, 5, 6, 7];
            let mut predictions = [u32::MAX; 5];
            model.prefill_chunk_greedy_all(&tokens, &mut batched_cache, &mut batched_scratch,
                &mut batched_logits, &mut predictions).unwrap();
            for (&token, &prediction) in tokens.iter().zip(&predictions) {
                model.decode_one(token, &mut step_cache, &mut step_scratch, &mut step_logits).unwrap();
                assert_eq!(prediction, SamplingConfig::Greedy.sample(&step_logits).unwrap());
            }
            assert_eq!(batched_cache.len(), step_cache.len());
            for (batched, step) in batched_logits.iter().zip(&step_logits) {
                assert!((batched - step).abs() < 1e-5);
            }
            assert_eq!(batched_cache.layer_keys(0).unwrap(), step_cache.layer_keys(0).unwrap());
        }
    }

    #[test]
    fn batched_greedy_rejects_wrong_prediction_shape_before_cache_write() {
        let config = config();
        let weights = weights(&config);
        let model = Qwen3::new(&config, &weights).unwrap();
        let mut cache = cache(&config);
        let mut scratch = Scratch::new(&config, 3, 8).unwrap();
        let mut logits = vec![42.0; config.vocab_size()];
        let mut predictions = [99; 2];
        assert!(matches!(model.prefill_chunk_greedy_all(&[2, 3, 4], &mut cache, &mut scratch,
            &mut logits, &mut predictions), Err(Error::InvalidTensor(_))));
        assert_eq!(cache.len(), 0);
        assert_eq!(logits, vec![42.0; config.vocab_size()]);
        assert_eq!(predictions, [99; 2]);
    }

    #[test]
    fn prepared_rope_forward_matches_scalar_for_prefill_and_decode() {
        let config = config();
        let weights = weights(&config);
        let scalar = Qwen3::new(&config, &weights).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut expected_cache = cache(&config);
        let mut expected_scratch = Scratch::new(&config, 3, 8).unwrap();
        let mut expected_logits = vec![0.; config.vocab_size()];
        scalar
            .prefill_chunk(
                &[2, 3, 4],
                &mut expected_cache,
                &mut expected_scratch,
                &mut expected_logits,
            )
            .unwrap();
        scalar
            .decode_one(
                5,
                &mut expected_cache,
                &mut expected_scratch,
                &mut expected_logits,
            )
            .unwrap();
        for dispatch in [Dispatch::Threaded, Dispatch::Optimized] {
            let model = Qwen3::new_with_dispatch(&config, &weights, dispatch, Some(&pool)).unwrap();
            let mut actual_cache = cache(&config);
            let mut scratch = Scratch::new(&config, 3, 8).unwrap();
            let mut logits = vec![0.; config.vocab_size()];
            model
                .prefill_chunk(&[2, 3, 4], &mut actual_cache, &mut scratch, &mut logits)
                .unwrap();
            model
                .decode_one(5, &mut actual_cache, &mut scratch, &mut logits)
                .unwrap();
            assert_eq!(actual_cache.len(), expected_cache.len());
            for (actual, expected) in actual_cache
                .layer_keys(0)
                .unwrap()
                .iter()
                .zip(expected_cache.layer_keys(0).unwrap())
            {
                assert!((actual - expected).abs() < 1e-6);
            }
            for (actual, expected) in logits.iter().zip(&expected_logits) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    #[ignore = "explicit repository-local full-checkpoint CPU differential"]
    fn full_checkpoint_cpu_dispatch_differential() {
        use crate::loader::safetensors::SafeTensors;
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("checkpoints/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca");
        let c = ModelConfig::from_json(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
        let bytes = std::fs::read(directory.join("model.safetensors")).unwrap();
        let weights = QwenWeights::from_checkpoint(&c, &SafeTensors::parse(&bytes).unwrap()).unwrap();
        drop(bytes);
        let prompt = [785, 6864, 315, 9822, 374];
        let make_cache = || KvCache::new(c.num_hidden_layers(), 64,
            c.num_key_value_heads(), c.head_dim()).unwrap();
        let scalar = Qwen3::new(&c, &weights).unwrap();
        let mut cache = make_cache();
        let mut scratch = Scratch::new(&c, prompt.len(), 64).unwrap();
        let mut logits = vec![0.; c.vocab_size()];
        scalar.prefill_chunk(&prompt, &mut cache, &mut scratch, &mut logits).unwrap();
        let mut references = vec![logits.clone()];
        let mut generated = vec![SamplingConfig::Greedy.sample(&logits).unwrap()];
        for _ in 0..3 {
            scalar.decode_one(*generated.last().unwrap(), &mut cache, &mut scratch, &mut logits).unwrap();
            generated.push(SamplingConfig::Greedy.sample(&logits).unwrap());
            references.push(logits.clone());
        }
        for (dispatch, threads) in [(Dispatch::Threaded, 4), (Dispatch::Optimized, 1),
            (Dispatch::Optimized, 4), (Dispatch::Optimized, 8)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let model = Qwen3::new_with_dispatch(&c, &weights, dispatch, Some(&pool)).unwrap();
            let mut cache = make_cache();
            let mut scratch = Scratch::new(&c, prompt.len(), 64).unwrap();
            model.prefill_chunk(&prompt, &mut cache, &mut scratch, &mut logits).unwrap();
            let mut max_error = 0f32;
            for step in 0..references.len() {
                if step > 0 {
                    model.decode_one(generated[step - 1], &mut cache, &mut scratch, &mut logits).unwrap();
                }
                assert_eq!(SamplingConfig::Greedy.sample(&logits).unwrap(), generated[step]);
                for (&a, &e) in logits.iter().zip(&references[step]) {
                    max_error = max_error.max((a - e).abs());
                    if dispatch == Dispatch::Threaded {
                        assert_eq!(a.to_bits(), e.to_bits());
                    } else {
                        // Existing fixture's final-token-logit tolerance, not a
                        // new or relaxed numerical acceptance contract.
                        assert!((a - e).abs() <= 2e-4 + 2e-4 * e.abs(), "{dispatch:?}/{threads}, step {step}: {a} != {e}");
                    }
                }
            }
            println!("full-checkpoint CPU {dispatch:?}/{threads} max_abs_logit_error={max_error:.8} greedy={generated:?}");
        }
    }

    #[test]
    fn cache_only_chunks_skip_head_but_preserve_final_logits() {
        let config = config();
        let weights = weights(&config);
        let model = Qwen3::new(&config, &weights).unwrap();
        let mut full_cache = cache(&config);
        let mut chunk_cache = cache(&config);
        let mut full_scratch = Scratch::new(&config, 5, 8).unwrap();
        let mut chunk_scratch = Scratch::new(&config, 2, 8).unwrap();
        let mut full_logits = vec![0.0; config.vocab_size()];
        let mut chunk_logits = vec![123.0; config.vocab_size()];
        model
            .prefill_chunk(
                &[2, 3, 4, 5, 6],
                &mut full_cache,
                &mut full_scratch,
                &mut full_logits,
            )
            .unwrap();
        model
            .prefill_chunk_cache_only(
                &[2, 3],
                &mut chunk_cache,
                &mut chunk_scratch,
                &mut chunk_logits,
            )
            .unwrap();
        assert_eq!(chunk_logits, vec![123.0; config.vocab_size()]);
        model
            .prefill_chunk_cache_only(
                &[4, 5],
                &mut chunk_cache,
                &mut chunk_scratch,
                &mut chunk_logits,
            )
            .unwrap();
        model
            .prefill_chunk(
                &[6],
                &mut chunk_cache,
                &mut chunk_scratch,
                &mut chunk_logits,
            )
            .unwrap();
        assert_eq!(chunk_cache.len(), 5);
        for (actual, expected) in chunk_logits.iter().zip(full_logits) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn numerical_failure_after_candidate_write_rolls_back_length() {
        let config = config();
        let mut weights = weights(&config);
        weights.layers[0].output.fill(f32::MAX);
        let model = Qwen3::new(&config, &weights).unwrap();
        let mut cache = cache(&config);
        let mut scratch = Scratch::new(&config, 1, 8).unwrap();
        let mut logits = vec![0.0; config.vocab_size()];

        let error = model
            .decode_one(2, &mut cache, &mut scratch, &mut logits)
            .unwrap_err();

        assert!(matches!(error, Error::Numeric(_)));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn rejects_external_shapes_and_tokens_before_cache_writes() {
        let config = config();
        let weights = weights(&config);
        let model = Qwen3::new(&config, &weights).unwrap();
        let mut cache = cache(&config);
        let mut scratch = Scratch::new(&config, 1, 8).unwrap();

        let mut short_logits = vec![0.0; config.vocab_size() - 1];
        assert!(matches!(
            model.decode_one(2, &mut cache, &mut scratch, &mut short_logits),
            Err(Error::InvalidTensor(_))
        ));
        let mut logits = vec![0.0; config.vocab_size()];
        assert!(matches!(
            model.decode_one(8, &mut cache, &mut scratch, &mut logits),
            Err(Error::InvalidToken(_))
        ));
        assert!(matches!(
            model.prefill_chunk(&[], &mut cache, &mut scratch, &mut logits),
            Err(Error::InvalidToken(_))
        ));
        assert_eq!(cache.len(), 0);

        let mut wrong_cache = KvCache::new(1, 8, 2, 2).unwrap();
        assert!(matches!(
            model.decode_one(2, &mut wrong_cache, &mut scratch, &mut logits),
            Err(Error::InvalidState(_))
        ));
        let mut short_scratch = Scratch::new(&config, 1, 4).unwrap();
        assert!(matches!(
            model.decode_one(2, &mut cache, &mut short_scratch, &mut logits),
            Err(Error::InvalidState(_))
        ));
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn checked_construction_rejects_malformed_weights() {
        let config = config();
        let mut malformed = weights(&config);
        malformed.layers[0].query.pop();
        assert!(matches!(
            Qwen3::new(&config, &malformed),
            Err(Error::InvalidTensor(_))
        ));

        let mut non_finite = weights(&config);
        non_finite.final_norm[0] = f32::NAN;
        assert!(matches!(
            Qwen3::new(&config, &non_finite),
            Err(Error::InvalidTensor(_))
        ));
    }
}
