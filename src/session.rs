//! Stateful cached generation over one immutable model.

use crate::cache::KvCache;
use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::model::qwen3::Qwen3;
use crate::sampler::SamplingConfig;
use crate::scratch::Scratch;
use crate::tokenizer::TokenId;
use std::fmt;
use std::collections::VecDeque;

#[derive(Debug)]
enum BackendState<'a> {
    Cpu {
        model: Qwen3<'a>,
        cache: KvCache,
        scratch: Scratch,
    },
    #[cfg(feature = "vulkan")]
    Vulkan {
        model: &'a crate::backend::vulkan::VulkanModel,
        state: crate::backend::vulkan::VulkanState,
    },
}

/// Token-selection and stopping policy fixed for one generation run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationConfig {
    /// Policy used to select the next token from model logits.
    pub sampling: SamplingConfig,
    /// Maximum number of non-stop tokens returned by the session.
    pub max_new_tokens: usize,
    /// Token IDs that finish generation without being returned to the caller.
    pub stop_token_ids: Vec<TokenId>,
}

impl GenerationConfig {
    /// Construct a deterministic greedy policy with no configured stop IDs.
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            sampling: SamplingConfig::Greedy,
            max_new_tokens,
            stop_token_ids: Vec::new(),
        }
    }
}

/// Allocation and generation limits for a [`Session`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionOptions {
    /// Maximum number of input positions that may be committed to the KV cache.
    pub context_capacity: usize,
    /// Largest prompt chunk processed by one model invocation.
    pub max_prefill_chunk_size: usize,
    /// Sampling and stopping policy for the run.
    pub generation: GenerationConfig,
}

impl SessionOptions {
    /// Construct session options with explicit cache and prefill limits.
    pub fn new(
        context_capacity: usize,
        max_prefill_chunk_size: usize,
        generation: GenerationConfig,
    ) -> Self {
        Self {
            context_capacity,
            max_prefill_chunk_size,
            generation,
        }
    }
}

/// Bounded prompt/history n-gram drafting for greedy generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpeculativeNgramConfig {
    pub ngram_size: usize,
    pub max_draft_tokens: usize,
    pub search_window: usize,
}

impl Default for SpeculativeNgramConfig {
    fn default() -> Self {
        Self { ngram_size: 2, max_draft_tokens: 4, search_window: 2_048 }
    }
}

/// Why a generation run finished.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    /// A configured stop token was selected. The token was not emitted.
    StopToken(TokenId),
    /// The requested number of emitted tokens was reached.
    MaxNewTokens,
    /// Continuing would require an input position beyond the cache capacity.
    ContextLimit,
}

impl fmt::Display for StopReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StopToken(token) => write!(formatter, "stop token {}", token.get()),
            Self::MaxNewTokens => formatter.write_str("maximum new tokens"),
            Self::ContextLimit => formatter.write_str("context limit"),
        }
    }
}

/// Result of advancing generation by one step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Step {
    /// A generated token that should be decoded or otherwise consumed.
    Token(TokenId),
    /// The terminal state of this run.
    Finished(StopReason),
}

/// A snapshot of a session's logical generation state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionStats {
    prompt_tokens: usize,
    emitted_tokens: usize,
    sampled_tokens: usize,
    committed_tokens: usize,
    context_capacity: usize,
    pending_token: Option<TokenId>,
    stop_reason: Option<StopReason>,
    speculative_proposed_tokens: usize,
    speculative_accepted_tokens: usize,
    speculative_verification_rounds: usize,
}

impl SessionStats {
    pub fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    pub fn emitted_tokens(&self) -> usize {
        self.emitted_tokens
    }

    pub fn sampled_tokens(&self) -> usize {
        self.sampled_tokens
    }

    pub fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }

    pub fn context_capacity(&self) -> usize {
        self.context_capacity
    }

    pub fn pending_token(&self) -> Option<TokenId> {
        self.pending_token
    }

    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop_reason
    }

    pub fn speculative_proposed_tokens(&self) -> usize { self.speculative_proposed_tokens }
    pub fn speculative_accepted_tokens(&self) -> usize { self.speculative_accepted_tokens }
    pub fn speculative_verification_rounds(&self) -> usize { self.speculative_verification_rounds }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State {
    Empty,
    Ready,
    Finished(StopReason),
}

/// Mutable state for one cached, batch-size-one generation run.
///
/// The cache counts tokens already processed by the model. A returned token is
/// held as pending until the following call, so emitting `G >= 1` tokens after a
/// prompt of length `P` consumes exactly `P + G - 1` cache positions.
#[derive(Debug)]
pub struct Session<'a> {
    backend: BackendState<'a>,
    config: &'a ModelConfig,
    logits: Vec<f32>,
    next_greedy: Option<u32>,
    input_tokens: Vec<u32>,
    history: Vec<TokenId>,
    options: SessionOptions,
    state: State,
    prompt_tokens: usize,
    emitted_tokens: usize,
    sampled_tokens: usize,
    logical_committed: usize,
    pending_token: Option<TokenId>,
    speculative_ngram: Option<SpeculativeNgramConfig>,
    draft_tokens: Vec<TokenId>,
    verification_predictions: Vec<u32>,
    verified_output: VecDeque<TokenId>,
    speculative_proposed_tokens: usize,
    speculative_accepted_tokens: usize,
    speculative_verification_rounds: usize,
}

impl<'a> Session<'a> {
    /// Prepare reusable storage for a session over `model`.
    pub(crate) fn new(model: Qwen3<'a>, options: SessionOptions) -> Result<Self> {
        validate_options(model.config(), &options)?;
        let config = model.config();
        let cache = KvCache::new(
            config.num_hidden_layers(),
            options.context_capacity,
            config.num_key_value_heads(),
            config.head_dim(),
        )?;
        let scratch = Scratch::new(
            config,
            options.max_prefill_chunk_size,
            options.context_capacity,
        )?;
        let logits = try_zeroed(config.vocab_size(), "session logits")?;
        let mut input_tokens = Vec::new();
        input_tokens
            .try_reserve_exact(options.max_prefill_chunk_size)
            .map_err(|error| {
                Error::InvalidConfig(format!("could not allocate prefill token buffer: {error}"))
            })?;
        let history_capacity = options.context_capacity.checked_add(1).ok_or_else(|| {
            Error::InvalidConfig("session token-history capacity overflows usize".into())
        })?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(history_capacity)
            .map_err(|error| {
                Error::InvalidConfig(format!("could not allocate session token history: {error}"))
            })?;

        Ok(Self {
            backend: BackendState::Cpu {
                model,
                cache,
                scratch,
            },
            config,
            logits,
            next_greedy: None,
            input_tokens,
            history,
            options,
            state: State::Empty,
            prompt_tokens: 0,
            emitted_tokens: 0,
            sampled_tokens: 0,
            logical_committed: 0,
            pending_token: None,
            speculative_ngram: None,
            draft_tokens: Vec::new(),
            verification_predictions: Vec::new(),
            verified_output: VecDeque::new(),
            speculative_proposed_tokens: 0,
            speculative_accepted_tokens: 0,
            speculative_verification_rounds: 0,
        })
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn new_vulkan(
        model: &'a crate::backend::vulkan::VulkanModel,
        config: &'a ModelConfig,
        options: SessionOptions,
    ) -> Result<Self> {
        validate_options(config, &options)?;
        let state = model.state(options.context_capacity)?;
        let logits = try_zeroed(config.vocab_size(), "session logits")?;
        let mut input_tokens = Vec::new();
        input_tokens
            .try_reserve_exact(options.max_prefill_chunk_size)
            .map_err(|e| {
                Error::InvalidConfig(format!("could not allocate prefill token buffer: {e}"))
            })?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(
                options.context_capacity.checked_add(1).ok_or_else(|| {
                    Error::InvalidConfig("session history capacity overflow".into())
                })?,
            )
            .map_err(|e| {
                Error::InvalidConfig(format!("could not allocate session history: {e}"))
            })?;
        Ok(Self {
            backend: BackendState::Vulkan { model, state },
            config,
            logits,
            next_greedy: None,
            input_tokens,
            history,
            options,
            state: State::Empty,
            prompt_tokens: 0,
            emitted_tokens: 0,
            sampled_tokens: 0,
            logical_committed: 0,
            pending_token: None,
            speculative_ngram: None,
            draft_tokens: Vec::new(),
            verification_predictions: Vec::new(),
            verified_output: VecDeque::new(),
            speculative_proposed_tokens: 0,
            speculative_accepted_tokens: 0,
            speculative_verification_rounds: 0,
        })
    }

    /// Enable bounded n-gram drafting before the first prefill.
    pub fn enable_speculative_ngram(&mut self, config: SpeculativeNgramConfig) -> Result<()> {
        if self.state != State::Empty {
            return Err(Error::InvalidState("enable speculation before prefill".into()));
        }
        if config.ngram_size == 0 || config.max_draft_tokens == 0 || config.search_window == 0 {
            return Err(Error::InvalidConfig("speculative n-gram settings must be nonzero".into()));
        }
        if config.max_draft_tokens > 32 || config.ngram_size > 16 || config.search_window > 65_536 {
            return Err(Error::InvalidConfig("speculative n-gram settings exceed supported bounds".into()));
        }
        self.draft_tokens.try_reserve(config.max_draft_tokens).map_err(|error| {
            Error::InvalidConfig(format!("could not allocate draft tokens: {error}"))
        })?;
        self.verification_predictions.try_reserve(config.max_draft_tokens + 1).map_err(|error| {
            Error::InvalidConfig(format!("could not allocate verification predictions: {error}"))
        })?;
        self.verified_output.try_reserve(config.max_draft_tokens + 1).map_err(|error| {
            Error::InvalidConfig(format!("could not allocate verified tokens: {error}"))
        })?;
        self.speculative_ngram = Some(config);
        Ok(())
    }

    /// Process a nonempty prompt and retain logits predicting its first output.
    ///
    /// Prefill is legal only for a new or reset session. If any internal chunk
    /// fails, the entire public operation returns the session to its empty state.
    pub fn prefill(&mut self, prompt: &[TokenId]) -> Result<()> {
        self.prefill_cancellable(prompt, || false).map(|_| ())
    }

    /// Prefill with cooperative cancellation between internal chunks.
    ///
    /// Returns `true` when ready to generate, or `false` when cancelled. On
    /// cancellation the session is empty and can be retried immediately. A
    /// running CPU/GPU chunk cannot be interrupted; no partial KV prefix is
    /// published. All validation and error semantics match [`Self::prefill`].
    pub fn prefill_cancellable(
        &mut self,
        prompt: &[TokenId],
        mut should_cancel: impl FnMut() -> bool,
    ) -> Result<bool> {
        if self.state != State::Empty {
            return Err(Error::InvalidState(
                "prefill requires a new or reset session".into(),
            ));
        }
        if prompt.is_empty() {
            return Err(Error::InvalidToken(
                "prefill prompt must be nonempty".into(),
            ));
        }
        if prompt.len() > self.options.context_capacity {
            return Err(Error::CapacityExceeded {
                requested: prompt.len(),
                available: self.options.context_capacity,
            });
        }
        let vocab_size = self.config.vocab_size();
        if let Some((index, token)) = prompt
            .iter()
            .copied()
            .enumerate()
            .find(|(_, token)| (token.get() as usize) >= vocab_size)
        {
            return Err(Error::InvalidToken(format!(
                "token ID {} at prompt index {index} is outside vocabulary 0..{vocab_size}",
                token.get()
            )));
        }

        let chunks = prompt.chunks(self.options.max_prefill_chunk_size);
        let chunk_count = chunks.len();
        for (chunk_index, chunk) in chunks.enumerate() {
            if should_cancel() {
                self.clear_logical_state();
                return Ok(false);
            }
            self.input_tokens.clear();
            self.input_tokens
                .extend(chunk.iter().map(|token| token.get()));
            let result = match &mut self.backend {
                BackendState::Cpu {
                    model,
                    cache,
                    scratch,
                } => {
                    if chunk_index + 1 == chunk_count {
                        model.prefill_chunk(&self.input_tokens, cache, scratch, &mut self.logits)
                    } else {
                        model.prefill_chunk_cache_only(
                            &self.input_tokens,
                            cache,
                            scratch,
                            &mut self.logits,
                        )
                    }
                }
                #[cfg(feature = "vulkan")]
                BackendState::Vulkan { model, state } => {
                    if chunk_index + 1 == chunk_count {
                        model.forward_greedy(state, &self.input_tokens)
                            .map(|token| self.next_greedy = Some(token))
                    } else {
                        model.forward_cache_only(state, &self.input_tokens)
                    }
                }
            };
            if let Err(error) = result {
                self.clear_logical_state();
                return Err(error);
            }
        }

        if should_cancel() {
            self.clear_logical_state();
            return Ok(false);
        }
        self.history.extend_from_slice(prompt);
        self.prompt_tokens = prompt.len();
        self.logical_committed = prompt.len();
        self.state = State::Ready;
        Ok(true)
    }

    /// Select or advance by one generated token.
    ///
    /// Stop tokens are sampled but never returned or appended to history/cache.
    /// Once finished, subsequent calls return the same reason without mutation.
    pub fn next_token(&mut self) -> Result<Step> {
        match self.state {
            State::Empty => {
                return Err(Error::InvalidState(
                    "next_token requires a successful prefill".into(),
                ));
            }
            State::Finished(reason) => return Ok(Step::Finished(reason)),
            State::Ready => {}
        }

        if self.emitted_tokens >= self.options.generation.max_new_tokens {
            return Ok(self.finish(StopReason::MaxNewTokens));
        }

        if let Some(token) = self.verified_output.pop_front() {
            return self.emit_verified(token);
        }

        if let Some(token) = self.pending_token {
            if self.committed_tokens() == self.options.context_capacity {
                return Ok(self.finish(StopReason::ContextLimit));
            }
            if self.speculative_ngram.is_some() && self.try_verify_ngram(token)? {
                let next = self.verified_output.pop_front().expect("verification produced a token");
                return self.emit_verified(next);
            }
            match &mut self.backend {
                BackendState::Cpu {
                    model,
                    cache,
                    scratch,
                } => model.decode_one(token.get(), cache, scratch, &mut self.logits)?,
                #[cfg(feature = "vulkan")]
                BackendState::Vulkan { model, state } => {
                    self.next_greedy = Some(model.forward_greedy(state, &[token.get()])?)
                }
            }
            // A failed decode leaves both the model cache and this pending token
            // unchanged, making a recoverable failure safe to retry.
            self.logical_committed += 1;
            self.pending_token = None;
        }

        let token = TokenId::new(match self.next_greedy.take() {
            Some(token) => token,
            None => self.options.generation.sampling.sample(&self.logits)?,
        });
        self.sampled_tokens += 1;
        if self.options.generation.stop_token_ids.contains(&token) {
            return Ok(self.finish(StopReason::StopToken(token)));
        }

        self.history.push(token);
        self.emitted_tokens += 1;
        self.pending_token = Some(token);
        Ok(Step::Token(token))
    }

    /// Return the session to its initial logical state without reallocating.
    pub fn reset(&mut self) {
        self.clear_logical_state();
    }

    /// Return counters and terminal state without mutating the session.
    pub fn stats(&self) -> SessionStats {
        SessionStats {
            prompt_tokens: self.prompt_tokens,
            emitted_tokens: self.emitted_tokens,
            sampled_tokens: self.sampled_tokens,
            committed_tokens: self.logical_committed,
            context_capacity: self.options.context_capacity,
            pending_token: self.pending_token,
            stop_reason: match self.state {
                State::Finished(reason) => Some(reason),
                State::Empty | State::Ready => None,
            },
            speculative_proposed_tokens: self.speculative_proposed_tokens,
            speculative_accepted_tokens: self.speculative_accepted_tokens,
            speculative_verification_rounds: self.speculative_verification_rounds,
        }
    }

    fn emit_verified(&mut self, token: TokenId) -> Result<Step> {
        self.logical_committed += 1;
        self.sampled_tokens += 1;
        if self.options.generation.stop_token_ids.contains(&token) {
            self.verified_output.clear();
            self.truncate_cache(self.logical_committed)?;
            self.pending_token = None;
            return Ok(self.finish(StopReason::StopToken(token)));
        }
        self.history.push(token);
        self.emitted_tokens += 1;
        self.pending_token = Some(token);
        if self.emitted_tokens == self.options.generation.max_new_tokens {
            self.verified_output.clear();
            self.truncate_cache(self.logical_committed)?;
        }
        Ok(Step::Token(token))
    }

    fn truncate_cache(&mut self, len: usize) -> Result<()> {
        match &mut self.backend {
            BackendState::Cpu { cache, .. } => cache.truncate(len),
            #[cfg(feature = "vulkan")]
            BackendState::Vulkan { state, .. } => state.truncate(len),
        }
    }

    fn try_verify_ngram(&mut self, pending: TokenId) -> Result<bool> {
        let config = self.speculative_ngram.expect("checked by caller");
        let available = self.options.context_capacity - self.committed_tokens();
        let output_left = self.options.generation.max_new_tokens - self.emitted_tokens;
        if available < 2 || output_left < 2 { return Ok(false); }
        let max_draft = config.max_draft_tokens.min(available - 1)
            .min(output_left - 1).min(self.options.max_prefill_chunk_size.saturating_sub(1));
        propose_ngram_into(&self.history, config.ngram_size, max_draft,
            config.search_window, &mut self.draft_tokens);
        if self.draft_tokens.is_empty() { return Ok(false); }
        let base = self.committed_tokens();
        self.input_tokens.clear();
        self.input_tokens.push(pending.get());
        self.input_tokens.extend(self.draft_tokens.iter().map(|token| token.get()));
        self.verification_predictions.clear();
        self.verification_predictions.resize(self.input_tokens.len(), 0);
        let result = match &mut self.backend {
            BackendState::Cpu { model, cache, scratch } => model.prefill_chunk_greedy_all(
                &self.input_tokens, cache, scratch, &mut self.logits, &mut self.verification_predictions),
            #[cfg(feature = "vulkan")]
            BackendState::Vulkan { model, state } => model.verify_greedy(
                state, &self.input_tokens, &mut self.verification_predictions),
        };
        result?;
        let accepted = accepted_prefix(&self.draft_tokens, &self.verification_predictions);
        self.truncate_cache(base + 1 + accepted)?;
        self.verified_output.extend(self.verification_predictions[..=accepted].iter().copied().map(TokenId::new));
        self.speculative_proposed_tokens += self.draft_tokens.len();
        self.speculative_accepted_tokens += accepted;
        self.speculative_verification_rounds += 1;
        Ok(true)
    }

    fn finish(&mut self, reason: StopReason) -> Step {
        self.state = State::Finished(reason);
        Step::Finished(reason)
    }

    fn clear_logical_state(&mut self) {
        match &mut self.backend {
            BackendState::Cpu { cache, scratch, .. } => {
                cache.reset();
                scratch.reset();
            }
            #[cfg(feature = "vulkan")]
            BackendState::Vulkan { state, .. } => state.reset(),
        }
        self.logits.fill(0.0);
        self.next_greedy = None;
        self.history.clear();
        self.draft_tokens.clear();
        self.verification_predictions.clear();
        self.verified_output.clear();
        self.input_tokens.clear();
        self.state = State::Empty;
        self.prompt_tokens = 0;
        self.emitted_tokens = 0;
        self.sampled_tokens = 0;
        self.logical_committed = 0;
        self.pending_token = None;
        self.speculative_proposed_tokens = 0;
        self.speculative_accepted_tokens = 0;
        self.speculative_verification_rounds = 0;
    }
    fn committed_tokens(&self) -> usize {
        match &self.backend {
            BackendState::Cpu { cache, .. } => cache.len(),
            #[cfg(feature = "vulkan")]
            BackendState::Vulkan { state, .. } => state.committed(),
        }
    }
}

fn validate_options(config: &ModelConfig, options: &SessionOptions) -> Result<()> {
    if options.context_capacity == 0 {
        return Err(Error::InvalidConfig(
            "session context capacity must be nonzero".into(),
        ));
    }
    if options.context_capacity > config.max_position_embeddings() {
        return Err(Error::CapacityExceeded {
            requested: options.context_capacity,
            available: config.max_position_embeddings(),
        });
    }
    if options.max_prefill_chunk_size == 0 {
        return Err(Error::InvalidConfig(
            "maximum prefill chunk size must be nonzero".into(),
        ));
    }
    if options.max_prefill_chunk_size > options.context_capacity {
        return Err(Error::CapacityExceeded {
            requested: options.max_prefill_chunk_size,
            available: options.context_capacity,
        });
    }
    let vocab_size = config.vocab_size();
    if let Some(token) = options
        .generation
        .stop_token_ids
        .iter()
        .copied()
        .find(|token| (token.get() as usize) >= vocab_size)
    {
        return Err(Error::InvalidToken(format!(
            "stop token ID {} is outside vocabulary 0..{vocab_size}",
            token.get()
        )));
    }
    Ok(())
}

#[cfg(test)]
fn propose_ngram(
    history: &[TokenId], ngram_size: usize, limit: usize, search_window: usize,
) -> Vec<TokenId> {
    let mut output = Vec::new();
    propose_ngram_into(history, ngram_size, limit, search_window, &mut output);
    output
}

fn propose_ngram_into(
    history: &[TokenId], ngram_size: usize, limit: usize, search_window: usize,
    output: &mut Vec<TokenId>,
) {
    output.clear();
    if history.len() <= ngram_size || limit == 0 { return; }
    let suffix = &history[history.len() - ngram_size..];
    let last_start = history.len() - ngram_size - 1;
    let first_start = history.len().saturating_sub(search_window + ngram_size);
    for start in (first_start..=last_start).rev() {
        if &history[start..start + ngram_size] == suffix {
            let following = &history[start + ngram_size..];
            output.extend_from_slice(&following[..following.len().min(limit)]);
            return;
        }
    }
}

fn accepted_prefix(proposed: &[TokenId], predictions: &[u32]) -> usize {
    proposed.iter().zip(predictions).take_while(|(token, prediction)| token.get() == **prediction).count()
}

fn try_zeroed(len: usize, name: &str) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| Error::InvalidConfig(format!("could not allocate {name}: {error}")))?;
    values.resize(len, 0.0);
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::model::weights::{LayerWeights, QwenWeights};

    fn config() -> ModelConfig { config_with_max_positions(8) }

    fn config_with_max_positions(max_positions: usize) -> ModelConfig {
        let raw = r#"{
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
            }"#;
        let expanded = raw.replace("\"max_position_embeddings\":8", &format!("\"max_position_embeddings\":{max_positions}"));
        ModelConfig::from_json(expanded.as_bytes()).unwrap()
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

    fn options(capacity: usize, max_new_tokens: usize) -> SessionOptions {
        SessionOptions::new(
            capacity,
            2.min(capacity),
            GenerationConfig::greedy(max_new_tokens),
        )
    }

    fn session<'a>(
        config: &'a ModelConfig,
        weights: &'a QwenWeights,
        options: SessionOptions,
    ) -> Session<'a> {
        Session::new(Qwen3::new(config, weights).unwrap(), options).unwrap()
    }

    #[test]
    fn first_output_is_sampled_without_committing_it() {
        let config = config();
        let weights = weights(&config);
        let mut session = session(&config, &weights, options(8, 3));

        session.prefill(&[2.into(), 3.into(), 4.into()]).unwrap();
        assert_eq!(session.stats().committed_tokens(), 3);
        let Step::Token(token) = session.next_token().unwrap() else {
            panic!("expected a generated token");
        };

        let stats = session.stats();
        assert_eq!(token, TokenId::new(6));
        assert_eq!(stats.committed_tokens(), 3);
        assert_eq!(stats.emitted_tokens(), 1);
        assert_eq!(stats.sampled_tokens(), 1);
        assert_eq!(stats.pending_token(), Some(token));

        assert!(matches!(session.next_token().unwrap(), Step::Token(_)));
        assert_eq!(session.stats().committed_tokens(), 4);
    }

    #[test]
    fn exact_capacity_allows_one_final_sample_then_stops_before_decode() {
        let config = config();
        let weights = weights(&config);
        let mut session = session(&config, &weights, options(3, 10));
        session.prefill(&[2.into(), 3.into(), 4.into()]).unwrap();

        assert!(matches!(session.next_token().unwrap(), Step::Token(_)));
        assert_eq!(session.stats().committed_tokens(), 3);
        assert_eq!(
            session.next_token().unwrap(),
            Step::Finished(StopReason::ContextLimit)
        );
        assert_eq!(session.stats().committed_tokens(), 3);
        assert_eq!(session.stats().emitted_tokens(), 1);
    }

    #[test]
    fn generation_limit_wins_before_consuming_pending_token() {
        let config = config();
        let weights = weights(&config);
        let mut session = session(&config, &weights, options(8, 1));
        session.prefill(&[2.into()]).unwrap();
        assert!(matches!(session.next_token().unwrap(), Step::Token(_)));

        let before = session.stats();
        let finished = session.next_token().unwrap();
        assert_eq!(finished, Step::Finished(StopReason::MaxNewTokens));
        assert_eq!(
            session.stats().committed_tokens(),
            before.committed_tokens()
        );
        assert_eq!(session.next_token().unwrap(), finished);
    }

    #[test]
    fn zero_generation_limit_finishes_without_sampling() {
        let config = config();
        let weights = weights(&config);
        let mut session = session(&config, &weights, options(8, 0));
        session.prefill(&[2.into()]).unwrap();

        assert_eq!(
            session.next_token().unwrap(),
            Step::Finished(StopReason::MaxNewTokens)
        );
        assert_eq!(session.stats().sampled_tokens(), 0);
    }

    #[test]
    fn stop_token_is_sampled_but_not_emitted_or_made_pending() {
        let config = config();
        let weights = weights(&config);
        let mut opts = options(8, 3);
        opts.generation.stop_token_ids.push(TokenId::new(6));
        let mut session = session(&config, &weights, opts);
        session.prefill(&[2.into(), 3.into(), 4.into()]).unwrap();

        assert_eq!(
            session.next_token().unwrap(),
            Step::Finished(StopReason::StopToken(TokenId::new(6)))
        );
        let stats = session.stats();
        assert_eq!(stats.sampled_tokens(), 1);
        assert_eq!(stats.emitted_tokens(), 0);
        assert_eq!(stats.pending_token(), None);
        assert_eq!(stats.committed_tokens(), 3);
    }

    #[test]
    fn reset_permits_reuse_and_reproduces_greedy_output() {
        let config = config();
        let weights = weights(&config);
        let mut session = session(&config, &weights, options(8, 3));
        session.prefill(&[2.into(), 3.into()]).unwrap();
        let first = session.next_token().unwrap();

        assert!(matches!(
            session.prefill(&[2.into()]),
            Err(Error::InvalidState(_))
        ));
        session.reset();
        assert_eq!(session.stats().committed_tokens(), 0);
        assert_eq!(session.stats().prompt_tokens(), 0);
        session.prefill(&[2.into(), 3.into()]).unwrap();
        assert_eq!(session.next_token().unwrap(), first);
    }

    #[test]
    fn rejects_invalid_prompts_and_options_without_committing() {
        let config = config();
        let weights = weights(&config);
        let mut session = session(&config, &weights, options(3, 1));
        assert!(matches!(session.prefill(&[]), Err(Error::InvalidToken(_))));
        assert!(matches!(
            session.prefill(&[8.into()]),
            Err(Error::InvalidToken(_))
        ));
        assert!(matches!(
            session.prefill(&[1.into(), 2.into(), 3.into(), 4.into()]),
            Err(Error::CapacityExceeded { .. })
        ));
        assert_eq!(session.stats().committed_tokens(), 0);

        let model = Qwen3::new(&config, &weights).unwrap();
        assert!(matches!(
            Session::new(model, options(9, 1)),
            Err(Error::CapacityExceeded { .. })
        ));
    }

    #[test]
    fn cancellable_prefill_discards_partial_chunks_and_allows_retry() {
        let config = config();
        let weights = weights(&config);
        let prompt = [2.into(), 3.into(), 4.into(), 2.into(), 3.into()];
        let mut reference = session(&config, &weights, options(8, 3));
        reference.prefill(&prompt).unwrap();
        let expected = reference.next_token().unwrap();
        for cancel_at in [0, 1, 2, 3] {
            let mut candidate = session(&config, &weights, options(8, 3));
            let mut checks = 0;
            assert!(!candidate.prefill_cancellable(&prompt, || {
                let cancel = checks == cancel_at;
                checks += 1;
                cancel
            }).unwrap());
            assert_eq!(candidate.stats().committed_tokens(), 0);
            assert_eq!(candidate.stats().prompt_tokens(), 0);
            assert!(candidate.history.is_empty());
            assert!(matches!(candidate.next_token(), Err(Error::InvalidState(_))));
            assert!(candidate.prefill_cancellable(&prompt, || false).unwrap());
            assert_eq!(candidate.next_token().unwrap(), expected);
        }
    }

    #[test]
    fn cancellable_prefill_validates_before_polling_or_mutating() {
        let config = config();
        let weights = weights(&config);
        let mut candidate = session(&config, &weights, options(8, 1));
        assert!(matches!(candidate.prefill_cancellable(&[], || panic!("invalid prompt must be rejected first")), Err(Error::InvalidToken(_))));
        candidate.prefill(&[2.into()]).unwrap();
        let before = candidate.stats();
        assert!(matches!(candidate.prefill_cancellable(&[2.into()], || true), Err(Error::InvalidState(_))));
        assert_eq!(candidate.stats(), before);
    }

    #[test]
    fn failed_later_prefill_chunk_restores_empty_session() {
        let config = config();
        let mut weights = weights(&config);
        let bad_row = 3 * config.hidden_size();
        weights.embedding[bad_row..bad_row + config.hidden_size()].fill(0.0);
        weights.embedding[bad_row] = f32::MAX;
        let mut opts = options(8, 1);
        opts.max_prefill_chunk_size = 1;
        let mut session = session(&config, &weights, opts);

        assert!(matches!(
            session.prefill(&[TokenId::new(2), TokenId::new(3)]),
            Err(Error::Numeric(_))
        ));
        assert_eq!(session.stats().committed_tokens(), 0);
        assert_eq!(session.stats().prompt_tokens(), 0);
        assert!(matches!(session.next_token(), Err(Error::InvalidState(_))));

        session.prefill(&[TokenId::new(2)]).unwrap();
        assert_eq!(session.stats().committed_tokens(), 1);
    }

    #[test]
    fn display_stop_reasons_is_suitable_for_diagnostics() {
        assert_eq!(
            StopReason::StopToken(TokenId::new(7)).to_string(),
            "stop token 7"
        );
        assert_eq!(StopReason::MaxNewTokens.to_string(), "maximum new tokens");
        assert_eq!(StopReason::ContextLimit.to_string(), "context limit");
    }

    #[test]
    fn ngram_proposals_are_bounded_and_prefer_recent_history() {
        let history: Vec<TokenId> = [1, 2, 3, 4, 1, 2, 5, 1, 2].map(TokenId::new).into();
        assert_eq!(propose_ngram(&history, 2, 4, 16), vec![TokenId::new(5), TokenId::new(1), TokenId::new(2)]);
        assert_eq!(propose_ngram(&history, 2, 1, 16), vec![TokenId::new(5)]);
        assert!(propose_ngram(&history, 2, 4, 1).is_empty());
    }

    #[test]
    fn speculative_acceptance_stops_at_first_mismatch() {
        let proposed = [3, 4, 5].map(TokenId::new);
        assert_eq!(accepted_prefix(&proposed, &[8, 4, 5, 9]), 0);
        assert_eq!(accepted_prefix(&proposed, &[3, 4, 8, 9]), 2);
        assert_eq!(accepted_prefix(&proposed, &[3, 4, 5, 9]), 3);
    }

    #[test]
    fn speculative_generation_matches_greedy_and_respects_limits() {
        let config = config();
        let weights = weights(&config);
        let prompt = [6.into(), 6.into(), 6.into(), 6.into()];
        let mut ordinary = session(&config, &weights, options(8, 4));
        let mut speculative = session(&config, &weights, options(8, 4));
        speculative.enable_speculative_ngram(SpeculativeNgramConfig {
            ngram_size: 1, max_draft_tokens: 3, search_window: 8,
        }).unwrap();
        ordinary.prefill(&prompt).unwrap();
        speculative.prefill(&prompt).unwrap();
        loop {
            let expected = ordinary.next_token().unwrap();
            let actual = speculative.next_token().unwrap();
            assert_eq!(actual, expected);
            assert_eq!(speculative.stats().committed_tokens(), ordinary.stats().committed_tokens());
            assert_eq!(speculative.stats().pending_token(), ordinary.stats().pending_token());
            if matches!(actual, Step::Finished(_)) { break; }
        }
        let before = speculative.stats();
        assert!(before.speculative_verification_rounds() > 0);
        speculative.reset();
        assert_eq!(speculative.stats().speculative_verification_rounds(), 0);
        assert_eq!(speculative.stats().emitted_tokens(), 0);
        assert_eq!(before.emitted_tokens(), 4);
    }

    #[test]
    fn speculative_stop_after_one_output_discards_future_cache() {
        let config = config();
        let weights = weights(&config);
        let prompt = [6.into(), 6.into(), 6.into(), 6.into()];
        let mut probe = session(&config, &weights, options(8, 6));
        probe.prefill(&prompt).unwrap();
        probe.next_token().unwrap();
        let Step::Token(second) = probe.next_token().unwrap() else { panic!("expected token") };

        let mut ordinary = session(&config, &weights, options(8, 6));
        let mut speculative = session(&config, &weights, options(8, 6));
        speculative.enable_speculative_ngram(SpeculativeNgramConfig {
            ngram_size: 1, max_draft_tokens: 3, search_window: 8,
        }).unwrap();
        ordinary.prefill(&prompt).unwrap();
        speculative.prefill(&prompt).unwrap();
        assert_eq!(ordinary.next_token().unwrap(), speculative.next_token().unwrap());
        ordinary.options.generation.stop_token_ids.push(second);
        speculative.options.generation.stop_token_ids.push(second);
        let stop = Step::Finished(StopReason::StopToken(second));
        assert_eq!(ordinary.next_token().unwrap(), stop);
        assert_eq!(speculative.next_token().unwrap(), stop);
        assert_eq!(speculative.stats().speculative_verification_rounds(), 1);
        assert_eq!(ordinary.stats().committed_tokens(), speculative.stats().committed_tokens());
        assert_eq!(ordinary.stats().pending_token(), None);
        assert_eq!(speculative.stats().pending_token(), None);
        assert_eq!(speculative.committed_tokens(), ordinary.committed_tokens());
        assert_eq!(speculative.next_token().unwrap(), stop);
    }

    #[test]
    fn speculative_context_limit_matches_ordinary() {
        let config = config();
        let weights = weights(&config);
        let prompt = [6.into(), 6.into(), 6.into(), 6.into()];
        let mut ordinary = session(&config, &weights, options(6, 6));
        let mut speculative = session(&config, &weights, options(6, 6));
        speculative.enable_speculative_ngram(SpeculativeNgramConfig {
            ngram_size: 1, max_draft_tokens: 3, search_window: 8,
        }).unwrap();
        ordinary.prefill(&prompt).unwrap();
        speculative.prefill(&prompt).unwrap();
        loop {
            let expected = ordinary.next_token().unwrap();
            let actual = speculative.next_token().unwrap();
            assert_eq!(expected, actual);
            assert_eq!(ordinary.stats().committed_tokens(), speculative.stats().committed_tokens());
            if matches!(actual, Step::Finished(_)) { break; }
        }
        assert_eq!(ordinary.stats().stop_reason(), Some(StopReason::ContextLimit));
    }

    #[test]
    #[allow(irrefutable_let_patterns)]
    fn speculative_rejection_at_first_and_middle_matches_greedy() {
        let config = config_with_max_positions(16);
        let weights = weights(&config);
        let prompt = [5.into(), 6.into(), 6.into(), 7.into(), 5.into(), 6.into()];
        for expected_accepted in [0, 1] {
            let mut opts = options(16, 5);
            opts.max_prefill_chunk_size = 4;
            let mut ordinary = session(&config, &weights, opts.clone());
            let mut speculative = session(&config, &weights, opts);
            speculative.enable_speculative_ngram(SpeculativeNgramConfig {
                ngram_size: 2,
                max_draft_tokens: 2, search_window: 16,
            }).unwrap();
            ordinary.prefill(&prompt).unwrap();
            speculative.prefill(&prompt).unwrap();
            let mut probe = session(&config, &weights, options(16, 5));
            probe.prefill(&prompt).unwrap();
            let Step::Token(pending) = probe.next_token().unwrap() else { panic!("expected token") };
            let Step::Token(second) = probe.next_token().unwrap() else { panic!("expected token") };
            let Step::Token(third) = probe.next_token().unwrap() else { panic!("expected token") };
            assert_eq!(ordinary.next_token().unwrap(), Step::Token(pending));
            assert_eq!(speculative.next_token().unwrap(), Step::Token(pending));
            let wrong_second = TokenId::new((second.get() + 1) % config.vocab_size() as u32);
            let wrong_third = TokenId::new((third.get() + 1) % config.vocab_size() as u32);
            let draft = if expected_accepted == 0 {
                [wrong_second, second]
            } else {
                [second, wrong_third]
            };
            let marker = (0..config.vocab_size() as u32)
                .map(TokenId::new)
                .find(|token| *token != pending && !draft.contains(token))
                .unwrap();
            // The draft source is independent of the model cache. Give it a
            // controlled previous n-gram so both rejection positions are covered.
            speculative.history = vec![marker, pending, draft[0], draft[1], marker, pending];
            assert_eq!(ordinary.next_token().unwrap(), speculative.next_token().unwrap());
            assert_eq!(speculative.stats().speculative_verification_rounds(), 1);
            assert_eq!(speculative.stats().speculative_proposed_tokens(), 2);
            assert_eq!(speculative.stats().speculative_accepted_tokens(), expected_accepted);
            loop {
                let expected = ordinary.next_token().unwrap();
                let actual = speculative.next_token().unwrap();
                assert_eq!(actual, expected);
                assert_eq!(speculative.stats().committed_tokens(), ordinary.stats().committed_tokens());
                if matches!(actual, Step::Finished(_)) { break; }
            }
            let BackendState::Cpu { cache: ordinary_cache, .. } = &ordinary.backend else { unreachable!() };
            let BackendState::Cpu { cache: speculative_cache, .. } = &speculative.backend else { unreachable!() };
            assert_eq!(speculative_cache.len(), ordinary_cache.len());
            assert_eq!(speculative_cache.layer_keys(0).unwrap(), ordinary_cache.layer_keys(0).unwrap());
            assert_eq!(speculative_cache.layer_values(0).unwrap(), ordinary_cache.layer_values(0).unwrap());
        }
    }

    #[test]
    fn speculative_full_acceptance_and_later_stop_keep_logical_cache() {
        let config = config_with_max_positions(16);
        let weights = weights(&config);
        let prompt = [5.into(), 6.into(), 6.into(), 7.into(), 5.into(), 6.into()];
        let mut opts = options(16, 6);
        opts.max_prefill_chunk_size = 4;
        let mut ordinary = session(&config, &weights, opts.clone());
        let mut speculative = session(&config, &weights, opts);
        speculative.enable_speculative_ngram(SpeculativeNgramConfig {
            ngram_size: 2, max_draft_tokens: 2, search_window: 16,
        }).unwrap();
        ordinary.prefill(&prompt).unwrap();
        speculative.prefill(&prompt).unwrap();
        let mut probe = session(&config, &weights, options(16, 6));
        probe.prefill(&prompt).unwrap();
        let Step::Token(first) = probe.next_token().unwrap() else { panic!("expected token") };
        let Step::Token(second) = probe.next_token().unwrap() else { panic!("expected token") };
        let Step::Token(third) = probe.next_token().unwrap() else { panic!("expected token") };
        let Step::Token(fourth) = probe.next_token().unwrap() else { panic!("expected token") };
        assert_eq!(ordinary.next_token().unwrap(), Step::Token(first));
        assert_eq!(speculative.next_token().unwrap(), Step::Token(first));
        let marker = (0..config.vocab_size() as u32)
            .map(TokenId::new)
            .find(|token| *token != first && *token != second && *token != third)
            .unwrap();
        speculative.history = vec![marker, first, second, third, marker, first];
        assert_eq!(ordinary.next_token().unwrap(), Step::Token(second));
        assert_eq!(speculative.next_token().unwrap(), Step::Token(second));
        assert_eq!(speculative.stats().speculative_accepted_tokens(), 2);
        assert_eq!(speculative.stats().speculative_proposed_tokens(), 2);
        assert_eq!(ordinary.stats().committed_tokens(), speculative.stats().committed_tokens());
        assert_eq!(ordinary.next_token().unwrap(), Step::Token(third));
        assert_eq!(speculative.next_token().unwrap(), Step::Token(third));
        ordinary.options.generation.stop_token_ids.push(fourth);
        speculative.options.generation.stop_token_ids.push(fourth);
        let stop = Step::Finished(StopReason::StopToken(fourth));
        assert_eq!(ordinary.next_token().unwrap(), stop);
        assert_eq!(speculative.next_token().unwrap(), stop);
        assert_eq!(ordinary.stats().committed_tokens(), speculative.stats().committed_tokens());
        assert_eq!(ordinary.committed_tokens(), speculative.committed_tokens());
        assert_eq!(speculative.stats().pending_token(), None);
    }

    #[test]
    fn speculative_max_new_tokens_truncates_prefetched_cache() {
        let config = config_with_max_positions(16);
        let weights = weights(&config);
        let prompt = [5.into(), 6.into(), 6.into(), 7.into(), 5.into(), 6.into()];
        let mut opts = options(16, 4);
        opts.max_prefill_chunk_size = 4;
        let mut ordinary = session(&config, &weights, opts.clone());
        let mut speculative = session(&config, &weights, opts);
        speculative.enable_speculative_ngram(SpeculativeNgramConfig {
            ngram_size: 2, max_draft_tokens: 2, search_window: 16,
        }).unwrap();
        ordinary.prefill(&prompt).unwrap();
        speculative.prefill(&prompt).unwrap();
        let mut expected = Vec::new();
        for _ in 0..4 {
            let Step::Token(token) = ordinary.next_token().unwrap() else { panic!("expected token") };
            expected.push(token);
        }
        assert_eq!(speculative.next_token().unwrap(), Step::Token(expected[0]));
        let marker = (0..config.vocab_size() as u32)
            .map(TokenId::new)
            .find(|token| !expected[..3].contains(token))
            .unwrap();
        speculative.history = vec![marker, expected[0], expected[1], expected[2], marker, expected[0]];
        for &token in &expected[1..] {
            assert_eq!(speculative.next_token().unwrap(), Step::Token(token));
        }
        assert_eq!(speculative.stats().speculative_accepted_tokens(), 2);
        assert_eq!(speculative.stats().committed_tokens(), ordinary.stats().committed_tokens());
        assert_eq!(speculative.committed_tokens(), ordinary.committed_tokens());
        assert_eq!(speculative.next_token().unwrap(), Step::Finished(StopReason::MaxNewTokens));
    }

    #[test]
    fn failed_speculative_verification_preserves_pending_token_for_retry() {
        let config = config_with_max_positions(16);
        let mut weights = weights(&config);
        let bad_token = 0_u32;
        weights.embedding[bad_token as usize * config.hidden_size()] = -1.0e20;
        let prompt = [5.into(), 6.into(), 6.into(), 7.into(), 5.into(), 6.into()];
        let mut opts = options(16, 4);
        opts.max_prefill_chunk_size = 4;
        let mut ordinary = session(&config, &weights, opts.clone());
        let mut speculative = session(&config, &weights, opts);
        speculative.enable_speculative_ngram(SpeculativeNgramConfig {
            ngram_size: 2, max_draft_tokens: 1, search_window: 16,
        }).unwrap();
        ordinary.prefill(&prompt).unwrap();
        speculative.prefill(&prompt).unwrap();
        let first = ordinary.next_token().unwrap();
        assert_eq!(speculative.next_token().unwrap(), first);
        let Step::Token(pending) = first else { panic!("expected token") };
        let marker = TokenId::new(if pending.get() == 1 { 2 } else { 1 });
        speculative.history = vec![marker, pending, TokenId::new(bad_token), marker, pending];
        let before = speculative.stats();
        assert!(matches!(speculative.next_token(), Err(Error::Numeric(_))));
        assert_eq!(speculative.stats(), before);
        assert_eq!(speculative.committed_tokens(), ordinary.committed_tokens());
        speculative.speculative_ngram = None;
        assert_eq!(speculative.next_token().unwrap(), ordinary.next_token().unwrap());
        assert_eq!(speculative.stats().committed_tokens(), ordinary.stats().committed_tokens());
    }

    #[test]
    fn speculation_without_proposal_or_chunk_space_matches_greedy() {
        let config = config();
        let weights = weights(&config);
        for (prompt, chunk_size) in [(vec![2.into(), 3.into()], 4),
            (vec![6.into(), 6.into(), 6.into()], 1)] {
            let mut opts = options(8, 3);
            opts.max_prefill_chunk_size = chunk_size;
            let mut ordinary = session(&config, &weights, opts.clone());
            let mut speculative = session(&config, &weights, opts);
            speculative.enable_speculative_ngram(SpeculativeNgramConfig {
                ngram_size: 3, max_draft_tokens: 2, search_window: 8,
            }).unwrap();
            ordinary.prefill(&prompt).unwrap();
            speculative.prefill(&prompt).unwrap();
            loop {
                let expected = ordinary.next_token().unwrap();
                let actual = speculative.next_token().unwrap();
                assert_eq!(actual, expected);
                if matches!(actual, Step::Finished(_)) { break; }
            }
            assert_eq!(speculative.stats().speculative_verification_rounds(), 0);
        }
    }
}
