//! Parsing and validation for the supported Qwen3 model configuration.

use serde::Deserialize;

use crate::error::{Error, Result};

/// A Qwen3 configuration whose cross-field invariants have been checked.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    bos_token_id: u32,
    eos_token_id: u32,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    architectures: Vec<String>,
    attention_bias: bool,
    attention_dropout: f32,
    bos_token_id: u32,
    eos_token_id: u32,
    head_dim: usize,
    hidden_act: String,
    hidden_size: usize,
    intermediate_size: usize,
    max_position_embeddings: usize,
    model_type: String,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f32,
    rope_scaling: Option<serde_json::Value>,
    rope_theta: f32,
    sliding_window: Option<usize>,
    tie_word_embeddings: bool,
    torch_dtype: String,
    use_sliding_window: bool,
    vocab_size: usize,
}

impl ModelConfig {
    /// Parse and validate a checkpoint `config.json`.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let raw: RawConfig = serde_json::from_slice(bytes)
            .map_err(|error| Error::InvalidConfig(format!("invalid config JSON: {error}")))?;
        Self::try_from(raw)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    pub fn num_hidden_layers(&self) -> usize {
        self.num_hidden_layers
    }

    pub fn num_attention_heads(&self) -> usize {
        self.num_attention_heads
    }

    pub fn num_key_value_heads(&self) -> usize {
        self.num_key_value_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn query_width(&self) -> usize {
        // Validated during construction.
        self.num_attention_heads * self.head_dim
    }

    pub fn key_value_width(&self) -> usize {
        // Validated during construction.
        self.num_key_value_heads * self.head_dim
    }

    pub fn query_heads_per_key_value_head(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    pub fn max_position_embeddings(&self) -> usize {
        self.max_position_embeddings
    }

    pub fn rms_norm_eps(&self) -> f32 {
        self.rms_norm_eps
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }
}

impl TryFrom<RawConfig> for ModelConfig {
    type Error = Error;

    fn try_from(raw: RawConfig) -> Result<Self> {
        require(raw.model_type == "qwen3", "model_type must be qwen3")?;
        require(
            raw.architectures.iter().any(|name| name == "Qwen3ForCausalLM"),
            "architectures must contain Qwen3ForCausalLM",
        )?;
        require(!raw.attention_bias, "attention bias is unsupported")?;
        require(
            raw.attention_dropout == 0.0,
            "nonzero attention dropout is unsupported",
        )?;
        require(raw.hidden_act == "silu", "hidden_act must be silu")?;
        require(raw.tie_word_embeddings, "untied embeddings are unsupported")?;
        require(raw.torch_dtype == "bfloat16", "checkpoint dtype must be bfloat16")?;
        require(!raw.use_sliding_window, "sliding-window attention is unsupported")?;
        require(raw.sliding_window.is_none(), "sliding_window must be null")?;
        require(raw.rope_scaling.is_none(), "RoPE scaling is unsupported")?;

        for (name, value) in [
            ("vocab_size", raw.vocab_size),
            ("hidden_size", raw.hidden_size),
            ("intermediate_size", raw.intermediate_size),
            ("num_hidden_layers", raw.num_hidden_layers),
            ("num_attention_heads", raw.num_attention_heads),
            ("num_key_value_heads", raw.num_key_value_heads),
            ("head_dim", raw.head_dim),
            ("max_position_embeddings", raw.max_position_embeddings),
        ] {
            require(value > 0, &format!("{name} must be greater than zero"))?;
        }
        require(
            raw.num_attention_heads % raw.num_key_value_heads == 0,
            "num_attention_heads must be divisible by num_key_value_heads",
        )?;
        require(raw.head_dim % 2 == 0, "head_dim must be even for RoPE")?;
        require(
            raw.num_attention_heads.checked_mul(raw.head_dim).is_some(),
            "query projection width overflows usize",
        )?;
        require(
            raw.num_key_value_heads.checked_mul(raw.head_dim).is_some(),
            "key/value projection width overflows usize",
        )?;
        require(
            raw.rms_norm_eps.is_finite() && raw.rms_norm_eps > 0.0,
            "rms_norm_eps must be finite and positive",
        )?;
        require(
            raw.rope_theta.is_finite() && raw.rope_theta > 0.0,
            "rope_theta must be finite and positive",
        )?;
        require(
            (raw.bos_token_id as usize) < raw.vocab_size,
            "bos_token_id is outside the vocabulary",
        )?;
        require(
            (raw.eos_token_id as usize) < raw.vocab_size,
            "eos_token_id is outside the vocabulary",
        )?;

        Ok(Self {
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            bos_token_id: raw.bos_token_id,
            eos_token_id: raw.eos_token_id,
        })
    }
}

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::InvalidConfig(message.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_json() -> String {
        serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 10,
            "eos_token_id": 11,
            "head_dim": 4,
            "hidden_act": "silu",
            "hidden_size": 8,
            "intermediate_size": 16,
            "max_position_embeddings": 32,
            "model_type": "qwen3",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_scaling": null,
            "rope_theta": 1000000.0,
            "sliding_window": null,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16",
            "use_sliding_window": false,
            "vocab_size": 16
        })
        .to_string()
    }

    #[test]
    fn validates_supported_tiny_qwen_config() {
        let config = ModelConfig::from_json(config_json().as_bytes()).unwrap();
        assert_eq!(config.query_width(), 16);
        assert_eq!(config.key_value_width(), 8);
        assert_eq!(config.query_heads_per_key_value_head(), 2);
    }

    #[test]
    fn rejects_invalid_gqa_divisibility() {
        let mut value: serde_json::Value = serde_json::from_str(&config_json()).unwrap();
        value["num_attention_heads"] = 3.into();
        let error = ModelConfig::from_json(value.to_string().as_bytes()).unwrap_err();
        assert!(error.to_string().contains("divisible"));
    }

    #[test]
    fn rejects_unsupported_sliding_window() {
        let mut value: serde_json::Value = serde_json::from_str(&config_json()).unwrap();
        value["use_sliding_window"] = true.into();
        value["sliding_window"] = 8.into();
        assert!(ModelConfig::from_json(value.to_string().as_bytes()).is_err());
    }
}
