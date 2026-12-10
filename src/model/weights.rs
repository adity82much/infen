//! Exact checkpoint tensor-name, dtype, shape, and materialization for Qwen3.

use std::collections::BTreeMap;

use crate::config::ModelConfig;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::loader::safetensors::SafeTensors;

/// Owned f32 weights for one Qwen3 decoder layer.
#[derive(Debug)]
pub(crate) struct LayerWeights {
    pub(crate) input_norm: Vec<f32>,
    pub(crate) query: Vec<f32>,
    pub(crate) key: Vec<f32>,
    pub(crate) value: Vec<f32>,
    pub(crate) query_norm: Vec<f32>,
    pub(crate) key_norm: Vec<f32>,
    pub(crate) output: Vec<f32>,
    pub(crate) post_attention_norm: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) down: Vec<f32>,
}

/// Fully resolved Qwen3 weights in the scalar backend's f32 representation.
///
/// The embedding allocation is also the tied output projection. A redundant
/// `lm_head.weight` is checked during construction but never materialized.
#[derive(Debug)]
pub(crate) struct QwenWeights {
    pub(crate) embedding: Vec<f32>,
    pub(crate) layers: Vec<LayerWeights>,
    pub(crate) final_norm: Vec<f32>,
}

impl QwenWeights {
    /// Validate and convert a complete checkpoint into its final owned layout.
    pub(crate) fn from_checkpoint(
        config: &ModelConfig,
        checkpoint: &SafeTensors<'_>,
    ) -> Result<Self> {
        use rayon::prelude::*;
        validate_inventory(config, checkpoint)?;

        // Field order of `LayerWeights`; tensors are converted in parallel and
        // reassembled in this order.
        const LAYER_TENSORS: [&str; 11] = [
            "input_layernorm", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.q_norm", "self_attn.k_norm", "self_attn.o_proj", "post_attention_layernorm",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ];
        let mut names = vec!["model.embed_tokens.weight".to_owned(), "model.norm.weight".to_owned()];
        for layer in 0..config.num_hidden_layers() {
            names.extend(LAYER_TENSORS.iter().map(|tensor| format!("model.layers.{layer}.{tensor}.weight")));
        }
        let mut values = names.par_iter().map(|name| materialize(checkpoint, name))
            .collect::<Result<Vec<_>>>()?.into_iter();
        let mut next = move || values.next().expect("one converted tensor per name");
        let embedding = next();
        let final_norm = next();
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.num_hidden_layers())
            .map_err(|error| {
                Error::InvalidTensor(format!("could not allocate layer weights: {error}"))
            })?;
        for _ in 0..config.num_hidden_layers() {
            layers.push(LayerWeights {
                input_norm: next(), query: next(), key: next(), value: next(), query_norm: next(),
                key_norm: next(), output: next(), post_attention_norm: next(), gate: next(), up: next(),
                down: next(),
            });
        }

        Ok(Self { embedding, layers, final_norm })
    }
}

pub(crate) fn materialize(checkpoint: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let tensor = checkpoint.tensor(name)?;
    let elements = tensor.info().element_count();
    let mut values = Vec::new();
    values.try_reserve_exact(elements).map_err(|error| {
        Error::InvalidTensor(format!("could not allocate tensor {name}: {error}"))
    })?;
    values.resize(elements, 0.0);
    tensor.write_f32(&mut values)?;
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(Error::InvalidTensor(format!(
            "tensor {name} contains non-finite value {value} at element {index}"
        )));
    }
    Ok(values)
}

/// Validate the complete Qwen3 inventory before any bulk f32 materialization.
pub(crate) fn validate_inventory(config: &ModelConfig, checkpoint: &SafeTensors<'_>) -> Result<()> {
    let expected = expected_inventory(config);
    let has_lm_head = checkpoint.tensor("lm_head.weight").is_ok();
    let expected_count = expected.len() + usize::from(has_lm_head);
    if checkpoint.len() != expected_count {
        return Err(Error::InvalidTensor(format!(
            "Qwen3 checkpoint has {} tensors, expected {} or {} with a tied lm_head.weight",
            checkpoint.len(),
            expected.len(),
            expected.len() + 1,
        )));
    }

    for (name, shape) in &expected {
        let tensor = checkpoint.tensor(name)?;
        if tensor.info().dtype() != DType::Bf16 {
            return Err(Error::InvalidTensor(format!(
                "tensor {name} has dtype {:?}, expected BF16",
                tensor.info().dtype()
            )));
        }
        if tensor.info().shape() != shape {
            return Err(Error::InvalidTensor(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                tensor.info().shape()
            )));
        }
    }

    for tensor in checkpoint.inventory() {
        if !expected.contains_key(tensor.name()) && tensor.name() != "lm_head.weight" {
            return Err(Error::InvalidTensor(format!(
                "unexpected Qwen3 tensor {}",
                tensor.name()
            )));
        }
    }

    // Safetensors writers commonly omit a shared tensor. If an explicit tied
    // head is present, require it to be a byte-identical redundant alias.
    if has_lm_head {
        let embedding = checkpoint.tensor("model.embed_tokens.weight")?;
        let lm_head = checkpoint.tensor("lm_head.weight")?;
        if lm_head.info().dtype() != DType::Bf16
            || lm_head.info().shape() != [config.vocab_size(), config.hidden_size()]
        {
            return Err(Error::InvalidTensor(
                "lm_head.weight does not match the tied embedding dtype and shape".into(),
            ));
        }
        if embedding.bytes() != lm_head.bytes() {
            return Err(Error::InvalidTensor(
                "tie_word_embeddings is true, but lm_head.weight differs from model.embed_tokens.weight"
                    .into(),
            ));
        }
    }

    Ok(())
}

fn expected_inventory(config: &ModelConfig) -> BTreeMap<String, Vec<usize>> {
    let mut tensors = BTreeMap::new();
    let hidden = config.hidden_size();
    let intermediate = config.intermediate_size();
    let query = config.query_width();
    let key_value = config.key_value_width();

    tensors.insert(
        "model.embed_tokens.weight".into(),
        vec![config.vocab_size(), hidden],
    );
    tensors.insert("model.norm.weight".into(), vec![hidden]);

    for layer in 0..config.num_hidden_layers() {
        let prefix = format!("model.layers.{layer}");
        tensors.insert(format!("{prefix}.input_layernorm.weight"), vec![hidden]);
        tensors.insert(
            format!("{prefix}.post_attention_layernorm.weight"),
            vec![hidden],
        );
        tensors.insert(
            format!("{prefix}.self_attn.q_proj.weight"),
            vec![query, hidden],
        );
        tensors.insert(
            format!("{prefix}.self_attn.k_proj.weight"),
            vec![key_value, hidden],
        );
        tensors.insert(
            format!("{prefix}.self_attn.v_proj.weight"),
            vec![key_value, hidden],
        );
        tensors.insert(
            format!("{prefix}.self_attn.o_proj.weight"),
            vec![hidden, query],
        );
        tensors.insert(
            format!("{prefix}.self_attn.q_norm.weight"),
            vec![config.head_dim()],
        );
        tensors.insert(
            format!("{prefix}.self_attn.k_norm.weight"),
            vec![config.head_dim()],
        );
        tensors.insert(
            format!("{prefix}.mlp.gate_proj.weight"),
            vec![intermediate, hidden],
        );
        tensors.insert(
            format!("{prefix}.mlp.up_proj.weight"),
            vec![intermediate, hidden],
        );
        tensors.insert(
            format!("{prefix}.mlp.down_proj.weight"),
            vec![hidden, intermediate],
        );
    }
    tensors
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> ModelConfig {
        let json = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"], "attention_bias": false,
            "attention_dropout": 0.0, "bos_token_id": 0, "eos_token_id": 1,
            "head_dim": 2, "hidden_act": "silu", "hidden_size": 4,
            "intermediate_size": 6, "max_position_embeddings": 16,
            "model_type": "qwen3", "num_attention_heads": 2,
            "num_hidden_layers": 1, "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6, "rope_scaling": null, "rope_theta": 10000.0,
            "sliding_window": null, "tie_word_embeddings": true,
            "torch_dtype": "bfloat16", "use_sliding_window": false,
            "vocab_size": 8
        });
        ModelConfig::from_json(json.to_string().as_bytes()).unwrap()
    }

    fn checkpoint(config: &ModelConfig) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape) in expected_inventory(config) {
            let elements = shape.iter().product::<usize>();
            let start = data.len();
            data.resize(start + elements * 2, 0);
            header.insert(name, serde_json::json!({
                "dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]
            }));
        }
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut file = (encoded.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&encoded);
        file.extend_from_slice(&data);
        file
    }

    #[test]
    fn accepts_complete_tiny_qwen_inventory() {
        let config = tiny_config();
        let file = checkpoint(&config);
        let parsed = SafeTensors::parse(&file).unwrap();
        validate_inventory(&config, &parsed).unwrap();
    }

    #[test]
    fn materializes_resolved_weights_without_a_duplicate_output_head() {
        let config = tiny_config();
        let file = checkpoint(&config);
        let parsed = SafeTensors::parse(&file).unwrap();
        let weights = QwenWeights::from_checkpoint(&config, &parsed).unwrap();

        assert_eq!(
            weights.embedding.len(),
            config.vocab_size() * config.hidden_size()
        );
        assert_eq!(weights.layers.len(), config.num_hidden_layers());
        let layer = &weights.layers[0];
        assert_eq!(layer.input_norm.len(), config.hidden_size());
        assert_eq!(layer.query.len(), config.query_width() * config.hidden_size());
        assert_eq!(layer.key.len(), config.key_value_width() * config.hidden_size());
        assert_eq!(layer.value.len(), config.key_value_width() * config.hidden_size());
        assert_eq!(layer.query_norm.len(), config.head_dim());
        assert_eq!(layer.key_norm.len(), config.head_dim());
        assert_eq!(layer.output.len(), config.hidden_size() * config.query_width());
        assert_eq!(layer.post_attention_norm.len(), config.hidden_size());
        assert_eq!(
            layer.gate.len(),
            config.intermediate_size() * config.hidden_size()
        );
        assert_eq!(
            layer.up.len(),
            config.intermediate_size() * config.hidden_size()
        );
        assert_eq!(
            layer.down.len(),
            config.hidden_size() * config.intermediate_size()
        );
        assert_eq!(weights.final_norm.len(), config.hidden_size());
    }

    #[test]
    fn accepts_matching_optional_tied_head_and_rejects_a_different_one() {
        let config = tiny_config();
        let mut tensors = expected_inventory(&config);
        tensors.insert(
            "lm_head.weight".into(),
            vec![config.vocab_size(), config.hidden_size()],
        );

        let build = |different_head: bool| {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (name, shape) in &tensors {
                let elements = shape.iter().product::<usize>();
                let start = data.len();
                data.resize(start + elements * 2, 0);
                if different_head && name == "lm_head.weight" {
                    data[start..start + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
                }
                header.insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": "BF16", "shape": shape,
                        "data_offsets": [start, data.len()]
                    }),
                );
            }
            let encoded = serde_json::to_vec(&header).unwrap();
            let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(&encoded);
            bytes.extend_from_slice(&data);
            bytes
        };

        let matching = build(false);
        let matching = SafeTensors::parse(&matching).unwrap();
        assert!(validate_inventory(&config, &matching).is_ok());
        let different = build(true);
        let different = SafeTensors::parse(&different).unwrap();
        assert!(validate_inventory(&config, &different).is_err());
    }

    #[test]
    fn expected_inventory_uses_qwen_projection_widths() {
        let inventory = expected_inventory(&tiny_config());
        assert_eq!(inventory["model.layers.0.self_attn.q_proj.weight"], [4, 4]);
        assert_eq!(inventory["model.layers.0.self_attn.k_proj.weight"], [2, 4]);
        assert_eq!(inventory["model.layers.0.self_attn.o_proj.weight"], [4, 4]);
    }

    #[test]
    fn validates_tied_head_across_separate_shards() {
        let config = tiny_config();
        let primary = checkpoint(&config);
        let elements = config.vocab_size() * config.hidden_size();
        let header = serde_json::to_vec(&serde_json::json!({
            "lm_head.weight": {"dtype":"BF16", "shape":[config.vocab_size(),config.hidden_size()], "data_offsets":[0,elements*2]}
        })).unwrap();
        let mut head = (header.len() as u64).to_le_bytes().to_vec();
        head.extend_from_slice(&header);
        head.resize(head.len() + elements * 2, 0);
        let merged = SafeTensors::merge(vec![SafeTensors::parse(&primary).unwrap(), SafeTensors::parse(&head).unwrap()]).unwrap();
        let weights = QwenWeights::from_checkpoint(&config, &merged).unwrap();
        assert_eq!(weights.embedding.len(), elements);
        drop(merged);
        let data_start = 8 + header.len();
        head[data_start..data_start + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
        let changed = SafeTensors::merge(vec![SafeTensors::parse(&primary).unwrap(), SafeTensors::parse(&head).unwrap()]).unwrap();
        assert!(validate_inventory(&config, &changed).unwrap_err().to_string().contains("differs"));
    }

    #[test]
    #[ignore = "requires the separately downloaded full checkpoint"]
    fn validates_full_checkpoint_from_environment() {
        let directory = std::env::var("INFEN_MODEL_DIR").expect("set INFEN_MODEL_DIR");
        let config_bytes = std::fs::read(format!("{directory}/config.json")).unwrap();
        let config = ModelConfig::from_json(&config_bytes).unwrap();
        let files = crate::loader::checkpoint::CheckpointFiles::load(std::path::Path::new(&directory)).unwrap();
        let checkpoint = files.parse().unwrap();
        validate_inventory(&config, &checkpoint).unwrap();
    }
}
