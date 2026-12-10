//! Explicit full-checkpoint numerical parity runner.
//!
//! This developer binary reuses internal modules by source path until the public
//! Engine construction API exists. It compares independently exported PyTorch
//! activations at embedding, selected decoder-layer, final-norm, and logits
//! boundaries.

#![allow(dead_code)]

#[path = "../cache.rs"]
mod cache;
#[path = "../config.rs"]
mod config;
#[path = "../dtype.rs"]
mod dtype;
#[path = "../error.rs"]
mod error;
#[path = "../kernel/mod.rs"]
mod kernel;
#[path = "../loader/mod.rs"]
mod loader;
#[path = "../model/mod.rs"]
mod model;
#[path = "../scratch.rs"]
mod scratch;
#[path = "../sampler.rs"]
mod sampler;
#[path = "../tensor.rs"]
mod tensor;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cache::KvCache;
use config::ModelConfig;
pub(crate) use error::{Error, Result};
use loader::safetensors::SafeTensors;
use model::qwen3::{ForwardPoint, Qwen3};
use model::weights::QwenWeights;
use scratch::Scratch;
use serde::Deserialize;

const EXPECTED_REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";
const EXPECTED_TRANSFORMERS: &str = "4.51.0";
const EXPECTED_SOURCE_HASH: &str =
    "704c914530530a1acb0b443add1f520404e3ac2c28c0ab7e16f80f86cfe8ccb2";

#[derive(Debug, Deserialize)]
struct FixtureManifest {
    schema_version: u32,
    case: String,
    input: FixtureInput,
    reference: Reference,
    checkpoint: Checkpoint,
    tolerances: Tolerances,
    tensors: BTreeMap<String, TensorMeta>,
}

#[derive(Debug, Deserialize)]
struct Tolerances {
    absolute: f32,
    relative: f32,
    basis: String,
}

#[derive(Debug, Deserialize)]
struct FixtureInput {
    input_ids: Vec<u32>,
    attention_mask: Vec<u8>,
    position_ids: Vec<usize>,
    batch_size: usize,
    sequence_length: usize,
}

#[derive(Debug, Deserialize)]
struct Reference {
    implementation: String,
    transformers_version: String,
    qwen3_source_sha256: String,
    parameter_dtype: String,
    attention_implementation: String,
}

#[derive(Debug, Deserialize)]
struct Checkpoint {
    repository: String,
    revision: String,
    files: BTreeMap<String, FileDigest>,
}

#[derive(Debug, Deserialize)]
struct FileDigest {
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct TensorMeta {
    file: PathBuf,
    dtype: String,
    byte_order: String,
    layout: String,
    shape: Vec<usize>,
    elements: usize,
    bytes: usize,
    sha256: String,
    absolute_tolerance: Option<f32>,
    relative_tolerance: Option<f32>,
}

#[derive(Debug)]
struct ExpectedTensor {
    meta: TensorMeta,
    values: Vec<f32>,
}

#[derive(Debug)]
struct Comparison {
    compared: usize,
    failures: usize,
    first_failure: Option<Divergence>,
    max_absolute: Divergence,
    max_relative: Divergence,
}

#[derive(Clone, Copy, Debug, Default)]
struct Divergence {
    index: usize,
    actual: f32,
    reference: f32,
    absolute: f32,
    relative: f32,
    limit: f32,
}

fn main() {
    if let Err(message) = run() {
        eprintln!("checkpoint parity failed: {message}");
        std::process::exit(1);
    }
}

fn run() -> std::result::Result<(), String> {
    let (checkpoint_dir, fixture_dir, dispatch) = arguments()?;
    let total_started = Instant::now();
    let manifest_path = fixture_dir.join("manifest.json");
    let manifest: FixtureManifest = serde_json::from_slice(&read(&manifest_path, "manifest")?)
        .map_err(|error| format!("{}: invalid JSON: {error}", manifest_path.display()))?;
    validate_manifest(&manifest)?;
    validate_checkpoint_files(&checkpoint_dir, &manifest.checkpoint)?;
    let atol = manifest.tolerances.absolute;
    let rtol = manifest.tolerances.relative;
    eprintln!(
        "tolerance: atol={atol:.1e}, rtol={rtol:.1e} ({})",
        manifest.tolerances.basis
    );
    let expected = load_expected(&fixture_dir, manifest.tensors)?;

    let load_started = Instant::now();
    let config = ModelConfig::from_json(&read(&checkpoint_dir.join("config.json"), "config")?)
        .map_err(|error| error.to_string())?;
    let model_path = checkpoint_dir.join("model.safetensors");
    let model_bytes = read(&model_path, "checkpoint weights")?;
    let weights = {
        let checkpoint = SafeTensors::parse(&model_bytes).map_err(|error| error.to_string())?;
        QwenWeights::from_checkpoint(&config, &checkpoint).map_err(|error| error.to_string())?
    };
    drop(model_bytes);
    let pool = rayon::ThreadPoolBuilder::new()
        .build()
        .map_err(|error| error.to_string())?;
    let model = Qwen3::new_with_dispatch(&config, &weights, dispatch, Some(&pool))
        .map_err(|error| error.to_string())?;
    let load_elapsed = load_started.elapsed();

    let tokens = &manifest.input.input_ids;
    let mut cache = KvCache::new(
        config.num_hidden_layers(),
        tokens.len(),
        config.num_key_value_heads(),
        config.head_dim(),
    )
    .map_err(|error| error.to_string())?;
    let mut scratch =
        Scratch::new(&config, tokens.len(), tokens.len()).map_err(|error| error.to_string())?;
    let mut logits = vec![0.0; config.vocab_size()];
    let mut seen = BTreeSet::new();
    let mut failed_tensors = 0usize;
    let mut compared_elements = 0usize;

    eprintln!(
        "loaded {} parameters' tensors for {} layers in {}",
        weights.layers.len(),
        config.num_hidden_layers(),
        duration(load_elapsed)
    );
    let forward_started = Instant::now();
    model
        .prefill_chunk_observed(
            tokens,
            &mut cache,
            &mut scratch,
            &mut logits,
            &mut |point, actual| {
                let name = point_name(point);
                let Some(reference) = expected.get(&name) else {
                    return Ok(());
                };
                let tensor_atol = reference.meta.absolute_tolerance.unwrap_or(atol);
                let tensor_rtol = reference.meta.relative_tolerance.unwrap_or(rtol);
                let comparison = compare(actual, &reference.values, tensor_atol, tensor_rtol);
                compared_elements += comparison.compared;
                failed_tensors += usize::from(comparison.failures != 0);
                seen.insert(name.clone());
                report(
                    &name,
                    &reference.meta.shape,
                    tensor_atol,
                    tensor_rtol,
                    &comparison,
                );
                Ok(())
            },
        )
        .map_err(|error| error.to_string())?;
    let full_forward_elapsed = forward_started.elapsed();

    let reference_logits = &expected
        .get("final_token_logits")
        .ok_or_else(|| "fixture is missing final_token_logits".to_owned())?
        .values;
    let logit_meta = &expected["final_token_logits"].meta;
    let logit_atol = logit_meta.absolute_tolerance.unwrap_or(atol);
    let logit_rtol = logit_meta.relative_tolerance.unwrap_or(rtol);
    let (actual_token, actual_margin) = argmax_and_margin(&logits)?;
    let (reference_token, reference_margin) = argmax_and_margin(reference_logits)?;
    eprintln!(
        "greedy: actual_token={actual_token} reference_token={reference_token} actual_margin={actual_margin:.6e} reference_margin={reference_margin:.6e}"
    );
    if actual_token != reference_token {
        return Err("greedy token differs from the reference".into());
    }

    // Exercise the actual cache boundary on the full checkpoint: prefill all but
    // the final input, then decode that final token and compare with the
    // independent full-prefix PyTorch logits.
    let mut cached_cache = KvCache::new(
        config.num_hidden_layers(),
        tokens.len(),
        config.num_key_value_heads(),
        config.head_dim(),
    )
    .map_err(|error| error.to_string())?;
    let mut cached_scratch =
        Scratch::new(&config, tokens.len() - 1, tokens.len()).map_err(|error| error.to_string())?;
    let mut cached_logits = vec![0.0; config.vocab_size()];
    let cached_started = Instant::now();
    model
        .prefill_chunk(
            &tokens[..tokens.len() - 1],
            &mut cached_cache,
            &mut cached_scratch,
            &mut cached_logits,
        )
        .map_err(|error| error.to_string())?;
    model
        .decode_one(
            tokens[tokens.len() - 1],
            &mut cached_cache,
            &mut cached_scratch,
            &mut cached_logits,
        )
        .map_err(|error| error.to_string())?;
    let cached_elapsed = cached_started.elapsed();
    let cached_comparison = compare(&cached_logits, reference_logits, logit_atol, logit_rtol);
    compared_elements += cached_comparison.compared;
    failed_tensors += usize::from(cached_comparison.failures != 0);
    report(
        "cached_final_token_logits",
        &[1, config.vocab_size()],
        logit_atol,
        logit_rtol,
        &cached_comparison,
    );
    let (cached_token, cached_margin) = argmax_and_margin(&cached_logits)?;
    eprintln!(
        "cached greedy: token={cached_token} margin={cached_margin:.6e} committed_positions={}",
        cached_cache.len()
    );
    if cached_token != reference_token {
        return Err("cached greedy token differs from the reference".into());
    }

    let expected_names: BTreeSet<_> = expected.keys().cloned().collect();
    if seen != expected_names {
        let missing: Vec<_> = expected_names.difference(&seen).collect();
        return Err(format!("fixture tensors were not observed: {missing:?}"));
    }
    eprintln!(
        "summary: case={}, tokens={}, tensors={}, elements={}, failures={}, load={}, full_forward={}, cached_forward={}, total={}",
        manifest.case,
        tokens.len(),
        seen.len() + 1,
        compared_elements,
        failed_tensors,
        duration(load_elapsed),
        duration(full_forward_elapsed),
        duration(cached_elapsed),
        duration(total_started.elapsed()),
    );
    if failed_tensors != 0 {
        return Err(format!(
            "{failed_tensors} of {} tensors diverged",
            seen.len() + 1
        ));
    }
    println!(
        "checkpoint parity passed: {} tensors, {} elements",
        seen.len() + 1,
        compared_elements
    );
    Ok(())
}

fn validate_checkpoint_files(
    directory: &Path,
    checkpoint: &Checkpoint,
) -> std::result::Result<(), String> {
    if directory.file_name().and_then(|name| name.to_str()) != Some(EXPECTED_REVISION) {
        return Err(format!(
            "checkpoint directory must be named for revision {EXPECTED_REVISION}"
        ));
    }
    for name in ["config.json", "model.safetensors"] {
        let expected = checkpoint
            .files
            .get(name)
            .ok_or_else(|| format!("fixture has no digest for {name}"))?;
        let path = directory.join(name);
        let actual = sha256sum(&path)?;
        if actual != expected.sha256 {
            return Err(format!(
                "checkpoint digest mismatch for {}: expected {}, got {actual}",
                path.display(),
                expected.sha256
            ));
        }
    }
    Ok(())
}

fn validate_manifest(manifest: &FixtureManifest) -> std::result::Result<(), String> {
    if manifest.schema_version != 1
        || manifest.reference.implementation != "huggingface/transformers"
        || manifest.reference.transformers_version != EXPECTED_TRANSFORMERS
        || manifest.reference.qwen3_source_sha256 != EXPECTED_SOURCE_HASH
        || manifest.reference.parameter_dtype != "float32"
        || manifest.reference.attention_implementation != "eager"
        || manifest.checkpoint.repository != "Qwen/Qwen3-0.6B"
        || manifest.checkpoint.revision != EXPECTED_REVISION
    {
        return Err("fixture provenance does not match the pinned reference contract".into());
    }
    if !manifest.tolerances.absolute.is_finite()
        || manifest.tolerances.absolute < 0.0
        || !manifest.tolerances.relative.is_finite()
        || manifest.tolerances.relative < 0.0
        || manifest.tolerances.basis.is_empty()
    {
        return Err("fixture has invalid or unexplained tolerances".into());
    }
    let input = &manifest.input;
    if input.batch_size != 1
        || input.sequence_length < 2
        || input.sequence_length != input.input_ids.len()
        || input.attention_mask != vec![1; input.sequence_length]
        || input.position_ids != (0..input.sequence_length).collect::<Vec<_>>()
    {
        return Err("fixture input is not an unpadded batch-one contiguous prefix".into());
    }
    Ok(())
}

fn load_expected(
    directory: &Path,
    tensors: BTreeMap<String, TensorMeta>,
) -> std::result::Result<BTreeMap<String, ExpectedTensor>, String> {
    let mut result = BTreeMap::new();
    for (name, meta) in tensors {
        if meta.dtype != "float32" || meta.byte_order != "little" || meta.layout != "C" {
            return Err(format!("tensor {name} has an unsupported storage contract"));
        }
        for (kind, tolerance) in [
            ("absolute", meta.absolute_tolerance),
            ("relative", meta.relative_tolerance),
        ] {
            if tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(format!("tensor {name} has invalid {kind} tolerance"));
            }
        }
        let elements = checked_elements(&meta.shape, &name)?;
        if elements != meta.elements || meta.bytes != elements * 4 {
            return Err(format!("tensor {name} metadata has inconsistent sizes"));
        }
        let path = directory.join(&meta.file);
        let bytes = read(&path, "reference tensor")?;
        if bytes.len() != meta.bytes || sha256sum(&path)? != meta.sha256 {
            return Err(format!(
                "tensor {name} byte length or SHA-256 does not match manifest"
            ));
        }
        let values = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        result.insert(name, ExpectedTensor { meta, values });
    }
    Ok(result)
}

fn point_name(point: ForwardPoint) -> String {
    match point {
        ForwardPoint::Embedding => "embedding".into(),
        ForwardPoint::LayerOutput(index) => format!("layer_{index:02}_output"),
        ForwardPoint::FinalNorm => "final_norm".into(),
        ForwardPoint::Logits => "final_token_logits".into(),
    }
}

fn arguments() -> std::result::Result<(PathBuf, PathBuf, kernel::Dispatch), String> {
    let mut arguments = std::env::args_os();
    let program = arguments.next().unwrap_or_default();
    let checkpoint = arguments.next();
    let fixtures = arguments.next();
    let backend = arguments.next().unwrap_or_else(|| "optimized".into());
    if checkpoint.is_none() || fixtures.is_none() || arguments.next().is_some() {
        return Err(format!(
            "usage: {} CHECKPOINT_DIR EXPORTED_FIXTURE_DIR [scalar|threaded|optimized]",
            program.to_string_lossy()
        ));
    }
    let dispatch = match backend.to_str() {
        Some("scalar") => kernel::Dispatch::Scalar,
        Some("threaded") => kernel::Dispatch::Threaded,
        Some("optimized") => kernel::Dispatch::Optimized,
        _ => return Err("backend must be scalar, threaded, or optimized".into()),
    };
    Ok((
        checkpoint.unwrap().into(),
        fixtures.unwrap().into(),
        dispatch,
    ))
}

fn read(path: &Path, description: &str) -> std::result::Result<Vec<u8>, String> {
    fs::read(path)
        .map_err(|error| format!("could not read {description} {}: {error}", path.display()))
}

fn sha256sum(path: &Path) -> std::result::Result<String, String> {
    let output = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|error| format!("could not hash {}: {error}", path.display()))?;
    if !output.status.success() {
        return Err(format!("sha256sum failed for {}", path.display()));
    }
    String::from_utf8(output.stdout)
        .map_err(|error| error.to_string())?
        .split_whitespace()
        .next()
        .map(str::to_owned)
        .ok_or_else(|| format!("sha256sum returned no digest for {}", path.display()))
}

fn checked_elements(shape: &[usize], name: &str) -> std::result::Result<usize, String> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(format!("tensor {name} has invalid shape {shape:?}"));
    }
    shape
        .iter()
        .try_fold(1usize, |count, &width| count.checked_mul(width))
        .ok_or_else(|| {
            format!("tensor {name} shape {shape:?} overflows the platform element count")
        })
}

fn compare(actual: &[f32], reference: &[f32], atol: f32, rtol: f32) -> Comparison {
    if actual.len() != reference.len() {
        return Comparison {
            compared: actual.len().max(reference.len()),
            failures: actual.len().max(reference.len()),
            first_failure: None,
            max_absolute: Divergence::default(),
            max_relative: Divergence::default(),
        };
    }
    let mut result = Comparison {
        compared: actual.len(),
        failures: 0,
        first_failure: None,
        max_absolute: Divergence::default(),
        max_relative: Divergence::default(),
    };
    for (index, (&actual, &reference)) in actual.iter().zip(reference).enumerate() {
        let absolute = (actual - reference).abs();
        let relative = absolute / reference.abs().max(f32::MIN_POSITIVE);
        let limit = atol + rtol * reference.abs();
        let divergence = Divergence {
            index,
            actual,
            reference,
            absolute,
            relative,
            limit,
        };
        if !actual.is_finite() || !reference.is_finite() || absolute > limit {
            result.failures += 1;
            result.first_failure.get_or_insert(divergence);
        }
        if index == 0 || absolute > result.max_absolute.absolute {
            result.max_absolute = divergence;
        }
        if index == 0 || relative > result.max_relative.relative {
            result.max_relative = divergence;
        }
    }
    result
}

fn report(name: &str, shape: &[usize], atol: f32, rtol: f32, result: &Comparison) {
    let status = if result.failures == 0 { "PASS" } else { "FAIL" };
    eprintln!(
        "  {status} {name} shape={shape:?} failures={}/{} atol={atol:.1e} rtol={rtol:.1e}",
        result.failures, result.compared
    );
    if let Some(first) = result.first_failure {
        eprintln!("    first: {}", describe(first));
    }
    eprintln!("    max abs: {}", describe(result.max_absolute));
}

fn argmax_and_margin(values: &[f32]) -> std::result::Result<(usize, f32), String> {
    if values.len() < 2 || values.iter().any(|value| !value.is_finite()) {
        return Err("cannot compute greedy margin from invalid logits".into());
    }
    let mut first = (0usize, values[0]);
    let mut second = (1usize, values[1]);
    if second.1 > first.1 {
        std::mem::swap(&mut first, &mut second);
    }
    for (index, &value) in values.iter().enumerate().skip(2) {
        if value > first.1 {
            second = first;
            first = (index, value);
        } else if value > second.1 {
            second = (index, value);
        }
    }
    Ok((first.0, first.1 - second.1))
}

fn describe(value: Divergence) -> String {
    format!(
        "index={} actual={:.9e} reference={:.9e} abs={:.9e} rel={:.9e} limit={:.9e}",
        value.index, value.actual, value.reference, value.absolute, value.relative, value.limit
    )
}

fn duration(value: Duration) -> String {
    format!("{:.3}s", value.as_secs_f64())
}
