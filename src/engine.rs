//! Validated construction of a model and its matching tokenizer.

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::fs;
use std::path::Path;

use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::kernel::Dispatch;
use crate::loader::checkpoint::CheckpointFiles;
use crate::model::Qwen3;
use crate::model::weights::QwenWeights;
use crate::session::{Session, SessionOptions};
use crate::tokenizer::Tokenizer;

/// Storage representation for model weight buffers. Packed formats require Vulkan.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum WeightRepresentation {
    /// Expand checkpoint weights to full-precision f32 (default).
    #[default]
    F32,
    /// Keep exactly representable BF16 values in packed 16-bit storage.
    PackedBf16,
    /// Experimental blockwise signed 8-bit quantization; 32 weights per scale.
    Q8,
    /// Experimental blockwise signed 4-bit quantization; 32 weights per scale.
    Q4,
}

/// Device used for model execution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ExecutionDevice {
    #[default]
    Cpu,
    /// Native Vulkan. Software adapters require an explicit test opt-in.
    Vulkan {
        adapter_index: Option<usize>,
        allow_software: bool,
    },
}

/// CPU kernel selection performed while constructing an engine.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum CpuDispatch {
    /// Select the best supported implementation for the current machine.
    #[default]
    Auto,
    /// Always use the portable scalar implementation.
    Scalar,
    /// Parallelize independent projection rows across available CPU threads.
    Threaded,
    /// Use persistent workers, lane reductions, and token-tiled GEMM.
    Optimized,
}

/// Options that control immutable model construction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LoadOptions {
    /// Representation used after checkpoint materialization.
    pub weight_representation: WeightRepresentation,
    /// CPU implementation selected for model operations.
    pub cpu_dispatch: CpuDispatch,
    /// Worker count for parallel CPU backends. `None` uses available parallelism.
    pub cpu_threads: Option<usize>,
    pub execution_device: ExecutionDevice,
}

/// An immutable loaded model and its matching tokenizer.
///
/// Expensive checkpoint parsing and weight conversion happen once here. Mutable
/// KV cache and scratch storage belong to sessions created from the engine.
#[derive(Debug)]
pub struct Engine {
    config: ModelConfig,
    weights: Option<QwenWeights>,
    tokenizer: Tokenizer,
    cpu_dispatch: CpuDispatch,
    cpu_pool: Option<ThreadPool>,
    #[cfg(feature = "vulkan")]
    vulkan: Option<crate::backend::vulkan::VulkanModel>,
}

impl Engine {
    /// Load a Qwen3 model directory containing `config.json`,
    /// `model.safetensors` (or `model.safetensors.index.json` with its shards),
    /// and the tokenizer assets. A single file takes precedence if both exist.
    pub fn load(path: impl AsRef<Path>, options: LoadOptions) -> Result<Self> {
        let path = path.as_ref();
        validate_options(options)?;
        #[cfg(feature = "vulkan")]
        let mut vulkan_device = match options.execution_device {
            ExecutionDevice::Cpu => None,
            ExecutionDevice::Vulkan {
                adapter_index,
                allow_software,
            } => {
                let info =
                    crate::backend::vulkan::select_adapter(adapter_index, None, allow_software)?;
                Some(crate::backend::vulkan::VulkanDevice::open(&info)?)
            }
        };
        #[cfg(not(feature = "vulkan"))]
        if matches!(options.execution_device, ExecutionDevice::Vulkan { .. }) {
            crate::backend::vulkan_unavailable()?;
        }
        let cpu_dispatch = resolve_dispatch(options.cpu_dispatch);
        let cpu_pool = match (options.execution_device, cpu_dispatch) {
            (ExecutionDevice::Vulkan { .. }, _) => None,
            (_, CpuDispatch::Scalar) => None,
            (_, CpuDispatch::Threaded | CpuDispatch::Optimized) => Some(
                ThreadPoolBuilder::new()
                    .num_threads(options.cpu_threads.unwrap_or_else(default_threads))
                    .thread_name(|index| format!("infen-cpu-{index}"))
                    .build()
                    .map_err(|error| {
                        Error::InvalidConfig(format!("could not create CPU worker pool: {error}"))
                    })?,
            ),
            (_, CpuDispatch::Auto) => unreachable!(),
        };

        // Validate the inexpensive assets before retaining the large checkpoint
        // byte buffer and materializing its f32 weights.
        let config_path = path.join("config.json");
        let config_bytes = read(&config_path, "reading model configuration")?;
        let config = ModelConfig::from_json(&config_bytes)?;
        let tokenizer = Tokenizer::load(path)?;
        validate_tokenizer(&config, &tokenizer)?;
        let checkpoint_files = CheckpointFiles::load(path)?;
        // Packed BF16 is the checkpoint's own byte layout: upload it directly
        // instead of building, validating and re-encoding a full f32 host copy.
        #[cfg(feature = "vulkan")]
        if options.weight_representation == WeightRepresentation::PackedBf16 {
            if let Some(device) = vulkan_device.take() {
                let checkpoint = checkpoint_files.parse()?;
                let source = crate::backend::vulkan::WeightSource::from_checkpoint(&config, &checkpoint)?;
                let vulkan = crate::backend::vulkan::VulkanModel::from_source(
                    device, &config, &source, options.weight_representation)?;
                return Ok(Self { config, weights: None, tokenizer, cpu_dispatch, cpu_pool, vulkan: Some(vulkan) });
            }
        }
        let weights = {
            let checkpoint = checkpoint_files.parse()?;
            QwenWeights::from_checkpoint(&config, &checkpoint)?
        };
        drop(checkpoint_files);

        // This performs the final structural and finite-value validation before
        // the model can be exposed to a session.
        Qwen3::new_with_dispatch(
            &config,
            &weights,
            if matches!(options.execution_device, ExecutionDevice::Cpu) {
                kernel_dispatch(resolve_dispatch(options.cpu_dispatch))
            } else {
                Dispatch::Scalar
            },
            cpu_pool.as_ref(),
        )?;
        #[cfg(feature = "vulkan")]
        let vulkan = vulkan_device
            .map(|device| crate::backend::vulkan::VulkanModel::new_with_representation(device, &config, &weights, options.weight_representation))
            .transpose()?;
        let weights = if matches!(options.execution_device, ExecutionDevice::Cpu) {
            Some(weights)
        } else {
            None
        };

        Ok(Self {
            config,
            weights,
            tokenizer,
            cpu_dispatch,
            cpu_pool,
            #[cfg(feature = "vulkan")]
            vulkan,
        })
    }

    /// Return the validated model configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Return the tokenizer loaded from the same model directory.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Return the CPU implementation selected at load time.
    pub fn cpu_dispatch(&self) -> CpuDispatch {
        self.cpu_dispatch
    }

    /// Human-readable identity of the backend that will execute sessions.
    pub fn backend_description(&self) -> String {
        #[cfg(feature = "vulkan")]
        if let Some(model) = &self.vulkan {
            return format!("Vulkan {}", model.adapter_info());
        }
        format!("CPU {:?}", self.cpu_dispatch)
    }

    /// Allocate independent mutable generation state borrowing this engine's
    /// immutable model weights.
    pub fn session(&self, options: SessionOptions) -> Result<Session<'_>> {
        #[cfg(feature = "vulkan")]
        if let Some(model) = &self.vulkan {
            return Session::new_vulkan(model, &self.config, options);
        }
        Session::new(self.model()?, options)
    }

    /// Create a short-lived checked model view for a session.
    pub(crate) fn model(&self) -> Result<Qwen3<'_>> {
        Ok(Qwen3::from_validated_parts(
            &self.config,
            self.weights.as_ref().ok_or_else(|| {
                Error::InvalidState("CPU model weights were released after Vulkan upload".into())
            })?,
            kernel_dispatch(self.cpu_dispatch),
            self.cpu_pool.as_ref(),
        ))
    }
}

fn validate_options(options: LoadOptions) -> Result<()> {
    match options.weight_representation {
        WeightRepresentation::F32 => {}
        WeightRepresentation::PackedBf16 | WeightRepresentation::Q8 | WeightRepresentation::Q4 => {
            if matches!(options.execution_device, ExecutionDevice::Cpu) {
                return Err(Error::Unsupported("packed BF16, Q8, and Q4 weights require Vulkan execution".into()));
            }
        }
    }
    match options.cpu_dispatch {
        CpuDispatch::Auto
        | CpuDispatch::Scalar
        | CpuDispatch::Threaded
        | CpuDispatch::Optimized => {}
    }
    match options.execution_device {
        ExecutionDevice::Cpu | ExecutionDevice::Vulkan { .. } => {}
    }
    if options.cpu_threads == Some(0) {
        return Err(Error::InvalidConfig(
            "CPU thread count must be nonzero".into(),
        ));
    }
    Ok(())
}

fn resolve_dispatch(dispatch: CpuDispatch) -> CpuDispatch {
    match dispatch {
        CpuDispatch::Auto => {
            if std::thread::available_parallelism().map_or(false, |threads| threads.get() > 1) {
                CpuDispatch::Threaded
            } else {
                CpuDispatch::Scalar
            }
        }
        CpuDispatch::Scalar | CpuDispatch::Threaded | CpuDispatch::Optimized => dispatch,
    }
}

fn kernel_dispatch(dispatch: CpuDispatch) -> Dispatch {
    match dispatch {
        CpuDispatch::Scalar => Dispatch::Scalar,
        CpuDispatch::Threaded => Dispatch::Threaded,
        CpuDispatch::Optimized => Dispatch::Optimized,
        CpuDispatch::Auto => unreachable!("CPU dispatch must be resolved during engine loading"),
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

fn validate_tokenizer(config: &ModelConfig, tokenizer: &Tokenizer) -> Result<()> {
    if tokenizer.vocab_len() > config.vocab_size() {
        return Err(Error::InvalidConfig(format!(
            "tokenizer has {} token IDs but the model vocabulary has {} entries",
            tokenizer.vocab_len(),
            config.vocab_size()
        )));
    }

    for (name, id) in [
        ("bos_token_id", config.bos_token_id()),
        ("eos_token_id", config.eos_token_id()),
    ] {
        if tokenizer.token(id.into()).is_none() {
            return Err(Error::InvalidConfig(format!(
                "model {name} {id} is not defined by the tokenizer assets"
            )));
        }
    }
    Ok(())
}

fn read(path: &Path, context: &str) -> Result<Vec<u8>> {
    fs::read(path).map_err(|source| Error::Io {
        context: format!("{context} at {}", path.display()),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_select_the_supported_baseline() {
        let options = LoadOptions::default();
        assert_eq!(options.weight_representation, WeightRepresentation::F32);
        assert_eq!(options.cpu_dispatch, CpuDispatch::Auto);
        let expected = if std::thread::available_parallelism().map_or(false, |n| n.get() > 1) {
            CpuDispatch::Threaded
        } else {
            CpuDispatch::Scalar
        };
        assert_eq!(resolve_dispatch(options.cpu_dispatch), expected);
    }

    #[test]
    fn missing_config_reports_the_exact_asset_path() {
        let directory = std::env::temp_dir().join(format!(
            "infen-engine-missing-config-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let expected = directory.join("config.json");
        let error = Engine::load(&directory, LoadOptions::default()).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("reading model configuration"));
        assert!(message.contains(&expected.display().to_string()));
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn unavailable_vulkan_fails_before_reading_checkpoint_assets() {
        let error = Engine::load(
            "/path/that/does/not/exist",
            LoadOptions {
                execution_device: ExecutionDevice::Vulkan {
                    adapter_index: None,
                    allow_software: false,
                },
                ..LoadOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("lacks the `vulkan` feature"));
    }
}
