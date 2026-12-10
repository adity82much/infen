use super::VulkanDevice;
use crate::config::ModelConfig;
use crate::engine::WeightRepresentation;
use crate::error::{Error, Result};
use crate::loader::safetensors::SafeTensors;
use crate::model::weights::{LayerWeights, QwenWeights, materialize, validate_inventory};
use crate::packed::{encode, encoded_bytes, format_id};
use std::sync::mpsc;
use std::sync::Mutex;
const BATCH: usize = 8;
const PARAMS_PER_PAGE: usize = 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputMode {
    None,
    LastLogits,
    LastGreedy,
    AllGreedy,
}

/// Records every dispatch of one submission into a single compute pass; wgpu
/// still inserts the storage barriers between dispatches inside the pass. The
/// pass is closed only around buffer copies and before finishing.
struct Recorder {
    encoder: wgpu::CommandEncoder,
    pass: Option<wgpu::ComputePass<'static>>,
}

impl Recorder {
    fn new(encoder: wgpu::CommandEncoder) -> Self { Self { encoder, pass: None } }
    fn pass(&mut self) -> &mut wgpu::ComputePass<'static> {
        if self.pass.is_none() {
            self.pass = Some(self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Qwen operations"),
                timestamp_writes: None,
            }).forget_lifetime());
        }
        self.pass.as_mut().expect("pass was just opened")
    }
    fn copy_buffer_to_buffer(&mut self, source: &wgpu::Buffer, source_offset: u64,
        destination: &wgpu::Buffer, destination_offset: u64, size: u64) {
        self.pass = None;
        self.encoder.copy_buffer_to_buffer(source, source_offset, destination, destination_offset, size);
    }
    fn finish(mut self) -> wgpu::CommandBuffer {
        self.pass = None;
        self.encoder.finish()
    }
}
#[derive(Debug)]
struct Layer {
    input_norm: wgpu::Buffer,
    query: wgpu::Buffer,
    key: wgpu::Buffer,
    value: wgpu::Buffer,
    query_norm: wgpu::Buffer,
    key_norm: wgpu::Buffer,
    output: wgpu::Buffer,
    post_norm: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    down: wgpu::Buffer,
}
#[derive(Debug)]
struct Shard {
    first: usize,
    rows: usize,
    buffer: wgpu::Buffer,
}
#[derive(Debug)]
struct DispatchSlot {
    buffers: [wgpu::Buffer; 7],
    bind: wgpu::BindGroup,
}
#[derive(Debug)]
struct DispatchPage {
    metadata: wgpu::Buffer,
    bytes: Vec<u8>,
}
#[derive(Debug, Default)]
struct DispatchArena {
    slots: Vec<DispatchSlot>,
    pages: Vec<DispatchPage>,
    cursor: usize,
    in_flight: bool,
}
#[derive(Debug)]
struct Pipelines {
    layout: wgpu::BindGroupLayout,
    embed: wgpu::ComputePipeline,
    norm: wgpu::ComputePipeline,
    norm_in_place: wgpu::ComputePipeline,
    rope_prepare: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    kv_write: wgpu::ComputePipeline,
    attention_scores: wgpu::ComputePipeline,
    attention_softmax: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    residual: wgpu::ComputePipeline,
    swiglu: wgpu::ComputePipeline,
    head: wgpu::ComputePipeline,
    argmax_stripes: wgpu::ComputePipeline,
    argmax_finish: wgpu::ComputePipeline,
    batch_embed: wgpu::ComputePipeline,
    batch_gemm: wgpu::ComputePipeline,
    batch_rope: wgpu::ComputePipeline,
    batch_kv_write: wgpu::ComputePipeline,
    batch_attention_scores: wgpu::ComputePipeline,
    batch_attention_softmax: wgpu::ComputePipeline,
    batch_attention: wgpu::ComputePipeline,
    batch_argmax_stripes: wgpu::ComputePipeline,
    batch_argmax_finish: wgpu::ComputePipeline,
}

#[derive(Debug)]
pub(crate) struct VulkanModel {
    gpu: VulkanDevice,
    config: ModelShape,
    embedding: Vec<Shard>,
    layers: Vec<Layer>,
    final_norm: wgpu::Buffer,
    pipelines: Pipelines,
    dummy: [wgpu::Buffer; 6],
}
#[derive(Clone, Copy, Debug)]
struct ModelShape {
    hidden: usize,
    intermediate: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_width: usize,
    kv_width: usize,
    layers: usize,
    vocab: usize,
    epsilon: f32,
    theta: f32,
}
#[derive(Debug)]
pub(crate) struct VulkanState {
    hidden: wgpu::Buffer,
    norm: wgpu::Buffer,
    query: wgpu::Buffer,
    key: wgpu::Buffer,
    value: wgpu::Buffer,
    attention: wgpu::Buffer,
    attention_scores: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    kv: Vec<wgpu::Buffer>,
    rope: wgpu::Buffer,
    logits: wgpu::Buffer,
    status: wgpu::Buffer,
    stripe_scores: wgpu::Buffer,
    stripe_indices: wgpu::Buffer,
    greedy: wgpu::Buffer,
    status_read: wgpu::Buffer,
    logits_read: wgpu::Buffer,
    batch_hidden: wgpu::Buffer,
    batch_norm: wgpu::Buffer,
    batch_query: wgpu::Buffer,
    batch_key: wgpu::Buffer,
    batch_value: wgpu::Buffer,
    batch_attention: wgpu::Buffer,
    batch_scores: wgpu::Buffer,
    batch_gate: wgpu::Buffer,
    batch_up: wgpu::Buffer,
    batch_logits: wgpu::Buffer,
    batch_stripe_scores: wgpu::Buffer,
    batch_stripe_indices: wgpu::Buffer,
    batch_greedy: wgpu::Buffer,
    dispatch: Mutex<DispatchArena>,
    capacity: usize,
    committed: usize,
}
impl VulkanState {
    pub(crate) fn reset(&mut self) {
        self.committed = 0;
    }
    pub(crate) fn committed(&self) -> usize {
        self.committed
    }
    pub(crate) fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.committed {
            return Err(Error::InvalidState(format!(
                "cannot extend Vulkan KV state from {} to {len}", self.committed
            )));
        }
        self.committed = len;
        Ok(())
    }
}

impl VulkanModel {
    pub(crate) fn adapter_info(&self) -> &super::AdapterInfo {
        &self.gpu.info
    }
    pub(crate) fn new(gpu: VulkanDevice, c: &ModelConfig, w: &QwenWeights) -> Result<Self> {
        Self::new_with_representation(gpu, c, w, WeightRepresentation::F32)
    }
    pub(crate) fn new_with_representation(
        gpu: VulkanDevice, c: &ModelConfig, w: &QwenWeights,
        representation: WeightRepresentation,
    ) -> Result<Self> {
        Self::from_source(gpu, c, &WeightSource::from(w), representation)
    }
    pub(crate) fn from_source(
        gpu: VulkanDevice, c: &ModelConfig, w: &WeightSource<'_>,
        representation: WeightRepresentation,
    ) -> Result<Self> {
        let shape = ModelShape {
            hidden: c.hidden_size(),
            intermediate: c.intermediate_size(),
            q_heads: c.num_attention_heads(),
            kv_heads: c.num_key_value_heads(),
            head_dim: c.head_dim(),
            q_width: c.query_width(),
            kv_width: c.key_value_width(),
            layers: c.num_hidden_layers(),
            vocab: c.vocab_size(),
            epsilon: c.rms_norm_eps(),
            theta: c.rope_theta(),
        };
        for (n, v) in [
            ("hidden", shape.hidden),
            ("intermediate", shape.intermediate),
            ("query width", shape.q_width),
            ("KV width", shape.kv_width),
            ("layers", shape.layers),
            ("vocabulary", shape.vocab),
        ] {
            u32::try_from(v).map_err(|_| {
                Error::InvalidConfig(format!("Vulkan {n} exceeds u32 shader indexing"))
            })?;
        }
        for (name, rows) in [
            ("attention heads", shape.q_heads),
        ] {
            if rows > gpu.limits.max_compute_workgroups_per_dimension as usize {
                return Err(Error::InvalidConfig(format!(
                    "Vulkan {name} exceeds the workgroup dispatch limit"
                )));
            }
        }
        let dispatch_limit = gpu.limits.max_compute_workgroups_per_dimension as usize;
        let available = (gpu.limits.max_storage_buffer_binding_size as u64)
            .min(gpu.limits.max_buffer_size) as usize;
        let head_width = dispatch_limit.min(64).max(1);
        let mut low = 0usize;
        let mut high = shape.vocab.min(dispatch_limit.saturating_mul(head_width));
        while low < high {
            let mid = low + (high - low + 1) / 2;
            let elements = mid.checked_mul(shape.hidden)
                .ok_or_else(|| Error::InvalidConfig("embedding shard size overflow".into()))?;
            if encoded_bytes(elements, representation)?.next_multiple_of(16) <= available { low = mid; }
            else { high = mid - 1; }
        }
        if low == 0 {
            return Err(Error::CapacityExceeded {
                requested: encoded_bytes(shape.hidden, representation)?, available,
            });
        }
        let max_rows = low;
        #[cfg(test)]
        let max_rows = max_rows.min(if shape.vocab >= 67 { 67 } else { 3 });
        gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Qwen Vulkan kernels"),
                source: wgpu::ShaderSource::Wgsl(format!(
                    "const WEIGHT_FORMAT:u32={}u;\n{}",
                    format_id(representation), include_str!("qwen.wgsl")
                ).into()),
            });
        let entries = (0..8)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding == 5 || binding == 6,
                    },
                    has_dynamic_offset: binding == 6,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Qwen operation layout"),
                entries: &entries,
            });
        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Qwen pipeline layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = |entry: &str| {
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let pipelines = Pipelines {
            embed: pipeline("embed"),
            norm: pipeline("norm"),
            norm_in_place: pipeline("norm_in_place"),
            rope_prepare: pipeline("rope_prepare"),
            rope: pipeline("rope"),
            kv_write: pipeline("kv_write"),
            attention_scores: pipeline("attention_scores"),
            attention_softmax: pipeline("attention_softmax"),
            attention: pipeline("attention"),
            residual: pipeline("residual"),
            swiglu: pipeline("swiglu"),
            head: pipeline("head"),
            argmax_stripes: pipeline("argmax_stripes"),
            argmax_finish: pipeline("argmax_finish"),
            batch_embed: pipeline("batch_embed"),
            batch_gemm: pipeline("batch_gemm"),
            batch_rope: pipeline("batch_rope"),
            batch_kv_write: pipeline("batch_kv_write"),
            batch_attention_scores: pipeline("batch_attention_scores"),
            batch_attention_softmax: pipeline("batch_attention_softmax"),
            batch_attention: pipeline("batch_attention"),
            batch_argmax_stripes: pipeline("batch_argmax_stripes"),
            batch_argmax_finish: pipeline("batch_argmax_finish"),
            layout,
        };
        let mut embedding = Vec::new();
        for first in (0..shape.vocab).step_by(max_rows) {
            let rows = (shape.vocab - first).min(max_rows);
            embedding.push(Shard {
                first,
                rows,
                buffer: upload_weight(&gpu, "embedding shard",
                    w.embedding.rows(first, rows, shape.hidden), representation, available)?,
            });
        }
        let layers = w.layers.iter().map(|l| upload_layer(&gpu, l, representation, available))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = upload(&gpu, "final norm", &w.final_norm);
        let dummy =
            std::array::from_fn(|index| gpu.storage(&format!("Qwen dummy {index}"), &[0, 0, 0, 0]));
        let validation = pollster::block_on(gpu.device.pop_error_scope());
        let oom = pollster::block_on(gpu.device.pop_error_scope());
        if let Some(error) = validation {
            return Err(Error::InvalidConfig(format!(
                "Vulkan Qwen pipeline validation failed: {error}"
            )));
        }
        if let Some(error) = oom {
            return Err(Error::InvalidConfig(format!(
                "Vulkan Qwen upload failed: {error}"
            )));
        }
        Ok(Self {
            gpu,
            config: shape,
            embedding,
            layers,
            final_norm,
            pipelines,
            dummy,
        })
    }
    pub(crate) fn state(&self, capacity: usize) -> Result<VulkanState> {
        let _operation = self.gpu.lock_operation()?;
        if capacity == 0 {
            return Err(Error::InvalidConfig(
                "Vulkan context capacity must be nonzero".into(),
            ));
        }
        let kv_len = 2usize
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(self.config.kv_width))
            .ok_or_else(|| Error::InvalidConfig("Vulkan KV dimensions overflow".into()))?;
        u32::try_from(kv_len)
            .map_err(|_| Error::InvalidConfig("Vulkan KV element indexing exceeds u32".into()))?;
        kv_len.checked_mul(self.config.layers).and_then(|v| v.checked_mul(4))
            .ok_or_else(|| Error::InvalidConfig("Vulkan total KV byte size overflow".into()))?;
        if capacity > self.gpu.limits.max_compute_workgroups_per_dimension as usize {
            return Err(Error::CapacityExceeded {
                requested: capacity,
                available: self.gpu.limits.max_compute_workgroups_per_dimension as usize,
            });
        }
        let scores_len = self
            .config
            .q_heads
            .checked_mul(capacity)
            .ok_or_else(|| Error::InvalidConfig("Vulkan attention score dimensions overflow".into()))?;
        u32::try_from(scores_len)
            .map_err(|_| Error::InvalidConfig("Vulkan attention score indexing exceeds u32".into()))?;
        for (label, len) in [
            ("hidden", self.config.hidden),
            ("norm", self.config.hidden),
            ("query", self.config.q_width),
            ("key", self.config.kv_width),
            ("value", self.config.kv_width),
            ("attention", self.config.q_width),
            ("attention scores", scores_len),
            ("gate", self.config.intermediate),
            ("up", self.config.intermediate),
            ("layer KV", kv_len),
            ("RoPE factors", BATCH * self.config.head_dim),
            ("logits", self.config.vocab),
            ("status", 1),
            ("stripe scores", self.config.vocab.div_ceil(64)),
            ("stripe indices", self.config.vocab.div_ceil(64)),
            ("greedy", 1),
            ("batch hidden", BATCH * self.config.hidden),
            ("batch norm", BATCH * self.config.hidden.max(self.config.q_width).max(self.config.intermediate)),
            ("batch query", BATCH * self.config.q_width),
            ("batch key", BATCH * self.config.kv_width),
            ("batch value", BATCH * self.config.kv_width),
            ("batch attention", BATCH * self.config.q_width),
            ("batch scores", BATCH * scores_len),
            ("batch gate", BATCH * self.config.intermediate),
            ("batch up", BATCH * self.config.intermediate),
            ("batch logits", BATCH * self.config.vocab),
            ("batch stripe scores", BATCH * self.config.vocab.div_ceil(64)),
            ("batch stripe indices", BATCH * self.config.vocab.div_ceil(64)),
            ("batch greedy", BATCH),
        ] {
            self.validate_buffer(label, len)?;
        }
        self.gpu
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let state = VulkanState {
            hidden: self.create_empty("hidden", self.config.hidden),
            norm: self.create_empty("norm", self.config.hidden),
            query: self.create_empty("query", self.config.q_width),
            key: self.create_empty("key", self.config.kv_width),
            value: self.create_empty("value", self.config.kv_width),
            attention: self.create_empty("attention", self.config.q_width),
            attention_scores: self.create_empty("attention scores", scores_len),
            gate: self.create_empty("gate", self.config.intermediate),
            up: self.create_empty("up", self.config.intermediate),
            kv: (0..self.config.layers).map(|_| self.create_empty("layer KV", kv_len)).collect(),
            rope: self.create_empty("RoPE factors", BATCH * self.config.head_dim),
            logits: self.create_empty("logits", self.config.vocab),
            status: self.create_empty("status", 1),
            stripe_scores: self.create_empty("stripe scores", self.config.vocab.div_ceil(64)),
            stripe_indices: self.create_empty("stripe indices", self.config.vocab.div_ceil(64)),
            greedy: self.create_empty("greedy", 1),
            status_read: self.readback("status and greedy readback", ((BATCH + 2) * 4) as u64),
            logits_read: self.readback("status and logits readback", (self.config.vocab * 4 + 8) as u64),
            batch_hidden: self.create_empty("batch hidden", BATCH * self.config.hidden),
            batch_norm: self.create_empty("batch norm", BATCH * self.config.hidden.max(self.config.q_width).max(self.config.intermediate)),
            batch_query: self.create_empty("batch query", BATCH * self.config.q_width),
            batch_key: self.create_empty("batch key", BATCH * self.config.kv_width),
            batch_value: self.create_empty("batch value", BATCH * self.config.kv_width),
            batch_attention: self.create_empty("batch attention", BATCH * self.config.q_width),
            batch_scores: self.create_empty("batch scores", BATCH * scores_len),
            batch_gate: self.create_empty("batch gate", BATCH * self.config.intermediate),
            batch_up: self.create_empty("batch up", BATCH * self.config.intermediate),
            batch_logits: self.create_empty("batch logits", BATCH * self.config.vocab),
            batch_stripe_scores: self.create_empty("batch stripe scores", BATCH * self.config.vocab.div_ceil(64)),
            batch_stripe_indices: self.create_empty("batch stripe indices", BATCH * self.config.vocab.div_ceil(64)),
            batch_greedy: self.create_empty("batch greedy", BATCH),
            dispatch: Mutex::new(DispatchArena::default()),
            capacity,
            committed: 0,
        };
        if let Some(e) = pollster::block_on(self.gpu.device.pop_error_scope()) {
            let _ = pollster::block_on(self.gpu.device.pop_error_scope());
            return Err(Error::InvalidState(format!(
                "Vulkan session allocation validation failed: {e}"
            )));
        }
        if let Some(e) = pollster::block_on(self.gpu.device.pop_error_scope()) {
            return Err(Error::InvalidConfig(format!(
                "Vulkan session allocation failed: {e}"
            )));
        }
        Ok(state)
    }
    fn validate_buffer(&self, label: &str, len: usize) -> Result<()> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidConfig(format!("{label} byte size overflow")))?;
        let available = (self.gpu.limits.max_storage_buffer_binding_size as u64)
            .min(self.gpu.limits.max_buffer_size) as usize;
        if bytes > available {
            return Err(Error::CapacityExceeded {
                requested: bytes,
                available,
            });
        }
        Ok(())
    }
    fn create_empty(&self, label: &str, len: usize) -> wgpu::Buffer {
        self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub(crate) fn forward(&self, state: &mut VulkanState, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::InvalidToken(
                "Vulkan forward input must be nonempty".into(),
            ));
        }
        if state
            .committed
            .checked_add(tokens.len())
            .filter(|&v| v <= state.capacity)
            .is_none()
        {
            return Err(Error::CapacityExceeded {
                requested: state.committed.saturating_add(tokens.len()),
                available: state.capacity,
            });
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.config.vocab) {
            return Err(Error::InvalidToken(format!(
                "token ID {t} is outside the vocabulary"
            )));
        }
        if tokens.len() > 1 {
            return self.forward_batch_logits(state, tokens);
        }
        let _operation = self.gpu.lock_operation()?;
        self.begin_dispatch(state)?;
        self.gpu.queue.write_buffer(&state.status, 0, &[0, 0, 0, 0]);
        self.gpu
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = Recorder::new(self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Qwen forward"),
            }));
        for (offset, &token) in tokens.iter().enumerate() {
            if let Err(error) = self.record_token(
                &mut encoder,
                state,
                token as usize,
                state.committed + offset,
                OutputMode::LastLogits,
            ) {
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                return Err(error);
            }
        }
        let logits_bytes = self.config.vocab * 4;
        encoder.copy_buffer_to_buffer(&state.status, 0, &state.logits_read, 0, 4);
        encoder.copy_buffer_to_buffer(&state.logits, 0, &state.logits_read, 8, logits_bytes as u64);
        self.flush_dispatch(state);
        self.gpu.queue.submit(Some(encoder.finish()));
        let bytes = self.execution_view(state, &state.logits_read)?;
        let logits = bytes[8..]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        drop(bytes);
        state.logits_read.unmap();
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::Numeric(
                "Vulkan Qwen produced non-finite logits".into(),
            ));
        }
        state.committed += tokens.len();
        Ok(logits)
    }

    fn forward_batch_logits(&self, state: &mut VulkanState, tokens: &[u32]) -> Result<Vec<f32>> {
        let _operation = self.gpu.lock_operation()?;
        self.begin_dispatch(state)?;
        self.gpu.queue.write_buffer(&state.status, 0, &[0, 0, 0, 0]);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = Recorder::new(self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Qwen batched forward"),
        }));
        for (tile, chunk) in tokens.chunks(BATCH).enumerate() {
            let last = (tile+1)*BATCH >= tokens.len();
            let mode = if last { OutputMode::LastLogits } else { OutputMode::None };
            if let Err(error) = self.record_batch(&mut encoder, state, chunk, state.committed+tile*BATCH, mode) {
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                return Err(error);
            }
        }
        let logits_bytes = (self.config.vocab*4) as u64;
        encoder.copy_buffer_to_buffer(&state.status, 0, &state.logits_read, 0, 4);
        encoder.copy_buffer_to_buffer(&state.logits, 0,
            &state.logits_read, 8, logits_bytes);
        self.flush_dispatch(state);
        self.gpu.queue.submit(Some(encoder.finish()));
        let view = self.execution_view(state, &state.logits_read)?;
        let logits = view[8..].chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect::<Vec<_>>();
        drop(view);
        state.logits_read.unmap();
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(Error::Numeric("Vulkan Qwen produced non-finite logits".into()));
        }
        state.committed += tokens.len();
        Ok(logits)
    }

    pub(crate) fn forward_cache_only(&self, state: &mut VulkanState, tokens: &[u32]) -> Result<()> {
        self.validate_tokens(state, tokens)?;
        let _operation = self.gpu.lock_operation()?;
        self.begin_dispatch(state)?;
        self.gpu.queue.write_buffer(&state.status, 0, &[0, 0, 0, 0]);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = Recorder::new(self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Qwen cache-only forward"),
        }));
        for (tile, chunk) in tokens.chunks(BATCH).enumerate() {
            if let Err(error) = self.record_batch(&mut encoder, state, chunk, state.committed + tile*BATCH, OutputMode::None) {
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                return Err(error);
            }
        }
        encoder.copy_buffer_to_buffer(&state.status, 0, &state.status_read, 0, 4);
        self.flush_dispatch(state);
        self.gpu.queue.submit(Some(encoder.finish()));
        drop(self.execution_view(state, &state.status_read)?);
        state.status_read.unmap();
        state.committed += tokens.len();
        Ok(())
    }

    pub(crate) fn forward_greedy(&self, state: &mut VulkanState, tokens: &[u32]) -> Result<u32> {
        self.validate_tokens(state, tokens)?;
        if tokens.len() > 1 {
            return self.forward_batch_greedy(state, tokens);
        }
        let _operation = self.gpu.lock_operation()?;
        self.begin_dispatch(state)?;
        self.gpu.queue.write_buffer(&state.status, 0, &[0, 0, 0, 0]);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = Recorder::new(self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Qwen greedy forward"),
        }));
        for (offset, &token) in tokens.iter().enumerate() {
            if let Err(error) = self.record_token(&mut encoder, state, token as usize, state.committed + offset, OutputMode::LastGreedy) {
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                return Err(error);
            }
        }
        encoder.copy_buffer_to_buffer(&state.status, 0, &state.status_read, 0, 4);
        encoder.copy_buffer_to_buffer(&state.greedy, 0, &state.status_read, 8, 4);
        self.flush_dispatch(state);
        self.gpu.queue.submit(Some(encoder.finish()));
        let bytes = self.execution_view(state, &state.status_read)?;
        let token = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        drop(bytes);
        state.status_read.unmap();
        if token as usize >= self.config.vocab {
            return Err(Error::Numeric("Vulkan greedy reduction produced invalid token".into()));
        }
        state.committed += tokens.len();
        Ok(token)
    }

    fn forward_batch_greedy(&self, state: &mut VulkanState, tokens: &[u32]) -> Result<u32> {
        let _operation = self.gpu.lock_operation()?;
        self.begin_dispatch(state)?;
        self.gpu.queue.write_buffer(&state.status, 0, &[0, 0, 0, 0]);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = Recorder::new(self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Qwen batched greedy forward"),
        }));
        let tiles = tokens.len().div_ceil(BATCH);
        for (tile, chunk) in tokens.chunks(BATCH).enumerate() {
            let mode = if tile + 1 == tiles { OutputMode::LastGreedy } else { OutputMode::None };
            if let Err(error) = self.record_batch(&mut encoder, state, chunk,
                state.committed + tile * BATCH, mode) {
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                let _ = pollster::block_on(self.gpu.device.pop_error_scope());
                return Err(error);
            }
        }
        encoder.copy_buffer_to_buffer(&state.status, 0, &state.status_read, 0, 4);
        encoder.copy_buffer_to_buffer(&state.greedy, 0,
            &state.status_read, 8, 4);
        self.flush_dispatch(state);
        self.gpu.queue.submit(Some(encoder.finish()));
        let bytes = self.execution_view(state, &state.status_read)?;
        let token = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        drop(bytes);
        state.status_read.unmap();
        if token as usize >= self.config.vocab {
            return Err(Error::Numeric("Vulkan greedy reduction produced invalid token".into()));
        }
        state.committed += tokens.len();
        Ok(token)
    }

    pub(crate) fn verify_greedy(&self, state: &mut VulkanState, tokens: &[u32],
        predictions: &mut [u32]) -> Result<()> {
        self.validate_tokens(state, tokens)?;
        if predictions.len() != tokens.len() {
            return Err(Error::InvalidState("Vulkan verification output length mismatch".into()));
        }
        let start = state.committed;
        for (tile, chunk) in tokens.chunks(BATCH).enumerate() {
            let output = &mut predictions[tile*BATCH..tile*BATCH+chunk.len()];
            if let Err(error) = self.verify_tile(state, chunk, output) {
                state.truncate(start)?;
                return Err(error);
            }
        }
        Ok(())
    }

    fn verify_tile(&self, state: &mut VulkanState, tokens: &[u32], output: &mut [u32]) -> Result<()> {
        let _operation = self.gpu.lock_operation()?;
        self.begin_dispatch(state)?;
        self.gpu.queue.write_buffer(&state.status, 0, &[0, 0, 0, 0]);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = Recorder::new(self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Qwen batched verification"),
        }));
        if let Err(error) = self.record_batch(&mut encoder, state, tokens, state.committed, OutputMode::AllGreedy) {
            let _ = pollster::block_on(self.gpu.device.pop_error_scope());
            let _ = pollster::block_on(self.gpu.device.pop_error_scope());
            return Err(error);
        }
        encoder.copy_buffer_to_buffer(&state.status, 0, &state.status_read, 0, 4);
        encoder.copy_buffer_to_buffer(&state.batch_greedy, 0, &state.status_read, 8, (tokens.len()*4) as u64);
        self.flush_dispatch(state);
        self.gpu.queue.submit(Some(encoder.finish()));
        let view = self.execution_view(state, &state.status_read)?;
        for (slot, bytes) in view[8..8+tokens.len()*4].chunks_exact(4).enumerate() {
            output[slot] = u32::from_le_bytes(bytes.try_into().unwrap());
        }
        drop(view);
        state.status_read.unmap();
        if output.iter().any(|&value| value as usize >= self.config.vocab) {
            return Err(Error::Numeric("Vulkan batch argmax produced an invalid token".into()));
        }
        state.committed += tokens.len();
        Ok(())
    }

    fn validate_tokens(&self, state: &VulkanState, tokens: &[u32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::InvalidToken("Vulkan forward input must be nonempty".into()));
        }
        if state.committed.checked_add(tokens.len()).filter(|&n| n <= state.capacity).is_none() {
            return Err(Error::CapacityExceeded {
                requested: state.committed.saturating_add(tokens.len()),
                available: state.capacity,
            });
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.config.vocab) {
            return Err(Error::InvalidToken(format!("token ID {t} is outside the vocabulary")));
        }
        Ok(())
    }

    fn record_argmax(&self, encoder: &mut Recorder, state: &VulkanState) -> Result<()> {
        let stripes = self.config.vocab.div_ceil(64);
        self.op(encoder, &self.pipelines.argmax_stripes,
            [&state.logits, &state.stripe_scores, &self.dummy[0],
             &self.dummy[1], &state.stripe_indices, &self.dummy[2]],
            [u(self.config.vocab)?, 0, 0, 0, 0, 0], u(stripes)?, state);
        self.op(encoder, &self.pipelines.argmax_finish,
            [&state.stripe_scores, &self.dummy[0], &state.greedy,
             &self.dummy[2], &state.stripe_indices, &self.dummy[1]],
            [u(stripes)?, 0, 0, 0, 0, 0], 1, state);
        Ok(())
    }

    fn execution_view<'a>(&self, state: &VulkanState, buffer: &'a wgpu::Buffer) -> Result<wgpu::BufferView<'a>> {
        let slice = buffer.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
        let poll = self.gpu.device.poll(wgpu::PollType::wait());
        if poll.is_ok() {
            state.dispatch.lock().expect("dispatch arena lock").in_flight = false;
        }
        let validation = pollster::block_on(self.gpu.device.pop_error_scope());
        let oom = pollster::block_on(self.gpu.device.pop_error_scope());
        let result = (|| {
            poll.map_err(|e| Error::InvalidState(format!("Vulkan forward poll failed: {e}")))?;
            if let Some(e) = validation {
                return Err(Error::InvalidState(format!("Vulkan forward validation failed: {e}")));
            }
            if let Some(e) = oom {
                return Err(Error::InvalidState(format!("Vulkan forward allocation failed: {e}")));
            }
            rx.recv().map_err(|_| Error::InvalidState("Vulkan map callback lost".into()))?
                .map_err(|e| Error::InvalidState(format!("Vulkan map failed: {e}")))
        })();
        if let Err(error) = result { buffer.unmap(); return Err(error); }
        let view = slice.get_mapped_range();
        if u32::from_le_bytes(view[..4].try_into().unwrap()) != 0 {
            drop(view);
            buffer.unmap();
            return Err(Error::Numeric("Vulkan Qwen shader reported a non-finite intermediate".into()));
        }
        Ok(view)
    }

    fn record_token(
        &self,
        encoder: &mut Recorder,
        state: &VulkanState,
        token: usize,
        position: usize,
        mode: OutputMode,
    ) -> Result<()> {
        self.prepare_rope(encoder, state, position, 1)?;
        let shard = self
            .embedding
            .iter()
            .find(|s| token >= s.first && token < s.first + s.rows)
            .ok_or_else(|| Error::InvalidState("embedding shard lookup failed".into()))?;
        self.op(
            encoder,
            &self.pipelines.embed,
            [
                &self.dummy[0],
                &state.hidden,
                &self.dummy[0],
                &self.dummy[1],
                &self.dummy[2],
                &shard.buffer,
            ],
            [u(token - shard.first)?, u(self.config.hidden)?, 0, 0, 0, 0],
            groups(self.config.hidden)?,
            state,
        );
        for (layer_index, layer) in self.layers.iter().enumerate() {
            self.norm(
                encoder,
                &state.hidden,
                &layer.input_norm,
                &state.norm,
                1,
                self.config.hidden,
                state,
            )?;
            self.gemv(
                encoder,
                &layer.query,
                &state.norm,
                &state.query,
                self.config.q_width,
                self.config.hidden,
                state,
            )?;
            self.gemv(
                encoder,
                &layer.key,
                &state.norm,
                &state.key,
                self.config.kv_width,
                self.config.hidden,
                state,
            )?;
            self.gemv(
                encoder,
                &layer.value,
                &state.norm,
                &state.value,
                self.config.kv_width,
                self.config.hidden,
                state,
            )?;
            self.norm_in_place(
                encoder,
                &state.query,
                &layer.query_norm,
                self.config.q_heads,
                self.config.head_dim,
                state,
            )?;
            self.norm_in_place(
                encoder,
                &state.key,
                &layer.key_norm,
                self.config.kv_heads,
                self.config.head_dim,
                state,
            )?;
            self.op(
                encoder,
                &self.pipelines.rope,
                [
                    &state.query,
                    &state.rope,
                    &self.dummy[1],
                    &self.dummy[2],
                    &self.dummy[3],
                    &self.dummy[4],
                ],
                [
                    u(self.config.q_heads)?,
                    u(self.config.head_dim)?,
                    u(position)?,
                    self.config.theta.to_bits(),
                    0,
                    0,
                ],
                groups(self.config.q_heads * self.config.head_dim / 2)?,
                state,
            );
            self.op(
                encoder,
                &self.pipelines.rope,
                [
                    &state.key,
                    &state.rope,
                    &self.dummy[1],
                    &self.dummy[2],
                    &self.dummy[3],
                    &self.dummy[4],
                ],
                [
                    u(self.config.kv_heads)?,
                    u(self.config.head_dim)?,
                    u(position)?,
                    self.config.theta.to_bits(),
                    0,
                    0,
                ],
                groups(self.config.kv_heads * self.config.head_dim / 2)?,
                state,
            );
            self.op(
                encoder,
                &self.pipelines.kv_write,
                [
                    &state.key,
                    &state.value,
                    &state.kv[layer_index],
                    &self.dummy[0],
                    &self.dummy[1],
                    &self.dummy[2],
                ],
                [
                    0,
                    u(self.config.layers)?,
                    u(state.capacity)?,
                    u(self.config.kv_width)?,
                    u(position)?,
                    0,
                ],
                groups(self.config.kv_width)?,
                state,
            );
            self.op_2d(
                encoder,
                &self.pipelines.attention_scores,
                [
                    &state.query,
                    &state.kv[layer_index],
                    &self.dummy[0],
                    &state.attention_scores,
                    &self.dummy[1],
                    &self.dummy[2],
                ],
                [
                    0,
                    u(state.capacity)?,
                    u(position)?,
                    u(self.config.q_heads)?,
                    u(self.config.kv_heads)?,
                    u(self.config.head_dim)?,
                ],
                [u(position + 1)?, u(self.config.q_heads)?],
                state,
            );
            self.op(
                encoder,
                &self.pipelines.attention_softmax,
                [
                    &state.query,
                    &state.kv[layer_index],
                    &state.attention,
                    &state.attention_scores,
                    &self.dummy[1],
                    &self.dummy[2],
                ],
                [
                    0,
                    u(state.capacity)?,
                    u(position)?,
                    u(self.config.q_heads)?,
                    u(self.config.kv_heads)?,
                    u(self.config.head_dim)?,
                ],
                u(self.config.q_heads)?,
                state,
            );
            self.op(
                encoder,
                &self.pipelines.attention,
                [
                    &state.query,
                    &state.kv[layer_index],
                    &state.attention,
                    &state.attention_scores,
                    &self.dummy[1],
                    &self.dummy[2],
                ],
                [
                    0,
                    u(state.capacity)?,
                    u(position)?,
                    u(self.config.q_heads)?,
                    u(self.config.kv_heads)?,
                    u(self.config.head_dim)?,
                ],
                groups(self.config.q_width)?,
                state,
            );
            self.gemv(
                encoder,
                &layer.output,
                &state.attention,
                &state.norm,
                self.config.hidden,
                self.config.q_width,
                state,
            )?;
            self.simple(
                encoder,
                &self.pipelines.residual,
                &state.hidden,
                &state.norm,
                self.config.hidden,
                state,
            )?;
            self.norm(
                encoder,
                &state.hidden,
                &layer.post_norm,
                &state.norm,
                1,
                self.config.hidden,
                state,
            )?;
            self.gemv(
                encoder,
                &layer.gate,
                &state.norm,
                &state.gate,
                self.config.intermediate,
                self.config.hidden,
                state,
            )?;
            self.gemv(
                encoder,
                &layer.up,
                &state.norm,
                &state.up,
                self.config.intermediate,
                self.config.hidden,
                state,
            )?;
            self.simple(
                encoder,
                &self.pipelines.swiglu,
                &state.gate,
                &state.up,
                self.config.intermediate,
                state,
            )?;
            self.gemv(
                encoder,
                &layer.down,
                &state.gate,
                &state.norm,
                self.config.hidden,
                self.config.intermediate,
                state,
            )?;
            self.simple(
                encoder,
                &self.pipelines.residual,
                &state.hidden,
                &state.norm,
                self.config.hidden,
                state,
            )?;
        }
        if mode != OutputMode::None {
            self.record_head(encoder, state)?;
            if mode == OutputMode::LastGreedy { self.record_argmax(encoder, state)?; }
        }
        Ok(())
    }

    fn record_head(&self, encoder: &mut Recorder, state: &VulkanState) -> Result<()> {
            self.norm(
                encoder,
                &state.hidden,
                &self.final_norm,
                &state.norm,
                1,
                self.config.hidden,
                state,
            )?;
            for shard in &self.embedding {
                // The head shader cooperates on four rows per workgroup.
                let row_groups = shard.rows.div_ceil(4);
                let x = row_groups
                    .min(64)
                    .min(self.gpu.limits.max_compute_workgroups_per_dimension as usize);
                let y = row_groups.div_ceil(x);
                self.op_2d(
                    encoder,
                    &self.pipelines.head,
                    [
                        &self.dummy[0],
                        &state.norm,
                        &state.logits,
                        &self.dummy[0],
                        &self.dummy[1],
                        &shard.buffer,
                    ],
                    [
                        u(shard.rows)?,
                        u(self.config.hidden)?,
                        u(shard.first)?,
                        u(x)?,
                        0,
                        0,
                    ],
                    [u(x)?, u(y)?],
                    state,
                );
            }
        Ok(())
    }
    fn record_batch(
        &self,
        encoder: &mut Recorder,
        state: &VulkanState,
        tokens: &[u32],
        start: usize,
        mode: OutputMode,
    ) -> Result<()> {
        debug_assert!(!tokens.is_empty() && tokens.len() <= BATCH);
        let batch = tokens.len();
        self.prepare_rope(encoder, state, start, batch)?;
        for (slot, &token) in tokens.iter().enumerate() {
            let shard = self.embedding.iter().find(|s| token as usize >= s.first && (token as usize) < s.first+s.rows)
                .ok_or_else(|| Error::InvalidState("embedding shard lookup failed".into()))?;
            self.op(encoder, &self.pipelines.batch_embed,
                [&self.dummy[0], &state.batch_hidden, &self.dummy[1], &self.dummy[2], &self.dummy[3], &shard.buffer],
                [u(token as usize-shard.first)?, u(self.config.hidden)?, u(slot)?, 0, 0, 0],
                groups(self.config.hidden)?, state);
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            self.norm(encoder, &state.batch_hidden, &layer.input_norm, &state.batch_norm, batch, self.config.hidden, state)?;
            self.batch_gemm(encoder, &layer.query, &state.batch_norm, &state.batch_query,
                self.config.q_width, self.config.hidden, batch, self.config.q_width, 0, state)?;
            self.batch_gemm(encoder, &layer.key, &state.batch_norm, &state.batch_key,
                self.config.kv_width, self.config.hidden, batch, self.config.kv_width, 0, state)?;
            self.batch_gemm(encoder, &layer.value, &state.batch_norm, &state.batch_value,
                self.config.kv_width, self.config.hidden, batch, self.config.kv_width, 0, state)?;
            self.norm_in_place(encoder, &state.batch_query, &layer.query_norm,
                batch*self.config.q_heads, self.config.head_dim, state)?;
            self.norm_in_place(encoder, &state.batch_key, &layer.key_norm,
                batch*self.config.kv_heads, self.config.head_dim, state)?;
            for (buffer, heads) in [(&state.batch_query, self.config.q_heads), (&state.batch_key, self.config.kv_heads)] {
                self.op_2d(encoder, &self.pipelines.batch_rope,
                    [buffer, &state.rope, &self.dummy[1], &self.dummy[2], &self.dummy[3], &self.dummy[4]],
                    [u(heads)?, u(self.config.head_dim)?, u(start)?, self.config.theta.to_bits(), u(batch)?, 0],
                    [groups(heads*self.config.head_dim/2)?, u(batch)?], state);
            }
            self.op_2d(encoder, &self.pipelines.batch_kv_write,
                [&state.batch_key, &state.batch_value, &state.kv[layer_index], &self.dummy[0], &self.dummy[1], &self.dummy[2]],
                [0, u(state.capacity)?, u(self.config.kv_width)?, u(start)?, u(batch)?, 0],
                [groups(self.config.kv_width)?, u(batch)?], state);
            let attn_params = [0, u(state.capacity)?, u(start)?,
                u(self.config.q_heads)?, u(self.config.kv_heads)?, u(self.config.head_dim)?];
            self.op_3d(encoder, &self.pipelines.batch_attention_scores,
                [&state.batch_query, &state.kv[layer_index], &self.dummy[0], &state.batch_scores, &self.dummy[1], &self.dummy[2]],
                attn_params, [u(start+batch)?, u(self.config.q_heads)?, u(batch)?], state);
            self.op_2d(encoder, &self.pipelines.batch_attention_softmax,
                [&state.batch_query, &state.kv[layer_index], &state.batch_attention, &state.batch_scores, &self.dummy[1], &self.dummy[2]],
                attn_params, [u(self.config.q_heads)?, u(batch)?], state);
            self.op_2d(encoder, &self.pipelines.batch_attention,
                [&state.batch_query, &state.kv[layer_index], &state.batch_attention, &state.batch_scores, &self.dummy[1], &self.dummy[2]],
                attn_params, [groups(self.config.q_width)?, u(batch)?], state);
            self.batch_gemm(encoder, &layer.output, &state.batch_attention, &state.batch_norm,
                self.config.hidden, self.config.q_width, batch, self.config.hidden, 0, state)?;
            self.simple(encoder, &self.pipelines.residual, &state.batch_hidden, &state.batch_norm,
                batch*self.config.hidden, state)?;
            self.norm(encoder, &state.batch_hidden, &layer.post_norm, &state.batch_norm,
                batch, self.config.hidden, state)?;
            self.batch_gemm(encoder, &layer.gate, &state.batch_norm, &state.batch_gate,
                self.config.intermediate, self.config.hidden, batch, self.config.intermediate, 0, state)?;
            self.batch_gemm(encoder, &layer.up, &state.batch_norm, &state.batch_up,
                self.config.intermediate, self.config.hidden, batch, self.config.intermediate, 0, state)?;
            self.simple(encoder, &self.pipelines.swiglu, &state.batch_gate, &state.batch_up,
                batch*self.config.intermediate, state)?;
            self.batch_gemm(encoder, &layer.down, &state.batch_gate, &state.batch_norm,
                self.config.hidden, self.config.intermediate, batch, self.config.hidden, 0, state)?;
            self.simple(encoder, &self.pipelines.residual, &state.batch_hidden, &state.batch_norm,
                batch*self.config.hidden, state)?;
        }
        if matches!(mode, OutputMode::LastLogits | OutputMode::LastGreedy) {
            // Ordinary prefill exposes only its last row; verification requires
            // every row. Reuse the single-token head without changing shard or
            // lowest-token-ID argmax semantics.
            let row_bytes = (self.config.hidden * 4) as u64;
            encoder.copy_buffer_to_buffer(&state.batch_hidden, (batch - 1) as u64 * row_bytes,
                &state.hidden, 0, row_bytes);
            self.record_head(encoder, state)?;
            if mode == OutputMode::LastGreedy { self.record_argmax(encoder, state)?; }
        } else if mode == OutputMode::AllGreedy {
            self.norm(encoder, &state.batch_hidden, &self.final_norm, &state.batch_norm,
                batch, self.config.hidden, state)?;
            for shard in &self.embedding {
                self.batch_gemm(encoder, &shard.buffer, &state.batch_norm, &state.batch_logits,
                    shard.rows, self.config.hidden, batch, self.config.vocab, shard.first, state)?;
            }
            let stripes = self.config.vocab.div_ceil(64);
            self.op_2d(encoder, &self.pipelines.batch_argmax_stripes,
                [&state.batch_logits, &state.batch_stripe_scores, &self.dummy[0],
                 &self.dummy[1], &state.batch_stripe_indices, &self.dummy[2]],
                [u(self.config.vocab)?, u(stripes)?, u(batch)?, 0, 0, 0],
                [u(stripes)?, u(batch)?], state);
            self.op(encoder, &self.pipelines.batch_argmax_finish,
                [&state.batch_stripe_scores, &self.dummy[0], &state.batch_greedy,
                 &self.dummy[2], &state.batch_stripe_indices, &self.dummy[1]],
                [u(stripes)?, 0, 0, 0, 0, 0], u(batch)?, state);
        }
        Ok(())
    }

    fn prepare_rope(&self, encoder: &mut Recorder, state: &VulkanState,
        start: usize, batch: usize) -> Result<()> {
        self.op_2d(encoder, &self.pipelines.rope_prepare,
            [&self.dummy[0], &state.rope, &self.dummy[1], &self.dummy[2], &self.dummy[3], &self.dummy[4]],
            [u(self.config.head_dim)?, u(start)?, self.config.theta.to_bits(), u(batch)?, 0, 0],
            [groups(self.config.head_dim / 2)?, u(batch)?], state);
        Ok(())
    }

    fn batch_gemm(&self, encoder: &mut Recorder,
        w: &wgpu::Buffer, x: &wgpu::Buffer, y: &wgpu::Buffer,
        rows: usize, cols: usize, batch: usize, stride: usize, offset: usize,
        state: &VulkanState) -> Result<()> {
        let row_groups = rows.div_ceil(4);
        let dispatch_x = row_groups.min(64).min(self.gpu.limits.max_compute_workgroups_per_dimension as usize);
        let dispatch_y = row_groups.div_ceil(dispatch_x);
        if dispatch_y > self.gpu.limits.max_compute_workgroups_per_dimension as usize {
            return Err(Error::InvalidConfig("Vulkan matrix dispatch exceeds workgroup limit".into()));
        }
        self.op_2d(encoder, &self.pipelines.batch_gemm,
            [&self.dummy[0], x, y, &self.dummy[1], &self.dummy[2], w],
            [u(rows)?, u(cols)?, u(batch)?, u(stride)?, u(offset)?, u(dispatch_x)?],
            [u(dispatch_x)?, u(dispatch_y)?], state);
        Ok(())
    }
    fn gemv(
        &self,
        e: &mut Recorder,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
        cols: usize,
        s: &VulkanState,
    ) -> Result<()> {
        // The four-rows-per-workgroup head kernel keeps far more loads in flight
        // than one 64-lane workgroup per row (measured ~6x faster on an RTX 3050).
        let row_groups = rows.div_ceil(4);
        let x_groups = row_groups.min(64).min(self.gpu.limits.max_compute_workgroups_per_dimension as usize);
        let y_groups = row_groups.div_ceil(x_groups);
        if y_groups > self.gpu.limits.max_compute_workgroups_per_dimension as usize {
            return Err(Error::InvalidConfig("Vulkan matrix dispatch exceeds workgroup limit".into()));
        }
        self.op_2d(
            e,
            &self.pipelines.head,
            [&self.dummy[0], x, y, &self.dummy[1], &self.dummy[2], w],
            [u(rows)?, u(cols)?, 0, u(x_groups)?, 0, 0],
            [u(x_groups)?, u(y_groups)?],
            s,
        );
        Ok(())
    }
    fn norm(
        &self,
        e: &mut Recorder,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
        width: usize,
        s: &VulkanState,
    ) -> Result<()> {
        self.op(
            e,
            &self.pipelines.norm,
            [x, w, y, &self.dummy[0], &self.dummy[1], &self.dummy[2]],
            [u(rows)?, u(width)?, self.config.epsilon.to_bits(), 0, 0, 0],
            u(rows)?,
            s,
        );
        Ok(())
    }
    fn norm_in_place(
        &self,
        e: &mut Recorder,
        x: &wgpu::Buffer,
        w: &wgpu::Buffer,
        rows: usize,
        width: usize,
        s: &VulkanState,
    ) -> Result<()> {
        self.op(
            e,
            &self.pipelines.norm_in_place,
            [
                x,
                w,
                &self.dummy[0],
                &self.dummy[1],
                &self.dummy[2],
                &self.dummy[3],
            ],
            [u(rows)?, u(width)?, self.config.epsilon.to_bits(), 0, 0, 0],
            u(rows)?,
            s,
        );
        Ok(())
    }
    fn simple(
        &self,
        e: &mut Recorder,
        p: &wgpu::ComputePipeline,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        len: usize,
        s: &VulkanState,
    ) -> Result<()> {
        self.op(
            e,
            p,
            [
                a,
                b,
                &self.dummy[0],
                &self.dummy[1],
                &self.dummy[2],
                &self.dummy[3],
            ],
            [u(len)?, 0, 0, 0, 0, 0],
            groups(len)?,
            s,
        );
        Ok(())
    }
    fn op(
        &self,
        e: &mut Recorder,
        pipeline: &wgpu::ComputePipeline,
        buffers: [&wgpu::Buffer; 6],
        params: [u32; 6],
        groups: u32,
        state: &VulkanState,
    ) {
        self.op_2d(e, pipeline, buffers, params, [groups, 1], state);
    }
    fn op_2d(
        &self,
        e: &mut Recorder,
        pipeline: &wgpu::ComputePipeline,
        buffers: [&wgpu::Buffer; 6],
        params: [u32; 6],
        groups: [u32; 2],
        state: &VulkanState,
    ) {
        self.op_3d(e, pipeline, buffers, params, [groups[0], groups[1], 1], state);
    }
    fn op_3d(
        &self,
        e: &mut Recorder,
        pipeline: &wgpu::ComputePipeline,
        buffers: [&wgpu::Buffer; 6],
        params: [u32; 6],
        groups: [u32; 3],
        state: &VulkanState,
    ) {
        let stride = self.parameter_stride();
        let (bind, dynamic_offset) = {
            let mut arena = state.dispatch.lock().expect("dispatch arena lock");
            let index = arena.cursor;
            let page = index / PARAMS_PER_PAGE;
            let offset = (index % PARAMS_PER_PAGE) * stride;
            if page == arena.pages.len() {
                let bytes = vec![0; stride * PARAMS_PER_PAGE];
                let metadata = self.gpu.storage("Qwen dispatch parameter page", &bytes);
                arena.pages.push(DispatchPage { metadata, bytes });
            }
            for (word, value) in params.iter().enumerate() {
                arena.pages[page].bytes[offset + word * 4..offset + word * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            let identities = [buffers[0].clone(), buffers[1].clone(), buffers[2].clone(),
                buffers[3].clone(), buffers[4].clone(), buffers[5].clone(), state.status.clone()];
            if index == arena.slots.len() || arena.slots[index].buffers != identities {
                let mut entries = Vec::with_capacity(8);
                for (i, buffer) in buffers.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: buffer.as_entire_binding(),
                    });
                }
                entries.push(wgpu::BindGroupEntry { binding: 6,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &arena.pages[page].metadata, offset: 0,
                        size: std::num::NonZeroU64::new(24),
                    }) });
                entries.push(wgpu::BindGroupEntry { binding: 7, resource: state.status.as_entire_binding() });
                let bind = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Qwen operation bind"),
                    layout: &self.pipelines.layout,
                    entries: &entries,
                });
                let slot = DispatchSlot { buffers: identities, bind };
                if index == arena.slots.len() { arena.slots.push(slot); }
                else { arena.slots[index] = slot; }
            }
            arena.cursor += 1;
            (arena.slots[index].bind.clone(), offset as u32)
        };
        let pass = e.pass();
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[dynamic_offset]);
        pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
    }
    fn parameter_stride(&self) -> usize {
        let alignment = self.gpu.limits.min_storage_buffer_offset_alignment as usize;
        24usize.div_ceil(alignment) * alignment
    }
    fn begin_dispatch(&self, state: &VulkanState) -> Result<()> {
        // The operation lock spans recording, submission and completion. Previous
        // submissions have completed before parameter slots may be overwritten.
        let mut arena = state.dispatch.lock().expect("dispatch arena lock");
        if arena.in_flight {
            // A previous completion failure is not permission to overwrite live
            // metadata. Retry the wait, or leave the arena quarantined on error.
            self.gpu.device.poll(wgpu::PollType::wait())
                .map_err(|e| Error::InvalidState(format!("Vulkan previous submission is still pending: {e}")))?;
            arena.in_flight = false;
        }
        arena.cursor = 0;
        Ok(())
    }
    fn flush_dispatch(&self, state: &VulkanState) {
        let mut arena = state.dispatch.lock().expect("dispatch arena lock");
        let stride = self.parameter_stride();
        for (page, data) in arena.pages.iter().enumerate() {
            let used = arena.cursor.saturating_sub(page * PARAMS_PER_PAGE).min(PARAMS_PER_PAGE);
            if used > 0 {
                self.gpu.queue.write_buffer(&data.metadata, 0, &data.bytes[..used * stride]);
            }
        }
        arena.in_flight = true;
    }
    fn readback(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }
}

/// A matrix as converted f32 values, or as the raw little-endian BF16 bytes of
/// the checkpoint. Packed BF16 storage has exactly the checkpoint byte layout,
/// so raw bytes upload without any conversion.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Matrix<'a> {
    F32(&'a [f32]),
    Bf16(&'a [u8]),
}

impl<'a> Matrix<'a> {
    fn rows(self, first: usize, rows: usize, width: usize) -> Self {
        let (start, end) = (first * width, (first + rows) * width);
        match self {
            Self::F32(values) => Self::F32(&values[start..end]),
            Self::Bf16(bytes) => Self::Bf16(&bytes[start * 2..end * 2]),
        }
    }
    fn encode(self, representation: WeightRepresentation) -> Result<std::borrow::Cow<'a, [u8]>> {
        match (self, representation) {
            (Self::Bf16(bytes), WeightRepresentation::PackedBf16) => Ok(std::borrow::Cow::Borrowed(bytes)),
            (Self::Bf16(bytes), representation) => {
                let values: Vec<f32> = bytes.chunks_exact(2)
                    .map(|pair| half::bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32()).collect();
                Ok(std::borrow::Cow::Owned(encode(&values, representation)?))
            }
            (Self::F32(values), representation) => Ok(std::borrow::Cow::Owned(encode(values, representation)?)),
        }
    }
}

/// Everything a Vulkan model uploads, borrowed from converted weights or
/// straight from validated checkpoint bytes.
pub(crate) struct WeightSource<'a> {
    embedding: Matrix<'a>,
    final_norm: Vec<f32>,
    layers: Vec<LayerSource<'a>>,
}

struct LayerSource<'a> {
    input_norm: Vec<f32>,
    query: Matrix<'a>,
    key: Matrix<'a>,
    value: Matrix<'a>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    output: Matrix<'a>,
    post_norm: Vec<f32>,
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

impl<'a> From<&'a QwenWeights> for WeightSource<'a> {
    fn from(w: &'a QwenWeights) -> Self {
        Self {
            embedding: Matrix::F32(&w.embedding),
            final_norm: w.final_norm.clone(),
            layers: w.layers.iter().map(|l: &LayerWeights| LayerSource {
                input_norm: l.input_norm.clone(), query: Matrix::F32(&l.query), key: Matrix::F32(&l.key),
                value: Matrix::F32(&l.value), query_norm: l.query_norm.clone(), key_norm: l.key_norm.clone(),
                output: Matrix::F32(&l.output), post_norm: l.post_attention_norm.clone(),
                gate: Matrix::F32(&l.gate), up: Matrix::F32(&l.up), down: Matrix::F32(&l.down),
            }).collect(),
        }
    }
}

impl<'a> WeightSource<'a> {
    /// Borrow matrices directly from a checkpoint: the inventory (names, shapes,
    /// BF16 dtype, tied head) is validated, every BF16 value is checked to be
    /// finite in parallel, and only the small norm vectors are converted.
    pub(crate) fn from_checkpoint(config: &ModelConfig, checkpoint: &'a SafeTensors<'a>) -> Result<Self> {
        use rayon::prelude::*;
        validate_inventory(config, checkpoint)?;
        let matrix = |name: &str| -> Result<(String, &'a [u8])> { Ok((name.to_owned(), checkpoint.tensor(name)?.bytes())) };
        let norm = |name: &str| materialize(checkpoint, name);
        let mut matrices = vec![matrix("model.embed_tokens.weight")?];
        let mut layers = Vec::with_capacity(config.num_hidden_layers());
        for layer in 0..config.num_hidden_layers() {
            let p = format!("model.layers.{layer}");
            let names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"].map(|n| format!("{p}.{n}.weight"));
            let m = names.iter().map(|n| matrix(n)).collect::<Result<Vec<_>>>()?;
            layers.push(LayerSource {
                input_norm: norm(&format!("{p}.input_layernorm.weight"))?,
                query: Matrix::Bf16(m[0].1), key: Matrix::Bf16(m[1].1), value: Matrix::Bf16(m[2].1),
                query_norm: norm(&format!("{p}.self_attn.q_norm.weight"))?,
                key_norm: norm(&format!("{p}.self_attn.k_norm.weight"))?,
                output: Matrix::Bf16(m[3].1), post_norm: norm(&format!("{p}.post_attention_layernorm.weight"))?,
                gate: Matrix::Bf16(m[4].1), up: Matrix::Bf16(m[5].1), down: Matrix::Bf16(m[6].1),
            });
            matrices.extend(m);
        }
        matrices.par_iter().try_for_each(|(name, bytes)| {
            // BF16 is non-finite exactly when all eight exponent bits are set.
            match bytes.chunks_exact(2).position(|pair| u16::from_le_bytes([pair[0], pair[1]]) & 0x7f80 == 0x7f80) {
                Some(index) => Err(Error::InvalidTensor(format!("tensor {name} contains a non-finite value at element {index}"))),
                None => Ok(()),
            }
        })?;
        Ok(Self { embedding: Matrix::Bf16(matrices[0].1), final_norm: norm("model.norm.weight")?, layers })
    }
}

fn upload_layer(g: &VulkanDevice, l: &LayerSource<'_>, representation: WeightRepresentation,
    available: usize) -> Result<Layer> {
    Ok(Layer {
        input_norm: upload(g, "input norm", &l.input_norm),
        query: upload_weight(g, "query", l.query, representation, available)?,
        key: upload_weight(g, "key", l.key, representation, available)?,
        value: upload_weight(g, "value", l.value, representation, available)?,
        query_norm: upload(g, "query norm", &l.query_norm),
        key_norm: upload(g, "key norm", &l.key_norm),
        output: upload_weight(g, "output", l.output, representation, available)?,
        post_norm: upload(g, "post norm", &l.post_norm),
        gate: upload_weight(g, "gate", l.gate, representation, available)?,
        up: upload_weight(g, "up", l.up, representation, available)?,
        down: upload_weight(g, "down", l.down, representation, available)?,
    })
}
fn upload_weight(g: &VulkanDevice, label: &str, matrix: Matrix<'_>,
    representation: WeightRepresentation, available: usize) -> Result<wgpu::Buffer> {
    let mut bytes = matrix.encode(representation)?;
    // The shader reads weights as vec4<u32>; a partial final word would be out of bounds.
    if bytes.len() % 16 != 0 {
        let padded = bytes.to_mut();
        padded.resize(padded.len().next_multiple_of(16), 0);
    }
    if bytes.len() > available {
        return Err(Error::CapacityExceeded { requested: bytes.len(), available });
    }
    Ok(g.storage(label, &bytes))
}
fn upload(g: &VulkanDevice, label: &str, v: &[f32]) -> wgpu::Buffer {
    g.storage(label, &f32s(v))
}
fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::InvalidConfig("Vulkan shader parameter exceeds u32".into()))
}
fn groups(v: usize) -> Result<u32> {
    Ok(u(v)?.div_ceil(64))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cache::KvCache,
        model::qwen3::Qwen3,
        scratch::Scratch,
        session::{GenerationConfig, Session, SessionOptions, Step, StopReason},
    };
    fn config() -> ModelConfig {
        ModelConfig::from_json(br#"{"architectures":["Qwen3ForCausalLM"],"attention_bias":false,"attention_dropout":0.0,"bos_token_id":0,"eos_token_id":1,"head_dim":4,"hidden_act":"silu","hidden_size":4,"intermediate_size":7,"max_position_embeddings":512,"model_type":"qwen3","num_attention_heads":2,"num_hidden_layers":2,"num_key_value_heads":1,"rms_norm_eps":0.000001,"rope_scaling":null,"rope_theta":10000.0,"sliding_window":null,"tie_word_embeddings":true,"torch_dtype":"bfloat16","use_sliding_window":false,"vocab_size":9}"#).unwrap()
    }
    fn wide_head_config() -> ModelConfig {
        ModelConfig::from_json(br#"{"architectures":["Qwen3ForCausalLM"],"attention_bias":false,"attention_dropout":0.0,"bos_token_id":0,"eos_token_id":1,"head_dim":70,"hidden_act":"silu","hidden_size":8,"intermediate_size":73,"max_position_embeddings":4096,"model_type":"qwen3","num_attention_heads":2,"num_hidden_layers":2,"num_key_value_heads":1,"rms_norm_eps":0.000001,"rope_scaling":null,"rope_theta":1000000.0,"sliding_window":null,"tie_word_embeddings":true,"torch_dtype":"bfloat16","use_sliding_window":false,"vocab_size":137}"#).unwrap()
    }
    fn weights(c: &ModelConfig) -> QwenWeights {
        let h = c.hidden_size();
        let q = c.query_width();
        let kv = c.key_value_width();
        let i = c.intermediate_size();
        let seq = |n: usize, s: f32| {
            (0..n)
                .map(|x| ((x as f32 * 1.37).sin() + 0.2) * s)
                .collect()
        };
        let layers = (0..c.num_hidden_layers())
            .map(|layer| {
                let z = 1.0 + layer as f32 * 0.1;
                LayerWeights {
                    input_norm: vec![1.; h],
                    query: seq(q * h, 0.12 * z),
                    key: seq(kv * h, 0.14 * z),
                    value: seq(kv * h, 0.16 * z),
                    query_norm: vec![1.; c.head_dim()],
                    key_norm: vec![1.; c.head_dim()],
                    output: seq(h * q, 0.11 * z),
                    post_attention_norm: vec![1.; h],
                    gate: seq(i * h, 0.09 * z),
                    up: seq(i * h, 0.08 * z),
                    down: seq(h * i, 0.07 * z),
                }
            })
            .collect();
        QwenWeights {
            embedding: seq(c.vocab_size() * h, 0.25),
            layers,
            final_norm: vec![1.; h],
        }
    }
    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn tiny_cached_forward_matches_scalar() {
        let gpu = VulkanDevice::open(&test_adapter()).unwrap();
        let c = config();
        let w = weights(&c);
        let model = VulkanModel::new(gpu, &c, &w).unwrap();
        let mut full = model.state(8).unwrap();
        let actual = model.forward(&mut full, &[2, 3, 4]).unwrap();
        assert_eq!(full.committed(), 3);
        let mut split = model.state(8).unwrap();
        model.forward(&mut split, &[2]).unwrap();
        let split_logits = model.forward(&mut split, &[3, 4]).unwrap();
        for (a, b) in actual.iter().zip(&split_logits) {
            assert!((a - b).abs() < 2e-5, "full {a} != split {b}");
        }
        split.reset();
        let reset_logits = model.forward(&mut split, &[2, 3, 4]).unwrap();
        for (a, b) in actual.iter().zip(reset_logits) {
            assert!((a - b).abs() < 2e-5);
        }
        let cpu = Qwen3::new(&c, &w).unwrap();
        let mut cache = KvCache::new(
            c.num_hidden_layers(),
            8,
            c.num_key_value_heads(),
            c.head_dim(),
        )
        .unwrap();
        let mut scratch = Scratch::new(&c, 1, 8).unwrap();
        let mut expected = vec![0.; c.vocab_size()];
        for token in [2, 3, 4] {
            cpu.decode_one(token, &mut cache, &mut scratch, &mut expected)
                .unwrap();
        }
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 8e-4, "{a} != {e}");
        }
    }
    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn wide_head_and_nonzero_position_match_scalar() {
        let info = test_adapter();
        let c = wide_head_config();
        let w = weights(&c);
        let model = VulkanModel::new(VulkanDevice::open(&info).unwrap(), &c, &w).unwrap();
        let cpu = Qwen3::new(&c, &w).unwrap();
        let mut gpu_state = model.state(16).unwrap();
        let mut cache = KvCache::new(2, 16, 1, 70).unwrap();
        let mut scratch = Scratch::new(&c, 1, 16).unwrap();
        let mut expected = vec![0.; c.vocab_size()];
        for token in [2, 3, 4, 5, 70, 7, 8, 9, 136, 2, 3, 4] {
            let actual = model.forward(&mut gpu_state, &[token]).unwrap();
            cpu.decode_one(token, &mut cache, &mut scratch, &mut expected)
                .unwrap();
            for (index, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).abs() < 2e-3,
                    "position {}, logit {index}: {a} != {e}",
                    gpu_state.committed() - 1
                );
            }
        }
    }
    fn write_embedding(model: &VulkanModel, token: usize, value: f32) {
        let shard = model
            .embedding
            .iter()
            .find(|s| token >= s.first && token < s.first + s.rows)
            .unwrap();
        let offset = ((token - shard.first) * model.config.hidden * 4) as u64;
        model
            .gpu
            .queue
            .write_buffer(&shard.buffer, offset, &value.to_le_bytes());
    }
    fn test_adapter() -> super::super::AdapterInfo {
        // Preserve software validation by default; hardware runs require an
        // explicit test-only index and never change production selection.
        if let Ok(index) = std::env::var("INFEN_TEST_VULKAN_ADAPTER") {
            let index = index.parse().expect("INFEN_TEST_VULKAN_ADAPTER must be an adapter index");
            return super::super::select_adapter(Some(index), None, false)
                .expect("explicit hardware Vulkan test adapter");
        }
        super::super::adapters().into_iter()
            .find(|a| a.device_type == wgpu::DeviceType::Cpu)
            .expect("software Vulkan adapter")
    }
    fn dequantize(values: &[f32], representation: WeightRepresentation) -> Vec<f32> {
        let bytes = encode(values, representation).unwrap();
        (0..values.len()).map(|index| match representation {
            WeightRepresentation::F32 => values[index],
            WeightRepresentation::PackedBf16 => {
                let offset = index * 2;
                half::bf16::from_bits(u16::from_le_bytes(bytes[offset..offset+2].try_into().unwrap())).to_f32()
            }
            WeightRepresentation::Q8 | WeightRepresentation::Q4 => {
                let (bits, block_bytes) = if representation == WeightRepresentation::Q8 {(8, 36)} else {(4, 20)};
                let block = index / 32;
                let within = index % 32;
                let base = block * block_bytes;
                let scale = f32::from_le_bytes(bytes[base..base+4].try_into().unwrap());
                let word = u32::from_le_bytes(bytes[base+4+(within*bits/32)*4..base+8+(within*bits/32)*4].try_into().unwrap());
                let code = (word >> (within*bits%32)) & ((1u32 << bits)-1);
                let signed = if bits == 8 {code as u8 as i8 as i32} else {code as i32-8};
                signed as f32 * scale
            }
        }).collect()
    }
    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn packed_formats_match_dequantized_cpu() {
        let c = config();
        for representation in [WeightRepresentation::PackedBf16, WeightRepresentation::Q8, WeightRepresentation::Q4] {
            let mut gpu_weights = weights(&c);
            if representation == WeightRepresentation::PackedBf16 {
                let round = |values: &mut Vec<f32>| {
                    for value in values { *value = half::bf16::from_f32(*value).to_f32(); }
                };
                round(&mut gpu_weights.embedding);
                for layer in &mut gpu_weights.layers {
                    for values in [&mut layer.query, &mut layer.key, &mut layer.value,
                        &mut layer.output, &mut layer.gate, &mut layer.up, &mut layer.down] { round(values); }
                }
            }
            let model = VulkanModel::new_with_representation(VulkanDevice::open(&test_adapter()).unwrap(),
                &c, &gpu_weights, representation).unwrap();
            let mut cpu_weights = weights(&c);
            // Each uploaded embedding shard restarts quantization block/scale
            // boundaries. Decoding the unsharded tensor is a different model.
            cpu_weights.embedding = model.embedding.iter().flat_map(|shard|
                dequantize(&gpu_weights.embedding[shard.first * c.hidden_size()
                    ..(shard.first + shard.rows) * c.hidden_size()], representation)).collect();
            for (cpu, gpu) in cpu_weights.layers.iter_mut().zip(&gpu_weights.layers) {
                cpu.query = dequantize(&gpu.query, representation);
                cpu.key = dequantize(&gpu.key, representation);
                cpu.value = dequantize(&gpu.value, representation);
                cpu.output = dequantize(&gpu.output, representation);
                cpu.gate = dequantize(&gpu.gate, representation);
                cpu.up = dequantize(&gpu.up, representation);
                cpu.down = dequantize(&gpu.down, representation);
            }
            let cpu = Qwen3::new(&c, &cpu_weights).unwrap();
            let mut gpu_state = model.state(20).unwrap();
            let mut cache = KvCache::new(c.num_hidden_layers(),20,c.num_key_value_heads(),c.head_dim()).unwrap();
            let mut scratch = Scratch::new(&c,1,20).unwrap();
            let mut expected = vec![0.;c.vocab_size()];
            for token in [2,3,4,5,6,7,8,2,3] {
                let actual = model.forward(&mut gpu_state, &[token]).unwrap();
                cpu.decode_one(token,&mut cache,&mut scratch,&mut expected).unwrap();
                for (index, (&a,&b)) in actual.iter().zip(&expected).enumerate() {
                    assert!((a-b).abs()<2e-3,"{representation:?} token {token} logit {index}: {a} vs {b}");
                }
            }
        }
    }
    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn batched_verification_multitile_split_and_rollback() {
        let c = config(); let w = weights(&c);
        let model = VulkanModel::new(VulkanDevice::open(&test_adapter()).unwrap(),&c,&w).unwrap();
        let tokens: Vec<u32> = (0..17).map(|i| 2+i%7).collect();
        let mut state = model.state(20).unwrap();
        let mut predictions = vec![0; tokens.len()];
        model.verify_greedy(&mut state,&tokens,&mut predictions).unwrap();
        let cpu = Qwen3::new(&c,&w).unwrap();
        let mut cache = KvCache::new(2,20,1,4).unwrap();
        let mut scratch = Scratch::new(&c,1,20).unwrap();
        let mut logits = vec![0.;c.vocab_size()];
        for (index,&token) in tokens.iter().enumerate() {
            cpu.decode_one(token,&mut cache,&mut scratch,&mut logits).unwrap();
            let expected = logits.iter().enumerate().max_by(|(ai,a),(bi,b)|
                a.total_cmp(b).then_with(||bi.cmp(ai))).unwrap().0 as u32;
            assert_eq!(predictions[index],expected,"position {index}");
        }
        let mut split = model.state(20).unwrap();
        assert_eq!(model.forward_greedy(&mut split,&tokens).unwrap(),*predictions.last().unwrap());
        let mut interleaved = model.state(20).unwrap();
        assert_eq!(model.forward_greedy(&mut interleaved,&tokens[..2]).unwrap(),predictions[1]);
        split.truncate(5).unwrap();
        assert_eq!(model.forward_greedy(&mut split,&tokens[5..]).unwrap(),*predictions.last().unwrap());
        let before = interleaved.committed();
        assert!(model.verify_greedy(&mut interleaved,&[2,99],&mut [0;2]).is_err());
        assert_eq!(interleaved.committed(),before);
        write_embedding(&model,2,f32::MAX);
        assert!(matches!(model.verify_greedy(&mut interleaved,&[2,3,4,5,6,7,8,2,3],&mut [0;9]),Err(Error::Numeric(_))));
        assert_eq!(interleaved.committed(),before);
        write_embedding(&model,2,w.embedding[2*c.hidden_size()]);
        assert_eq!(model.forward_greedy(&mut interleaved,&tokens[2..]).unwrap(),*predictions.last().unwrap());
    }
    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn vulkan_session_lifecycle_and_transactional_failures() {
        let info = test_adapter();
        let c = config();
        let w = weights(&c);
        let model = VulkanModel::new(VulkanDevice::open(&info).unwrap(), &c, &w).unwrap();
        let opts = SessionOptions::new(3, 2, GenerationConfig::greedy(3));
        let mut gpu = Session::new_vulkan(&model, &c, opts).unwrap();
        write_embedding(&model, 2, f32::NAN);
        assert!(matches!(
            gpu.prefill(&[2.into(), 3.into(), 4.into()]),
            Err(Error::Numeric(_))
        ));
        assert_eq!(gpu.stats().committed_tokens(), 0);
        write_embedding(&model, 2, w.embedding[2 * c.hidden_size()]);
        gpu.prefill(&[2.into(), 3.into(), 4.into()]).unwrap();
        let first = gpu.next_token().unwrap();
        assert!(matches!(first, Step::Token(_)));
        let before = gpu.stats();
        assert_eq!(
            gpu.next_token().unwrap(),
            Step::Finished(StopReason::ContextLimit)
        );
        assert_eq!(gpu.stats().committed_tokens(), before.committed_tokens());
        gpu.reset();
        gpu.prefill(&[2.into(), 3.into()]).unwrap();
        let Step::Token(pending) = gpu.next_token().unwrap() else {
            panic!()
        };
        let before = gpu.stats();
        write_embedding(&model, pending.get() as usize, f32::NAN);
        assert!(matches!(gpu.next_token(), Err(Error::Numeric(_))));
        assert_eq!(gpu.stats().pending_token(), Some(pending));
        assert_eq!(gpu.stats().committed_tokens(), before.committed_tokens());
        write_embedding(
            &model,
            pending.get() as usize,
            w.embedding[pending.get() as usize * c.hidden_size()],
        );
        assert!(matches!(gpu.next_token().unwrap(), Step::Token(_)));
        let mut other = Session::new_vulkan(
            &model,
            &c,
            SessionOptions::new(8, 2, GenerationConfig::greedy(1)),
        )
        .unwrap();
        other.prefill(&[2.into(), 3.into(), 4.into()]).unwrap();
        assert_eq!(other.next_token().unwrap(), first);
        for cancel_at in [0, 1, 2] {
            other.reset();
            let mut checks = 0;
            assert!(!other.prefill_cancellable(&[2.into(), 3.into(), 4.into()], || {
                let cancel = checks == cancel_at;
                checks += 1;
                cancel
            }).unwrap());
            assert_eq!(other.stats().committed_tokens(), 0);
            assert!(matches!(other.next_token(), Err(Error::InvalidState(_))));
            other.prefill(&[2.into(), 3.into(), 4.into()]).unwrap();
            assert_eq!(other.next_token().unwrap(), first);
        }
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits.iter().enumerate().max_by(|(ai, a), (bi, b)|
            a.total_cmp(b).then_with(|| bi.cmp(ai))).unwrap().0 as u32
    }

    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn output_modes_cover_tile_tails_prefixes_and_lowest_id_ties() {
        let c = wide_head_config();
        let w = weights(&c);
        let model = VulkanModel::new(VulkanDevice::open(&test_adapter()).unwrap(), &c, &w).unwrap();
        let cpu = Qwen3::new(&c, &w).unwrap();
        let prefix = [2, 3, 70];
        let mut state = model.state(32).unwrap();
        for len in [1, 2, 7, 8, 9, 16, 17] {
            let tokens: Vec<u32> = (0..len).map(|i| (i * 19 + 4) as u32 % 137).collect();
            let mut cache = KvCache::new(2, 32, 1, 70).unwrap();
            let mut scratch = Scratch::new(&c, 1, 32).unwrap();
            let mut expected = vec![0.; 137];
            let mut predictions = Vec::new();
            for &token in prefix.iter().chain(&tokens) {
                cpu.decode_one(token, &mut cache, &mut scratch, &mut expected).unwrap();
                predictions.push(argmax(&expected));
            }
            state.reset();
            model.forward_cache_only(&mut state, &prefix).unwrap();
            let actual = model.forward(&mut state, &tokens).unwrap();
            for (&a, &e) in actual.iter().zip(&expected) {
                assert!((a - e).abs() < 2e-3, "length {len}: {a} != {e}");
            }
            state.reset();
            model.forward_cache_only(&mut state, &prefix).unwrap();
            assert_eq!(model.forward_greedy(&mut state, &tokens).unwrap(), argmax(&expected));
            state.reset();
            model.forward_cache_only(&mut state, &prefix).unwrap();
            let mut verified = vec![u32::MAX; len];
            model.verify_greedy(&mut state, &tokens, &mut verified).unwrap();
            assert_eq!(verified, predictions[prefix.len()..]);
            assert_eq!(state.committed(), prefix.len() + len);
        }
        // All equal vocabulary rows span forced shards and a final partial stripe.
        let mut tied = weights(&c);
        tied.embedding.fill(0.);
        let ties = VulkanModel::new(VulkanDevice::open(&test_adapter()).unwrap(), &c, &tied).unwrap();
        let mut tie_state = ties.state(32).unwrap();
        assert_eq!(ties.forward_greedy(&mut tie_state, &[136; 17]).unwrap(), 0);
        tie_state.reset();
        let mut predictions = [u32::MAX; 17];
        ties.verify_greedy(&mut tie_state, &[136; 17], &mut predictions).unwrap();
        assert_eq!(predictions, [0; 17]);
    }

    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn dispatch_arena_reuses_pages_without_position_churn_and_survives_failure() {
        let c = config();
        let w = weights(&c);
        let model = VulkanModel::new(VulkanDevice::open(&test_adapter()).unwrap(), &c, &w).unwrap();
        let mut state = model.state(256).unwrap();
        let tokens: Vec<u32> = (0..208).map(|i| 2 + i % 7).collect();
        let expected = model.forward_greedy(&mut state, &tokens).unwrap();
        let (slots, pages) = {
            let arena = state.dispatch.lock().unwrap();
            assert!(arena.pages.len() >= 2, "exercise dynamic offsets across parameter pages");
            (arena.slots.len(), arena.pages.len())
        };
        state.reset();
        assert_eq!(model.forward_greedy(&mut state, &tokens).unwrap(), expected);
        assert_eq!(state.dispatch.lock().unwrap().slots.len(), slots);
        let mut other = model.state(256).unwrap();
        for &token in &tokens[..80] {
            model.forward_greedy(&mut other, &[token]).unwrap();
        }
        let single_slots = other.dispatch.lock().unwrap().slots.len();
        model.forward_greedy(&mut other, &[2]).unwrap();
        let binds = other.dispatch.lock().unwrap().slots.iter().map(|s| s.bind.clone()).collect::<Vec<_>>();
        // 2 -> 3 crosses an embedding shard and legitimately replaces that one
        // binding; 2 -> 1 stays in the same shard while position still advances.
        model.forward_greedy(&mut other, &[1]).unwrap();
        assert_eq!(other.dispatch.lock().unwrap().slots.iter().map(|s| s.bind.clone()).collect::<Vec<_>>(), binds);
        assert_eq!(other.dispatch.lock().unwrap().slots.len(), single_slots);
        state.reset();
        write_embedding(&model, 2, f32::NAN);
        assert!(matches!(model.forward_greedy(&mut state, &tokens), Err(Error::Numeric(_))));
        assert_eq!(state.committed(), 0);
        write_embedding(&model, 2, w.embedding[2 * c.hidden_size()]);
        assert_eq!(model.forward_greedy(&mut state, &tokens).unwrap(), expected);
        assert_eq!(state.dispatch.lock().unwrap().pages.len(), pages);
        assert_eq!(state.dispatch.lock().unwrap().slots.len(), slots);
        assert_eq!(state.kv.len(), c.num_hidden_layers());
        assert!(state.kv.iter().all(|b| b.size() == (2 * 256 * c.key_value_width() * 4) as u64));
    }

    // Direct primitive dispatches still use production parameter pages, numerical
    // status, combined mapping and completion. No special test shader path.
    fn test_encoder(model: &VulkanModel, state: &VulkanState) -> Recorder {
        model.begin_dispatch(state).unwrap();
        model.gpu.queue.write_buffer(&state.status, 0, &[0; 4]);
        model.gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        model.gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        Recorder::new(model.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default()))
    }
    fn read_test_output(model: &VulkanModel, state: &VulkanState,
        mut encoder: Recorder, output: &wgpu::Buffer, len: usize) -> Vec<f32> {
        let read = model.readback("primitive test combined readback", (8 + len * 4) as u64);
        encoder.copy_buffer_to_buffer(&state.status, 0, &read, 0, 4);
        encoder.copy_buffer_to_buffer(output, 0, &read, 8, (len * 4) as u64);
        model.flush_dispatch(state);
        model.gpu.queue.submit(Some(encoder.finish()));
        let view = model.execution_view(state, &read).unwrap();
        let values = view[8..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        drop(view);
        read.unmap();
        values
    }

    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn prepared_rope_matches_scalar_at_long_positions_and_split_half_tails() {
        let c = wide_head_config();
        let model = VulkanModel::new(VulkanDevice::open(&test_adapter()).unwrap(), &c, &weights(&c)).unwrap();
        let state = model.state(4096).unwrap();
        let dim = c.head_dim();
        let heads = c.num_attention_heads();
        let mut max_error = 0f32;
        for start in [0, 1, 511, 2047, 4088, 4095] {
            let batch = BATCH.min(4096 - start);
            let mut expected: Vec<f32> = (0..batch * heads * dim).map(|i| (i as f32 * 0.017).sin()).collect();
            model.gpu.queue.write_buffer(&state.batch_query, 0, &f32s(&expected));
            let mut encoder = test_encoder(&model, &state);
            model.prepare_rope(&mut encoder, &state, start, batch).unwrap();
            model.op_2d(&mut encoder, &model.pipelines.batch_rope,
                [&state.batch_query, &state.rope, &model.dummy[1], &model.dummy[2], &model.dummy[3], &model.dummy[4]],
                [heads as u32, dim as u32, start as u32, c.rope_theta().to_bits(), batch as u32, 0],
                [groups(heads * dim / 2).unwrap(), batch as u32], &state);
            let actual = read_test_output(&model, &state, encoder, &state.batch_query, expected.len());
            let positions: Vec<usize> = (start..start + batch).collect();
            crate::kernel::apply_rope(&mut expected, &positions, heads, dim, c.rope_theta()).unwrap();
            for (&a, &e) in actual.iter().zip(&expected) {
                max_error = max_error.max((a - e).abs());
                assert!((a - e).abs() < 1e-3, "position {start}: {a} != {e}");
            }
        }
        println!("Vulkan {} prepared RoPE max_abs_error={max_error}", model.adapter_info());
    }

    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn packed_projection_and_batch_shard_tails_match_dequantized_reference() {
        for representation in [WeightRepresentation::F32, WeightRepresentation::PackedBf16,
            WeightRepresentation::Q8, WeightRepresentation::Q4] {
            let c = config();
            let mut w = weights(&c);
            if representation == WeightRepresentation::PackedBf16 {
                for v in &mut w.embedding { *v = half::bf16::from_f32(*v).to_f32(); }
                for l in &mut w.layers {
                    for values in [&mut l.query, &mut l.key, &mut l.value, &mut l.output,
                        &mut l.gate, &mut l.up, &mut l.down] {
                        for v in values { *v = half::bf16::from_f32(*v).to_f32(); }
                    }
                }
            }
            let model = VulkanModel::new_with_representation(VulkanDevice::open(&test_adapter()).unwrap(),
                &c, &w, representation).unwrap();
            let state = model.state(8).unwrap();
            for width in [1, 31, 32, 33, 63, 64, 65, 70, 128, 129, 513, 1024, 2048, 3072, 6144] {
                let rows = 67;
                let mut weights: Vec<f32> = (0..rows * width).map(|i| (i as f32 * 0.137).sin() * 0.3).collect();
                if representation == WeightRepresentation::PackedBf16 {
                    for v in &mut weights { *v = half::bf16::from_f32(*v).to_f32(); }
                }
                let decoded = dequantize(&weights, representation);
                let weights = upload_weight(&model.gpu, "tail test weights", Matrix::F32(&weights), representation, usize::MAX).unwrap();
                let input: Vec<f32> = (0..4 * width).map(|i| (i as f32 * 0.113).cos()).collect();
                let x = upload(&model.gpu, "tail test input", &input);
                let single = model.create_empty("single tail test output", rows);
                let mut encoder = test_encoder(&model, &state);
                model.gemv(&mut encoder, &weights, &x, &single, rows, width, &state).unwrap();
                let actual = read_test_output(&model, &state, encoder, &single, rows);
                for row in 0..rows {
                    let expected = decoded[row * width..(row + 1) * width].iter()
                        .zip(&input[..width]).fold(0f64, |s, (&w, &x)| s + f64::from(w) * f64::from(x)) as f32;
                    assert!((actual[row] - expected).abs() < 2e-5 + 2e-5 * expected.abs(),
                        "GEMV {representation:?}, width {width}, row {row}: {} != {expected}", actual[row]);
                }
                let y = model.create_empty("tail test output", 4 * 71);
                let mut encoder = test_encoder(&model, &state);
                model.batch_gemm(&mut encoder, &weights, &x, &y, rows, width, 4, 71, 3, &state).unwrap();
                let actual = read_test_output(&model, &state, encoder, &y, 4 * 71);
                for token in 0..4 {
                    for row in 0..rows {
                        let expected = decoded[row * width..(row + 1) * width].iter()
                            .zip(&input[token * width..(token + 1) * width])
                            .fold(0f64, |s, (&w, &x)| s + f64::from(w) * f64::from(x)) as f32;
                        let a = actual[token * 71 + 3 + row];
                        assert!((a - expected).abs() < 2e-5 + 2e-5 * expected.abs(),
                            "{representation:?}, width {width}, token {token}, row {row}: {a} != {expected}");
                    }
                    assert_eq!(actual[token * 71], 0.);
                    assert_eq!(actual[token * 71 + 70], 0.);
                }
            }
        }
    }

    #[test]
    #[ignore = "explicit software Vulkan validation"]
    fn layer_sharded_attention_matches_scalar_at_long_context_boundaries() {
        let c = wide_head_config();
        let model = VulkanModel::new(VulkanDevice::open(&test_adapter()).unwrap(), &c, &weights(&c)).unwrap();
        let state = model.state(4096).unwrap();
        let (heads, kv_heads, dim) = (c.num_attention_heads(), c.num_key_value_heads(), c.head_dim());
        let mut max_error = 0f32;
        for context in [1, 63, 64, 65, 128, 512, 2048, 4096] {
            let batch = BATCH.min(context);
            let start = context - batch;
            let q: Vec<f32> = (0..batch * heads * dim).map(|i| (i as f32 * 0.017).sin()).collect();
            let k: Vec<f32> = (0..context * kv_heads * dim).map(|i| (i as f32 * 0.021).cos()).collect();
            let v: Vec<f32> = (0..context * kv_heads * dim).map(|i| (i as f32 * 0.037).sin()).collect();
            model.gpu.queue.write_buffer(&state.batch_query, 0, &f32s(&q));
            // Deliberately exercise layer 1's independent binding, not layer 0.
            model.gpu.queue.write_buffer(&state.kv[1], 0, &f32s(&k));
            model.gpu.queue.write_buffer(&state.kv[1], (state.capacity * kv_heads * dim * 4) as u64, &f32s(&v));
            let mut encoder = test_encoder(&model, &state);
            let params = [0, state.capacity as u32, start as u32, heads as u32, kv_heads as u32, dim as u32];
            model.op_3d(&mut encoder, &model.pipelines.batch_attention_scores,
                [&state.batch_query, &state.kv[1], &model.dummy[0], &state.batch_scores, &model.dummy[1], &model.dummy[2]],
                params, [context as u32, heads as u32, batch as u32], &state);
            model.op_2d(&mut encoder, &model.pipelines.batch_attention_softmax,
                [&state.batch_query, &state.kv[1], &state.batch_attention, &state.batch_scores, &model.dummy[1], &model.dummy[2]],
                params, [heads as u32, batch as u32], &state);
            model.op_2d(&mut encoder, &model.pipelines.batch_attention,
                [&state.batch_query, &state.kv[1], &state.batch_attention, &state.batch_scores, &model.dummy[1], &model.dummy[2]],
                params, [groups(heads * dim).unwrap(), batch as u32], &state);
            let actual = read_test_output(&model, &state, encoder, &state.batch_attention, q.len());
            let mut expected = vec![0.; q.len()];
            crate::kernel::causal_gqa(&q, &k, &v, batch, context, heads, kv_heads,
                dim, start, &mut vec![0.; context], &mut expected).unwrap();
            for (&a, &e) in actual.iter().zip(&expected) {
                max_error = max_error.max((a - e).abs());
                assert!((a - e).abs() < 2e-4, "context {context}: {a} != {e}");
            }
        }
        println!("Vulkan {} long-context attention max_abs_error={max_error}", model.adapter_info());
    }
}
