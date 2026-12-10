//! Small native compute foundation used by the Qwen Vulkan executor.
use super::{AdapterInfo, instance};
use crate::{Error, Result};
use std::sync::mpsc;
use std::sync::{Mutex, MutexGuard};
use wgpu::util::DeviceExt;

pub struct VulkanDevice {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) limits: wgpu::Limits,
    operation_lock: Mutex<()>,
    pub info: AdapterInfo,
}
impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanDevice")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl VulkanDevice {
    pub fn open(selected: &AdapterInfo) -> Result<Self> {
        pollster::block_on(Self::open_async(selected))
    }
    async fn open_async(selected: &AdapterInfo) -> Result<Self> {
        let instance = instance();
        let adapter=instance.enumerate_adapters(wgpu::Backends::VULKAN).into_iter().nth(selected.index).filter(|a|{let i=a.get_info();i.name==selected.name&&i.vendor==selected.vendor&&i.device==selected.device}).ok_or_else(||Error::InvalidConfig("selected Vulkan adapter disappeared or enumeration order changed before device creation".into()))?;
        let supported = adapter.limits();
        if supported.max_storage_buffers_per_shader_stage < 8 {
            return Err(Error::InvalidConfig(format!(
                "Vulkan adapter exposes {} storage buffers per shader stage; Qwen execution requires 8",
                supported.max_storage_buffers_per_shader_stage
            )));
        }
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
            max_buffer_size: supported.max_buffer_size,
            max_storage_buffers_per_shader_stage: 8,
            ..wgpu::Limits::downlevel_defaults().using_resolution(supported)
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("infen Vulkan device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| Error::InvalidConfig(format!("could not create Vulkan device: {e}")))?;
        Ok(Self {
            device,
            queue,
            limits,
            operation_lock: Mutex::new(()),
            info: selected.clone(),
        })
    }

    /// Execute a native FP32 GEMV. This is also the software-Vulkan differential
    /// smoke test and shares the reduction contract used by projection shaders.
    pub fn gemv(
        &self,
        weights: &[f32],
        rows: usize,
        cols: usize,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let _operation = self.lock_operation()?;
        let elements = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::InvalidTensor("Vulkan GEMV dimensions overflow".into()))?;
        let rows_u32 = u32::try_from(rows).map_err(|_| {
            Error::InvalidTensor("Vulkan GEMV row count exceeds u32 dispatch indexing".into())
        })?;
        let cols_u32 = u32::try_from(cols).map_err(|_| {
            Error::InvalidTensor("Vulkan GEMV column count exceeds u32 shader indexing".into())
        })?;
        let weight_bytes = elements
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidTensor("Vulkan GEMV weight byte size overflows".into()))?;
        let output_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidTensor("Vulkan GEMV output byte size overflows".into()))?;
        let input_bytes = cols
            .checked_mul(4)
            .ok_or_else(|| Error::InvalidTensor("Vulkan GEMV input byte size overflows".into()))?;
        if rows == 0 || cols == 0 || weights.len() != elements || input.len() != cols {
            return Err(Error::InvalidTensor("invalid Vulkan GEMV shape".into()));
        }
        for size in [weight_bytes, input_bytes, output_bytes] {
            if size as u64 > self.limits.max_buffer_size
                || size as u64 > u64::from(self.limits.max_storage_buffer_binding_size)
            {
                return Err(Error::CapacityExceeded {
                    requested: size,
                    available: self.limits.max_storage_buffer_binding_size as usize,
                });
            }
        }
        let groups = rows_u32.div_ceil(64);
        if groups > self.limits.max_compute_workgroups_per_dimension {
            return Err(Error::CapacityExceeded {
                requested: groups as usize,
                available: self.limits.max_compute_workgroups_per_dimension as usize,
            });
        }
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let weights = self.storage("weights", &f32_bytes(weights));
        let input = self.storage("input", &f32_bytes(input));
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size: output_bytes as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = self.storage("params", &u32_bytes(&[rows_u32, cols_u32]));
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gemv"),
                source: wgpu::ShaderSource::Wgsl(GEMV.into()),
            });
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gemv layout"),
                entries: &[
                    entry(0, true),
                    entry(1, true),
                    entry(2, false),
                    entry(3, true),
                ],
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gemv pipeline layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gemv pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gemv bind"),
            layout: &layout,
            entries: &[
                binding(0, &weights),
                binding(1, &input),
                binding(2, &output),
                binding(3, &params),
            ],
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemv readback"),
            size: output_bytes as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gemv commands"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gemv pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes as u64);
        self.queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let poll = self.device.poll(wgpu::PollType::wait());
        let validation = pollster::block_on(self.device.pop_error_scope());
        let oom = pollster::block_on(self.device.pop_error_scope());
        poll.map_err(|e| Error::InvalidState(format!("Vulkan poll failed: {e}")))?;
        if let Some(error) = validation {
            return Err(Error::InvalidState(format!(
                "Vulkan validation failed: {error}"
            )));
        }
        if let Some(error) = oom {
            return Err(Error::InvalidState(format!(
                "Vulkan allocation failed: {error}"
            )));
        }
        rx.recv()
            .map_err(|_| Error::InvalidState("Vulkan map callback was lost".into()))?
            .map_err(|e| Error::InvalidState(format!("Vulkan readback failed: {e}")))?;
        let mapped = slice.get_mapped_range();
        let result = bytes_f32(&mapped)?;
        drop(mapped);
        readback.unmap();
        if let Some(i) = result.iter().position(|v| !v.is_finite()) {
            return Err(Error::Numeric(format!(
                "Vulkan GEMV produced non-finite output at {i}"
            )));
        }
        Ok(result)
    }
    pub(super) fn storage(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }
    pub(super) fn lock_operation(&self) -> Result<MutexGuard<'_, ()>> {
        self.operation_lock
            .lock()
            .map_err(|_| Error::InvalidState("Vulkan device operation lock was poisoned".into()))
    }
}
fn entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn bytes_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(Error::InvalidTensor(
            "Vulkan readback byte count is not f32-aligned".into(),
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}
const GEMV: &str = r#"
struct Params { rows:u32, cols:u32 }
@group(0) @binding(0) var<storage,read> weights:array<f32>;
@group(0) @binding(1) var<storage,read> input:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
@group(0) @binding(3) var<storage,read> params:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){let row=id.x;if(row>=params.rows){return;}var sum=0.0;for(var col=0u;col<params.cols;col++){sum+=weights[row*params.cols+col]*input[col];}output[row]=sum;}
"#;
