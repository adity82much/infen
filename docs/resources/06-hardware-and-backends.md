# Hardware and future backends

## CPU targets

### Ryzen 5 7500F system

Zen 4 gives six cores/twelve threads and supports AVX2/FMA plus AVX-512 execution.
AVX-512 support does not imply every AVX-512 subset or that it is always faster.
Detect exact features at runtime and benchmark. The scalar/AVX2 path remains the
portability baseline.

### Ryzen 9 6900HS system

This is an eight-core/sixteen-thread Zen 3+ mobile CPU. AMD's
[official specification](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-6000-series/amd-ryzen-9-6900hs.html)
lists AVX2 and FMA3, not AVX-512. It also has mobile power/thermal limits, so
repeatable benchmarking requires a fixed power mode and thermal monitoring.

### 16 GB RAM implications

Qwen3-0.6B BF16 is safe. Expanded f32 weights, temporary buffers, a Python oracle,
and OS page cache still fit, but do not run several full model processes during
memory-sensitive tests. A 7B BF16 model does not have safe headroom; use a later
quantized representation and measure peak RSS.

Run and save these on each real machine before optimization:

```text
lscpu
numactl --hardware        # if installed
free -h
rustc -vV
uname -a
```

Also measure sustainable memory bandwidth. Peak advertised bandwidth is not the
bandwidth a one-thread or all-core GEMV loop necessarily obtains.

## Why CPU decode is usually memory-bound

At batch size 1, each generated token uses each layer's large matrices once with
little reuse of each weight. Approximate lower-bound decode time is therefore
related to:

```text
bytes of weights read per token / sustainable memory bandwidth
```

This is only a bound—cache behavior, KV traffic, compute, synchronization, and
packing add cost—but it explains why weight quantization and good memory layout
can matter more than nominal peak floating-point throughput.

Prefill has multiple token rows and can reuse weight tiles, so it is more like
GEMM and may become compute-bound. Never use one kernel strategy or one metric
for both modes without evidence.

## GPU targets

### RTX 2060

Use as the first GPU learning/backend target because CUDA documentation, tools,
and libraries offer a coherent path. Typical RTX 2060 cards have limited VRAM,
so begin with Qwen3-0.6B. Treat capabilities—supported dtypes, compute capability,
memory, peer access—as runtime data rather than hard-coded assumptions.

The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
defines separate host/device memories, kernels, thread hierarchy, and the GPU
memory hierarchy. The backend API must make these costs visible.

### Radeon RX 6700S

This mobile RDNA2 GPU has 8 GB VRAM according to AMD's
[product guide](https://www.amd.com/content/dam/amd/en/documents/partner-hub/ryzen/amd-consumer-pocket-guide-ryzen-radeon-july-2024.pdf).
It should not be assumed to have official ROCm support. AMD's supported consumer
matrix changes; check the current
[Radeon/Ryzen compatibility pages](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibility.html)
before choosing HIP/ROCm.

For this device, evaluate later:

- HIP only if the exact device/OS combination is officially supported and stable;
- Vulkan compute for wider consumer support, accepting more manual kernel work;
- llama.cpp Vulkan/HIP behavior as a hardware feasibility probe.

Do not let uncertain RX 6700S support distort the CPU-first or CUDA design.

## The “two GPU” requirement

The listed RTX 2060 and RX 6700S appear to belong to different systems and use
different vendor stacks. Two-GPU inference normally means two GPUs visible to
one host process. Cross-machine execution adds networking/distributed-systems
work; NVIDIA+AMD execution adds incompatible runtimes and collective libraries.

Define the initial multi-GPU acceptance hardware later as:

- two NVIDIA GPUs in one Linux host, or
- two officially supported AMD GPUs in one Linux host.

NVIDIA NCCL provides collectives such as all-reduce, all-gather, and
reduce-scatter; its [collective documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
also emphasizes that ranks must make matching calls, otherwise hangs or data
corruption can result. Keep collectives behind a narrow communication interface.

## Partition choices

| Strategy | Main benefit | Communication | Best first use |
|---|---|---|---|
| Layer/pipeline split | Fit a larger model | activations at boundaries | first correctness implementation |
| Tensor parallel | Share work within every layer | collectives every layer | latency on fast links/large models |
| Replicated model | Aggregate request throughput | nearly none per token | independent requests |
| CPU/GPU layer offload | Fit beyond VRAM | boundary/possibly repeated PCIe | constrained consumer hardware |

On ordinary PCIe and a tiny model, two GPUs may be slower. The system should
support a partition because it serves a measured capacity or throughput goal,
not because two devices are available.

## Backend evolution rules

1. Scalar CPU is the permanent semantic reference.
2. CPU packed weights are derived artifacts, not the canonical file view.
3. Device storage and host storage are distinct types.
4. Backend capabilities include dtype, alignment, memory, and operation support.
5. Transfers and synchronization are explicit and measurable.
6. The model graph stays Qwen-specific until another model is actually added.
7. Cross-device failure cannot leave caches at inconsistent logical positions.
8. Multi-GPU results always include communication volume and time.
