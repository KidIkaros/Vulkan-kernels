# Vulkan Kernels

[![Crates.io](https://img.shields.io/crates/v/vulkan-kernels.svg)](https://crates.io/crates/vulkan-kernels)
[![Documentation](https://docs.rs/vulkan-kernels/badge.svg)](https://docs.rs/vulkan-kernels)
[![Build Status](https://github.com/origin/vulkan-kernels/workflows/CI/badge.svg)](https://github.com/origin/vulkan-kernels/actions)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)
[![Rust Version](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](https://www.rust-lang.org)

Portable fused Vulkan compute kernels for matrix operations, cryptography, image processing, and custom element-wise operations. Works on any Vulkan 1.0+ capable device including desktop GPUs, mobile devices, and integrated graphics.

## Features

- **Universal Compatibility**: Targets Vulkan 1.0 baseline for maximum device support
- **Fused Kernels**: Automatically combines element-wise operations to reduce memory traffic
- **Multiple Backends**: Supports both `ash` (native Vulkan) and `wgpu` (portable WebGPU)
- **Device-Aware Tuning**: Automatically selects optimal workgroup sizes based on GPU capabilities
- **Comprehensive Kernels**:
  - **LLM/Transformer**: Flash Attention, RMSNorm, RoPE, KV Cache management
  - **Activations**: SiLU, SwiGLU, GELU, Softmax (online variants)
  - **Sampling**: Top-k, Top-p, temperature, multinomial on GPU
  - **Quantization**: INT8/FP16 weights, dynamic quantization for edge
  - Matrix: GEMM, batch matmul, vector operations
  - Crypto: Parallel SHA-256, field arithmetic for ZK proofs
  - Image: 2D convolution, Gaussian blur, edge detection
  - Custom: User-defined fused element-wise operations
- **Memory Efficient**: Flash Attention reduces HBM traffic from O(N²) to O(N)
- **Hardware Fused**: Kernel fusion keeps data in SRAM across operations
- **Edge Optimized**: INT8 quantization for 2-4x memory reduction on mobile
- **Smart Fusion**: Transformer block pattern matching, automatic kernel fusion, buffer memory planning

## Non-LLM Use Cases

While designed for LLM inference, these kernels have broad applicability:

### Scientific Computing
- **N-body simulation** (GEMM for pairwise force calculations)
- **Fluid dynamics** (conv2d for pressure/velocity fields)
- **Molecular dynamics** (neighbor search with quantized positions)

### Computer Vision
- **Image filtering** (Gaussian blur, sharpening, edge detection)
- **Object detection** (quantized MobileNet/YOLO on edge devices)
- **Video processing** (real-time filter pipelines)
- **Medical imaging** (CT/MRI enhancement, segmentation)

### Cryptography & Blockchain
- **Parallel SHA-256** (transaction verification, Merkle trees)
- **Proof-of-work mining** (parallel nonce search)
- **File integrity** (parallel hash trees for large files)
- **ZK-proof systems** (finite field arithmetic)

### General ML (beyond transformers)
- **CNNs** (conv2d, pooling for ResNet, ConvNeXt)
- **Recommendation systems** (embedding lookups, similarity search)
- **Speech recognition** (streaming attention, mel-spectrogram conv)
- **Time series** (1D convolutions, attention for forecasting)

### Gaming/Game Engines (Compute Workloads)
These kernels accelerate **compute** workloads alongside your graphics engine (Unity, Unreal, Godot, custom):

- **Procedural Generation**: Terrain heightmaps, noise textures, cave systems
- **Physics Simulation**: Particle systems, cloth, fluids, destruction
- **AI/Pathfinding**: Parallel A*, flow fields, crowd simulation
- **Culling**: Visibility determination, occlusion queries
- **Post-Processing** (compute-based): Bloom, depth of field, ambient occlusion
- **Audio Processing**: FFT for spatial audio, real-time synthesis

**Note**: This crate provides **compute shaders only**, not graphics rendering. It complements your existing renderer (Vulkan, Metal, DirectX, OpenGL).

## Quick Start

```rust
use vulkan_kernels::ComputeContextBuilder;

// Create context with automatic device selection
let context = ComputeContextBuilder::new()
    .enable_fusion(true)
    .build()?;

// Matrix multiplication
let a = context.create_buffer(1024 * 1024 * 4, BufferUsage::storage())?;
let b = context.create_buffer(1024 * 1024 * 4, BufferUsage::storage())?;
let c = context.create_buffer(1024 * 1024 * 4, BufferUsage::storage())?;

// Upload data
context.upload(&matrix_a_data, &a, 0)?;
context.upload(&matrix_b_data, &b, 0)?;

// Compute C = A * B
context.matmul(&a, &b, &c, 1024, 1024, 1024, 1.0, 0.0)?;

// Download result
let result: Vec<f32> = context.download(&c, 0, 1024 * 1024)?;
```

## Device Compatibility

| Device Type | Status | Notes |
|-------------|--------|-------|
| NVIDIA Desktop | ✅ Full | Use `desktop` feature for optimal performance |
| AMD Desktop | ✅ Full | RDNA/Graphics Core Next supported |
| Intel Arc | ✅ Full | Xe architecture optimized |
| Intel iGPU | ✅ Full | Works on UHD/HD Graphics |
| Apple Silicon | ✅ Full | Via MoltenVK |
| ARM Mali | ✅ Full | Mobile-optimized workgroups |
| Qualcomm Adreno | ✅ Full | Common in Android devices |
| Software (SwiftShader) | ✅ Full | CPU fallback |

## Building

```bash
# Default (portable, universal compatibility)
cargo build

# Desktop optimizations
cargo build --features desktop

# With runtime shader compilation
cargo build --features shaderc

# WebGPU backend (no native Vulkan required)
cargo build --no-default-features --features wgpu
```

## Examples

### Basic GEMM

```rust
use vulkan_kernels::{ComputeContextBuilder, BufferUsage};
use bytemuck::cast_slice;

let ctx = ComputeContextBuilder::new().build()?;

// Allocate GPU buffers
let a = ctx.create_buffer((1024 * 1024 * 4) as u64, BufferUsage::storage())?;
let b = ctx.create_buffer((1024 * 1024 * 4) as u64, BufferUsage::storage())?;
let c = ctx.create_buffer((1024 * 1024 * 4) as u64, BufferUsage::storage())?;

// Upload and compute
ctx.upload(&a_data, &a, 0)?;
ctx.upload(&b_data, &b, 0)?;
ctx.matmul(&a, &b, &c, 1024, 1024, 1024, 1.0, 0.0)?;
```

### Batch SHA-256

```rust
// Hash multiple inputs in parallel
let inputs: Vec<Vec<u32>> = vec![
    vec![0u32; 16], // Message 1
    vec![1u32; 16], // Message 2
    // ... more messages
];

let hashes = ctx.sha256_batch(&inputs)?;
// Each hash is 8 u32s = 256 bits
```

### Fused Operations

```rust
// Enable fusion for element-wise chains
let ctx = ComputeContextBuilder::new()
    .enable_fusion(true)
    .build()?;

// These will be automatically fused into single kernel:
// y = relu(alpha * x + beta)
ctx.submit_fused(Box::new(ElementWiseOp::scale("input", 2.0f32)?))?;
ctx.submit_fused(Box::new(ElementWiseOp::bias("tmp", 1.0f32)?))?;
ctx.submit_fused(Box::new(ElementWiseOp::relu("output")?))?;

// Execute fused kernel
let stats = ctx.execute_fused()?;
```

### Custom Kernel

```rust
use vulkan_kernels::api::CustomKernelBuilder;

let kernel = CustomKernelBuilder::new("my_kernel")
    .with_source(r#"
        #version 450
        layout(local_size_x = 256) in;
        layout(set = 0, binding = 0) buffer Data { float d[]; } data;
        void main() {
            uint idx = gl_GlobalInvocationID.x;
            data.d[idx] = sqrt(data.d[idx]);
        }
    "#)
    .with_buffer(data_buffer.clone())
    .with_workgroup_size(256, 1, 1)
    .build()?;

ctx.execute_custom(&kernel, &[], (count + 255) / 256, 1, 1)?;
```

### LLM Inference (Flash Attention)

```rust
use vulkan_kernels::{ComputeContext, AttentionConfig, RMSNormConfig, RoPEConfig};

let ctx = ComputeContext::new(runtime, true)?;

// Flash Attention: memory-efficient O(N) attention
let q = ctx.create_buffer((seq_len * num_heads * head_dim * 4) as u64, BufferUsage::storage())?;
let k = ctx.create_buffer((seq_len * num_heads * head_dim * 4) as u64, BufferUsage::storage())?;
let v = ctx.create_buffer((seq_len * num_heads * head_dim * 4) as u64, BufferUsage::storage())?;
let out = ctx.create_buffer((seq_len * num_heads * head_dim * 4) as u64, BufferUsage::storage())?;

let attn_config = AttentionConfig {
    num_heads: 32,
    head_dim: 64,
    seq_len: 2048,
    causal: true,  // Autoregressive masking
    scale: 0.125,  // 1/sqrt(64)
};

ctx.flash_attention(&q, &k, &v, &out, &attn_config)?;

// RMSNorm (like Llama uses)
let gamma = ctx.create_buffer((hidden_dim * 4) as u64, BufferUsage::uniform())?;
let normalized = ctx.create_buffer((num_tokens * hidden_dim * 4) as u64, BufferUsage::storage())?;

let norm_config = RMSNormConfig {
    hidden_dim: 4096,
    eps: 1e-6,
};

ctx.rmsnorm(&input, &gamma, &normalized, &norm_config)?;

// RoPE (Rotary Position Embedding)
let positions = ctx.create_buffer((seq_len * 4) as u64, BufferUsage::uniform())?;
ctx.apply_rope(&q, &positions, &q_rotated, &rope_config, false)?;
```

## Kernel Fusion

The library automatically fuses compatible element-wise operations:

```rust
// Without fusion: 3 kernel launches, 2 intermediate buffers
// temp1 = input * 2.0
// temp2 = temp1 + 1.0
// output = max(0, temp2)

// With fusion: 1 kernel launch, no intermediates
// output = max(0, input * 2.0 + 1.0)
```

Fusion is enabled by default. Disable for debugging:
```rust
ComputeContextBuilder::new()
    .enable_fusion(false)
    .build()
```

### Transformer Block Fusion

The fusion engine recognizes transformer patterns and optimizes them:

```rust
// Pattern: RMSNorm → Q/K/V Proj → RoPE → FlashAttn → O Proj
// Without fusion: 7+ kernel launches, intermediate buffers
// With fusion: 1-2 kernel launches, data stays in SRAM

use vulkan_kernels::fusion::{FusionGraph, FusionOptimizer};

let mut graph = FusionGraph::new();
graph.add_operation(Box::new(rmsnorm_op))?;
graph.add_operation(Box::new(q_proj_op))?;
graph.add_operation(Box::new(k_proj_op))?;
graph.add_operation(Box::new(v_proj_op))?;
graph.add_operation(Box::new(rope_q_op))?;
graph.add_operation(Box::new(rope_k_op))?;
graph.add_operation(Box::new(flash_attn_op))?;

let optimizer = FusionOptimizer::new(&device_caps);
let sequence = optimizer.optimize_transformer_block(&graph)?;

// Execute fused sequence
ctx.execute_fused_sequence(&sequence)?;
```

### Memory Planning

Automatic buffer reuse reduces VRAM usage:

```rust
// Without planning: 7 buffers for attention temps
// With planning: 2-3 buffers (non-overlapping lifetimes share memory)

let mut sequence = optimizer.optimize(&graph)?;
optimizer.plan_memory(&graph, &mut sequence);

println!("Memory reuse opportunities: {}", sequence.memory_reuse());
```

## Architecture

```
vulkan-kernels/
├── src/
│   ├── lib.rs           # Public API
│   ├── api/             # High-level operations (matrix, crypto, image)
│   ├── runtime/         # Device management, memory, command buffers
│   ├── shader/          # Compilation, pipelines, specialization
│   ├── fusion/          # Kernel fusion optimization
│   ├── device/          # Capability detection, device selection
│   └── platform/        # Platform-specific tuning
├── shaders/             # GLSL compute shaders
│   ├── gemm.glsl        # Tiled GEMM with shared memory
│   ├── elementwise.glsl # Fused element-wise operations
│   ├── sha256_parallel.glsl # Parallel SHA-256
│   └── conv2d.glsl      # 2D convolution
└── examples/            # Usage examples
```

## Performance Tips

1. **Use fusion**: Enable `enable_fusion(true)` for element-wise chains
2. **Batch operations**: Process multiple items in single dispatch
3. **Reuse buffers**: Pre-allocate and reuse GPU buffers
4. **Choose workgroup size**: Let the library auto-tune, or specify based on your GPU:
   - Desktop: 256-512 threads
   - Mobile: 64-128 threads
5. **Staging for uploads**: Use `create_staging_buffer()` for host→device transfers

## License

MIT OR Apache-2.0
