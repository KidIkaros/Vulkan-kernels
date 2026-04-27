//! LLM Inference Example
//!
//! Demonstrates Flash Attention, RMSNorm, and RoPE kernels
//! for efficient transformer inference.

use std::sync::Arc;
use vulkan_kernels::{
    BufferUsage, ComputeContext, Runtime,
    api::llm::{AttentionConfig, RMSNormConfig, RoPEConfig},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("LLM Inference Example\n");

    // Initialize compute context
    println!("Initializing Vulkan context...");
    let runtime = Arc::new(create_runtime()?);
    let ctx = ComputeContext::new(runtime, true)?;

    let caps = ctx.runtime().device_caps();
    println!("Device: {}", caps.name);
    println!("  Type: {:?}", caps.device_type);
    println!("  Max workgroup: {:?}", caps.max_compute_work_group_size);
    println!();

    // Example: Small transformer attention (Llama-like)
    let batch_size = 1;
    let seq_len = 512;
    let num_heads = 8;
    let head_dim = 64;
    let hidden_dim = num_heads * head_dim; // 512

    println!(
        "Running attention: batch={}, seq={}, heads={}, head_dim={}",
        batch_size, seq_len, num_heads, head_dim
    );

    // Allocate Q, K, V buffers
    let q_size = (batch_size * seq_len * num_heads * head_dim * 4) as u64;
    let k_size = q_size;
    let v_size = q_size;
    let out_size = q_size;

    println!("Allocating buffers...");
    let q = ctx.create_buffer(q_size, BufferUsage::storage())?;
    let k = ctx.create_buffer(k_size, BufferUsage::storage())?;
    let v = ctx.create_buffer(v_size, BufferUsage::storage())?;
    let attn_out = ctx.create_buffer(out_size, BufferUsage::storage())?;

    // Initialize with random data (in practice, these come from projections)
    println!("Initializing Q, K, V with test data...");
    let q_data = generate_random_data(q_size as usize / 4);
    let k_data = generate_random_data(k_size as usize / 4);
    let v_data = generate_random_data(v_size as usize / 4);

    upload_data(&ctx, &q, &q_data)?;
    upload_data(&ctx, &k, &k_data)?;
    upload_data(&ctx, &v, &v_data)?;

    // Run Flash Attention
    println!("\nRunning Flash Attention...");
    let attn_config = AttentionConfig {
        num_heads,
        head_dim,
        seq_len,
        causal: true,  // For autoregressive generation
        scale: 1.0 / (head_dim as f32).sqrt(),
    };

    ctx.flash_attention(&q, &k, &v, &attn_out, &attn_config)?;
    println!("  ✓ Flash Attention complete");

    // Run RMSNorm (like Llama uses)
    println!("\nRunning RMSNorm...");
    let norm_buffer = ctx.create_buffer(q_size, BufferUsage::storage())?;
    let gamma = ctx.create_buffer((hidden_dim * 4) as u64, BufferUsage::uniform())?;

    // Initialize gamma to 1.0 (identity)
    let gamma_data: Vec<f32> = vec![1.0f32; hidden_dim as usize];
    upload_data(&ctx, &gamma, &gamma_data)?;

    let norm_config = RMSNormConfig {
        hidden_dim,
        eps: 1e-6,
    };

    ctx.rmsnorm(&attn_out, &gamma, &norm_buffer, &norm_config)?;
    println!("  ✓ RMSNorm complete");

    // Run RoPE on Q
    println!("\nApplying RoPE to Q...");
    let q_rotated = ctx.create_buffer(q_size, BufferUsage::storage())?;
    let positions = ctx.create_buffer((seq_len * 4) as u64, BufferUsage::uniform())?;

    // Position indices 0 to seq_len-1
    let pos_data: Vec<u32> = (0..seq_len).collect();
    upload_data_u32(&ctx, &positions, &pos_data)?;

    let rope_config = RoPEConfig {
        head_dim,
        base: 10000.0,
        scale: 1.0,
        num_heads,
    };

    ctx.apply_rope(&q, &positions, &q_rotated, &rope_config, false)?;
    println!("  ✓ RoPE applied");

    // Synchronize and verify
    println!("\nSynchronizing GPU...");
    ctx.synchronize()?;

    // Download results (small slice for verification)
    println!("\nVerifying output (first 10 values):");
    let mut output_bytes = vec![0u8; 10 * 4];
    norm_buffer.copy_to_host(&mut output_bytes, 0)?;
    let output_slice: &[f32] = bytemuck::cast_slice(&output_bytes);
    for (i, val) in output_slice.iter().enumerate() {
        println!("  [{}] = {:.6}", i, val);
    }

    println!("\n✓ All operations completed successfully!");
    println!();
    println!("Performance Notes:");
    println!("  - Flash Attention: O(N) memory vs O(N²) for standard attention");
    println!("  - Tiled execution keeps intermediate data in SRAM");
    println!("  - Fused kernels reduce round-trips to VRAM");

    Ok(())
}

fn create_runtime() -> Result<impl Runtime, Box<dyn std::error::Error>> {
    use vulkan_kernels::{
        device::{DeviceCaps, DeviceSelector},
        runtime::ash_runtime::AshRuntime,
    };

    let selector = DeviceSelector::high_performance();
    let runtime = AshRuntime::new(selector, 256 * 1024 * 1024, None)?;
    Ok(runtime)
}

fn generate_random_data(count: usize) -> Vec<f32> {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    (0..count).map(|_| rng.gen::<f32>() * 0.02 - 0.01).collect()
}

fn upload_data(
    _ctx: &ComputeContext,
    buffer: &Arc<dyn vulkan_kernels::runtime::Buffer>,
    data: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    // Direct upload if buffer is host-visible
    let bytes = bytemuck::cast_slice(data);
    buffer.copy_from_host(bytes, 0)?;
    Ok(())
}

fn upload_data_u32(
    _ctx: &ComputeContext,
    buffer: &Arc<dyn vulkan_kernels::runtime::Buffer>,
    data: &[u32],
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = bytemuck::cast_slice(data);
    buffer.copy_from_host(bytes, 0)?;
    Ok(())
}
