//! Basic compute example

use vulkan_kernels::{ComputeContextBuilder, BufferUsage, Result, runtime::Buffer};

fn main() -> Result<()> {
    // Initialize context
    println!("Initializing Vulkan context...");
    let context = ComputeContextBuilder::new()
        .enable_fusion(true)
        .build()?;

    // Print device info
    let caps = context.runtime().device_caps();
    println!("Device: {}", caps.name);
    println!("  Type: {:?}", caps.device_type);
    println!("  API Version: {}.{}.{}", caps.api_version.0, caps.api_version.1, caps.api_version.2);
    println!("  Max Workgroup: {:?}", caps.max_compute_work_group_size);
    println!("  Shared Memory: {} bytes", caps.max_compute_shared_memory);

    // Vector addition example
    println!("\nVector addition example:");

    const N: usize = 1024 * 1024; // 1M elements

    // Create input data
    let a_data: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_data: Vec<f32> = (0..N).map(|i| (N - i) as f32).collect();

    // Allocate GPU buffers
    let a = context.create_buffer((N * 4) as u64, BufferUsage::storage())?;
    let b = context.create_buffer((N * 4) as u64, BufferUsage::storage())?;
    let out = context.create_buffer((N * 4) as u64, BufferUsage::storage())?;

    // Upload data
    println!("Uploading data...");
    a.copy_from_host(bytemuck::cast_slice(&a_data), 0)?;
    b.copy_from_host(bytemuck::cast_slice(&b_data), 0)?;

    // Compute
    println!("Computing...");
    context.vec_add(&a, &b, &out, N as u64)?;

    // Download result
    println!("Downloading result...");
    let mut result_bytes = vec![0u8; N * 4];
    out.copy_to_host(&mut result_bytes, 0)?;
    let result: Vec<f32> = bytemuck::cast_slice(&result_bytes).to_vec();

    // Verify
    println!("Verifying...");
    let mut correct = true;
    for i in 0..10 {
        let expected = a_data[i] + b_data[i];
        let actual = result[i];
        if (expected - actual).abs() > 0.001 {
            println!("Mismatch at {}: expected {}, got {}", i, expected, actual);
            correct = false;
        }
    }

    if correct {
        println!("✓ Vector addition correct!");
    }

    // Matrix multiplication example
    println!("\nMatrix multiplication example:");

    const M: u32 = 512;
    const K: u32 = 512;
    const N_MAT: u32 = 512;

    let mat_a: Vec<f32> = (0..(M * K) as usize).map(|i| (i % 10) as f32 / 10.0).collect();
    let mat_b: Vec<f32> = (0..(K * N_MAT) as usize).map(|i| (i % 10) as f32 / 10.0).collect();

    let mat_a_buf = context.create_buffer((M * K * 4) as u64, BufferUsage::storage())?;
    let mat_b_buf = context.create_buffer((K * N_MAT * 4) as u64, BufferUsage::storage())?;
    let mat_c_buf = context.create_buffer((M * N_MAT * 4) as u64, BufferUsage::storage())?;

    println!("Uploading matrices...");
    mat_a_buf.copy_from_host(bytemuck::cast_slice(&mat_a), 0)?;
    mat_b_buf.copy_from_host(bytemuck::cast_slice(&mat_b), 0)?;

    println!("Computing GEMM ({}x{} * {}x{})...", M, K, K, N_MAT);
    context.matmul(&mat_a_buf, &mat_b_buf, &mat_c_buf, M, N_MAT, K, 1.0, 0.0)?;

    println!("Done!");

    Ok(())
}
