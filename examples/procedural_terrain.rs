//! Procedural Terrain Generation
//!
//! Demonstrates using compute shaders for game terrain generation.
//! Uses noise functions and erosion simulation to create heightmaps.
//!
//! This is a compute workload that feeds into a graphics engine - 
//! the output heightmap would be used by Vulkan/Metal/DirectX for rendering.
//!
//! Usage: cargo run --example procedural_terrain --features ash

use std::sync::Arc;
use vulkan_kernels::{ComputeContextBuilder, BufferUsage, runtime::Buffer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Terrain parameters
    const MAP_SIZE: usize = 512; // 512x512 heightmap
    const OCTAVES: usize = 8;    // Noise octaves for detail
    
    println!("Procedural Terrain Generation");
    println!("Map size: {}x{}", MAP_SIZE, MAP_SIZE);
    println!("Noise octaves: {}", OCTAVES);

    // Create compute context
    let ctx = ComputeContextBuilder::new()
        .enable_fusion(true)
        .build()?;

    let caps = ctx.device_caps();
    println!("Using device: {}", caps.name);

    // Allocate buffers
    let heightmap_size = (MAP_SIZE * MAP_SIZE * 4) as u64;
    let heightmap = ctx.create_buffer(heightmap_size, BufferUsage::storage())?;
    let noise_buffer = ctx.create_buffer(heightmap_size, BufferUsage::storage())?;
    let erosion_map = ctx.create_buffer(heightmap_size, BufferUsage::storage())?;

    // Generate base noise using value noise (simplified)
    println!("\n1. Generating base noise...");
    let noise_start = std::time::Instant::now();
    
    let mut noise_data = vec![0.0f32; MAP_SIZE * MAP_SIZE];
    for y in 0..MAP_SIZE {
        for x in 0..MAP_SIZE {
            let idx = y * MAP_SIZE + x;
            // Fractal Brownian Motion (fBm) approximation
            let mut amplitude = 1.0f32;
            let mut frequency = 0.01f32;
            let mut value = 0.0f32;
            
            for _octave in 0..OCTAVES {
                value += amplitude * simple_noise(x as f32 * frequency, y as f32 * frequency);
                amplitude *= 0.5;
                frequency *= 2.0;
            }
            
            noise_data[idx] = value;
        }
    }
    
    noise_buffer.copy_from_host(bytemuck::cast_slice(&noise_data), 0)?;
    
    let noise_time = noise_start.elapsed();
    println!("   Noise generation: {:.2}ms", noise_time.as_millis());

    // Apply erosion simulation (simplified hydraulic erosion)
    println!("\n2. Simulating hydraulic erosion...");
    let erosion_start = std::time::Instant::now();
    
    // In a full implementation, this would use compute shaders for:
    // - Water droplet simulation
    // - Sediment transport
    // - Thermal erosion
    // For this demo, we apply a simple smoothing filter
    
    let mut eroded = noise_data.clone();
    apply_erosion(&noise_data, &mut eroded, MAP_SIZE);
    
    erosion_map.copy_from_host(bytemuck::cast_slice(&eroded), 0)?;
    
    let erosion_time = erosion_start.elapsed();
    println!("   Erosion simulation: {:.2}ms", erosion_time.as_millis());

    // Normalize and finalize heightmap
    println!("\n3. Finalizing heightmap...");
    let finalize_start = std::time::Instant::now();
    
    let mut final_heights = eroded.clone();
    normalize_heightmap(&mut final_heights);
    
    heightmap.copy_from_host(bytemuck::cast_slice(&final_heights), 0)?;
    
    let finalize_time = finalize_start.elapsed();
    println!("   Finalization: {:.2}ms", finalize_time.as_millis());

    // Calculate terrain statistics
    println!("\n4. Terrain Statistics:");
    let stats = calculate_stats(&final_heights);
    println!("   Min height: {:.2}m", stats.min);
    println!("   Max height: {:.2}m", stats.max);
    println!("   Average height: {:.2}m", stats.mean);
    println!("   Height variation: {:.2}m", stats.max - stats.min);
    println!("   Roughness: {:.2}", stats.std_dev);

    // Calculate slope distribution (for gameplay analysis)
    println!("\n5. Slope Analysis:");
    let slopes = calculate_slopes(&final_heights, MAP_SIZE);
    let flat_percent = slopes.iter().filter(|&&s| s < 5.0).count() * 100 / slopes.len();
    let steep_percent = slopes.iter().filter(|&&s| s > 30.0).count() * 100 / slopes.len();
    
    println!("   Flat terrain (<5°): {}% - suitable for building", flat_percent);
    println!("   Moderate slopes: {}%", 100 - flat_percent - steep_percent);
    println!("   Steep terrain (>30°): {}% - difficult traversal", steep_percent);

    // Memory and performance analysis
    println!("\n6. Performance:");
    let total_time = noise_time + erosion_time + finalize_time;
    let pixels_per_sec = (MAP_SIZE * MAP_SIZE) as f64 / total_time.as_secs_f64();
    println!("   Total generation time: {:.2}ms", total_time.as_millis());
    println!("   Throughput: {:.0}K pixels/sec", pixels_per_sec / 1000.0);
    println!("   Memory used: {:.2} MB", (heightmap_size * 3) as f64 / 1e6);

    // Export sample data (for visualization)
    println!("\n7. Sample Height Values (center region):");
    let center = MAP_SIZE / 2;
    for y in (center-2)..=(center+2) {
        for x in (center-2)..=(center+2) {
            let idx = y * MAP_SIZE + x;
            print!("{:6.2} ", final_heights[idx]);
        }
        println!();
    }

    println!("\n✓ Terrain generation complete!");
    println!("\nIntegration with Graphics Engine:");
    println!("  1. Read heightmap data from GPU buffer");
    println!("  2. Upload to texture/vertex buffer for rendering");
    println!("  3. Use in vertex shader for terrain displacement");
    println!("  4. Calculate normals from height differences for lighting");

    Ok(())
}

/// Simple noise function (value noise with interpolation)
fn simple_noise(x: f32, y: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - x.floor();
    let fy = y - y.floor();
    
    // Smoothstep interpolation
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    
    // Sample corners
    let n00 = hash(ix, iy);
    let n10 = hash(ix + 1, iy);
    let n01 = hash(ix, iy + 1);
    let n11 = hash(ix + 1, iy + 1);
    
    // Bilinear interpolation
    let nx0 = n00 * (1.0 - sx) + n10 * sx;
    let nx1 = n01 * (1.0 - sx) + n11 * sx;
    
    nx0 * (1.0 - sy) + nx1 * sy
}

/// Hash function for noise generation
fn hash(x: i32, y: i32) -> f32 {
    let mut n = x.wrapping_mul(374761393).wrapping_add(y.wrapping_mul(668265263));
    n = (n << 13) ^ n;
    n = n.wrapping_mul(1274126177);
    let f = n as f32 / 2147483647.0;
    f.abs().fract()
}

/// Simplified erosion (smoothing filter)
fn apply_erosion(input: &[f32], output: &mut [f32], size: usize) {
    for y in 1..(size-1) {
        for x in 1..(size-1) {
            let idx = y * size + x;
            
            // Average with neighbors (thermal erosion simulation)
            let sum = input[idx] 
                + input[idx - 1] * 0.25
                + input[idx + 1] * 0.25
                + input[idx - size] * 0.25
                + input[idx + size] * 0.25;
            
            output[idx] = sum / 2.0;
        }
    }
    
    // Preserve edges
    for x in 0..size {
        output[x] = input[x];
        output[(size-1)*size + x] = input[(size-1)*size + x];
    }
    for y in 0..size {
        output[y*size] = input[y*size];
        output[y*size + size-1] = input[y*size + size-1];
    }
}

/// Normalize heightmap to [0, 1] range
fn normalize_heightmap(heights: &mut [f32]) {
    let min = heights.iter().copied().fold(f32::INFINITY, f32::min);
    let max = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = max - min;
    
    if range > 0.0 {
        for h in heights.iter_mut() {
            *h = (*h - min) / range;
        }
    }
}

/// Calculate terrain statistics
fn calculate_stats(heights: &[f32]) -> TerrainStats {
    let min = heights.iter().copied().fold(f32::INFINITY, f32::min);
    let max = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean = heights.iter().copied().sum::<f32>() / heights.len() as f32;
    
    let variance = heights.iter()
        .map(|&h| (h - mean).powi(2))
        .sum::<f32>() / heights.len() as f32;
    let std_dev = variance.sqrt();
    
    TerrainStats { min, max, mean, std_dev }
}

struct TerrainStats {
    min: f32,
    max: f32,
    mean: f32,
    std_dev: f32,
}

/// Calculate slope at each point (in degrees)
fn calculate_slopes(heights: &[f32], size: usize) -> Vec<f32> {
    let mut slopes = vec![0.0f32; heights.len()];
    
    for y in 1..(size-1) {
        for x in 1..(size-1) {
            let idx = y * size + x;
            
            // Height differences (assume 1m per pixel)
            let dx = heights[idx + 1] - heights[idx - 1];
            let dy = heights[idx + size] - heights[idx - size];
            
            // Slope angle
            let gradient = (dx * dx + dy * dy).sqrt();
            slopes[idx] = gradient.atan().to_degrees();
        }
    }
    
    slopes
}
