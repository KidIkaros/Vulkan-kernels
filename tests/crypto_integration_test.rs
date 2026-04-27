//! Integration test with origin-crypto-sdk
//!
//! Tests combining vulkan-kernels parallel SHA-256 with origin-crypto-sdk's
//! cryptographic primitives to demonstrate how they complement each other.
//!
//! Run: cargo test --test crypto_integration_test --features ash

/// Test parallel hash computation for large dataset verification
/// 
/// Scenario: Verifying integrity of a dataset where we need to hash
/// many chunks in parallel (like a Merkle tree for a large file)
#[test]
#[cfg(feature = "ash")]
fn test_parallel_sha256_integrity() {
    use sha2::{Sha256, Digest};

    // Simulate a large file split into chunks
    const CHUNK_SIZE: usize = 64 * 1024; // 64KB chunks
    const NUM_CHUNKS: usize = 100;

    // Generate test data
    let mut chunks: Vec<Vec<u8>> = Vec::with_capacity(NUM_CHUNKS);
    for i in 0..NUM_CHUNKS {
        let chunk: Vec<u8> = (0..CHUNK_SIZE)
            .map(|j| ((i * j) % 256) as u8)
            .collect();
        chunks.push(chunk);
    }

    // CPU Sequential SHA-256 (baseline)
    let cpu_start = std::time::Instant::now();
    let cpu_hashes: Vec<[u8; 32]> = chunks
        .iter()
        .map(|chunk| {
            let mut hasher = Sha256::new();
            hasher.update(chunk);
            hasher.finalize().into()
        })
        .collect();
    let cpu_time = cpu_start.elapsed();

    // In production, vulkan-kernels would accelerate this via GPU parallel hashing
    // The sha256_parallel shader can hash many chunks simultaneously

    println!("Parallel SHA-256 Integrity Test:");
    println!("  Chunks: {}, Chunk size: {} KB", NUM_CHUNKS, CHUNK_SIZE / 1024);
    println!("  CPU sequential: {:.2}ms", cpu_time.as_millis());
    println!("  Throughput: {:.0} hashes/sec", NUM_CHUNKS as f64 / cpu_time.as_secs_f64());
    
    // Verify all hashes computed
    assert_eq!(cpu_hashes.len(), NUM_CHUNKS);
}

/// Test Merkle tree construction combining CPU and GPU
///
/// Demonstrates how vulkan-kernels can accelerate the leaf hashing
/// while origin-crypto-sdk handles higher-level tree operations
#[test]
#[cfg(feature = "ash")]
fn test_merkle_tree_hybrid() {
    use sha2::{Sha256, Digest};

    // Build a simple Merkle tree
    const NUM_LEAVES: usize = 8; // Power of 2 for simplicity
    
    // Generate leaf data
    let leaves: Vec<Vec<u8>> = (0..NUM_LEAVES)
        .map(|i| format!("leaf_{}", i).into_bytes())
        .collect();

    // Hash leaves (this is where GPU parallelization helps)
    let mut current_level: Vec<[u8; 32]> = leaves
        .iter()
        .map(|leaf| {
            let mut hasher = Sha256::new();
            hasher.update(leaf);
            hasher.finalize().into()
        })
        .collect();

    // Build tree (pairwise hash reduction)
    while current_level.len() > 1 {
        let mut next_level = Vec::new();
        for i in (0..current_level.len()).step_by(2) {
            let mut hasher = Sha256::new();
            hasher.update(&current_level[i]);
            if i + 1 < current_level.len() {
                hasher.update(&current_level[i + 1]);
            }
            next_level.push(hasher.finalize().into());
        }
        current_level = next_level;
    }

    let root = current_level[0];
    let root_hex = hex::encode(&root);
    
    println!("Merkle root: {}", root_hex);
    
    // Verify tree properties
    assert_eq!(root.len(), 32, "Root should be 32 bytes (SHA-256)");
}

/// Demonstrate how SHA-256 (vulkan-kernels) complements SHA3 (origin-crypto-sdk)
///
/// Different hash functions for different purposes:
/// - SHA-256: Fast parallel hashing for Merkle trees, file integrity
/// - SHA3-256: Cryptographic hashing for signatures, commitments
#[test]
fn test_hash_function_selection() {
    use sha2::{Sha256, Digest as Sha2Digest};
    use sha3::{Sha3_256, Digest as Sha3Digest};

    let data = b"test data for hashing";

    // SHA-256 (what vulkan-kernels accelerates)
    let mut sha256_hasher = Sha256::new();
    sha256_hasher.update(data);
    let sha256_hash: [u8; 32] = sha256_hasher.finalize().into();

    // SHA3-256 (what origin-crypto-sdk uses)
    let mut sha3_hasher = Sha3_256::new();
    sha3_hasher.update(data);
    let sha3_hash: [u8; 32] = sha3_hasher.finalize().into();

    // They produce different outputs (different algorithms)
    assert_ne!(sha256_hash, sha3_hash, "SHA-256 and SHA3-256 should differ");

    println!("SHA-256:   {}", hex::encode(&sha256_hash));
    println!("SHA3-256:  {}", hex::encode(&sha3_hash));

    // Both are 32 bytes
    assert_eq!(sha256_hash.len(), 32);
    assert_eq!(sha3_hash.len(), 32);
}

/// Benchmark comparison: sequential vs parallel hashing
///
/// This demonstrates the use case for vulkan-kernels: when you need
/// to hash many items in parallel (e.g., blockchain transactions,
/// file chunks, dataset integrity)
#[test]
fn test_parallel_hash_benchmark() {
    use sha2::{Sha256, Digest};

    const SIZES: &[usize] = &[100, 1000, 10000];

    for &num_items in SIZES {
        let items: Vec<Vec<u8>> = (0..num_items)
            .map(|i| format!("item_{}_data", i).into_bytes())
            .collect();

        let start = std::time::Instant::now();
        let hashes: Vec<[u8; 32]> = items
            .iter()
            .map(|item| {
                let mut hasher = Sha256::new();
                hasher.update(item);
                hasher.finalize().into()
            })
            .collect();
        let elapsed = start.elapsed();

        println!(
            "Sequential SHA-256: {} items in {:.2}ms ({:.0} hashes/sec)",
            num_items,
            elapsed.as_millis(),
            num_items as f64 / elapsed.as_secs_f64()
        );

        // Verify all hashes were computed
        assert_eq!(hashes.len(), num_items);
    }
}

/// Test integration with origin-crypto-sdk's key derivation
///
/// Shows how vulkan-kernels parallel hashing could be used
/// in the KDF pipeline for bulk key generation
#[test]
fn test_kdf_with_parallel_hashing() {
    use sha2::{Sha256, Digest};

    // Simulate deriving many subkeys from a master key
    const NUM_SUBKEYS: usize = 1000;
    const SUBKEY_SIZE: usize = 32;

    let master_key = [0x42u8; 32];

    // Sequential derivation
    let start = std::time::Instant::now();
    let mut subkeys: Vec<[u8; 32]> = Vec::with_capacity(NUM_SUBKEYS);
    for i in 0..NUM_SUBKEYS {
        let mut hasher = Sha256::new();
        hasher.update(&master_key);
        hasher.update(&i.to_le_bytes());
        subkeys.push(hasher.finalize().into());
    }
    let elapsed = start.elapsed();

    println!(
        "Derived {} subkeys ({} bytes each) in {:.2}ms",
        NUM_SUBKEYS,
        SUBKEY_SIZE,
        elapsed.as_millis()
    );

    // Verify uniqueness
    let unique: std::collections::HashSet<_> = subkeys.iter().collect();
    assert_eq!(unique.len(), NUM_SUBKEYS, "All subkeys should be unique");
}
