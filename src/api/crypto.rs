//! Cryptographic operations API

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::{
    api::ComputeContext,
    runtime::{Buffer, DispatchSize, WorkgroupSize},
    Result, VulkanKernelError,
};

/// Hash algorithms
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashAlgorithm {
    Sha256,
    Sha512,
    Blake2b,
    Keccak256,
}

/// Cryptographic operations trait
pub trait CryptoOp {
    /// Batch hash computation
    fn hash_batch(
        &self,
        algorithm: HashAlgorithm,
        inputs: &[&[u8]],
    ) -> Result<Vec<Vec<u8>>>;

    /// Parallel hash of single large buffer
    fn hash_parallel(
        &self,
        algorithm: HashAlgorithm,
        input: &[u8],
    ) -> Result<Vec<u8>>;
}

/// SHA-256 push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Sha256PushConstants {
    pub num_hashes: u32,
    pub message_words: u32,
}

impl ComputeContext {
    /// Batch SHA-256 hash computation
    ///
    /// # Arguments
    /// * `inputs` - Input buffers to hash (each must be exactly 64 bytes / 16 words)
    ///
    /// # Returns
    /// Vector of 32-byte (8 word) hash outputs
    pub fn sha256_batch(
        &self,
        inputs: &[Vec<u32>],
    ) -> Result<Vec<Vec<u32>>> {
        if inputs.is_empty() {
            return Ok(vec![]);
        }

        let num_hashes = inputs.len() as u32;
        let message_words = inputs[0].len() as u32;

        // Validate all inputs same size
        for input in inputs {
            if input.len() as u32 != message_words {
                return Err(VulkanKernelError::Execution("Mismatched input sizes".into()));
            }
        }

        // Flatten inputs
        let input_data: Vec<u32> = inputs.iter().flatten().copied().collect();
        let input_bytes = bytemuck::cast_slice(&input_data);

        // Create input buffer
        let input_buffer = self.create_buffer(input_bytes.len() as u64, crate::runtime::BufferUsage::storage())?;
        input_buffer.copy_from_host(input_bytes, 0)?;

        // Create output buffer (8 words per hash = 256 bits)
        let output_size = num_hashes as u64 * 8 * 4;
        let output_buffer = self.create_buffer(output_size, crate::runtime::BufferUsage::storage())?;

        // Push constants
        let push_constants = Sha256PushConstants {
            num_hashes,
            message_words,
        };

        // Dispatch
        let workgroup_size = WorkgroupSize::new_1d(64);
        let dispatch = DispatchSize::new_1d((num_hashes + 63) / 64);

        let _stats = self.execute_kernel(
            "sha256_parallel",
            &[input_buffer.clone(), output_buffer.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        // Read results
        let mut output_data = vec![0u32; (num_hashes * 8) as usize];
        output_buffer.copy_to_host(bytemuck::cast_slice_mut(&mut output_data), 0)?;

        // Split into per-hash results
        let mut results = Vec::with_capacity(inputs.len());
        for i in 0..num_hashes as usize {
            let start = i * 8;
            results.push(output_data[start..start + 8].to_vec());
        }

        Ok(results)
    }

    /// Single SHA-256 hash (for convenience)
    pub fn sha256(&self, input: &[u32]) -> Result<[u32; 8]> {
        let results = self.sha256_batch(&[input.to_vec()])?;
        Ok(results[0].as_slice().try_into().unwrap())
    }

    /// Field arithmetic operations for ZK proofs
    /// Addition in finite field: result = (a + b) mod field_modulus
    pub fn field_add(
        &self,
        a: &Arc<dyn Buffer>,
        b: &Arc<dyn Buffer>,
        result: &Arc<dyn Buffer>,
        count: u64,
        field_modulus: u64,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct FieldAddPushConstants {
            count: u32,
            _padding: u32,
            field_modulus: u64,
        }

        let push_constants = FieldAddPushConstants {
            count: count as u32,
            _padding: 0,
            field_modulus,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d((count as u32 + 255) / 256);

        let _stats = self.execute_kernel(
            "field_add",
            &[a.clone(), b.clone(), result.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Field multiplication: result = (a * b) mod field_modulus
    pub fn field_mul(
        &self,
        a: &Arc<dyn Buffer>,
        b: &Arc<dyn Buffer>,
        result: &Arc<dyn Buffer>,
        count: u64,
        field_modulus: u64,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct FieldMulPushConstants {
            count: u32,
            _padding: u32,
            field_modulus: u64,
        }

        let push_constants = FieldMulPushConstants {
            count: count as u32,
            _padding: 0,
            field_modulus,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d((count as u32 + 255) / 256);

        let _stats = self.execute_kernel(
            "field_mul",
            &[a.clone(), b.clone(), result.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Montgomery multiplication (optimized for ZK)
    /// result = (a * b * r_inv) mod field_modulus
    pub fn montgomery_mul(
        &self,
        a: &Arc<dyn Buffer>,
        b: &Arc<dyn Buffer>,
        result: &Arc<dyn Buffer>,
        count: u64,
        field_modulus: u64,
        r_inv: u64,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct MontgomeryMulPushConstants {
            count: u32,
            _padding: u32,
            field_modulus: u64,
            r_inv: u64,
        }

        let push_constants = MontgomeryMulPushConstants {
            count: count as u32,
            _padding: 0,
            field_modulus,
            r_inv,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d((count as u32 + 255) / 256);

        let _stats = self.execute_kernel(
            "montgomery_mul",
            &[a.clone(), b.clone(), result.clone()],
            bytemuck::cast_slice(&[push_constants]),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }
}
