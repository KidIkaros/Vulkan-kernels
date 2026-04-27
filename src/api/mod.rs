//! Public API for compute operations
//!
//! High-level interface for matrix operations, cryptography, image processing,
//! and custom kernel fusion.

use crate::runtime::{DispatchSize, WorkgroupSize};

pub mod context;
pub mod matrix;
pub mod crypto;
pub mod image;
pub mod custom;
pub mod llm;

pub use context::{ComputeContext, KernelOptions};
pub use matrix::{MatrixOp, MatrixView};
pub use crypto::CryptoOp;
pub use image::ImageOp;
pub use custom::{CustomKernel, CustomKernelBuilder};
pub use llm::{
    LLMOp, TransformerConfig, TransformerWeights,
    AttentionConfig, RMSNormConfig, RoPEConfig, KVCacheConfig,
    ActivationConfig, ActivationOp, SoftmaxConfig, SoftmaxOp,
    SamplingConfig, SamplingOp,
    QuantizedMatmulConfig, QuantizedWeightFormat, QuantizedActivationFormat,
    QuantizationConfig, QuantizationOp,
};

/// Kernel execution statistics
#[derive(Debug, Clone, Default)]
pub struct KernelStats {
    /// Kernel name
    pub name: String,
    /// Workgroup size used
    pub workgroup_size: WorkgroupSize,
    /// Dispatch dimensions
    pub dispatch_size: DispatchSize,
    /// Shared memory used (bytes)
    pub shared_memory: u32,
    /// Execution time if available (nanoseconds)
    pub execution_time_ns: Option<u64>,
}

