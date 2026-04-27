//! Portable Fused Vulkan Compute Kernels
//!
//! A cross-platform GPU compute library providing fused kernels for:
//! - Matrix/vector operations (GEMM, matmul)
//! - Cryptographic primitives (parallel hashing, field arithmetic)
//! - Image/graphics processing (convolution, filtering)
//! - Custom element-wise fused operations
//!
//! Designed for universal Vulkan 1.0+ compatibility across desktop, mobile, and server GPUs.

#![warn(missing_docs)]
#![allow(clippy::too_many_arguments)]

use std::sync::Arc;
use thiserror::Error;

pub mod api;
pub mod device;
pub mod fusion;
pub mod runtime;
pub mod shader;

#[cfg(feature = "ash")]
pub mod platform;

pub use api::ComputeContext;
pub use device::{DeviceCaps, DeviceSelector};
pub use runtime::{Buffer, BufferUsage, ComputeQueue, Runtime};

/// Library error type
#[derive(Error, Debug)]
pub enum VulkanKernelError {
    /// Vulkan initialization failed
    #[error("Vulkan initialization failed: {0}")]
    Initialization(String),

    /// No suitable device found
    #[error("No suitable Vulkan device found")]
    NoDevice,

    /// Device capability not supported
    #[error("Required capability not supported: {0}")]
    CapabilityNotSupported(String),

    /// Shader compilation error
    #[error("Shader error: {0}")]
    Shader(String),

    /// Memory allocation failed
    #[error("Memory allocation failed: {0}")]
    MemoryAllocation(String),

    /// Buffer operation error
    #[error("Buffer error: {0}")]
    Buffer(String),

    /// Kernel execution error
    #[error("Kernel execution failed: {0}")]
    Execution(String),

    /// Fusion graph error
    #[error("Fusion error: {0}")]
    Fusion(String),

    /// Platform-specific error
    #[cfg(feature = "ash")]
    #[error("Vulkan error: {0}")]
    Ash(#[from] ash::vk::Result),
}

/// Result type alias
pub type Result<T> = std::result::Result<T, VulkanKernelError>;

/// Compute context builder for ergonomic initialization
pub struct ComputeContextBuilder {
    device_selector: DeviceSelector,
    enable_fusion: bool,
    memory_pool_size: u64,
    queue_family_index: Option<u32>,
}

impl Default for ComputeContextBuilder {
    fn default() -> Self {
        Self {
            device_selector: DeviceSelector::default(),
            enable_fusion: true,
            memory_pool_size: 256 * 1024 * 1024, // 256MB default
            queue_family_index: None,
        }
    }
}

impl ComputeContextBuilder {
    /// Create new builder with defaults
    pub fn new() -> Self {
        Self::default()
    }

    /// Set device selector
    pub fn device_selector(mut self, selector: DeviceSelector) -> Self {
        self.device_selector = selector;
        self
    }

    /// Enable/disable kernel fusion
    pub fn enable_fusion(mut self, enable: bool) -> Self {
        self.enable_fusion = enable;
        self
    }

    /// Set memory pool size in bytes
    pub fn memory_pool_size(mut self, size: u64) -> Self {
        self.memory_pool_size = size;
        self
    }

    /// Set specific queue family index
    pub fn queue_family_index(mut self, index: u32) -> Self {
        self.queue_family_index = Some(index);
        self
    }

    /// Build compute context
    #[cfg(feature = "ash")]
    pub fn build(self) -> Result<Arc<ComputeContext>> {
        use runtime::ash_runtime::AshRuntime;
        let runtime = AshRuntime::new(
            self.device_selector,
            self.memory_pool_size,
            self.queue_family_index,
        )?;
        ComputeContext::new(Arc::new(runtime), self.enable_fusion)
    }

    /// Build with wgpu backend
    #[cfg(all(feature = "wgpu", not(feature = "ash")))]
    pub fn build(self) -> Result<Arc<ComputeContext>> {
        use runtime::wgpu_runtime::WgpuRuntime;
        let runtime = WgpuRuntime::new(self.memory_pool_size)?;
        ComputeContext::new(Arc::new(runtime), self.enable_fusion)
    }
}

/// Version info
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Maximum Vulkan API version supported
pub const MAX_VULKAN_VERSION: (u32, u32, u32) = (1, 3, 0);

/// Minimum Vulkan API version required (1.0 for universal compatibility)
pub const MIN_VULKAN_VERSION: (u32, u32, u32) = (1, 0, 0);
