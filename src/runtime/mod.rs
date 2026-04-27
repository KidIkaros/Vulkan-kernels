//! GPU runtime abstraction
//!
//! Provides device management, memory allocation, command submission,
//! and synchronization primitives.

use std::sync::Arc;

use ash::vk;

use crate::{device::DeviceCaps, Result};

pub mod buffer;
pub mod command;
pub mod device;
pub mod sync;

#[cfg(feature = "ash")]
pub mod ash_runtime;

#[cfg(feature = "wgpu")]
pub mod wgpu_runtime;

#[cfg(test)]
pub mod mock_runtime;

pub use buffer::AshBuffer;
pub use command::{CommandBuffer, CommandPool};
pub use device::{ComputeDevice, QueueFamily};
pub use sync::{Fence, Semaphore, TimelineSemaphore};

/// Trait for runtime implementations (ash or wgpu)
pub trait Runtime: Send + Sync {
    /// Get device capabilities
    fn device_caps(&self) -> &DeviceCaps;

    /// Create buffer with specified usage and size
    fn create_buffer(&self, size: u64, usage: BufferUsage) -> Result<Arc<dyn Buffer>>;

    /// Create command pool for compute queue
    fn create_command_pool(&self) -> Result<CommandPool>;

    /// Allocate command buffer from pool
    fn allocate_command_buffer(&self, pool: &CommandPool) -> Result<CommandBuffer>;

    /// Submit command buffer to queue
    fn submit(
        &self,
        cmd_buffer: &CommandBuffer,
        wait_semaphores: &[&dyn Semaphore],
        signal_semaphores: &[&dyn Semaphore],
        fence: Option<&dyn Fence>,
    ) -> Result<()>;

    /// Wait for queue to become idle
    fn queue_wait_idle(&self) -> Result<()>;

    /// Create fence
    fn create_fence(&self, signaled: bool) -> Result<Box<dyn Fence>>;

    /// Create binary semaphore
    fn create_semaphore(&self) -> Result<Box<dyn Semaphore>>;

    /// Create timeline semaphore if supported
    fn create_timeline_semaphore(&self, initial: u64) -> Result<Option<Box<dyn TimelineSemaphore>>>;

    /// Get compute queue family index
    fn compute_queue_family(&self) -> u32;

    /// Get max workgroup size
    fn max_workgroup_size(&self) -> [u32; 3];

    /// Get max compute shared memory
    fn max_shared_memory(&self) -> u32;

    /// Allocate descriptor set from pool
    fn allocate_descriptor_set(&self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet>;
}

/// Compute queue handle
#[derive(Debug, Clone)]
pub struct ComputeQueue {
    pub(crate) family_index: u32,
    pub(crate) queue_index: u32,
}

impl ComputeQueue {
    /// Create new compute queue reference
    pub fn new(family_index: u32, queue_index: u32) -> Self {
        Self {
            family_index,
            queue_index,
        }
    }

    /// Get queue family index
    pub fn family_index(&self) -> u32 {
        self.family_index
    }

    /// Get queue index within family
    pub fn queue_index(&self) -> u32 {
        self.queue_index
    }
}

/// Buffer usage flags
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferUsage {
    pub(crate) storage: bool,
    pub(crate) uniform: bool,
    pub(crate) transfer_src: bool,
    pub(crate) transfer_dst: bool,
    pub(crate) indirect: bool,
}

impl BufferUsage {
    /// Storage buffer (read/write in shader)
    pub fn storage() -> Self {
        Self {
            storage: true,
            uniform: false,
            transfer_src: false,
            transfer_dst: false,
            indirect: false,
        }
    }

    /// Uniform buffer (read-only, smaller)
    pub fn uniform() -> Self {
        Self {
            storage: false,
            uniform: true,
            transfer_src: false,
            transfer_dst: false,
            indirect: false,
        }
    }

    /// Transfer source
    pub fn transfer_src() -> Self {
        Self {
            storage: false,
            uniform: false,
            transfer_src: true,
            transfer_dst: false,
            indirect: false,
        }
    }

    /// Transfer destination
    pub fn transfer_dst() -> Self {
        Self {
            storage: false,
            uniform: false,
            transfer_src: false,
            transfer_dst: true,
            indirect: false,
        }
    }

    /// Add storage flag
    pub fn with_storage(mut self) -> Self {
        self.storage = true;
        self
    }

    /// Add uniform flag
    pub fn with_uniform(mut self) -> Self {
        self.uniform = true;
        self
    }

    /// Add transfer source flag
    pub fn with_transfer_src(mut self) -> Self {
        self.transfer_src = true;
        self
    }

    /// Add transfer destination flag
    pub fn with_transfer_dst(mut self) -> Self {
        self.transfer_dst = true;
        self
    }

    /// Add indirect flag
    pub fn with_indirect(mut self) -> Self {
        self.indirect = true;
        self
    }
}

impl Default for BufferUsage {
    fn default() -> Self {
        Self::storage()
    }
}

/// Mapped buffer handle for CPU access
#[derive(Debug)]
pub struct MappedBuffer {
    /// Pointer to mapped memory
    pub ptr: *mut u8,
    /// Size of mapping in bytes
    pub size: u64,
    /// Offset within buffer
    pub offset: u64,
}

/// Buffer trait for runtime-agnostic buffer operations
///
/// Buffer objects can be used as keys in HashMaps because they are compared by identity (pointer).
pub trait Buffer: Send + Sync {
    /// Get buffer size in bytes
    fn size(&self) -> u64;

    /// Get buffer usage
    fn usage(&self) -> BufferUsage;

    /// Map buffer for CPU access (if host-visible)
    fn map(&self, offset: u64, size: u64) -> Result<MappedBuffer>;

    /// Unmap buffer
    fn unmap(&self) -> Result<()>;

    /// Copy data to buffer (host-visible path)
    fn copy_from_host(&self, data: &[u8], offset: u64) -> Result<()>;

    /// Copy data from buffer (host-visible path)
    fn copy_to_host(&self, data: &mut [u8], offset: u64) -> Result<()>;

    /// Get device address (if supported)
    fn device_address(&self) -> Option<u64>;

    /// Get unique buffer ID for hashing
    fn buffer_id(&self) -> usize;

    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn std::any::Any;
}

impl PartialEq for dyn Buffer {
    fn eq(&self, other: &Self) -> bool {
        self.buffer_id() == other.buffer_id()
    }
}

impl Eq for dyn Buffer {}

impl std::hash::Hash for dyn Buffer {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.buffer_id().hash(state);
    }
}

/// Memory type for buffer allocation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryType {
    /// Host-visible, coherent (slow GPU access, fast CPU access)
    HostVisible,
    /// Device-local (fast GPU access, staging required)
    DeviceLocal,
    /// Host-visible, cached (for readback)
    HostCached,
}

impl MemoryType {
    /// Get preferred memory type for staging buffer
    pub fn staging() -> Self {
        Self::HostVisible
    }

    /// Get preferred memory type for GPU-only compute
    pub fn device_local() -> Self {
        Self::DeviceLocal
    }
}

/// Workgroup dimensions for dispatch
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorkgroupSize {
    /// X dimension
    pub x: u32,
    /// Y dimension
    pub y: u32,
    /// Z dimension
    pub z: u32,
}

impl WorkgroupSize {
    /// 1D workgroup
    pub fn new_1d(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// 2D workgroup
    pub fn new_2d(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    /// 3D workgroup
    pub fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Total workgroup invocations
    pub fn total(&self) -> u32 {
        self.x * self.y * self.z
    }

    /// Clamp to device limits
    pub fn clamp_to_limits(&self, max: [u32; 3]) -> Self {
        Self {
            x: self.x.min(max[0]),
            y: self.y.min(max[1]),
            z: self.z.min(max[2]),
        }
    }
}

impl From<u32> for WorkgroupSize {
    fn from(x: u32) -> Self {
        Self::new_1d(x)
    }
}

impl From<(u32, u32)> for WorkgroupSize {
    fn from((x, y): (u32, u32)) -> Self {
        Self::new_2d(x, y)
    }
}

impl From<(u32, u32, u32)> for WorkgroupSize {
    fn from((x, y, z): (u32, u32, u32)) -> Self {
        Self::new(x, y, z)
    }
}

/// Dispatch dimensions
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DispatchSize {
    /// X groups
    pub x: u32,
    /// Y groups
    pub y: u32,
    /// Z groups
    pub z: u32,
}

impl DispatchSize {
    /// 1D dispatch
    pub fn new_1d(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// 2D dispatch
    pub fn new_2d(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    /// 3D dispatch
    pub fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Calculate from global size and workgroup size
    pub fn from_global_workgroup(global: [u64; 3], workgroup: WorkgroupSize) -> Self {
        Self {
            x: ((global[0] + workgroup.x as u64 - 1) / workgroup.x as u64) as u32,
            y: ((global[1] + workgroup.y as u64 - 1) / workgroup.y as u64) as u32,
            z: ((global[2] + workgroup.z as u64 - 1) / workgroup.z as u64) as u32,
        }
    }

    /// Total dispatch groups
    pub fn total(&self) -> u64 {
        self.x as u64 * self.y as u64 * self.z as u64
    }
}
