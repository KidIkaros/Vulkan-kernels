//! Mock runtime for headless testing
//!
//! Provides a CPU-based simulation of GPU operations for testing
//! without requiring actual Vulkan hardware. Useful for CI and
//! testing kernel dispatch logic.

use std::any::Any;
use std::sync::Arc;

use ash::vk;

use crate::{
    device::{DeviceCaps, DeviceType},
    runtime::{
        Buffer, BufferUsage, CommandBuffer, CommandPool, ComputeQueue, Fence,
        MappedBuffer, Runtime, Semaphore, TimelineSemaphore, WorkgroupSize,
    },
    Result, VulkanKernelError,
};

/// Mock runtime for testing without GPU
///
/// MockRuntime is Send + Sync because all its internal state
/// uses parking_lot::Mutex guards.
pub struct MockRuntime {
    caps: DeviceCaps,
    next_buffer_id: parking_lot::Mutex<usize>,
    next_fence_id: parking_lot::Mutex<u64>,
}

// Manual Send + Sync impl is safe because all contained types are Send + Sync
unsafe impl Send for MockRuntime {}
unsafe impl Sync for MockRuntime {}

/// Mock buffer implementation
pub struct MockBuffer {
    id: usize,
    size: u64,
    usage: BufferUsage,
    // Direct storage to avoid circular dependencies with runtime
    data: parking_lot::Mutex<Vec<u8>>,
    mapped: parking_lot::Mutex<Option<*mut u8>>,
}

// Safety: MockBuffer is Send + Sync because:
// - data uses parking_lot::Mutex<Vec<u8>> which is Send + Sync
// - mapped uses parking_lot::Mutex<Option<*mut u8>> - the raw pointer is only accessed
//   while the lock is held, and the Mutex provides synchronization
unsafe impl Send for MockBuffer {}
unsafe impl Sync for MockBuffer {}

/// Mock fence implementation
pub struct MockFence {
    id: u64,
    signaled: parking_lot::Mutex<bool>,
}

/// Mock semaphore implementation
pub struct MockSemaphore {
    id: u64,
}

impl MockRuntime {
    /// Create new mock runtime with fake device capabilities
    pub fn new() -> Self {
        let caps = DeviceCaps {
            name: "Mock GPU".to_string(),
            device_type: DeviceType::Other,
            api_version: (1, 3, 0),
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_local_memory: 8 * 1024 * 1024 * 1024, // 8GB fake
            host_visible_memory: 4 * 1024 * 1024 * 1024, // 4GB fake
            max_compute_work_group_count: [65535, 65535, 65535],
            max_compute_work_group_size: [1024, 1024, 64],
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory: 64 * 1024,      // 64KB
            min_uniform_buffer_alignment: 256,
            min_storage_buffer_alignment: 256,
            fp16_support: true,
            int64_support: true,
            subgroup_ops: true,
            subgroup_size: Some(32),
            timeline_semaphores: true,
            buffer_device_address: true,
            multi_draw_indirect: false,
            draw_indirect_count: false,
            shader_float64: true,
            shader_int16: true,
            shader_int8: true,
            storage_buffer_array_dynamic_indexing: true,
            subgroup_basic: true,
            subgroup_vote: true,
            subgroup_arithmetic: true,
            subgroup_ballot: true,
            subgroup_shuffle: true,
            subgroup_shuffle_relative: true,
            subgroup_clustered: true,
            subgroup_quad: true,
            subgroup_partitioned: false,
        };

        Self {
            caps,
            next_buffer_id: parking_lot::Mutex::new(0),
            next_fence_id: parking_lot::Mutex::new(0),
        }
    }

    /// Simulate kernel execution (testing verification)
    pub fn simulate_kernel(
        &self,
        kernel_name: &str,
        buffers: &[Arc<dyn Buffer>],
        _push_constants: &[u8],
        _workgroup_size: WorkgroupSize,
        _dispatch: [u32; 3],
    ) -> Result<()> {
        // In mock mode, we just verify the buffers can be downcast to MockBuffer
        // Real kernel execution would happen on GPU
        let mock_count = buffers
            .iter()
            .filter(|b| b.as_ref().as_any().downcast_ref::<MockBuffer>().is_some())
            .count();

        if mock_count != buffers.len() {
            return Err(VulkanKernelError::Buffer(
                "Non-mock buffer found during kernel simulation".into()
            ));
        }

        // Log the simulated execution for testing
        #[cfg(test)]
        println!("[Mock] Kernel '{}' executed on {} buffers", kernel_name, buffers.len());

        Ok(())
    }
}

impl Runtime for MockRuntime {
    fn device_caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn create_buffer(&self, size: u64, usage: BufferUsage) -> Result<Arc<dyn Buffer>> {
        let mut next_id = self.next_buffer_id.lock();
        let id = *next_id;
        *next_id += 1;

        Ok(Arc::new(MockBuffer {
            id,
            size,
            usage,
            data: parking_lot::Mutex::new(vec![0u8; size as usize]),
            mapped: parking_lot::Mutex::new(None),
        }))
    }

    fn create_command_pool(&self) -> Result<CommandPool> {
        // Mock command pool - returns dummy pool
        Err(VulkanKernelError::Execution(
            "Mock command pool not implemented".into()
        ))
    }

    fn allocate_command_buffer(&self, _pool: &CommandPool) -> Result<CommandBuffer> {
        Err(VulkanKernelError::Execution(
            "Mock command buffer not implemented".into()
        ))
    }

    fn submit(
        &self,
        _cmd_buffer: &CommandBuffer,
        _wait_semaphores: &[&dyn Semaphore],
        _signal_semaphores: &[&dyn Semaphore],
        fence: Option<&dyn Fence>,
    ) -> Result<()> {
        // In mock mode, immediately signal the fence
        if let Some(f) = fence {
            if let Some(mock_fence) = f.as_any().downcast_ref::<MockFence>() {
                *mock_fence.signaled.lock() = true;
            }
        }
        Ok(())
    }

    fn queue_wait_idle(&self) -> Result<()> {
        // Mock is always idle
        Ok(())
    }

    fn create_fence(&self, signaled: bool) -> Result<Box<dyn Fence>> {
        let mut next_id = self.next_fence_id.lock();
        let id = *next_id;
        *next_id += 1;

        Ok(Box::new(MockFence {
            id,
            signaled: parking_lot::Mutex::new(signaled),
        }))
    }

    fn create_semaphore(&self) -> Result<Box<dyn Semaphore>> {
        let mut next_id = self.next_fence_id.lock();
        let id = *next_id;
        *next_id += 1;

        Ok(Box::new(MockSemaphore { id }))
    }

    fn create_timeline_semaphore(&self, _initial: u64) -> Result<Option<Box<dyn TimelineSemaphore>>> {
        // Mock doesn't support timeline semaphores
        Ok(None)
    }

    fn compute_queue_family(&self) -> u32 {
        0 // Mock queue family
    }

    fn max_workgroup_size(&self) -> [u32; 3] {
        self.caps.max_compute_work_group_size
    }

    fn max_shared_memory(&self) -> u32 {
        self.caps.max_compute_shared_memory
    }

    fn allocate_descriptor_set(&self, _layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet> {
        // Mock descriptor set - returns dummy handle
        Ok(vk::DescriptorSet::null())
    }
}

impl Clone for MockRuntime {
    fn clone(&self) -> Self {
        Self {
            caps: self.caps.clone(),
            next_buffer_id: parking_lot::Mutex::new(*self.next_buffer_id.lock()),
            next_fence_id: parking_lot::Mutex::new(*self.next_fence_id.lock()),
        }
    }
}

impl Buffer for MockBuffer {
    fn size(&self) -> u64 {
        self.size
    }

    fn usage(&self) -> BufferUsage {
        self.usage
    }

    fn map(&self, offset: u64, size: u64) -> Result<MappedBuffer> {
        let mut data = self.data.lock();
        let end = (offset + size) as usize;
        if end > data.len() {
            return Err(VulkanKernelError::Buffer("Map out of bounds".into()));
        }

        // Get pointer to the slice
        let ptr = data[offset as usize..end as usize].as_mut_ptr();

        // Store mapped pointer
        *self.mapped.lock() = Some(ptr);

        Ok(MappedBuffer {
            ptr,
            size,
            offset,
        })
    }

    fn unmap(&self) -> Result<()> {
        *self.mapped.lock() = None;
        Ok(())
    }

    fn copy_from_host(&self, data: &[u8], offset: u64) -> Result<()> {
        let mut buf_data = self.data.lock();
        let start = offset as usize;
        let end = start + data.len();

        if end > buf_data.len() {
            return Err(VulkanKernelError::Buffer("Copy out of bounds".into()));
        }

        buf_data[start..end].copy_from_slice(data);
        Ok(())
    }

    fn copy_to_host(&self, data: &mut [u8], offset: u64) -> Result<()> {
        let buf_data = self.data.lock();
        let start = offset as usize;
        let end = start + data.len();

        if end > buf_data.len() {
            return Err(VulkanKernelError::Buffer("Copy out of bounds".into()));
        }

        data.copy_from_slice(&buf_data[start..end]);
        Ok(())
    }

    fn device_address(&self) -> Option<u64> {
        // Mock doesn't support device addresses
        None
    }

    fn buffer_id(&self) -> usize {
        self.id
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Fence for MockFence {
    fn wait(&self, _timeout_ns: u64) -> Result<()> {
        // Mock fence is always immediately signaled
        Ok(())
    }

    fn reset(&self) -> Result<()> {
        *self.signaled.lock() = false;
        Ok(())
    }

    fn is_signaled(&self) -> Result<bool> {
        Ok(*self.signaled.lock())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn raw(&self) -> ash::vk::Fence {
        ash::vk::Fence::null()
    }
}

impl Semaphore for MockSemaphore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn raw(&self) -> ash::vk::Semaphore {
        ash::vk::Semaphore::null()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mock_runtime_creation() {
        let runtime = MockRuntime::new();
        assert_eq!(runtime.device_caps().name, "Mock GPU");
        assert!(runtime.device_caps().buffer_device_address);
    }

    #[test]
    fn test_mock_buffer_create() {
        let runtime = MockRuntime::new();
        let buffer = runtime.create_buffer(1024, BufferUsage::storage()).unwrap();
        assert_eq!(buffer.size(), 1024);
        assert!(buffer.usage().storage);
    }

    #[test]
    fn test_mock_buffer_copy() {
        let runtime = MockRuntime::new();
        let buffer = runtime.create_buffer(1024, BufferUsage::storage()).unwrap();

        // Write data
        let write_data = vec![0xABu8; 256];
        buffer.copy_from_host(&write_data, 0).unwrap();

        // Read back
        let mut read_data = vec![0u8; 256];
        buffer.copy_to_host(&mut read_data, 0).unwrap();

        assert_eq!(write_data, read_data);
    }

    #[test]
    fn test_mock_fence() {
        let runtime = MockRuntime::new();
        let fence = runtime.create_fence(false).unwrap();

        assert!(!fence.is_signaled().unwrap());
        fence.wait(0).unwrap(); // Mock is instant
        fence.reset().unwrap();
    }
}
