//! Buffer implementation for Ash and wgpu backends

use std::sync::{Arc, Mutex};

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, Allocator, AllocationScheme};
use gpu_allocator::MemoryLocation;

use crate::{
    runtime::{Buffer, BufferUsage, MappedBuffer, MemoryType},
    Result, VulkanKernelError,
};

/// Ash buffer implementation
pub struct AshBuffer {
    device: ash::Device,
    buffer: vk::Buffer,
    allocation: Arc<Mutex<Allocation>>,
    size: u64,
    usage: BufferUsage,
    memory_type: MemoryType,
    mapped_ptr: Option<*mut u8>,
}

impl AshBuffer {
    /// Get raw Vulkan buffer handle
    pub fn raw(&self) -> vk::Buffer {
        self.buffer
    }

    /// Create new buffer
    pub fn new(
        device: &ash::Device,
        allocator: Arc<Mutex<Allocator>>,
        size: u64,
        usage: BufferUsage,
        memory_type: MemoryType,
    ) -> Result<Self> {
        // Convert usage to Vulkan flags
        let mut vk_usage = vk::BufferUsageFlags::empty();
        if usage.storage {
            vk_usage |= vk::BufferUsageFlags::STORAGE_BUFFER;
        }
        if usage.uniform {
            vk_usage |= vk::BufferUsageFlags::UNIFORM_BUFFER;
        }
        if usage.transfer_src {
            vk_usage |= vk::BufferUsageFlags::TRANSFER_SRC;
        }
        if usage.transfer_dst {
            vk_usage |= vk::BufferUsageFlags::TRANSFER_DST;
        }
        if usage.indirect {
            vk_usage |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }

        // Always allow transfer for staging
        vk_usage |= vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;

        let buffer_info = vk::BufferCreateInfo {
            size,
            usage: vk_usage,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };

        let buffer = unsafe {
            device.create_buffer(&buffer_info, None)
                .map_err(|e| VulkanKernelError::Buffer(format!("Create: {e}")))?
        };

        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };

        // Determine memory location
        let location = match memory_type {
            MemoryType::HostVisible | MemoryType::HostCached => MemoryLocation::CpuToGpu,
            MemoryType::DeviceLocal => MemoryLocation::GpuOnly,
        };

        let allocation = allocator.lock().unwrap()
            .allocate(&AllocationCreateDesc {
                name: "compute_buffer",
                requirements,
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| VulkanKernelError::MemoryAllocation(format!("Buffer: {e}")))?;

        unsafe {
            device.bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
                .map_err(|e| VulkanKernelError::Buffer(format!("Bind: {e}")))?;
        }

        Ok(Self {
            device: device.clone(),
            buffer,
            allocation: Arc::new(Mutex::new(allocation)),
            size,
            usage,
            memory_type,
            mapped_ptr: None,
        })
    }

    /// Get allocation info
    pub fn allocation(&self) -> &Arc<Mutex<Allocation>> {
        &self.allocation
    }

    /// Create staging buffer for upload
    pub fn create_staging(
        device: &ash::Device,
        allocator: Arc<Mutex<Allocator>>,
        size: u64,
    ) -> Result<Self> {
        Self::new(
            device,
            allocator,
            size,
            BufferUsage::transfer_src(),
            MemoryType::HostVisible,
        )
    }

    /// Is host-visible memory?
    pub fn is_host_visible(&self) -> bool {
        matches!(self.memory_type, MemoryType::HostVisible | MemoryType::HostCached)
    }
}

impl Buffer for AshBuffer {
    fn size(&self) -> u64 {
        self.size
    }

    fn usage(&self) -> BufferUsage {
        self.usage
    }

    fn map(&self, offset: u64, size: u64) -> Result<MappedBuffer> {
        if offset + size > self.size {
            return Err(VulkanKernelError::Buffer("Map out of bounds".into()));
        }

        if !self.is_host_visible() {
            return Err(VulkanKernelError::Buffer("Buffer not host-visible".into()));
        }

        let allocation = self.allocation.lock().unwrap();
        let ptr = unsafe {
            allocation.mapped_ptr()
                .ok_or_else(|| VulkanKernelError::Buffer("Not mappable".into()))?
                .as_ptr()
                .add(offset as usize)
        };

        Ok(MappedBuffer {
            ptr: ptr as *mut u8,
            size,
            offset,
        })
    }

    fn unmap(&self) -> Result<()> {
        // No-op for host-coherent memory
        Ok(())
    }

    fn copy_from_host(&self, data: &[u8], offset: u64) -> Result<()> {
        if offset + data.len() as u64 > self.size {
            return Err(VulkanKernelError::Buffer("Copy out of bounds".into()));
        }

        let mapped = self.map(offset, data.len() as u64)?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.ptr, data.len());
        }
        self.unmap()?;

        Ok(())
    }

    fn copy_to_host(&self, data: &mut [u8], offset: u64) -> Result<()> {
        if offset + data.len() as u64 > self.size {
            return Err(VulkanKernelError::Buffer("Copy out of bounds".into()));
        }

        let mapped = self.map(offset, data.len() as u64)?;
        unsafe {
            std::ptr::copy_nonoverlapping(mapped.ptr, data.as_mut_ptr(), data.len());
        }
        self.unmap()?;

        Ok(())
    }

    fn device_address(&self) -> Option<u64> {
        // Would need buffer device address feature enabled
        None
    }

    fn buffer_id(&self) -> usize {
        // Use the allocation pointer as unique ID
        Arc::as_ptr(&self.allocation) as usize
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for AshBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
        }
        // Allocation freed when Arc drops
    }
}

// Safety: Buffer can be sent between threads
unsafe impl Send for AshBuffer {}
unsafe impl Sync for AshBuffer {}
