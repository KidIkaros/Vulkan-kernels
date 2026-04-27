//! Device management types

use ash::vk;


/// Compute device abstraction
pub struct ComputeDevice {
    pub(crate) physical_device: vk::PhysicalDevice,
    pub(crate) logical_device: ash::Device,
    pub(crate) queue_family_index: u32,
}

impl ComputeDevice {
    /// Get physical device handle
    pub fn physical(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// Get logical device handle
    pub fn logical(&self) -> &ash::Device {
        &self.logical_device
    }

    /// Get queue family index
    pub fn queue_family(&self) -> u32 {
        self.queue_family_index
    }
}

/// Queue family info
#[derive(Debug, Clone)]
pub struct QueueFamily {
    pub index: u32,
    pub queue_flags: vk::QueueFlags,
    pub queue_count: u32,
    pub supports_compute: bool,
    pub supports_graphics: bool,
    pub supports_transfer: bool,
}

impl From<(u32, vk::QueueFamilyProperties)> for QueueFamily {
    fn from((index, props): (u32, vk::QueueFamilyProperties)) -> Self {
        Self {
            index,
            queue_flags: props.queue_flags,
            queue_count: props.queue_count,
            supports_compute: props.queue_flags.contains(vk::QueueFlags::COMPUTE),
            supports_graphics: props.queue_flags.contains(vk::QueueFlags::GRAPHICS),
            supports_transfer: props.queue_flags.contains(vk::QueueFlags::TRANSFER),
        }
    }
}

/// Memory type info
#[derive(Debug, Clone)]
pub struct MemoryType {
    pub index: u32,
    pub property_flags: vk::MemoryPropertyFlags,
    pub heap_index: u32,
    pub is_device_local: bool,
    pub is_host_visible: bool,
    pub is_host_coherent: bool,
    pub is_host_cached: bool,
}

impl From<(u32, vk::MemoryType)> for MemoryType {
    fn from((index, ty): (u32, vk::MemoryType)) -> Self {
        let props = ty.property_flags;
        Self {
            index,
            property_flags: props,
            heap_index: ty.heap_index,
            is_device_local: props.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            is_host_visible: props.contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
            is_host_coherent: props.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
            is_host_cached: props.contains(vk::MemoryPropertyFlags::HOST_CACHED),
        }
    }
}
