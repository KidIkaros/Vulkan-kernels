//! Device capability detection and selection

use std::ffi::CStr;

use ash::vk;

use crate::Result;

/// Device type classification
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeviceType {
    /// Discrete GPU (NVIDIA, AMD, Intel Arc)
    DiscreteGpu = 0,
    /// Integrated GPU (Intel iGPU, AMD APU)
    IntegratedGpu = 1,
    /// Virtual GPU
    VirtualGpu = 2,
    /// CPU software implementation
    Cpu = 3,
    /// Other/unknown
    Other = 4,
}

impl From<vk::PhysicalDeviceType> for DeviceType {
    fn from(ty: vk::PhysicalDeviceType) -> Self {
        match ty {
            vk::PhysicalDeviceType::DISCRETE_GPU => Self::DiscreteGpu,
            vk::PhysicalDeviceType::INTEGRATED_GPU => Self::IntegratedGpu,
            vk::PhysicalDeviceType::VIRTUAL_GPU => Self::VirtualGpu,
            vk::PhysicalDeviceType::CPU => Self::Cpu,
            _ => Self::Other,
        }
    }
}

/// Device capabilities
#[derive(Debug, Clone)]
pub struct DeviceCaps {
    /// Device name
    pub name: String,
    /// Device type
    pub device_type: DeviceType,
    /// Vulkan API version
    pub api_version: (u32, u32, u32),
    /// Driver version
    pub driver_version: u32,
    /// Vendor ID
    pub vendor_id: u32,
    /// Device ID
    pub device_id: u32,

    // Compute limits
    /// Max compute workgroup count per dimension
    pub max_compute_work_group_count: [u32; 3],
    /// Max compute workgroup size per dimension
    pub max_compute_work_group_size: [u32; 3],
    /// Max total compute invocations per workgroup
    pub max_compute_work_group_invocations: u32,
    /// Max compute shared memory per workgroup (bytes)
    pub max_compute_shared_memory: u32,

    // Memory
    /// Minimum uniform buffer alignment
    pub min_uniform_buffer_alignment: u64,
    /// Minimum storage buffer alignment
    pub min_storage_buffer_alignment: u64,
    /// Total device-local memory (bytes)
    pub device_local_memory: u64,
    /// Total host-visible memory (bytes)
    pub host_visible_memory: u64,

    // Features
    /// 16-bit float support
    pub fp16_support: bool,
    /// 64-bit integer support
    pub int64_support: bool,
    /// Subgroup operations supported
    pub subgroup_ops: bool,
    /// Subgroup size (if supported)
    pub subgroup_size: Option<u32>,
    /// Timeline semaphores supported
    pub timeline_semaphores: bool,
    /// Buffer device address supported
    pub buffer_device_address: bool,
    /// Multi-draw indirect supported
    pub multi_draw_indirect: bool,
    /// Draw indirect count supported
    pub draw_indirect_count: bool,
    /// Shader float64 supported
    pub shader_float64: bool,
    /// Shader int16 supported
    pub shader_int16: bool,
    /// Shader int8 supported
    pub shader_int8: bool,
    /// Storage buffer array dynamic indexing
    pub storage_buffer_array_dynamic_indexing: bool,

    // Subgroup operations (if supported)
    /// Basic subgroup operations
    pub subgroup_basic: bool,
    /// Vote operations
    pub subgroup_vote: bool,
    /// Arithmetic operations
    pub subgroup_arithmetic: bool,
    /// Ballot operations
    pub subgroup_ballot: bool,
    /// Shuffle operations
    pub subgroup_shuffle: bool,
    /// Shuffle relative
    pub subgroup_shuffle_relative: bool,
    /// Clustered operations
    pub subgroup_clustered: bool,
    /// Quad operations
    pub subgroup_quad: bool,
    /// Partitioned operations
    pub subgroup_partitioned: bool,
}

impl DeviceCaps {
    /// Query capabilities from physical device
    pub fn from_physical_device(
        instance: &ash::Instance,
        device: vk::PhysicalDevice,
    ) -> Result<Self> {
        let props = unsafe { instance.get_physical_device_properties(device) };
        let limits = props.limits;

        let name = unsafe {
            CStr::from_ptr(props.device_name.as_ptr())
                .to_str()
                .unwrap_or("Unknown")
                .to_string()
        };

        let api_version = (
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );

        // Query memory properties
        let mem_props = unsafe {
            instance.get_physical_device_memory_properties(device)
        };

        let mut device_local_memory = 0u64;
        let mut host_visible_memory = 0u64;

        for i in 0..mem_props.memory_heap_count as usize {
            let heap = mem_props.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                device_local_memory += heap.size;
            }
            if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                host_visible_memory += heap.size;
            }
        }

        // Query features
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();

        let mut features = vk::PhysicalDeviceFeatures2::default();
        features.p_next = &mut features11 as *mut _ as *mut _;
        features11.p_next = &mut features12 as *mut _ as *mut _;
        features12.p_next = &mut features13 as *mut _ as *mut _;

        let mut props2 = vk::PhysicalDeviceProperties2::default();
        props2.p_next = &mut subgroup_props as *mut _ as *mut _;

        unsafe {
            instance.get_physical_device_features2(device, &mut features);
            instance.get_physical_device_properties2(device, &mut props2);
        }

        let subgroup_supported = api_version.0 > 1 ||
            (api_version.0 == 1 && api_version.1 >= 1);

        Ok(Self {
            name,
            device_type: props.device_type.into(),
            api_version,
            driver_version: props.driver_version,
            vendor_id: props.vendor_id,
            device_id: props.device_id,

            max_compute_work_group_count: [
                limits.max_compute_work_group_count[0],
                limits.max_compute_work_group_count[1],
                limits.max_compute_work_group_count[2],
            ],
            max_compute_work_group_size: [
                limits.max_compute_work_group_size[0],
                limits.max_compute_work_group_size[1],
                limits.max_compute_work_group_size[2],
            ],
            max_compute_work_group_invocations: limits.max_compute_work_group_invocations,
            max_compute_shared_memory: limits.max_compute_shared_memory_size,

            min_uniform_buffer_alignment: limits.min_uniform_buffer_offset_alignment as u64,
            min_storage_buffer_alignment: limits.min_storage_buffer_offset_alignment as u64,
            device_local_memory,
            host_visible_memory,

            fp16_support: features12.shader_float16 != 0,
            int64_support: features.features.shader_int64 != 0,
            subgroup_ops: subgroup_supported,
            subgroup_size: if subgroup_supported {
                Some(subgroup_props.subgroup_size)
            } else {
                None
            },
            timeline_semaphores: features12.timeline_semaphore != 0,
            buffer_device_address: features12.buffer_device_address != 0,
            multi_draw_indirect: features.features.multi_draw_indirect != 0,
            draw_indirect_count: features.features.draw_indirect_first_instance != 0,
            shader_float64: features.features.shader_float64 != 0,
            shader_int16: features.features.shader_int16 != 0,
            shader_int8: features12.shader_int8 != 0,
            storage_buffer_array_dynamic_indexing: features.features.shader_storage_buffer_array_dynamic_indexing != 0,

            subgroup_basic: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::BASIC.as_raw()) != 0,
            subgroup_vote: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::VOTE.as_raw()) != 0,
            subgroup_arithmetic: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()) != 0,
            subgroup_ballot: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::BALLOT.as_raw()) != 0,
            subgroup_shuffle: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::SHUFFLE.as_raw()) != 0,
            subgroup_shuffle_relative: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE.as_raw()) != 0,
            subgroup_clustered: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::CLUSTERED.as_raw()) != 0,
            subgroup_quad: (subgroup_props.supported_operations.as_raw() & vk::SubgroupFeatureFlags::QUAD.as_raw()) != 0,
            subgroup_partitioned: false, // PARTITIONED_NV not supported in all ash versions
        })
    }

    /// Get recommended workgroup size for compute
    pub fn recommended_workgroup_size(&self, dimensions: usize) -> [u32; 3] {
        let max_invocations = self.max_compute_work_group_invocations.min(256);

        match dimensions {
            1 => {
                let x = max_invocations.min(self.max_compute_work_group_size[0]);
                [x, 1, 1]
            }
            2 => {
                // Prefer 16x16 = 256 or similar square-ish layouts
                let x = (max_invocations as f32).sqrt().min(self.max_compute_work_group_size[0] as f32) as u32;
                let y = (max_invocations / x).min(self.max_compute_work_group_size[1]);
                let x = max_invocations / y;
                [x, y, 1]
            }
            _ => {
                // 3D: try to balance dimensions
                let cube_root = (max_invocations as f32).powf(1.0 / 3.0) as u32;
                let x = cube_root.min(self.max_compute_work_group_size[0]);
                let y = cube_root.min(self.max_compute_work_group_size[1]);
                let z = (max_invocations / (x * y)).min(self.max_compute_work_group_size[2]);
                [x, y, z]
            }
        }
    }

    /// Check if device is suitable for compute workloads
    pub fn is_suitable_for_compute(&self) -> bool {
        // Needs at least some compute capability
        self.max_compute_work_group_invocations > 0 &&
        self.max_compute_work_group_size[0] > 0
    }

    /// Estimate maximum buffer size that can be allocated
    pub fn max_buffer_size(&self) -> u64 {
        // Conservative estimate: 75% of device memory
        (self.device_local_memory as f64 * 0.75) as u64
    }
}

/// Device selector for choosing appropriate GPU
#[derive(Debug, Clone)]
pub struct DeviceSelector {
    /// Prefer device type (None = any)
    pub prefer_type: Option<DeviceType>,
    /// Minimum required compute workgroup invocations
    pub min_workgroup_invocations: u32,
    /// Minimum required shared memory (bytes)
    pub min_shared_memory: u32,
    /// Require FP16 support
    pub require_fp16: bool,
    /// Require int64 support
    pub require_int64: bool,
    /// Require subgroup operations
    pub require_subgroup_ops: bool,
    /// Require timeline semaphores
    pub require_timeline_semaphores: bool,
    /// Require buffer device address
    pub require_buffer_device_address: bool,
    /// Maximum acceptable API version
    pub max_api_version: Option<(u32, u32, u32)>,
    /// Minimum acceptable API version
    pub min_api_version: Option<(u32, u32, u32)>,
    /// Specific vendor preference (AMD, NVIDIA, Intel)
    pub prefer_vendor: Option<u32>,
}

impl Default for DeviceSelector {
    fn default() -> Self {
        Self {
            prefer_type: Some(DeviceType::DiscreteGpu),
            min_workgroup_invocations: 64,
            min_shared_memory: 8192, // 8KB minimum
            require_fp16: false,
            require_int64: false,
            require_subgroup_ops: false,
            require_timeline_semaphores: false,
            require_buffer_device_address: false,
            max_api_version: None,
            min_api_version: Some((1, 0, 0)),
            prefer_vendor: None,
        }
    }
}

impl DeviceSelector {
    /// Create portable selector (minimum requirements)
    pub fn portable() -> Self {
        Self {
            prefer_type: None,
            min_workgroup_invocations: 1,
            min_shared_memory: 1024,
            require_fp16: false,
            require_int64: false,
            require_subgroup_ops: false,
            require_timeline_semaphores: false,
            require_buffer_device_address: false,
            max_api_version: None,
            min_api_version: Some((1, 0, 0)),
            prefer_vendor: None,
        }
    }

    /// Create high-performance selector
    pub fn high_performance() -> Self {
        Self {
            prefer_type: Some(DeviceType::DiscreteGpu),
            min_workgroup_invocations: 256,
            min_shared_memory: 32768, // 32KB
            require_fp16: true,
            require_int64: true,
            require_subgroup_ops: true,
            require_timeline_semaphores: false,
            require_buffer_device_address: false,
            max_api_version: None,
            min_api_version: Some((1, 1, 0)),
            prefer_vendor: None,
        }
    }

    /// Score a device for selection (higher = better match)
    pub fn score(&self, caps: &DeviceCaps, props: &vk::PhysicalDeviceProperties) -> i32 {
        // Check hard requirements
        if caps.max_compute_work_group_invocations < self.min_workgroup_invocations {
            return -1;
        }
        if caps.max_compute_shared_memory < self.min_shared_memory {
            return -1;
        }
        if self.require_fp16 && !caps.fp16_support {
            return -1;
        }
        if self.require_int64 && !caps.int64_support {
            return -1;
        }
        if self.require_subgroup_ops && !caps.subgroup_ops {
            return -1;
        }
        if self.require_timeline_semaphores && !caps.timeline_semaphores {
            return -1;
        }
        if self.require_buffer_device_address && !caps.buffer_device_address {
            return -1;
        }

        // Check API version
        if let Some((major, minor, _)) = self.max_api_version {
            if caps.api_version.0 > major ||
                (caps.api_version.0 == major && caps.api_version.1 > minor) {
                return -1;
            }
        }
        if let Some((major, minor, _)) = self.min_api_version {
            if caps.api_version.0 < major ||
                (caps.api_version.0 == major && caps.api_version.1 < minor) {
                return -1;
            }
        }

        // Scoring
        let mut score = 0i32;

        // Device type preference
        score += match caps.device_type {
            DeviceType::DiscreteGpu => 100,
            DeviceType::IntegratedGpu => 50,
            DeviceType::VirtualGpu => 25,
            DeviceType::Cpu => 10,
            DeviceType::Other => 5,
        };

        if let Some(prefer_type) = self.prefer_type {
            if caps.device_type == prefer_type {
                score += 50;
            }
        }

        // Compute capability
        score += (caps.max_compute_work_group_invocations / 64) as i32;
        score += (caps.max_compute_shared_memory / 4096) as i32;

        // Memory
        score += (caps.device_local_memory / (256 * 1024 * 1024)) as i32; // +1 per 256MB

        // Features
        if caps.fp16_support { score += 10; }
        if caps.int64_support { score += 5; }
        if caps.subgroup_ops { score += 15; }
        if caps.timeline_semaphores { score += 5; }

        // Vendor preference
        if let Some(vendor) = self.prefer_vendor {
            if caps.vendor_id == vendor {
                score += 20;
            }
        }

        score
    }
}

/// Vendor IDs
pub mod vendors {
    /// NVIDIA
    pub const NVIDIA: u32 = 0x10DE;
    /// AMD
    pub const AMD: u32 = 0x1002;
    /// Intel
    pub const INTEL: u32 = 0x8086;
    /// ARM Mali
    pub const ARM: u32 = 0x13B5;
    /// Qualcomm Adreno
    pub const QUALCOMM: u32 = 0x5143;
    /// Imagination PowerVR
    pub const IMAGINATION: u32 = 0x1010;
}
