//! Platform-specific optimizations
//!
//! Provides tailored code paths for desktop, mobile, and portable scenarios.

use crate::device::{DeviceCaps, DeviceType};

/// Platform type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    /// Desktop (Windows, Linux, macOS)
    Desktop,
    /// Mobile (Android, iOS)
    Mobile,
    /// Web (WebGPU via WASM)
    Web,
    /// Universal (lowest common denominator)
    Portable,
}

/// Detect platform from device capabilities
pub fn detect_platform(caps: &DeviceCaps) -> Platform {
    match caps.device_type {
        DeviceType::DiscreteGpu => Platform::Desktop,
        DeviceType::IntegratedGpu => {
            // Could be desktop or mobile - use API version as hint
            if caps.api_version.0 >= 1 && caps.api_version.1 >= 1 {
                Platform::Desktop
            } else {
                Platform::Portable
            }
        }
        DeviceType::VirtualGpu | DeviceType::Cpu => Platform::Portable,
        DeviceType::Other => Platform::Portable,
    }
}

/// Platform-specific tuning parameters
#[derive(Debug, Clone)]
pub struct PlatformTuning {
    /// Preferred workgroup size multiplier
    pub workgroup_size: u32,
    /// Maximum shared memory to use per kernel
    pub max_shared_memory: u32,
    /// Prefer subgroup operations
    pub prefer_subgroup: bool,
    /// Use timeline semaphores if available
    pub use_timeline_semaphores: bool,
    /// Batch size for operations
    pub batch_size: u32,
    /// Prefer staging uploads or direct mapping
    pub prefer_staging: bool,
}

impl PlatformTuning {
    /// Get tuning for platform
    pub fn for_platform(platform: Platform) -> Self {
        match platform {
            Platform::Desktop => Self::desktop(),
            Platform::Mobile => Self::mobile(),
            Platform::Web => Self::web(),
            Platform::Portable => Self::portable(),
        }
    }

    /// Get tuning for device
    pub fn for_device(caps: &DeviceCaps) -> Self {
        let platform = detect_platform(caps);
        let mut tuning = Self::for_platform(platform);

        // Adjust based on actual device limits
        tuning.max_shared_memory = tuning.max_shared_memory.min(caps.max_compute_shared_memory);
        tuning.workgroup_size = tuning.workgroup_size.min(caps.max_compute_work_group_invocations);

        // Disable features not supported
        if !caps.subgroup_ops {
            tuning.prefer_subgroup = false;
        }
        if !caps.timeline_semaphores {
            tuning.use_timeline_semaphores = false;
        }

        tuning
    }

    /// Desktop-optimized tuning
    pub fn desktop() -> Self {
        Self {
            workgroup_size: 256,
            max_shared_memory: 32768,
            prefer_subgroup: true,
            use_timeline_semaphores: true,
            batch_size: 1024,
            prefer_staging: false, // Use direct mapping for uploads
        }
    }

    /// Mobile-optimized tuning
    pub fn mobile() -> Self {
        Self {
            workgroup_size: 128, // Smaller workgroups for mobile
            max_shared_memory: 8192,
            prefer_subgroup: false, // Many mobile GPUs have limited subgroup support
            use_timeline_semaphores: false,
            batch_size: 256,
            prefer_staging: true, // Staging reduces CPU-GPU contention
        }
    }

    /// Web/WebGPU tuning
    pub fn web() -> Self {
        Self {
            workgroup_size: 64,
            max_shared_memory: 4096,
            prefer_subgroup: false,
            use_timeline_semaphores: false,
            batch_size: 128,
            prefer_staging: true,
        }
    }

    /// Portable (safe for all devices)
    pub fn portable() -> Self {
        Self {
            workgroup_size: 64,
            max_shared_memory: 2048,
            prefer_subgroup: false,
            use_timeline_semaphores: false,
            batch_size: 64,
            prefer_staging: true,
        }
    }
}

/// Workgroup size presets
pub mod workgroup {
    use crate::runtime::WorkgroupSize;

    /// 64 threads (portable safe)
    pub const WG64: WorkgroupSize = WorkgroupSize { x: 64, y: 1, z: 1 };
    /// 128 threads (mobile)
    pub const WG128: WorkgroupSize = WorkgroupSize { x: 128, y: 1, z: 1 };
    /// 256 threads (desktop)
    pub const WG256: WorkgroupSize = WorkgroupSize { x: 256, y: 1, z: 1 };
    /// 512 threads (high-end desktop)
    pub const WG512: WorkgroupSize = WorkgroupSize { x: 512, y: 1, z: 1 };
    /// 16x16 2D (256 total)
    pub const WG16X16: WorkgroupSize = WorkgroupSize { x: 16, y: 16, z: 1 };
    /// 8x8 2D (64 total, safe)
    pub const WG8X8: WorkgroupSize = WorkgroupSize { x: 8, y: 8, z: 1 };
}
