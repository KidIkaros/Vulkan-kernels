//! Ash-based Vulkan runtime implementation
//!
//! Production-ready implementation using ash bindings with gpu-allocator

use std::sync::{Arc, Mutex};

use ash::{vk, Entry};
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use gpu_allocator::{AllocationSizes, AllocatorDebugSettings, MemoryLocation};

use crate::{
    device::{DeviceCaps, DeviceSelector},
    runtime::{
        buffer::AshBuffer,
        sync::{AshFence, AshSemaphore, AshTimelineSemaphore},
        Buffer, BufferUsage, CommandBuffer, CommandPool, ComputeQueue, Fence,
        MemoryType, Runtime, Semaphore, TimelineSemaphore,
    },
    Result, VulkanKernelError,
};

/// Ash-based runtime implementation
pub struct AshRuntime {
    _entry: Entry,
    instance: ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: ComputeQueue,
    allocator: Arc<Mutex<Allocator>>,
    caps: DeviceCaps,
    compute_queue_family: u32,
    pipeline_cache: vk::PipelineCache,
    descriptor_pool: vk::DescriptorPool,
    #[cfg(feature = "shaderc")]
    compiler: Arc<Mutex<shaderc::Compiler>>,
}

impl AshRuntime {
    /// Create new Ash runtime with device selection
    pub fn new(
        selector: DeviceSelector,
        memory_pool_size: u64,
        requested_queue_family: Option<u32>,
    ) -> Result<Self> {
        // Load Vulkan entry point
        let entry = unsafe { Entry::load() }
            .map_err(|e| VulkanKernelError::Initialization(format!("Failed to load Vulkan: {e}")))?;

        // Create instance with validation in debug builds
        let instance = Self::create_instance(&entry)?;

        // Enumerate and select physical device
        let (physical_device, caps) = Self::select_physical_device(&instance, &selector)?;

        // Find compute queue family
        let compute_queue_family = requested_queue_family
            .or_else(|| Self::find_compute_queue_family(&instance, physical_device))
            .ok_or(VulkanKernelError::NoDevice)?;

        // Create logical device
        let device = Self::create_logical_device(
            &instance,
            physical_device,
            compute_queue_family,
            &caps,
        )?;

        // Create memory allocator
        let allocator = Self::create_allocator(
            &instance,
            physical_device,
            &device,
            memory_pool_size,
        )?;

        // Create pipeline cache
        let pipeline_cache = unsafe {
            let cache_info = vk::PipelineCacheCreateInfo::default();
            device.create_pipeline_cache(&cache_info, None)
        }.map_err(|e| VulkanKernelError::Initialization(format!("Pipeline cache: {e}")))?;

        // Create descriptor pool
        let descriptor_pool = Self::create_descriptor_pool(&device)?;

        let queue = ComputeQueue::new(compute_queue_family, 0);

        #[cfg(feature = "shaderc")]
        let compiler = Arc::new(Mutex::new(
            shaderc::Compiler::new()
                .map_err(|e| VulkanKernelError::Shader(format!("Shaderc init: {e}")))?
        ));

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            allocator,
            caps,
            compute_queue_family,
            pipeline_cache,
            descriptor_pool,
            #[cfg(feature = "shaderc")]
            compiler,
        })
    }

    fn create_instance(entry: &Entry) -> Result<ash::Instance> {
        let app_info = vk::ApplicationInfo {
            api_version: vk::make_api_version(0, 1, 0, 0),
            ..Default::default()
        };

        // Minimal instance extensions for compute-only
        let extensions: Vec<*const i8> = vec![];

        // Validation layers in debug
        #[cfg(debug_assertions)]
        let layers: Vec<*const i8> = vec![
            b"VK_LAYER_KHRONOS_validation\0".as_ptr() as *const i8,
        ];
        #[cfg(not(debug_assertions))]
        let layers: Vec<*const i8> = vec![];

        let create_info = vk::InstanceCreateInfo {
            p_application_info: &app_info,
            enabled_extension_count: extensions.len() as u32,
            pp_enabled_extension_names: extensions.as_ptr(),
            enabled_layer_count: layers.len() as u32,
            pp_enabled_layer_names: layers.as_ptr(),
            ..Default::default()
        };

        unsafe {
            entry.create_instance(&create_info, None)
                .map_err(|e| VulkanKernelError::Initialization(format!("Instance: {e}")).into())
        }
    }

    fn select_physical_device(
        instance: &ash::Instance,
        selector: &DeviceSelector,
    ) -> Result<(vk::PhysicalDevice, DeviceCaps)> {
        let devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| VulkanKernelError::Initialization(format!("Enum devices: {e}")))?;

        if devices.is_empty() {
            return Err(VulkanKernelError::NoDevice);
        }

        let mut candidates = Vec::new();

        for device in devices {
            let props = unsafe { instance.get_physical_device_properties(device) };
            let caps = DeviceCaps::from_physical_device(instance, device)?;

            // Check compute support
            let queue_props = unsafe {
                instance.get_physical_device_queue_family_properties(device)
            };

            let has_compute = queue_props.iter().any(|q| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            });

            if !has_compute {
                continue;
            }

            // Apply selector criteria
            let score = selector.score(&caps, &props);
            candidates.push((device, caps, score));
        }

        // Sort by score descending
        candidates.sort_by(|a, b| b.2.cmp(&a.2));

        candidates.into_iter()
            .next()
            .map(|(d, c, _)| (d, c))
            .ok_or(VulkanKernelError::NoDevice)
    }

    fn find_compute_queue_family(
        instance: &ash::Instance,
        device: vk::PhysicalDevice,
    ) -> Option<u32> {
        let queue_props = unsafe {
            instance.get_physical_device_queue_family_properties(device)
        };

        // Prefer dedicated compute queue (no graphics)
        for (i, props) in queue_props.iter().enumerate() {
            if props.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !props.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            {
                return Some(i as u32);
            }
        }

        // Fall back to any compute queue
        for (i, props) in queue_props.iter().enumerate() {
            if props.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                return Some(i as u32);
            }
        }

        None
    }

    fn create_logical_device(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_family: u32,
        caps: &DeviceCaps,
    ) -> Result<ash::Device> {
        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo {
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: queue_priorities.as_ptr(),
            ..Default::default()
        };

        // Enable features based on caps
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();

        if caps.subgroup_ops {
            features12.shader_subgroup_extended_types = vk::TRUE;
        }
        if caps.timeline_semaphores {
            features12.timeline_semaphore = vk::TRUE;
        }
        if caps.buffer_device_address {
            features12.buffer_device_address = vk::TRUE;
        }

        let mut device_features = vk::PhysicalDeviceFeatures2 {
            features: vk::PhysicalDeviceFeatures {
                shader_int64: caps.int64_support as u32,
                shader_int16: caps.fp16_support as u32,
                ..Default::default()
            },
            ..Default::default()
        };

        device_features.p_next = &mut features12 as *mut _ as *mut _;
        features12.p_next = &mut features13 as *mut _ as *mut _;

        let extensions: Vec<*const i8> = if caps.buffer_device_address {
            vec![vk::KHR_BUFFER_DEVICE_ADDRESS_NAME.as_ptr()]
        } else {
            vec![]
        };

        let create_info = vk::DeviceCreateInfo {
            p_next: &device_features as *const _ as *const _,
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_info,
            enabled_extension_count: extensions.len() as u32,
            pp_enabled_extension_names: extensions.as_ptr(),
            ..Default::default()
        };

        unsafe {
            instance.create_device(physical_device, &create_info, None)
                .map_err(|e| VulkanKernelError::Initialization(format!("Device: {e}")).into())
        }
    }

    fn create_allocator(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        _pool_size: u64,
    ) -> Result<Arc<Mutex<Allocator>>> {
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: true,
            allocation_sizes: AllocationSizes::default(),
        }).map_err(|e| VulkanKernelError::MemoryAllocation(format!("Allocator: {e}")))?;

        Ok(Arc::new(Mutex::new(allocator)))
    }

    fn create_descriptor_pool(device: &ash::Device) -> Result<vk::DescriptorPool> {
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1024,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 256,
            },
        ];

        let create_info = vk::DescriptorPoolCreateInfo {
            max_sets: 256,
            pool_size_count: pool_sizes.len() as u32,
            p_pool_sizes: pool_sizes.as_ptr(),
            ..Default::default()
        };

        unsafe {
            device.create_descriptor_pool(&create_info, None)
                .map_err(|e| VulkanKernelError::Initialization(format!("Descriptor pool: {e}")).into())
        }
    }

    /// Get raw Vulkan device handle
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Get pipeline cache
    pub fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    /// Get descriptor pool
    pub fn descriptor_pool(&self) -> vk::DescriptorPool {
        self.descriptor_pool
    }

    /// Get allocator
    pub fn allocator(&self) -> &Arc<Mutex<Allocator>> {
        &self.allocator
    }

    /// Get compute queue handle
    pub fn compute_queue(&self) -> vk::Queue {
        unsafe { self.device.get_device_queue(self.compute_queue_family, 0) }
    }

    /// Compile GLSL to SPIR-V at runtime (if shaderc enabled)
    #[cfg(feature = "shaderc")]
    pub fn compile_glsl(&self, source: &str, stage: shaderc::ShaderKind, entry: &str) -> Result<Vec<u32>> {
        let compiler = self.compiler.lock().unwrap();
        let options = shaderc::CompileOptions::new()
            .ok_or_else(|| VulkanKernelError::Shader("Options creation failed".into()))?;

        let binary = compiler.compile_into_spirv(source, stage, "shader.glsl", entry, Some(&options))
            .map_err(|e| VulkanKernelError::Shader(format!("Compilation: {e}")))?;

        Ok(binary.as_binary().to_vec())
    }
}

impl Runtime for AshRuntime {
    fn device_caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn create_buffer(&self, size: u64, usage: BufferUsage) -> Result<Arc<dyn Buffer>> {
        let buffer = AshBuffer::new(
            &self.device,
            self.allocator.clone(),
            size,
            usage,
            MemoryType::DeviceLocal,
        )?;
        Ok(Arc::new(buffer))
    }

    fn create_command_pool(&self) -> Result<CommandPool> {
        CommandPool::new(&self.device, self.compute_queue_family)
    }

    fn allocate_command_buffer(&self, pool: &CommandPool) -> Result<CommandBuffer> {
        pool.allocate()
    }

    fn submit(
        &self,
        cmd_buffer: &CommandBuffer,
        wait_semaphores: &[&dyn Semaphore],
        signal_semaphores: &[&dyn Semaphore],
        fence: Option<&dyn Fence>,
    ) -> Result<()> {
        let wait_stages = vec![vk::PipelineStageFlags::COMPUTE_SHADER; wait_semaphores.len()];

        // Convert wait semaphores to raw handles (binary or timeline only, not fences)
        let wait_sems: Vec<vk::Semaphore> = wait_semaphores
            .iter()
            .filter_map(|s| {
                s.as_any()
                    .downcast_ref::<AshSemaphore>()
                    .map(|sem| sem.raw())
                    .or_else(|| {
                        s.as_any()
                            .downcast_ref::<AshTimelineSemaphore>()
                            .map(|sem| sem.raw())
                    })
            })
            .collect();

        // Convert signal semaphores to raw handles
        let signal_sems: Vec<vk::Semaphore> = signal_semaphores
            .iter()
            .filter_map(|s| {
                s.as_any()
                    .downcast_ref::<AshSemaphore>()
                    .map(|sem| sem.raw())
                    .or_else(|| {
                        s.as_any()
                            .downcast_ref::<AshTimelineSemaphore>()
                            .map(|sem| sem.raw())
                    })
            })
            .collect();

        let ash_fence = fence.map(|f| {
            f.as_any()
                .downcast_ref::<AshFence>()
                .map(|af| af.raw())
        }).flatten();

        let submit_info = vk::SubmitInfo {
            wait_semaphore_count: wait_sems.len() as u32,
            p_wait_semaphores: if wait_sems.is_empty() { std::ptr::null() } else { wait_sems.as_ptr() },
            p_wait_dst_stage_mask: wait_stages.as_ptr(),
            command_buffer_count: 1,
            p_command_buffers: &cmd_buffer.raw(),
            signal_semaphore_count: signal_sems.len() as u32,
            p_signal_semaphores: if signal_sems.is_empty() { std::ptr::null() } else { signal_sems.as_ptr() },
            ..Default::default()
        };

        unsafe {
            self.device.queue_submit(self.compute_queue(), &[submit_info], ash_fence.unwrap_or_default())
                .map_err(|e| VulkanKernelError::Execution(format!("Submit: {e}")).into())
        }
    }

    fn queue_wait_idle(&self) -> Result<()> {
        unsafe {
            self.device.queue_wait_idle(self.compute_queue())
                .map_err(|e| VulkanKernelError::Execution(format!("Wait idle: {e}")).into())
        }
    }

    fn create_fence(&self, signaled: bool) -> Result<Box<dyn Fence>> {
        let create_info = vk::FenceCreateInfo {
            flags: if signaled { vk::FenceCreateFlags::SIGNALED } else { vk::FenceCreateFlags::empty() },
            ..Default::default()
        };

        let fence = unsafe {
            self.device.create_fence(&create_info, None)
                .map_err(|e| VulkanKernelError::Execution(format!("Fence: {e}")))?
        };

        Ok(Box::new(AshFence::new(fence, self.device.clone())))
    }

    fn create_semaphore(&self) -> Result<Box<dyn Semaphore>> {
        let create_info = vk::SemaphoreCreateInfo::default();
        let semaphore = unsafe {
            self.device.create_semaphore(&create_info, None)
                .map_err(|e| VulkanKernelError::Execution(format!("Semaphore: {e}")))?
        };

        Ok(Box::new(super::sync::AshSemaphore::new(semaphore, self.device.clone())))
    }

    fn create_timeline_semaphore(&self, initial: u64) -> Result<Option<Box<dyn TimelineSemaphore>>> {
        if !self.caps.timeline_semaphores {
            return Ok(None);
        }

        let mut timeline_info = vk::SemaphoreTypeCreateInfo {
            semaphore_type: vk::SemaphoreType::TIMELINE,
            initial_value: initial,
            ..Default::default()
        };

        let create_info = vk::SemaphoreCreateInfo {
            p_next: &mut timeline_info as *mut _ as *mut _,
            ..Default::default()
        };

        let semaphore = unsafe {
            self.device.create_semaphore(&create_info, None)
                .map_err(|e| VulkanKernelError::Execution(format!("Timeline semaphore: {e}")))?
        };

        Ok(Some(Box::new(super::sync::AshTimelineSemaphore::new(semaphore, self.device.clone()))))
    }

    fn compute_queue_family(&self) -> u32 {
        self.compute_queue_family
    }

    fn max_workgroup_size(&self) -> [u32; 3] {
        self.caps.max_compute_work_group_size
    }

    fn max_shared_memory(&self) -> u32 {
        self.caps.max_compute_shared_memory
    }

    fn allocate_descriptor_set(&self, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet> {
        let alloc_info = vk::DescriptorSetAllocateInfo {
            descriptor_pool: self.descriptor_pool,
            descriptor_set_count: 1,
            p_set_layouts: &layout,
            ..Default::default()
        };

        unsafe {
            self.device.allocate_descriptor_sets(&alloc_info)
                .map_err(|e| VulkanKernelError::Execution(format!("Descriptor set allocation: {e}")).into())
                .map(|sets| sets[0])
        }
    }
}

impl Drop for AshRuntime {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            // Allocator dropped automatically
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
