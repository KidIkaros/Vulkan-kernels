//! Compute pipeline management

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::{
    runtime::Runtime,
    shader::{kernel::KernelRegistry, DescriptorBinding, ShaderModule},
    Result, VulkanKernelError,
};

/// Pipeline cache for reusing compiled pipelines
pub struct PipelineCache {
    device: ash::Device,
    vk_cache: vk::PipelineCache,
    pipelines: Mutex<HashMap<String, ComputePipeline>>,
}

impl PipelineCache {
    /// Create new pipeline cache
    pub fn new(runtime: &dyn Runtime) -> Result<Self> {
        let device = get_device(runtime)?;

        let cache_info = vk::PipelineCacheCreateInfo::default();
        let vk_cache = unsafe {
            device.create_pipeline_cache(&cache_info, None)
                .map_err(|e| VulkanKernelError::Shader(format!("Pipeline cache: {}", e)))?
        };

        Ok(Self {
            device,
            vk_cache,
            pipelines: Mutex::new(HashMap::new()),
        })
    }

    /// Get or create compute pipeline
    pub fn get_or_create(
        &self,
        kernel_name: &str,
        runtime: &dyn Runtime,
        registry: &KernelRegistry,
    ) -> Result<Arc<ComputePipeline>> {
        // Check cache
        {
            let pipelines = self.pipelines.lock().unwrap();
            if let Some(pipeline) = pipelines.get(kernel_name) {
                return Ok(Arc::new(pipeline.clone()));
            }
        }

        // Get kernel descriptor
        let desc = registry.get(kernel_name)
            .ok_or_else(|| VulkanKernelError::Shader(format!("Unknown kernel: {}", kernel_name)))?;

        // Create shader module
        let shader = ShaderModule::from_spirv(&self.device, desc.spirv.clone(), &desc.entry_point)?;

        // Create descriptor set layout
        let descriptor_layout = self.create_descriptor_layout(&desc.descriptor_bindings)?;

        // Create pipeline layout
        let pipeline_layout = self.create_pipeline_layout(
            descriptor_layout,
            desc.push_constant_size,
        )?;

        // Create compute pipeline
        let pipeline = self.create_compute_pipeline(&shader, pipeline_layout)?;

        let compute_pipeline = ComputePipeline {
            pipeline,
            layout: pipeline_layout,
            descriptor_layout,
            workgroup_size: desc.workgroup_size,
        };

        // Cache it
        let mut pipelines = self.pipelines.lock().unwrap();
        pipelines.insert(kernel_name.to_string(), compute_pipeline.clone());

        Ok(Arc::new(compute_pipeline))
    }

    fn create_descriptor_layout(
        &self,
        bindings: &[DescriptorBinding],
    ) -> Result<vk::DescriptorSetLayout> {
        if bindings.is_empty() {
            // Create empty layout
            let create_info = vk::DescriptorSetLayoutCreateInfo::default();
            return unsafe {
                self.device.create_descriptor_set_layout(&create_info, None)
                    .map_err(|e| VulkanKernelError::Shader(format!("Descriptor layout: {}", e)).into())
            };
        }

        let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|b| b.to_vk())
            .collect();

        let create_info = vk::DescriptorSetLayoutCreateInfo {
            binding_count: vk_bindings.len() as u32,
            p_bindings: vk_bindings.as_ptr(),
            ..Default::default()
        };

        unsafe {
            self.device.create_descriptor_set_layout(&create_info, None)
                .map_err(|e| VulkanKernelError::Shader(format!("Descriptor layout: {}", e)).into())
        }
    }

    fn create_pipeline_layout(
        &self,
        descriptor_layout: vk::DescriptorSetLayout,
        push_constant_size: u32,
    ) -> Result<vk::PipelineLayout> {
        let mut push_constant_range = None;
        let ranges = if push_constant_size > 0 {
            push_constant_range = Some(vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: push_constant_size,
            });
            std::slice::from_ref(push_constant_range.as_ref().unwrap())
        } else {
            &[]
        };

        let create_info = vk::PipelineLayoutCreateInfo {
            set_layout_count: 1,
            p_set_layouts: &descriptor_layout,
            push_constant_range_count: ranges.len() as u32,
            p_push_constant_ranges: ranges.as_ptr(),
            ..Default::default()
        };

        unsafe {
            self.device.create_pipeline_layout(&create_info, None)
                .map_err(|e| VulkanKernelError::Shader(format!("Pipeline layout: {}", e)).into())
        }
    }

    fn create_compute_pipeline(
        &self,
        shader: &ShaderModule,
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline> {
        let stage_info = vk::PipelineShaderStageCreateInfo {
            stage: vk::ShaderStageFlags::COMPUTE,
            module: shader.raw(),
            p_name: b"main\0".as_ptr() as *const _,
            ..Default::default()
        };

        let create_info = vk::ComputePipelineCreateInfo {
            stage: stage_info,
            layout,
            ..Default::default()
        };

        unsafe {
            let pipelines = self.device.create_compute_pipelines(
                self.vk_cache,
                &[create_info],
                None,
            ).map_err(|(_, e)| VulkanKernelError::Shader(format!("Pipeline: {}", e)))?;

            Ok(pipelines[0])
        }
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        unsafe {
            let pipelines = self.pipelines.lock().unwrap();
            for (_, pipeline) in pipelines.iter() {
                self.device.destroy_pipeline(pipeline.pipeline, None);
                self.device.destroy_pipeline_layout(pipeline.layout, None);
                self.device.destroy_descriptor_set_layout(pipeline.descriptor_layout, None);
            }
            self.device.destroy_pipeline_cache(self.vk_cache, None);
        }
    }
}

/// Compute pipeline wrapper
#[derive(Debug, Clone)]
pub struct ComputePipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor_layout: vk::DescriptorSetLayout,
    workgroup_size: [u32; 3],
}

impl ComputePipeline {
    /// Get raw pipeline handle
    pub fn raw(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// Get pipeline layout
    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    /// Get descriptor layout
    pub fn descriptor_layout(&self) -> vk::DescriptorSetLayout {
        self.descriptor_layout
    }

    /// Get workgroup size
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }
}

/// Pipeline layout wrapper
#[derive(Debug, Clone)]
pub struct PipelineLayout {
    layout: vk::PipelineLayout,
}

// Helper to get device from runtime
fn get_device(runtime: &dyn Runtime) -> Result<ash::Device> {
    // This is a workaround - ideally the runtime would expose this directly
    // For now, we assume the runtime is AshRuntime
    Err(VulkanKernelError::Initialization(
        "Device access not implemented".into()
    ))
}
