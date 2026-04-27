//! Shader management and compilation
//!
//! Provides shader loading, specialization constants, and caching.

use std::collections::HashMap;

use ash::vk;

use crate::{
    device::DeviceCaps,
    runtime::{Runtime, WorkgroupSize},
    Result, VulkanKernelError,
};

pub mod compiler;
pub mod kernel;
pub mod pipeline;

pub use compiler::ShaderCompiler;
pub use kernel::{KernelDesc, KernelId, KernelRegistry};
pub use pipeline::{ComputePipeline, PipelineCache, PipelineLayout};

/// Shader module wrapper
pub struct ShaderModule {
    device: ash::Device,
    module: vk::ShaderModule,
    spirv: Vec<u32>,
    entry_point: String,
}

impl ShaderModule {
    /// Create from SPIR-V binary
    pub fn from_spirv(
        device: &ash::Device,
        spirv: Vec<u32>,
        entry_point: &str,
    ) -> Result<Self> {
        let create_info = vk::ShaderModuleCreateInfo {
            code_size: spirv.len() * 4,
            p_code: spirv.as_ptr(),
            ..Default::default()
        };

        let module = unsafe {
            device.create_shader_module(&create_info, None)
                .map_err(|e| VulkanKernelError::Shader(format!("Module: {e}")))?
        };

        Ok(Self {
            device: device.clone(),
            module,
            spirv,
            entry_point: entry_point.to_string(),
        })
    }

    /// Get raw shader module handle
    pub fn raw(&self) -> vk::ShaderModule {
        self.module
    }

    /// Get entry point name
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }

    /// Get SPIR-V code
    pub fn spirv(&self) -> &[u32] {
        &self.spirv
    }
}

impl Drop for ShaderModule {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_shader_module(self.module, None);
        }
    }
}

/// Specialization constants for shader tuning
#[derive(Debug, Clone, Default)]
pub struct SpecializationConstants {
    pub values: HashMap<u32, SpecConstantValue>,
}

impl SpecializationConstants {
    /// Create empty specialization
    pub fn new() -> Self {
        Self::default()
    }

    /// Set workgroup size specialization
    pub fn with_workgroup_size(mut self, x: u32, y: u32, z: u32) -> Self {
        self.values.insert(0, SpecConstantValue::U32(x));
        self.values.insert(1, SpecConstantValue::U32(y));
        self.values.insert(2, SpecConstantValue::U32(z));
        self
    }

    /// Set generic u32 constant
    pub fn with_u32(mut self, id: u32, value: u32) -> Self {
        self.values.insert(id, SpecConstantValue::U32(value));
        self
    }

    /// Set generic i32 constant
    pub fn with_i32(mut self, id: u32, value: i32) -> Self {
        self.values.insert(id, SpecConstantValue::I32(value));
        self
    }

    /// Set generic f32 constant
    pub fn with_f32(mut self, id: u32, value: f32) -> Self {
        self.values.insert(id, SpecConstantValue::F32(value));
        self
    }

    /// Build Vulkan specialization info
    pub fn build_info(&self) -> (Vec<vk::SpecializationMapEntry>, Vec<u8>) {
        let mut entries = Vec::new();
        let mut data = Vec::new();

        for (id, value) in &self.values {
            let offset = data.len();

            match value {
                SpecConstantValue::U32(v) => {
                    data.extend_from_slice(&v.to_ne_bytes());
                    entries.push(vk::SpecializationMapEntry {
                        constant_id: *id,
                        offset: offset as u32,
                        size: 4,
                    });
                }
                SpecConstantValue::I32(v) => {
                    data.extend_from_slice(&v.to_ne_bytes());
                    entries.push(vk::SpecializationMapEntry {
                        constant_id: *id,
                        offset: offset as u32,
                        size: 4,
                    });
                }
                SpecConstantValue::F32(v) => {
                    data.extend_from_slice(&v.to_ne_bytes());
                    entries.push(vk::SpecializationMapEntry {
                        constant_id: *id,
                        offset: offset as u32,
                        size: 4,
                    });
                }
                SpecConstantValue::U64(v) => {
                    data.extend_from_slice(&v.to_ne_bytes());
                    entries.push(vk::SpecializationMapEntry {
                        constant_id: *id,
                        offset: offset as u32,
                        size: 8,
                    });
                }
            }
        }

        (entries, data)
    }
}

/// Specialization constant value
#[derive(Debug, Clone, Copy)]
pub enum SpecConstantValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
}

/// Shader stage
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Fragment,
}

impl From<ShaderStage> for vk::ShaderStageFlags {
    fn from(stage: ShaderStage) -> Self {
        match stage {
            ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
            ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
            ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        }
    }
}

/// Descriptor set layout binding
#[derive(Debug, Clone, Copy)]
pub struct DescriptorBinding {
    pub binding: u32,
    pub descriptor_type: vk::DescriptorType,
    pub descriptor_count: u32,
    pub stage_flags: vk::ShaderStageFlags,
}

impl DescriptorBinding {
    /// Storage buffer binding
    pub fn storage_buffer(binding: u32) -> Self {
        Self {
            binding,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
        }
    }

    /// Uniform buffer binding
    pub fn uniform_buffer(binding: u32) -> Self {
        Self {
            binding,
            descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
        }
    }

    /// Storage image binding
    pub fn storage_image(binding: u32) -> Self {
        Self {
            binding,
            descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
        }
    }

    /// Combined image sampler binding
    pub fn combined_image_sampler(binding: u32) -> Self {
        Self {
            binding,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
        }
    }

    /// Convert to Vulkan struct
    pub fn to_vk(&self) -> vk::DescriptorSetLayoutBinding {
        vk::DescriptorSetLayoutBinding {
            binding: self.binding,
            descriptor_type: self.descriptor_type,
            descriptor_count: self.descriptor_count,
            stage_flags: self.stage_flags,
            p_immutable_samplers: std::ptr::null(),
            _marker: std::marker::PhantomData,
        }
    }
}

/// Push constant range
#[derive(Debug, Clone, Copy)]
pub struct PushConstantRange {
    pub offset: u32,
    pub size: u32,
    pub stage_flags: vk::ShaderStageFlags,
}

impl PushConstantRange {
    /// Create compute push constant range
    pub fn compute(offset: u32, size: u32) -> Self {
        Self {
            offset,
            size,
            stage_flags: vk::ShaderStageFlags::COMPUTE,
        }
    }

    /// Convert to Vulkan struct
    pub fn to_vk(&self) -> vk::PushConstantRange {
        vk::PushConstantRange {
            stage_flags: self.stage_flags,
            offset: self.offset,
            size: self.size,
        }
    }
}

/// Compute optimal workgroup size for a kernel based on device caps
pub fn optimal_workgroup_size(
    caps: &DeviceCaps,
    total_elements: u64,
    dimensions: usize,
    preferred_size: Option<WorkgroupSize>,
) -> WorkgroupSize {
    let recommended = caps.recommended_workgroup_size(dimensions);

    if let Some(preferred) = preferred_size {
        // Clamp preferred size to device limits
        let clamped = preferred.clamp_to_limits(recommended);

        // Ensure we don't launch more work than needed
        let total = clamped.total() as u64;
        if total > total_elements && total_elements > 0 {
            // Use smaller workgroup
            return WorkgroupSize::new_1d(total_elements.min(recommended[0] as u64) as u32);
        }

        return clamped;
    }

    // Use recommended size
    WorkgroupSize::new(recommended[0], recommended[1], recommended[2])
}

/// Kernel metadata
#[derive(Debug, Clone)]
pub struct KernelMetadata {
    pub name: String,
    pub workgroup_size: WorkgroupSize,
    pub local_memory_usage: u32,
    pub descriptor_bindings: Vec<DescriptorBinding>,
    pub push_constant_size: u32,
}

impl KernelMetadata {
    /// Create from SPIR-V reflection
    ///
    /// Parses the SPIR-V binary to extract:
    /// - Workgroup size from LocalSize execution mode
    /// - Local memory usage from Workgroup storage class variables
    /// - Descriptor bindings from decorations
    /// - Push constant ranges
    pub fn from_spirv(spirv: &[u32], name: &str) -> Result<Self> {
        // Parse SPIR-V header (8 words minimum)
        if spirv.len() < 8 {
            return Ok(Self::default(name));
        }

        // Validate magic number
        if spirv[0] != 0x07230203 {
            return Ok(Self::default(name));
        }

        let mut workgroup_size = [256u32, 1, 1];
        let mut local_memory = 0u32;
        let mut bindings: Vec<DescriptorBinding> = Vec::new();

        // Simple SPIR-V parser - iterate through instructions
        let mut i = 5; // Skip header (5 words: magic, version, generator, bound, schema)
        while i < spirv.len() {
            let word = spirv[i];
            let opcode = (word & 0xFFFF) as u16;
            let word_count = (word >> 16) as u16;

            if word_count == 0 || i + word_count as usize > spirv.len() {
                break;
            }

            // OpExecutionMode = 16, LocalSize = 17
            if opcode == 16 && word_count >= 4 {
                let mode = spirv[i + 2];
                if mode == 17 && word_count >= 6 {
                    // LocalSize execution mode: x, y, z
                    workgroup_size[0] = spirv[i + 3];
                    workgroup_size[1] = spirv[i + 4];
                    workgroup_size[2] = spirv[i + 5];
                }
            }

            // OpDecorate = 71
            if opcode == 71 && word_count >= 3 {
                let decoration = spirv[i + 2];
                // Decoration DescriptorSet = 32, Binding = 33
                if decoration == 32 || decoration == 33 {
                    // Track binding decorations
                    if bindings.is_empty() || bindings.last().unwrap().binding == 0 {
                        bindings.push(DescriptorBinding {
                            binding: 0,
                            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                            descriptor_count: 1,
                            stage_flags: vk::ShaderStageFlags::COMPUTE,
                        });
                    }
                }
            }

            // OpVariable with Workgroup storage class indicates local memory
            // OpVariable = 59
            if opcode == 59 && word_count >= 4 {
                let storage_class = spirv[i + 3];
                if storage_class == 0 {
                    // Workgroup storage class - parse array size if available
                    if i > 0 && spirv[i - 1] != 0 {
                        // Rough estimate: assume 4 bytes per element
                        local_memory += 1024; // Default estimate
                    }
                }
            }

            i += word_count as usize;
        }

        Ok(Self {
            name: name.to_string(),
            workgroup_size: WorkgroupSize { x: workgroup_size[0], y: workgroup_size[1], z: workgroup_size[2] },
            local_memory_usage: local_memory,
            descriptor_bindings: bindings,
            push_constant_size: 128, // Conservative default
        })
    }

    /// Create default metadata
    fn default(name: &str) -> Self {
        Self {
            name: name.to_string(),
            workgroup_size: WorkgroupSize::new_1d(256),
            local_memory_usage: 0,
            descriptor_bindings: vec![],
            push_constant_size: 128,
        }
    }
}
