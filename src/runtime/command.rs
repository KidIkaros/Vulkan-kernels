//! Command buffer and pool management

use std::any::Any;

use ash::vk;

use crate::{
    runtime::{Buffer, BufferUsage},
    Result, VulkanKernelError,
};

/// Command pool for allocating command buffers
pub struct CommandPool {
    device: ash::Device,
    pool: vk::CommandPool,
    queue_family: u32,
}

impl CommandPool {
    /// Create new command pool
    pub fn new(device: &ash::Device, queue_family: u32) -> Result<Self> {
        let create_info = vk::CommandPoolCreateInfo {
            flags: vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            queue_family_index: queue_family,
            ..Default::default()
        };

        let pool = unsafe {
            device.create_command_pool(&create_info, None)
                .map_err(|e| VulkanKernelError::Execution(format!("Pool: {e}")))?
        };

        Ok(Self {
            device: device.clone(),
            pool,
            queue_family,
        })
    }

    /// Allocate command buffer from pool
    pub fn allocate(&self) -> Result<CommandBuffer> {
        let alloc_info = vk::CommandBufferAllocateInfo {
            command_pool: self.pool,
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };

        let cmd_buffer = unsafe {
            self.device.allocate_command_buffers(&alloc_info)
                .map_err(|e| VulkanKernelError::Execution(format!("Alloc: {e}")))?
        };

        Ok(CommandBuffer::new_ash(
            self.device.clone(),
            cmd_buffer[0],
            self.pool,
        ))
    }

    /// Get raw pool handle
    pub fn raw(&self) -> vk::CommandPool {
        self.pool
    }

    /// Get queue family
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
        }
    }
}

/// Command buffer wrapper
pub struct CommandBuffer {
    inner: CommandBufferInner,
}

enum CommandBufferInner {
    Ash {
        device: ash::Device,
        cmd_buffer: vk::CommandBuffer,
        pool: vk::CommandPool,
        recording: bool,
    },
}

impl CommandBuffer {
    /// Create new Ash command buffer
    pub fn new_ash(device: ash::Device, cmd_buffer: vk::CommandBuffer, pool: vk::CommandPool) -> Self {
        Self {
            inner: CommandBufferInner::Ash {
                device,
                cmd_buffer,
                pool,
                recording: false,
            },
        }
    }

    /// Begin recording
    pub fn begin(&mut self) -> Result<()> {
        match &mut self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, recording, .. } => {
                let begin_info = vk::CommandBufferBeginInfo {
                    flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
                    ..Default::default()
                };

                unsafe {
                    device.begin_command_buffer(*cmd_buffer, &begin_info)
                        .map_err(|e| VulkanKernelError::Execution(format!("Begin: {e}")))?;
                }

                *recording = true;
                Ok(())
            }
        }
    }

    /// End recording
    pub fn end(&mut self) -> Result<()> {
        match &mut self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, recording, .. } => {
                unsafe {
                    device.end_command_buffer(*cmd_buffer)
                        .map_err(|e| VulkanKernelError::Execution(format!("End: {e}")))?;
                }

                *recording = false;
                Ok(())
            }
        }
    }

    /// Bind compute pipeline
    pub fn bind_compute_pipeline(&mut self, pipeline: vk::Pipeline) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_bind_pipeline(*cmd_buffer, vk::PipelineBindPoint::COMPUTE, pipeline);
                }
                Ok(())
            }
        }
    }

    /// Bind descriptor sets
    pub fn bind_descriptor_sets(
        &mut self,
        layout: vk::PipelineLayout,
        first_set: u32,
        descriptor_sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_bind_descriptor_sets(
                        *cmd_buffer,
                        vk::PipelineBindPoint::COMPUTE,
                        layout,
                        first_set,
                        descriptor_sets,
                        dynamic_offsets,
                    );
                }
                Ok(())
            }
        }
    }

    /// Dispatch compute shader
    pub fn dispatch(&mut self, groups_x: u32, groups_y: u32, groups_z: u32) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_dispatch(*cmd_buffer, groups_x, groups_y, groups_z);
                }
                Ok(())
            }
        }
    }

    /// Dispatch with indirect buffer
    pub fn dispatch_indirect(&mut self, buffer: vk::Buffer, offset: u64) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_dispatch_indirect(*cmd_buffer, buffer, offset);
                }
                Ok(())
            }
        }
    }

    /// Insert memory barrier
    pub fn memory_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                let barrier = vk::MemoryBarrier {
                    src_access_mask: src_access,
                    dst_access_mask: dst_access,
                    ..Default::default()
                };

                unsafe {
                    device.cmd_pipeline_barrier(
                        *cmd_buffer,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                Ok(())
            }
        }
    }

    /// Bind buffer to descriptor set
    pub fn bind_buffer_descriptor(
        &mut self,
        descriptor_set: &vk::DescriptorSet,
        binding: u32,
        buffer: &dyn Buffer,
        usage: BufferUsage,
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, .. } => {
                let descriptor_type = if usage.uniform {
                    vk::DescriptorType::UNIFORM_BUFFER
                } else {
                    vk::DescriptorType::STORAGE_BUFFER
                };

                let buffer_info = vk::DescriptorBufferInfo {
                    buffer: buffer.as_any().downcast_ref::<super::buffer::AshBuffer>()
                        .map(|b| b.raw())
                        .unwrap_or(vk::Buffer::null()),
                    offset: 0,
                    range: buffer.size(),
                };

                let write = vk::WriteDescriptorSet {
                    dst_set: *descriptor_set,
                    dst_binding: binding,
                    descriptor_count: 1,
                    descriptor_type,
                    p_buffer_info: &buffer_info,
                    ..Default::default()
                };

                unsafe {
                    device.update_descriptor_sets(&[write], &[]);
                }
                Ok(())
            }
        }
    }

    /// Bind descriptor set to pipeline
    pub fn bind_descriptor_set(
        &mut self,
        pipeline: vk::Pipeline,
        descriptor_set: &vk::DescriptorSet,
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_bind_descriptor_sets(
                        *cmd_buffer,
                        vk::PipelineBindPoint::COMPUTE,
                        vk::PipelineLayout::null(), // Layout is bound with pipeline
                        0,
                        &[*descriptor_set],
                        &[],
                    );
                }
                Ok(())
            }
        }
    }

    /// Buffer memory barrier
    pub fn buffer_barrier(
        &mut self,
        buffer: vk::Buffer,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
        size: u64,
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                let barrier = vk::BufferMemoryBarrier {
                    buffer,
                    src_access_mask: src_access,
                    dst_access_mask: dst_access,
                    src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                    size,
                    ..Default::default()
                };

                unsafe {
                    device.cmd_pipeline_barrier(
                        *cmd_buffer,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[barrier],
                        &[],
                    );
                }
                Ok(())
            }
        }
    }

    /// Copy buffer to buffer
    pub fn copy_buffer(
        &mut self,
        src: vk::Buffer,
        dst: vk::Buffer,
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_copy_buffer(*cmd_buffer, src, dst, regions);
                }
                Ok(())
            }
        }
    }

    /// Fill buffer
    pub fn fill_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
        data: u32,
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_fill_buffer(*cmd_buffer, buffer, offset, size, data);
                }
                Ok(())
            }
        }
    }

    /// Push constants
    pub fn push_constants(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) -> Result<()> {
        match &self.inner {
            CommandBufferInner::Ash { device, cmd_buffer, .. } => {
                unsafe {
                    device.cmd_push_constants(*cmd_buffer, layout, stages, offset, data);
                }
                Ok(())
            }
        }
    }

    /// Get raw command buffer handle
    pub fn raw(&self) -> vk::CommandBuffer {
        match &self.inner {
            CommandBufferInner::Ash { cmd_buffer, .. } => *cmd_buffer,
        }
    }

    /// Get pool handle
    pub fn pool(&self) -> vk::CommandPool {
        match &self.inner {
            CommandBufferInner::Ash { pool, .. } => *pool,
        }
    }

    /// Convert to Any for downcasting
    pub fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        // Command buffer freed when pool is destroyed
    }
}
