//! Compute context and kernel options

use std::cell::RefCell;
use std::sync::Arc;

use crate::{
    device::DeviceCaps,
    fusion::{FusionGraph, FusionOptimizer},
    runtime::{Buffer, BufferUsage, DispatchSize, Runtime, WorkgroupSize},
    shader::{kernel::KernelRegistry, PipelineCache, SpecializationConstants},
    Result,
};

/// Compute context for executing kernels
///
/// This is the main entry point for GPU compute operations.
pub struct ComputeContext {
    runtime: Arc<dyn Runtime>,
    kernel_registry: KernelRegistry,
    pipeline_cache: PipelineCache,
    fusion_enabled: bool,
    fusion_graph: RefCell<Option<FusionGraph>>,
    fusion_optimizer: FusionOptimizer,
}

impl ComputeContext {
    /// Create new compute context
    pub fn new(runtime: Arc<dyn Runtime>, enable_fusion: bool) -> Result<Arc<Self>> {
        let kernel_registry = KernelRegistry::new(&*runtime)?;
        let pipeline_cache = PipelineCache::new(&*runtime)?;
        let fusion_optimizer = FusionOptimizer::new(runtime.device_caps());

        Ok(Arc::new(Self {
            runtime,
            kernel_registry,
            pipeline_cache,
            fusion_enabled: enable_fusion,
            fusion_graph: RefCell::new(if enable_fusion { Some(FusionGraph::new()) } else { None }),
            fusion_optimizer,
        }))
    }

    /// Get runtime reference
    pub fn runtime(&self) -> &dyn Runtime {
        &*self.runtime
    }

    /// Check if fusion is enabled
    pub fn fusion_enabled(&self) -> bool {
        self.fusion_enabled
    }

    /// Execute a kernel immediately
    pub fn execute_kernel(
        &self,
        kernel_name: &str,
        buffers: &[Arc<dyn Buffer>],
        push_constants: &[u8],
        workgroup_size: WorkgroupSize,
        dispatch: DispatchSize,
    ) -> Result<()> {
        // Get or create pipeline for this kernel
        let pipeline = self.pipeline_cache.get_or_create(
            kernel_name,
            &*self.runtime,
            &self.kernel_registry,
        )?;

        // Create command pool and buffer for this execution
        let mut cmd_pool = self.runtime.create_command_pool()?;
        let mut cmd_buffer = self.runtime.allocate_command_buffer(&cmd_pool)?;

        // Begin recording
        cmd_buffer.begin()?;

        // Bind compute pipeline
        cmd_buffer.bind_compute_pipeline(pipeline.raw())?;

        // Allocate and bind descriptor sets for buffers
        let descriptor_layout = pipeline.descriptor_layout();
        let descriptor_set = self.runtime.allocate_descriptor_set(descriptor_layout)?;
        
        // Bind buffers to descriptor set
        for (i, buffer) in buffers.iter().enumerate() {
            let binding = i as u32;
            let usage = BufferUsage::storage();
            cmd_buffer.bind_buffer_descriptor(&descriptor_set, binding, buffer.as_ref(), usage)?;
        }
        
        cmd_buffer.bind_descriptor_set(pipeline.raw(), &descriptor_set)?;

        // Push constants if provided
        if !push_constants.is_empty() {
            cmd_buffer.push_constants(
                pipeline.layout(),
                ash::vk::ShaderStageFlags::COMPUTE,
                0,
                push_constants,
            )?;
        }

        // Dispatch compute shader
        cmd_buffer.dispatch(dispatch.x, dispatch.y, dispatch.z)?;

        // End recording
        cmd_buffer.end()?;

        // Submit to queue (synchronous for now)
        let fence = self.runtime.create_fence(false)?;
        self.runtime.submit(
            &cmd_buffer,
            &[],  // wait semaphores
            &[],  // signal semaphores
            Some(&*fence),
        )?;

        // Wait for completion
        fence.wait(u64::MAX)?;

        Ok(())
    }

    /// Create buffer
    pub fn create_buffer(&self, size: u64, usage: BufferUsage) -> Result<Arc<dyn Buffer>> {
        self.runtime.create_buffer(size, usage)
    }

    /// Free buffer explicitly
    ///
    /// Buffers are automatically freed when dropped, but this method
    /// allows explicit deallocation for deterministic memory management.
    /// Games and real-time applications may prefer explicit control.
    pub fn free_buffer(&self, buffer: Arc<dyn Buffer>) {
        // Drop the buffer reference - actual GPU memory is freed
        // when the Arc reference count reaches zero
        drop(buffer);
    }

    /// Synchronize - wait for all pending operations
    pub fn synchronize(&self) -> Result<()> {
        self.runtime.queue_wait_idle()
    }

    /// Get device capabilities
    pub fn device_caps(&self) -> &DeviceCaps {
        self.runtime.device_caps()
    }
}

/// Kernel configuration options
#[derive(Debug, Clone)]
pub struct KernelOptions {
    /// Workgroup size override
    pub workgroup_size: Option<WorkgroupSize>,
    /// Specialization constants
    pub specialization: SpecializationConstants,
    /// Use shared memory optimization
    pub use_shared_memory: bool,
    /// Number of pipeline stages (for fused kernels)
    pub num_stages: u32,
}

impl Default for KernelOptions {
    fn default() -> Self {
        Self {
            workgroup_size: None,
            specialization: SpecializationConstants::new(),
            use_shared_memory: true,
            num_stages: 1,
        }
    }
}

impl KernelOptions {
    /// Create with workgroup size
    pub fn with_workgroup_size(x: u32, y: u32, z: u32) -> Self {
        Self {
            workgroup_size: Some(WorkgroupSize::new(x, y, z)),
            specialization: SpecializationConstants::new(),
            use_shared_memory: true,
            num_stages: 1,
        }
    }

    /// Add specialization constant
    pub fn with_specialization(mut self, id: u32, value: u32) -> Self {
        self.specialization = self.specialization.with_u32(id, value);
        self
    }
}
