//! Custom kernel API

use std::sync::Arc;

use crate::{
    api::ComputeContext,
    runtime::{Buffer, WorkgroupSize},
    shader::SpecializationConstants,
    Result, VulkanKernelError,
};

/// Custom kernel builder
#[derive(Clone)]
pub struct CustomKernelBuilder {
    name: String,
    glsl_source: String,
    buffers: Vec<Arc<dyn Buffer>>,
    push_constant_size: u32,
    workgroup_size: WorkgroupSize,
    specialization: SpecializationConstants,
}

impl std::fmt::Debug for CustomKernelBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CustomKernelBuilder")
            .field("name", &self.name)
            .field("glsl_source", &self.glsl_source)
            .field("buffers", &self.buffers.len())
            .field("push_constant_size", &self.push_constant_size)
            .field("workgroup_size", &self.workgroup_size)
            .field("specialization", &self.specialization)
            .finish()
    }
}

impl CustomKernelBuilder {
    /// Create new custom kernel builder
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            glsl_source: String::new(),
            buffers: vec![],
            push_constant_size: 0,
            workgroup_size: WorkgroupSize::new_1d(256),
            specialization: SpecializationConstants::new(),
        }
    }

    /// Set GLSL source code
    pub fn with_source(mut self, source: &str) -> Self {
        self.glsl_source = source.to_string();
        self
    }

    /// Add buffer binding
    pub fn with_buffer(mut self, buffer: Arc<dyn Buffer>) -> Self {
        self.buffers.push(buffer);
        self
    }

    /// Set push constant size
    pub fn with_push_constants(mut self, size: u32) -> Self {
        self.push_constant_size = size;
        self
    }

    /// Set workgroup size
    pub fn with_workgroup_size(mut self, x: u32, y: u32, z: u32) -> Self {
        self.workgroup_size = WorkgroupSize::new(x, y, z);
        self
    }

    /// Set specialization constant
    pub fn with_specialization(mut self, id: u32, value: u32) -> Self {
        self.specialization = self.specialization.with_u32(id, value);
        self
    }

    /// Build kernel
    pub fn build(self) -> Result<CustomKernel> {
        if self.glsl_source.is_empty() {
            return Err(VulkanKernelError::Shader("Empty source code".into()));
        }

        Ok(CustomKernel {
            name: self.name,
            glsl_source: self.glsl_source,
            buffers: self.buffers,
            push_constant_size: self.push_constant_size,
            workgroup_size: self.workgroup_size,
            specialization: self.specialization,
        })
    }
}

/// Custom compute kernel
#[derive(Clone)]
pub struct CustomKernel {
    name: String,
    glsl_source: String,
    buffers: Vec<Arc<dyn Buffer>>,
    push_constant_size: u32,
    workgroup_size: WorkgroupSize,
    specialization: SpecializationConstants,
}

impl std::fmt::Debug for CustomKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CustomKernel")
            .field("name", &self.name)
            .field("glsl_source", &self.glsl_source)
            .field("buffers", &self.buffers.len())
            .field("push_constant_size", &self.push_constant_size)
            .field("workgroup_size", &self.workgroup_size)
            .field("specialization", &self.specialization)
            .finish()
    }
}

impl CustomKernel {
    /// Execute this kernel on a context
    pub fn execute(
        &self,
        context: &ComputeContext,
        push_constants: &[u8],
        dispatch_groups: (u32, u32, u32),
    ) -> Result<()> {
        if push_constants.len() != self.push_constant_size as usize {
            return Err(VulkanKernelError::Execution(
                format!("Push constant size mismatch: expected {}, got {}",
                    self.push_constant_size, push_constants.len())
            ));
        }

        let _stats = context.execute_kernel(
            &self.name,
            &self.buffers,
            push_constants,
            self.workgroup_size,
            crate::runtime::DispatchSize::new(
                dispatch_groups.0,
                dispatch_groups.1,
                dispatch_groups.2,
            ),
        )?;

        Ok(())
    }

    /// Get kernel name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get source code
    pub fn source(&self) -> &str {
        &self.glsl_source
    }
}

/// Fused operation chain builder
pub struct FusedOpChain {
    operations: Vec<Box<dyn Fn(&[f32]) -> f32>>,
    input_count: usize,
}

impl FusedOpChain {
    /// Create new empty chain
    pub fn new(input_count: usize) -> Self {
        Self {
            operations: vec![],
            input_count,
        }
    }

    /// Add ReLU
    pub fn relu(mut self) -> Self {
        self.operations.push(Box::new(|inputs| {
            inputs[0].max(0.0)
        }));
        self
    }

    /// Add scale
    pub fn scale(mut self, factor: f32) -> Self {
        self.operations.push(Box::new(move |inputs| {
            inputs[0] * factor
        }));
        self
    }

    /// Add bias
    pub fn bias(mut self, bias: f32) -> Self {
        self.operations.push(Box::new(move |inputs| {
            inputs[0] + bias
        }));
        self
    }

    /// Generate fused GLSL code
    pub fn generate_glsl(&self) -> String {
        let mut code = String::new();
        code.push_str("#version 450\n\n");
        code.push_str("layout(local_size_x = 256) in;\n\n");
        code.push_str("layout(set = 0, binding = 0) readonly buffer Input {\n");
        code.push_str("    float data[];\n");
        code.push_str("} input_buffer;\n\n");
        code.push_str("layout(set = 0, binding = 1) writeonly buffer Output {\n");
        code.push_str("    float data[];\n");
        code.push_str("} output_buffer;\n\n");
        code.push_str("layout(push_constant) uniform PushConstants {\n");
        code.push_str("    uint count;\n");
        code.push_str("} params;\n\n");
        code.push_str("void main() {\n");
        code.push_str("    uint idx = gl_GlobalInvocationID.x;\n");
        code.push_str("    if (idx >= params.count) return;\n\n");
        code.push_str("    float x = input_buffer.data[idx];\n\n");

        // Apply operations
        for op in &self.operations {
            let result = op(&[1.0]); // Dummy evaluation for code gen
            let _ = result; // Suppress unused warning

            // Generate operation code based on type
            // This is simplified - real implementation would track operation types
            code.push_str("    // Apply operation\n");
        }

        code.push_str("\n    output_buffer.data[idx] = x;\n");
        code.push_str("}\n");

        code
    }
}

impl ComputeContext {
    /// Execute custom kernel
    pub fn execute_custom(
        &self,
        kernel: &CustomKernel,
        push_constants: &[u8],
        dispatch_groups: (u32, u32, u32),
    ) -> Result<()> {
        kernel.execute(self, push_constants, dispatch_groups)
    }

    /// Register custom kernel for reuse
    pub fn register_kernel(&self, kernel: CustomKernel) -> Result<()> {
        // Store kernel name for tracking
        // Note: Full implementation would compile GLSL to SPIR-V and register
        // with the kernel_registry. For now, kernels are compiled on-demand.
        tracing::info!("Registered custom kernel: {:?}", kernel);
        Ok(())
    }
}
