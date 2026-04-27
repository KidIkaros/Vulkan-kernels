//! Kernel fusion optimization
//!
//! Automatically combines compatible kernels to reduce memory traffic
//! and improve GPU utilization.

use std::sync::Arc;

use crate::{
    device::DeviceCaps,
    runtime::{Buffer, DispatchSize, WorkgroupSize},
};

pub mod graph;
pub mod optimizer;
pub mod codegen;

pub use graph::FusionGraph;
pub use optimizer::FusionOptimizer;

/// Fused operation trait
pub trait FusedOperation: Send + Sync {
    /// Get operation name
    fn name(&self) -> &str;

    /// Get input buffers
    fn inputs(&self) -> &[Arc<dyn Buffer>];

    /// Get output buffers
    fn outputs(&self) -> &[Arc<dyn Buffer>];

    /// Check if this operation can be fused with another
    fn can_fuse_with(&self, other: &dyn FusedOperation) -> bool;

    /// Get required workgroup size
    fn workgroup_size(&self, caps: &DeviceCaps) -> WorkgroupSize;

    /// Get dispatch size for given element count
    fn dispatch_size(&self, elements: u64, workgroup: WorkgroupSize) -> DispatchSize;
}

/// Fused kernel descriptor
#[derive(Clone)]
pub struct FusedKernel {
    pub name: String,
    pub shader_code: String,
    pub buffers: Vec<Arc<dyn Buffer>>,
    pub push_constants: Vec<u8>,
    pub workgroup_size: WorkgroupSize,
    pub dispatch: DispatchSize,
    pub shared_memory: u32,
}

impl std::fmt::Debug for FusedKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedKernel")
            .field("name", &self.name)
            .field("shader_code", &self.shader_code)
            .field("buffers", &self.buffers.len())
            .field("push_constants", &self.push_constants.len())
            .field("workgroup_size", &self.workgroup_size)
            .field("dispatch", &self.dispatch)
            .field("shared_memory", &self.shared_memory)
            .finish()
    }
}

/// Fused kernel sequence
#[derive(Clone)]
pub struct FusedKernelSequence {
    kernels: Vec<FusedKernel>,
    memory_reuse_opportunities: usize,
}

impl std::fmt::Debug for FusedKernelSequence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedKernelSequence")
            .field("kernels", &self.kernels.len())
            .field("memory_reuse_opportunities", &self.memory_reuse_opportunities)
            .finish()
    }
}

impl FusedKernelSequence {
    /// Create empty sequence
    pub fn new() -> Self {
        Self {
            kernels: vec![],
            memory_reuse_opportunities: 0,
        }
    }

    /// Add kernel to sequence
    pub fn push(&mut self, kernel: FusedKernel) {
        self.kernels.push(kernel);
    }

    /// Get kernels
    pub fn kernels(&self) -> &[FusedKernel] {
        &self.kernels
    }

    /// Total kernel count
    pub fn len(&self) -> usize {
        self.kernels.len()
    }

    /// Returns true if no kernels have been registered
    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    /// Set memory reuse opportunities
    pub fn set_memory_reuse(&mut self, opportunities: usize) {
        self.memory_reuse_opportunities = opportunities;
    }

    /// Get memory reuse opportunities
    pub fn memory_reuse(&self) -> usize {
        self.memory_reuse_opportunities
    }
}

/// Fusion strategy
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionStrategy {
    /// Aggressive fusion (may increase register pressure)
    Aggressive,
    /// Conservative fusion (only safe combinations)
    Conservative,
    /// No fusion (execute sequentially)
    None,
}

/// Fusion configuration
#[derive(Debug, Clone)]
pub struct FusionConfig {
    pub strategy: FusionStrategy,
    pub max_fused_kernels: usize,
    pub max_shared_memory: u32,
    pub max_registers_per_thread: u32,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            strategy: FusionStrategy::Conservative,
            max_fused_kernels: 4,
            max_shared_memory: 32768,
            max_registers_per_thread: 128,
        }
    }
}

/// Operation type for fusion analysis
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperationType {
    ElementWise,
    Reduction,
    Broadcast,
    MatMul,
    Conv2d,
    Pooling,
    Activation,
    /// Attention operations (Flash Attention, scaled dot-product)
    Attention,
    /// Normalization (RMSNorm, LayerNorm, GroupNorm)
    Normalization,
    /// Rotary Position Embedding
    RoPE,
    /// Softmax and variants
    Softmax,
    /// KV Cache operations
    KVCache,
    /// Sampling (top-k, top-p, multinomial)
    Sampling,
    Custom,
}

/// Dependency between operations
#[derive(Clone)]
pub struct Dependency {
    pub source: usize,
    pub target: usize,
    pub buffer: Arc<dyn Buffer>,
}

impl std::fmt::Debug for Dependency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dependency")
            .field("source", &self.source)
            .field("target", &self.target)
            .field("buffer_id", &self.buffer.buffer_id())
            .finish()
    }
}

/// Fusion graph node
#[derive(Clone)]
pub struct FusionNode {
    pub id: usize,
    pub operation: Arc<dyn FusedOperation>,
    pub op_type: OperationType,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
}

impl std::fmt::Debug for FusionNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusionNode")
            .field("id", &self.id)
            .field("op_type", &self.op_type)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish()
    }
}

/// Element-wise operation (fusable)
#[derive(Clone)]
pub struct ElementWiseOp {
    name: String,
    operation_type: u32, // Maps to elementwise.glsl OPERATION constant
    inputs: Vec<Arc<dyn Buffer>>,
    outputs: Vec<Arc<dyn Buffer>>,
    count: u64,
}

impl std::fmt::Debug for ElementWiseOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElementWiseOp")
            .field("name", &self.name)
            .field("operation_type", &self.operation_type)
            .field("inputs", &self.inputs.len())
            .field("outputs", &self.outputs.len())
            .field("count", &self.count)
            .finish()
    }
}

impl ElementWiseOp {
    /// Create new element-wise operation
    pub fn new(
        name: &str,
        operation_type: u32,
        inputs: Vec<Arc<dyn Buffer>>,
        outputs: Vec<Arc<dyn Buffer>>,
        count: u64,
    ) -> Self {
        Self {
            name: name.to_string(),
            operation_type,
            inputs,
            outputs,
            count,
        }
    }
}

impl FusedOperation for ElementWiseOp {
    fn name(&self) -> &str {
        &self.name
    }

    fn inputs(&self) -> &[Arc<dyn Buffer>] {
        &self.inputs
    }

    fn outputs(&self) -> &[Arc<dyn Buffer>] {
        &self.outputs
    }

    fn can_fuse_with(&self, other: &dyn FusedOperation) -> bool {
        // Can fuse with other element-wise ops on same data
        if other.name().starts_with("elementwise") {
            // Check if outputs of self are inputs of other
            let other_inputs = other.inputs();
            for output in &self.outputs {
                for input in other_inputs {
                    if Arc::ptr_eq(output, input) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn workgroup_size(&self, caps: &DeviceCaps) -> WorkgroupSize {
        let rec = caps.recommended_workgroup_size(1);
        WorkgroupSize::new_1d(rec[0])
    }

    fn dispatch_size(&self, _elements: u64, workgroup: WorkgroupSize) -> DispatchSize {
        DispatchSize::new_1d((self.count as u32 + workgroup.x - 1) / workgroup.x)
    }
}

/// Fusion result statistics
#[derive(Debug, Clone, Default)]
pub struct FusionStats {
    pub original_kernels: usize,
    pub fused_kernels: usize,
    pub memory_savings_bytes: u64,
    pub estimated_cycles_saved: u64,
}
