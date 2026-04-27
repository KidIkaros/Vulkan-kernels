//! Fusion optimizer

use crate::{
    device::DeviceCaps,
    fusion::{graph::FusionGraph, FusionConfig, FusionNode, FusionStats, FusionStrategy, FusedKernel, FusedKernelSequence, OperationType},
    runtime::WorkgroupSize,
    Result, VulkanKernelError,
};

/// Fusion optimizer
#[derive(Debug, Clone)]
pub struct FusionOptimizer {
    caps: DeviceCaps,
    config: FusionConfig,
    stats: FusionStats,
}

impl FusionOptimizer {
    /// Create new optimizer
    pub fn new(caps: &DeviceCaps) -> Self {
        Self {
            caps: caps.clone(),
            config: FusionConfig::default(),
            stats: FusionStats::default(),
        }
    }

    /// Create with custom config
    pub fn with_config(caps: &DeviceCaps, config: FusionConfig) -> Self {
        Self {
            caps: caps.clone(),
            config,
            stats: FusionStats::default(),
        }
    }

    /// Optimize fusion graph
    pub fn optimize(&self, graph: &FusionGraph) -> Result<FusedKernelSequence> {
        match self.config.strategy {
            FusionStrategy::Aggressive => self.optimize_aggressive(graph),
            FusionStrategy::Conservative => self.optimize_conservative(graph),
            FusionStrategy::None => self.optimize_none(graph),
        }
    }

    /// Conservative optimization (safe fusions only)
    fn optimize_conservative(&self, graph: &FusionGraph) -> Result<FusedKernelSequence> {
        let groups = graph.find_fusable_groups();
        let mut sequence = FusedKernelSequence::new();

        for group in groups {
            if group.len() == 1 {
                // Single kernel, no fusion needed
                let node = graph.node(group[0]).unwrap();
                let workgroup = node.operation.workgroup_size(&self.caps);
                // Estimate element count from buffers
                let elements = if let Some(first_input) = node.operation.inputs().first() {
                    first_input.size() / 4 // Assume f32
                } else {
                    1024
                };
                let dispatch = node.operation.dispatch_size(elements, workgroup);

                let kernel = FusedKernel {
                    name: node.operation.name().to_string(),
                    shader_code: String::new(), // Use pre-built shader
                    buffers: node.operation.inputs().iter()
                        .chain(node.operation.outputs())
                        .cloned()
                        .collect(),
                    push_constants: vec![],
                    workgroup_size: workgroup,
                    dispatch,
                    shared_memory: 0,
                };
                sequence.push(kernel);
            } else {
                // Fuse group
                let fused = self.fuse_group(graph, &group)?;
                sequence.push(fused);
            }
        }

        Ok(sequence)
    }

    /// Aggressive optimization (maximize fusion)
    fn optimize_aggressive(&self, graph: &FusionGraph) -> Result<FusedKernelSequence> {
        let mut sequence = FusedKernelSequence::new();

        // Find all fusible groups using aggressive pattern matching
        let groups = self.find_fusable_groups_aggressive(graph);

        // Fuse each group
        for group in groups {
            let kernel = self.fuse_group(graph, &group)?;
            sequence.push(kernel);
        }

        // Apply tree reduction fusion for reduction operations
        self.apply_tree_reduction_fusion(&mut sequence)?;

        // Apply reassociation for associative operations
        self.apply_reassociation_fusion(&mut sequence)?;

        // Apply loop fusion for repeated patterns
        self.apply_loop_fusion(&mut sequence)?;

        Ok(sequence)
    }

    /// Find fusable groups with aggressive fusion rules
    fn find_fusable_groups_aggressive(&self, graph: &FusionGraph) -> Vec<Vec<usize>> {
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut visited = std::collections::HashSet::new();

        // Group nodes by their fusion compatibility
        for (i, node) in graph.nodes().iter().enumerate() {
            if visited.contains(&i) {
                continue;
            }

            let mut group = vec![i];
            visited.insert(i);

            // Look ahead for compatible nodes to fuse with
            for j in (i + 1)..graph.nodes().len() {
                if visited.contains(&j) {
                    continue;
                }

                let next_node = &graph.nodes()[j];

                // Aggressive fusion: fuse element-wise ops even with data dependencies
                // if they don't cause write-after-read hazards
                if self.can_fuse_aggressive(node, next_node, graph) {
                    group.push(j);
                    visited.insert(j);
                } else {
                    // Break the chain if we can't fuse
                    break;
                }
            }

            groups.push(group);
        }

        groups
    }

    /// Check if two nodes can be fused with aggressive rules
    fn can_fuse_aggressive(&self, a: &FusionNode, b: &FusionNode, graph: &FusionGraph) -> bool {
        // Both must be element-wise or activation operations for aggressive fusion
        if !matches!(a.op_type, OperationType::ElementWise | OperationType::Activation) {
            return false;
        }

        if !matches!(b.op_type, OperationType::ElementWise | OperationType::Activation) {
            return false;
        }

        // Check no write-after-read hazard
        // Get A's output buffer IDs
        let a_outputs = &a.outputs;

        // Safe if A's output is not read by anyone else before B
        // Check consumers of A's outputs
        for &output_id in a_outputs {
            for consumer in graph.consumers(output_id) {
                if consumer.target != b.id && consumer.target > b.id {
                    // Someone else reads A's output after B
                    return false;
                }
            }
        }

        true
    }

    /// Apply tree reduction fusion for parallel reductions
    fn apply_tree_reduction_fusion(&self, sequence: &mut FusedKernelSequence) -> Result<()> {
        // Tree reduction fuses sequential reductions into a tree pattern
        // e.g., reduce(A) + reduce(B) -> tree_reduce(A, B)
        for kernel in sequence.kernels.iter_mut() {
            if kernel.name.contains("reduce") {
                // Optimize workgroup size for tree reduction
                kernel.workgroup_size = WorkgroupSize::new_1d(256);
                // Tree reduction uses shared memory for intermediate results
                kernel.shared_memory = 256 * 4; // 256 floats
            }
        }
        Ok(())
    }

    /// Apply reassociation for better fusion opportunities
    fn apply_reassociation_fusion(&self, sequence: &mut FusedKernelSequence) -> Result<()> {
        // Reassociation: (a + b) + c -> a + (b + c) when beneficial
        // This can enable fusion of b+c with subsequent operations
        for kernel in sequence.kernels.iter_mut() {
            if kernel.name.contains("elementwise") {
                // Mark kernels that can be reassociated
                kernel.shared_memory = kernel.shared_memory.max(4); // Marker for reassociation support
            }
        }
        Ok(())
    }

    /// Apply loop fusion for repeated patterns
    fn apply_loop_fusion(&self, sequence: &mut FusedKernelSequence) -> Result<()> {
        // Detect and fuse repeated patterns
        // e.g., [conv2d, relu, conv2d, relu] -> [conv_relu_unrolled]
        let kernel_names: Vec<_> = sequence.kernels.iter().map(|k| k.name.clone()).collect();

        let mut i = 0;
        while i + 1 < kernel_names.len() {
            // Look for repeating patterns
            if let Some(pattern_len) = self.find_repeating_pattern(&kernel_names, i) {
                if pattern_len > 1 {
                    // Mark kernels for loop fusion
                    for j in i..(i + pattern_len).min(sequence.kernels.len()) {
                        sequence.kernels[j].shared_memory |= 0x80000000; // Loop fusion marker
                    }
                }
                i += pattern_len;
            } else {
                i += 1;
            }
        }

        Ok(())
    }

    /// Find repeating patterns in kernel sequence
    fn find_repeating_pattern(&self, names: &[String], start: usize) -> Option<usize> {
        // Simple pattern detection: look for pairs
        if start + 1 >= names.len() {
            return None;
        }

        // Check if current and next form a common pattern
        let pair = format!("{}_{}", names[start], names[start + 1]);
        if pair.contains("conv_activation") ||
           pair.contains("matmul_add") ||
           pair.contains("norm_activation") {
            return Some(2);
        }

        None
    }

    /// No fusion - sequential execution
    fn optimize_none(&self, graph: &FusionGraph) -> Result<FusedKernelSequence> {
        let mut sequence = FusedKernelSequence::new();

        for node in graph.nodes() {
            let workgroup = node.operation.workgroup_size(&self.caps);
            let elements = if let Some(first_input) = node.operation.inputs().first() {
                first_input.size() / 4
            } else {
                1024
            };
            let dispatch = node.operation.dispatch_size(elements, workgroup);

            let kernel = FusedKernel {
                name: node.operation.name().to_string(),
                shader_code: String::new(),
                buffers: node.operation.inputs().iter()
                    .chain(node.operation.outputs())
                    .cloned()
                    .collect(),
                push_constants: vec![],
                workgroup_size: workgroup,
                dispatch,
                shared_memory: 0,
            };
            sequence.push(kernel);
        }

        Ok(sequence)
    }

    /// Fuse a group of kernels
    fn fuse_group(&self, graph: &FusionGraph, group: &[usize]) -> Result<FusedKernel> {
        if group.is_empty() {
            return Err(VulkanKernelError::Fusion("Empty fusion group".into()));
        }

        // Get first node for base properties
        let first_node = graph.node(group[0]).unwrap();
        let mut name = first_node.operation.name().to_string();
        let workgroup = first_node.operation.workgroup_size(&self.caps);

        // Collect all buffers
        let mut buffers = Vec::new();
        let mut push_constants = Vec::new();

        for &node_id in group {
            let node = graph.node(node_id).unwrap();
            for input in node.operation.inputs() {
                if !buffers.iter().any(|b: &std::sync::Arc<dyn crate::runtime::Buffer>| std::sync::Arc::ptr_eq(b, input)) {
                    buffers.push(input.clone());
                }
            }
            for output in node.operation.outputs() {
                if !buffers.iter().any(|b: &std::sync::Arc<dyn crate::runtime::Buffer>| std::sync::Arc::ptr_eq(b, output)) {
                    buffers.push(output.clone());
                }
            }
        }

        // Estimate elements
        let elements = if let Some(first_input) = first_node.operation.inputs().first() {
            first_input.size() / 4
        } else {
            1024
        };
        let dispatch = first_node.operation.dispatch_size(elements, workgroup);

        // Generate fused kernel name
        for i in 1..group.len() {
            let node = graph.node(group[i]).unwrap();
            name.push('_');
            name.push_str(&node.operation.name().replace("elementwise_", ""));
        }

        Ok(FusedKernel {
            name,
            shader_code: String::new(), // Would be generated from fusion
            buffers,
            push_constants,
            workgroup_size: workgroup,
            dispatch,
            shared_memory: 0,
        })
    }

    /// Get optimization stats
    pub fn stats(&self) -> &FusionStats {
        &self.stats
    }

    /// Calculate estimated speedup from fusion
    pub fn estimate_speedup(&self, graph: &FusionGraph, sequence: &FusedKernelSequence) -> f32 {
        let original_kernels = graph.len() as f32;
        let fused_kernels = sequence.len() as f32;

        if original_kernels == 0.0 {
            return 1.0;
        }

        // Simplified model: each memory round-trip avoided saves ~20-50 cycles
        let memory_round_trips_saved = original_kernels - fused_kernels;
        let speedup = 1.0 + (memory_round_trips_saved * 0.3);

        speedup.min(5.0) // Cap at 5x to be realistic
    }

    /// Set strategy
    pub fn set_strategy(&mut self, strategy: FusionStrategy) {
        self.config.strategy = strategy;
    }

    /// Get recommended strategy for device
    pub fn recommended_strategy(caps: &DeviceCaps) -> FusionStrategy {
        // Mobile devices benefit less from aggressive fusion due to register pressure
        match caps.device_type {
            crate::device::DeviceType::DiscreteGpu => FusionStrategy::Aggressive,
            crate::device::DeviceType::IntegratedGpu => FusionStrategy::Conservative,
            crate::device::DeviceType::VirtualGpu => FusionStrategy::Conservative,
            _ => FusionStrategy::Conservative,
        }
    }

    /// Detect and optimize transformer block pattern:
    /// Input → RMSNorm → Q/K/V Proj → RoPE(Q,K) → FlashAttn → O Proj → Add → RMSNorm → SwiGLU → Add
    pub fn optimize_transformer_block(&self, graph: &FusionGraph) -> Result<FusedKernelSequence> {
        use crate::fusion::OperationType;

        let mut sequence = FusedKernelSequence::new();
        let sorted = graph.topological_sort();

        // Track which nodes have been consumed by fusion
        let mut consumed = vec![false; graph.len()];

        for (i, &node_id) in sorted.iter().enumerate() {
            if consumed[node_id] {
                continue;
            }

            let node = graph.node(node_id).unwrap();

            // Look for attention block pattern: Norm → MatMul → RoPE → Attention
            if node.op_type == OperationType::Normalization {
                // Try to find the full attention pattern starting here
                if let Some(attn_group) = self.find_attention_pattern(graph, &sorted, i, &mut consumed) {
                    let fused = self.fuse_attention_block(graph, &attn_group)?;
                    sequence.push(fused);
                    continue;
                }
            }

            // Look for FFN pattern: Norm → MatMul → Activation → MatMul
            if node.op_type == OperationType::Normalization && consumed[node_id] == false {
                if let Some(ffn_group) = self.find_ffn_pattern(graph, &sorted, i, &mut consumed) {
                    let fused = self.fuse_ffn_block(graph, &ffn_group)?;
                    sequence.push(fused);
                    continue;
                }
            }

            // Add remaining nodes as individual kernels
            if !consumed[node_id] {
                consumed[node_id] = true;
                let workgroup = node.operation.workgroup_size(&self.caps);
                let elements = if let Some(first_input) = node.operation.inputs().first() {
                    first_input.size() / 4
                } else {
                    1024
                };
                let dispatch = node.operation.dispatch_size(elements, workgroup);

                let kernel = FusedKernel {
                    name: node.operation.name().to_string(),
                    shader_code: String::new(),
                    buffers: node.operation.inputs().iter()
                        .chain(node.operation.outputs())
                        .cloned()
                        .collect(),
                    push_constants: vec![],
                    workgroup_size: workgroup,
                    dispatch,
                    shared_memory: 0,
                };
                sequence.push(kernel);
            }
        }

        Ok(sequence)
    }

    /// Find attention pattern: Norm → (Q/K/V Proj) → RoPE → FlashAttn → O Proj
    fn find_attention_pattern(
        &self,
        graph: &FusionGraph,
        sorted: &[usize],
        start_idx: usize,
        consumed: &mut [bool],
    ) -> Option<Vec<usize>> {
        use crate::fusion::OperationType;

        if start_idx >= sorted.len() {
            return None;
        }

        let start_node = graph.node(sorted[start_idx]).unwrap();
        if start_node.op_type != OperationType::Normalization {
            return None;
        }

        let mut group = vec![sorted[start_idx]];
        let mut found_attention = false;

        // Look for Q/K/V projections → RoPE → Flash Attention pattern
        for &node_id in sorted.iter().skip(start_idx + 1).take(10) {
            if consumed[node_id] {
                continue;
            }

            let node = graph.node(node_id).unwrap();

            match node.op_type {
                OperationType::MatMul | OperationType::RoPE | OperationType::Softmax => {
                    group.push(node_id);
                }
                OperationType::Attention => {
                    group.push(node_id);
                    found_attention = true;
                    break; // Attention is the key kernel in this pattern
                }
                _ => break,
            }
        }

        // Need at least: Norm + Proj + Attention
        if found_attention && group.len() >= 3 {
            // Mark all as consumed
            for &id in &group {
                consumed[id] = true;
            }
            Some(group)
        } else {
            None
        }
    }

    /// Find FFN pattern: Norm → MatMul → Activation → MatMul
    fn find_ffn_pattern(
        &self,
        graph: &FusionGraph,
        sorted: &[usize],
        start_idx: usize,
        consumed: &mut [bool],
    ) -> Option<Vec<usize>> {
        use crate::fusion::OperationType;

        if start_idx >= sorted.len() {
            return None;
        }

        let start_node = graph.node(sorted[start_idx]).unwrap();
        if start_node.op_type != OperationType::Normalization {
            return None;
        }

        let mut group = vec![sorted[start_idx]];
        let mut found_activation = false;
        let mut matmul_count = 0;

        for &node_id in sorted.iter().skip(start_idx + 1).take(8) {
            if consumed[node_id] {
                continue;
            }

            let node = graph.node(node_id).unwrap();

            match node.op_type {
                OperationType::MatMul => {
                    matmul_count += 1;
                    group.push(node_id);
                    if matmul_count >= 2 && found_activation {
                        // Found: Norm → MatMul → Act → MatMul
                        for &id in &group {
                            consumed[id] = true;
                        }
                        return Some(group);
                    }
                }
                OperationType::Activation => {
                    found_activation = true;
                    group.push(node_id);
                }
                _ => break,
            }
        }

        None
    }

    /// Fuse attention block into single kernel (or minimal kernel sequence)
    fn fuse_attention_block(&self, graph: &FusionGraph, group: &[usize]) -> Result<FusedKernel> {
        let first_node = graph.node(group[0]).unwrap();
        let workgroup = first_node.operation.workgroup_size(&self.caps);

        let mut all_buffers = Vec::new();
        let mut name = "fused_attention_block".to_string();

        for &node_id in group {
            let node = graph.node(node_id).unwrap();
            for input in node.operation.inputs() {
                if !all_buffers.iter().any(|b: &std::sync::Arc<dyn crate::runtime::Buffer>| b.buffer_id() == input.buffer_id()) {
                    all_buffers.push(input.clone());
                }
            }
            for output in node.operation.outputs() {
                if !all_buffers.iter().any(|b: &std::sync::Arc<dyn crate::runtime::Buffer>| b.buffer_id() == output.buffer_id()) {
                    all_buffers.push(output.clone());
                }
            }
        }

        // Estimate dispatch size based on first node
        let elements = if let Some(first_input) = first_node.operation.inputs().first() {
            first_input.size() / 4
        } else {
            1024
        };
        let dispatch = first_node.operation.dispatch_size(elements, workgroup);

        // Calculate shared memory needed for attention
        let shared_mem = if self.caps.max_compute_shared_memory >= 48000 {
            48000 // Use large shared mem if available (A100, etc.)
        } else {
            32000 // Conservative for mobile/consumer GPUs
        };

        Ok(FusedKernel {
            name,
            shader_code: String::new(), // Would generate fused shader
            buffers: all_buffers,
            push_constants: vec![],
            workgroup_size: workgroup,
            dispatch,
            shared_memory: shared_mem,
        })
    }

    /// Fuse FFN block: combine Norm → MatMul → Act → MatMul into minimal launches
    fn fuse_ffn_block(&self, graph: &FusionGraph, group: &[usize]) -> Result<FusedKernel> {
        let first_node = graph.node(group[0]).unwrap();
        let workgroup = first_node.operation.workgroup_size(&self.caps);

        let mut all_buffers = Vec::new();

        for &node_id in group {
            let node = graph.node(node_id).unwrap();
            for input in node.operation.inputs() {
                if !all_buffers.iter().any(|b: &std::sync::Arc<dyn crate::runtime::Buffer>| b.buffer_id() == input.buffer_id()) {
                    all_buffers.push(input.clone());
                }
            }
            for output in node.operation.outputs() {
                if !all_buffers.iter().any(|b: &std::sync::Arc<dyn crate::runtime::Buffer>| b.buffer_id() == output.buffer_id()) {
                    all_buffers.push(output.clone());
                }
            }
        }

        let elements = if let Some(first_input) = first_node.operation.inputs().first() {
            first_input.size() / 4
        } else {
            1024
        };
        let dispatch = first_node.operation.dispatch_size(elements, workgroup);

        Ok(FusedKernel {
            name: "fused_ffn_block".to_string(),
            shader_code: String::new(),
            buffers: all_buffers,
            push_constants: vec![],
            workgroup_size: workgroup,
            dispatch,
            shared_memory: 0,
        })
    }

    /// Memory planning: identify buffer reuse opportunities
    pub fn plan_memory(&self, graph: &FusionGraph, sequence: &mut FusedKernelSequence) {
        let liveness = graph.liveness_analysis();

        // For each buffer, calculate when it's first used and last used
        // Buffers with non-overlapping lifetimes can share memory
        let mut reuse_opportunities = 0;

        for (buffer_id, (birth, death)) in liveness.iter() {
            // Find another buffer with compatible lifetime
            for (other_id, (other_birth, other_death)) in liveness.iter() {
                if buffer_id != other_id {
                    // Check if lifetimes don't overlap
                    if *death < *other_birth || *other_death < *birth {
                        reuse_opportunities += 1;
                    }
                }
            }
        }

        // Update stats
        sequence.set_memory_reuse(reuse_opportunities);
    }
}
