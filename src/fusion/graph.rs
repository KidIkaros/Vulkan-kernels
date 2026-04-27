//! Fusion graph for dependency tracking

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::{
    fusion::{Dependency, FusionConfig, FusionNode, FusedOperation, OperationType},
    runtime::Buffer,
};

/// Fusion graph for kernel dependency analysis
#[derive(Clone)]
pub struct FusionGraph {
    nodes: Vec<FusionNode>,
    edges: Vec<Dependency>,
    config: FusionConfig,
    buffer_producers: HashMap<Arc<dyn Buffer>, usize>,
    buffer_consumers: HashMap<Arc<dyn Buffer>, Vec<usize>>,
}

impl std::fmt::Debug for FusionGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusionGraph")
            .field("nodes", &self.nodes.len())
            .field("edges", &self.edges.len())
            .field("config", &self.config)
            .field("buffer_producers", &self.buffer_producers.len())
            .field("buffer_consumers", &self.buffer_consumers.len())
            .finish()
    }
}

impl FusionGraph {
    /// Create new empty fusion graph
    pub fn new() -> Self {
        Self {
            nodes: vec![],
            edges: vec![],
            config: FusionConfig::default(),
            buffer_producers: HashMap::new(),
            buffer_consumers: HashMap::new(),
        }
    }

    /// Add operation to graph
    pub fn add_operation(&mut self, operation: Arc<dyn FusedOperation>) {
        let id = self.nodes.len();

        // Determine operation type
        let op_type = Self::classify_operation(operation.name());

        // Track inputs and outputs
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        // Find producer nodes for each input
        for input in operation.inputs() {
            if let Some(producer) = self.buffer_producers.get(input) {
                inputs.push(*producer);
                self.edges.push(Dependency {
                    source: *producer,
                    target: id,
                    buffer: input.clone(),
                });
            }

            self.buffer_consumers.entry(input.clone())
                .or_insert_with(Vec::new)
                .push(id);
        }

        // Track outputs
        for output in operation.outputs() {
            outputs.push(id);
            self.buffer_producers.insert(output.clone(), id);
        }

        let node = FusionNode {
            id,
            operation,
            op_type,
            inputs,
            outputs,
        };

        self.nodes.push(node);
    }

    /// Classify operation type from name
    fn classify_operation(name: &str) -> OperationType {
        if name.contains("elementwise") || name.contains("add") || name.contains("mul") {
            OperationType::ElementWise
        } else if name.contains("reduce") || name.contains("sum") || name.contains("mean") {
            OperationType::Reduction
        } else if name.contains("matmul") || name.contains("gemm") {
            OperationType::MatMul
        } else if name.contains("conv") {
            OperationType::Conv2d
        } else if name.contains("pool") || name.contains("max_pool") || name.contains("avg_pool") {
            OperationType::Pooling
        } else if name.contains("relu") || name.contains("sigmoid") || name.contains("tanh") {
            OperationType::Activation
        } else if name.contains("broadcast") {
            OperationType::Broadcast
        } else if name.contains("flash_attention") || name.contains("attention") {
            OperationType::Attention
        } else if name.contains("rmsnorm") || name.contains("layernorm") || name.contains("norm") {
            OperationType::Normalization
        } else if name.contains("rope") || name.contains("rotary") {
            OperationType::RoPE
        } else if name.contains("softmax") {
            OperationType::Softmax
        } else if name.contains("silu") || name.contains("gelu") || name.contains("swiglu") {
            OperationType::Activation
        } else {
            OperationType::Custom
        }
    }

    /// Get topological sort of nodes
    pub fn topological_sort(&self) -> Vec<usize> {
        let mut in_degree = vec![0; self.nodes.len()];
        let mut adj: Vec<Vec<usize>> = vec![vec![]; self.nodes.len()];

        for edge in &self.edges {
            adj[edge.source].push(edge.target);
            in_degree[edge.target] += 1;
        }

        let mut queue = VecDeque::new();
        for (i, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                queue.push_back(i);
            }
        }

        let mut result = Vec::new();

        while let Some(node) = queue.pop_front() {
            result.push(node);
            for &neighbor in &adj[node] {
                in_degree[neighbor] -= 1;
                if in_degree[neighbor] == 0 {
                    queue.push_back(neighbor);
                }
            }
        }

        result
    }

    /// Find fusable groups
    pub fn find_fusable_groups(&self) -> Vec<Vec<usize>> {
        let sorted = self.topological_sort();
        let mut groups: Vec<Vec<usize>> = vec![];
        let mut current_group: Vec<usize> = vec![];
        let mut current_type = OperationType::Custom;

        for &node_id in &sorted {
            let node = &self.nodes[node_id];

            if current_group.is_empty() {
                // Start new group
                if Self::is_fusable_type(node.op_type) {
                    current_group.push(node_id);
                    current_type = node.op_type;
                } else {
                    // Non-fusable operation gets its own group
                    groups.push(vec![node_id]);
                }
            } else {
                // Check if can fuse with current group
                let can_fuse = node.op_type == current_type
                    && current_group.len() < self.config.max_fused_kernels
                    && self.are_adjacent(&current_group[current_group.len() - 1], &node_id);

                if can_fuse {
                    current_group.push(node_id);
                } else {
                    // Finish current group and start new one
                    groups.push(current_group.clone());
                    current_group.clear();

                    if Self::is_fusable_type(node.op_type) {
                        current_group.push(node_id);
                        current_type = node.op_type;
                    } else {
                        groups.push(vec![node_id]);
                    }
                }
            }
        }

        // Don't forget last group
        if !current_group.is_empty() {
            groups.push(current_group);
        }

        groups
    }

    /// Check if operation type is fusable
    fn is_fusable_type(op_type: OperationType) -> bool {
        matches!(op_type, OperationType::ElementWise | OperationType::Activation)
    }

    /// Check if two nodes are adjacent (output of a is input to b)
    fn are_adjacent(&self, a: &usize, b: &usize) -> bool {
        for edge in &self.edges {
            if edge.source == *a && edge.target == *b {
                return true;
            }
        }
        false
    }

    /// Get node
    pub fn node(&self, id: usize) -> Option<&FusionNode> {
        self.nodes.get(id)
    }

    /// Get all nodes
    pub fn nodes(&self) -> &[FusionNode] {
        &self.nodes
    }

    /// Get node count
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns true if the fusion graph contains no nodes
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Get dependencies for a node
    pub fn dependencies(&self, node_id: usize) -> Vec<&Dependency> {
        self.edges.iter()
            .filter(|e| e.target == node_id)
            .collect()
    }

    /// Get consumers of a node
    pub fn consumers(&self, node_id: usize) -> Vec<&Dependency> {
        self.edges.iter()
            .filter(|e| e.source == node_id)
            .collect()
    }

    /// Clear graph
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.edges.clear();
        self.buffer_producers.clear();
        self.buffer_consumers.clear();
    }

    /// Calculate memory footprint
    pub fn memory_footprint(&self) -> u64 {
        let mut total = 0u64;
        let mut counted: HashSet<Arc<dyn Buffer>> = HashSet::new();

        for node in &self.nodes {
            for input in node.operation.inputs() {
                if counted.insert(input.clone()) {
                    total += input.size();
                }
            }
            for output in node.operation.outputs() {
                if counted.insert(output.clone()) {
                    total += output.size();
                }
            }
        }

        total
    }

    /// Get buffer liveness analysis
    pub fn liveness_analysis(&self) -> HashMap<usize, (usize, usize)> {
        let mut liveness: HashMap<usize, (usize, usize)> = HashMap::new();

        // Find first use (birth) and last use (death) for each buffer
        for (node_id, node) in self.nodes.iter().enumerate() {
            for input in node.operation.inputs() {
                let id = input.buffer_id();
                liveness.entry(id)
                    .and_modify(|(birth, death)| {
                        *death = (*death).max(node_id);
                    })
                    .or_insert((node_id, node_id));
            }
            for output in node.operation.outputs() {
                let id = output.buffer_id();
                liveness.entry(id)
                    .and_modify(|(birth, death)| {
                        *birth = (*birth).min(node_id);
                        *death = (*death).max(node_id);
                    })
                    .or_insert((node_id, node_id));
            }
        }

        liveness
    }
}

impl Default for FusionGraph {
    fn default() -> Self {
        Self::new()
    }
}
