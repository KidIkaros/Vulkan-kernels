//! Kernel registry

use std::collections::HashMap;

use crate::{
    runtime::Runtime,
    shader::compiler::{get_builtin_source, ShaderCompiler, ShaderStage},
    Result, VulkanKernelError,
};

/// Kernel identifier
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KernelId {
    pub name: String,
    pub specialization_hash: u64,
}

impl KernelId {
    /// Create new kernel ID
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            specialization_hash: 0,
        }
    }

    /// With specialization
    pub fn with_specialization(mut self, hash: u64) -> Self {
        self.specialization_hash = hash;
        self
    }
}

/// Kernel descriptor
#[derive(Debug, Clone)]
pub struct KernelDesc {
    pub id: KernelId,
    pub spirv: Vec<u32>,
    pub entry_point: String,
    pub workgroup_size: [u32; 3],
    pub shared_memory: u32,
    pub descriptor_bindings: Vec<super::DescriptorBinding>,
    pub push_constant_size: u32,
}

/// Kernel registry
pub struct KernelRegistry {
    kernels: HashMap<String, KernelDesc>,
    compiler: ShaderCompiler,
}

impl KernelRegistry {
    /// Create new registry and compile built-in kernels
    pub fn new(runtime: &dyn Runtime) -> Result<Self> {
        let mut registry = Self {
            kernels: HashMap::new(),
            compiler: ShaderCompiler::new(),
        };

        // Compile built-in kernels
        registry.compile_builtin_kernels(runtime)?;

        Ok(registry)
    }

    /// Compile all built-in kernels
    fn compile_builtin_kernels(&mut self, _runtime: &dyn Runtime) -> Result<()> {
        let builtins = vec![
            ("gemm", "main"),
            ("elementwise", "main"),
            ("sha256_parallel", "main"),
            ("conv2d", "main"),
            ("flash_attention", "main"),
            ("normalization", "main"),
            ("rope", "main"),
            ("kv_cache", "main"),
            ("activations_advanced", "main"),
            ("softmax", "main"),
            ("sampling", "main"),
            ("quantized_matmul", "main"),
            ("quantize", "main"),
        ];

        for (name, entry) in builtins {
            if let Some(source) = get_builtin_source(name) {
                match self.compile_kernel(name, source, entry) {
                    Ok(desc) => {
                        self.kernels.insert(name.to_string(), desc);
                    }
                    Err(e) => {
                        tracing::warn!("Failed to compile kernel {}: {}", name, e);
                        // Continue with other kernels
                    }
                }
            }
        }

        Ok(())
    }

    /// Compile a kernel
    fn compile_kernel(&self, name: &str, source: &str, entry: &str) -> Result<KernelDesc> {
        let spirv = self.compiler.compile_glsl(source, ShaderStage::Compute, entry)?;

        Ok(KernelDesc {
            id: KernelId::new(name),
            spirv,
            entry_point: entry.to_string(),
            workgroup_size: [256, 1, 1], // Default, would be parsed from SPIR-V
            shared_memory: 0,
            descriptor_bindings: vec![],
            push_constant_size: 128, // Default
        })
    }

    /// Get kernel descriptor
    pub fn get(&self, name: &str) -> Option<&KernelDesc> {
        self.kernels.get(name)
    }

    /// Check if kernel exists
    pub fn contains(&self, name: &str) -> bool {
        self.kernels.contains_key(name)
    }

    /// Register custom kernel
    pub fn register(&mut self, name: &str, desc: KernelDesc) {
        self.kernels.insert(name.to_string(), desc);
    }

    /// Get all kernel names
    pub fn kernel_names(&self) -> Vec<&str> {
        self.kernels.keys().map(|s| s.as_str()).collect()
    }

    /// Count of registered kernels
    pub fn len(&self) -> usize {
        self.kernels.len()
    }

    /// Returns true if the registry contains no kernels
    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }
}
