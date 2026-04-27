//! Shader compilation

use std::collections::HashMap;
use std::sync::Mutex;

use once_cell::sync::Lazy;

use crate::{Result, VulkanKernelError};

/// Shader compiler
pub struct ShaderCompiler {
    /// Compiled shader cache
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl ShaderCompiler {
    /// Create new shader compiler
    pub fn new() -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Compile GLSL to SPIR-V
    #[cfg(feature = "shaderc")]
    pub fn compile_glsl(&self, source: &str, stage: ShaderStage, entry: &str) -> Result<Vec<u32>> {
        // Check cache first
        let cache_key = format!("{:x}", md5::compute(source));
        {
            let cache = self.cache.lock().unwrap();
            if let Some(spirv) = cache.get(&cache_key) {
                return Ok(spirv.clone());
            }
        }

        // Compile
        let compiler = shaderc::Compiler::new()
            .ok_or_else(|| VulkanKernelError::Shader("Failed to create shader compiler".into()))?;

        let options = shaderc::CompileOptions::new()
            .ok_or_else(|| VulkanKernelError::Shader("Failed to create compile options".into()))?;

        options.set_target_env(
            shaderc::TargetEnv::Vulkan,
            shaderc::EnvVersion::Vulkan1_0 as u32,
        );
        options.set_optimization_level(shaderc::OptimizationLevel::Performance);

        let kind = match stage {
            ShaderStage::Compute => shaderc::ShaderKind::Compute,
            ShaderStage::Vertex => shaderc::ShaderKind::Vertex,
            ShaderStage::Fragment => shaderc::ShaderKind::Fragment,
        };

        let binary = compiler.compile_into_spirv(source, kind, "shader.glsl", entry, Some(&options))
            .map_err(|e| VulkanKernelError::Shader(format!("Compilation failed: {}", e)))?;

        let spirv = binary.as_binary().to_vec();

        // Cache result
        let mut cache = self.cache.lock().unwrap();
        cache.insert(cache_key, spirv.clone());

        Ok(spirv)
    }

    /// Compile GLSL to SPIR-V (fallback without shaderc)
    #[cfg(not(feature = "shaderc"))]
    pub fn compile_glsl(&self, _source: &str, _stage: ShaderStage, _entry: &str) -> Result<Vec<u32>> {
        Err(VulkanKernelError::Shader(
            "shaderc feature not enabled. Use pre-compiled SPIR-V or enable shaderc feature.".into()
        ))
    }

    /// Load pre-compiled SPIR-V from file
    pub fn load_spirv(&self, path: &str) -> Result<Vec<u32>> {
        let bytes = std::fs::read(path)
            .map_err(|e| VulkanKernelError::Shader(format!("Failed to load {}: {}", path, e)))?;

        if bytes.len() % 4 != 0 {
            return Err(VulkanKernelError::Shader(
                format!("SPIR-V file {} has invalid size", path)
            ));
        }

        let spirv: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        // Validate header
        if spirv.is_empty() || spirv[0] != 0x07230203 {
            return Err(VulkanKernelError::Shader(
                format!("{} is not valid SPIR-V", path)
            ));
        }

        Ok(spirv)
    }

    /// Clear cache
    pub fn clear_cache(&self) {
        let mut cache = self.cache.lock().unwrap();
        cache.clear();
    }
}

impl Default for ShaderCompiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Shader stage
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Fragment,
}

/// Global shader compiler instance
pub static GLOBAL_COMPILER: Lazy<ShaderCompiler> = Lazy::new(ShaderCompiler::new);

/// Built-in shader sources
pub mod builtins {
    /// GEMM kernel source
    pub const GEMM: &str = include_str!("../../shaders/gemm.glsl");

    /// Element-wise operations kernel source
    pub const ELEMENTWISE: &str = include_str!("../../shaders/elementwise.glsl");

    /// SHA-256 parallel kernel source
    pub const SHA256_PARALLEL: &str = include_str!("../../shaders/sha256_parallel.glsl");

    /// 2D convolution kernel source
    pub const CONV2D: &str = include_str!("../../shaders/conv2d.glsl");

    /// Flash Attention kernel source
    pub const FLASH_ATTENTION: &str = include_str!("../../shaders/flash_attention.glsl");

    /// Normalization (RMSNorm, LayerNorm) kernel source
    pub const NORMALIZATION: &str = include_str!("../../shaders/normalization.glsl");

    /// RoPE (Rotary Position Embedding) kernel source
    pub const ROPE: &str = include_str!("../../shaders/rope.glsl");

    /// KV Cache management kernel source
    pub const KV_CACHE: &str = include_str!("../../shaders/kv_cache.glsl");

    /// Advanced activations (SiLU, GELU, SwiGLU) kernel source
    pub const ACTIVATIONS_ADVANCED: &str = include_str!("../../shaders/activations_advanced.glsl");

    /// Softmax variants kernel source
    pub const SOFTMAX: &str = include_str!("../../shaders/softmax.glsl");

    /// Sampling (top-k, top-p, multinomial) kernel source
    pub const SAMPLING: &str = include_str!("../../shaders/sampling.glsl");

    /// Quantized matrix multiplication kernel source
    pub const QUANTIZED_MATMUL: &str = include_str!("../../shaders/quantized_matmul.glsl");

    /// Dynamic quantization kernel source
    pub const QUANTIZE: &str = include_str!("../../shaders/quantize.glsl");
}

/// Get shader source by name
pub fn get_builtin_source(name: &str) -> Option<&'static str> {
    match name {
        "gemm" => Some(builtins::GEMM),
        "elementwise" | "elementwise_add" | "elementwise_mul" | "elementwise_fma" => Some(builtins::ELEMENTWISE),
        "sha256" | "sha256_parallel" => Some(builtins::SHA256_PARALLEL),
        "conv2d" => Some(builtins::CONV2D),
        "flash_attention" | "flash_attn" => Some(builtins::FLASH_ATTENTION),
        "normalization" | "rmsnorm" | "layernorm" => Some(builtins::NORMALIZATION),
        "rope" | "rotary" => Some(builtins::ROPE),
        "kv_cache" | "kv" => Some(builtins::KV_CACHE),
        "activations" | "silu" | "gelu" | "swiglu" => Some(builtins::ACTIVATIONS_ADVANCED),
        "softmax" => Some(builtins::SOFTMAX),
        "sampling" | "topk" | "topp" => Some(builtins::SAMPLING),
        "quantized_matmul" | "qmatmul" | "int8_matmul" => Some(builtins::QUANTIZED_MATMUL),
        "quantize" | "dequantize" => Some(builtins::QUANTIZE),
        _ => None,
    }
}

/// Compile shader at build time using spirv-builder
#[cfg(feature = "spirv-builder")]
pub fn build_shaders() {
    // This would be called in build.rs
    use spirv_builder::{MetadataPrintout, SpirvBuilder};

    SpirvBuilder::new("shaders", "spirv-unknown-vulkan1.0")
        .print_metadata(MetadataPrintout::Full)
        .build()
        .expect("Failed to build shaders");
}
