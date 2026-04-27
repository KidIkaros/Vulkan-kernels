//! LLM-specific operations
//!
//! High-level API for transformer inference including:
//! - Flash Attention
//! - RMSNorm / LayerNorm
//! - RoPE (Rotary Position Embedding)
//! - KV Cache management

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::{
    api::ComputeContext,
    runtime::{Buffer, DispatchSize, WorkgroupSize},
    Result, VulkanKernelError,
};

/// Attention configuration
#[derive(Debug, Clone, Copy)]
pub struct AttentionConfig {
    /// Number of attention heads
    pub num_heads: u32,
    /// Head dimension (D)
    pub head_dim: u32,
    /// Sequence length
    pub seq_len: u32,
    /// Use causal mask (for autoregressive)
    pub causal: bool,
    /// Scale factor (typically 1/sqrt(D))
    pub scale: f32,
}

/// Flash Attention push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FlashAttentionPushConstants {
    pub batch_size: u32,
    pub num_heads: u32,
    pub seq_len: u32,
    pub kv_len: u32,
    pub q_stride: u32,
    pub k_stride: u32,
    pub v_stride: u32,
    pub o_stride: u32,
}

/// RMSNorm configuration
#[derive(Debug, Clone, Copy)]
pub struct RMSNormConfig {
    /// Hidden dimension size
    pub hidden_dim: u32,
    /// Epsilon for numerical stability
    pub eps: f32,
}

/// RMSNorm push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RMSNormPushConstants {
    pub batch_size: u32,
    pub seq_len: u32,
    pub num_tokens: u32,
}

/// RoPE configuration
#[derive(Debug, Clone, Copy)]
pub struct RoPEConfig {
    /// Head dimension
    pub head_dim: u32,
    /// RoPE base (typically 10000.0)
    pub base: f32,
    /// Scaling factor for extended contexts
    pub scale: f32,
    /// Number of heads
    pub num_heads: u32,
}

/// RoPE push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RoPEPushConstants {
    pub batch_size: u32,
    pub num_heads: u32,
    pub seq_len: u32,
    pub num_tokens: u32,
    pub qk_stride: u32,
    pub head_stride: u32,
    pub is_key: u32,
}

/// KV Cache configuration
#[derive(Debug, Clone, Copy)]
pub struct KVCacheConfig {
    /// Maximum sequence length (cache capacity)
    pub max_seq_len: u32,
    /// Number of heads
    pub num_heads: u32,
    /// Head dimension
    pub head_dim: u32,
    /// Batch size
    pub batch_size: u32,
}

/// Activation configuration
#[derive(Debug, Clone, Copy)]
pub struct ActivationConfig {
    pub hidden_dim: u32,
    pub operation: ActivationOp,
}

/// Activation function types for neural networks
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationOp {
    /// SiLU (Swish) activation: x * sigmoid(x)
    SiLU = 0,
    /// SwiGLU activation: Swish-gated linear unit
    SwiGLU = 1,
    /// GELU (Gaussian Error Linear Unit): x * Φ(x)
    GELU = 2,
    /// QuickGELU: Faster approximation of GELU
    QuickGELU = 4,
    /// GLU (Gated Linear Unit)
    GLU = 6,
}

/// Softmax configuration
#[derive(Debug, Clone, Copy)]
pub struct SoftmaxConfig {
    pub seq_len: u32,
    pub use_temperature: bool,
    pub temperature: f32,
    pub operation: SoftmaxOp,
}

/// Softmax operation variants
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftmaxOp {
    /// Standard softmax: exp(x_i) / sum(exp(x_j))
    Standard = 0,
    /// Temperature-scaled softmax with temperature parameter
    Temperature = 1,
    /// Online softmax for numerical stability (streaming computation)
    Online = 2,
    /// Log-softmax: log(softmax(x)) for log probabilities
    LogSoftmax = 4,
}

/// Sampling configuration
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub vocab_size: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub operation: SamplingOp,
}

/// Token sampling strategies for language model generation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingOp {
    /// Greedy decoding: always select highest probability token
    Greedy = 5,
    /// Multinomial sampling: sample from full probability distribution
    Multinomial = 6,
    /// Top-k sampling: sample from k most likely tokens
    TopK = 0,
    /// Top-p (nucleus) sampling: sample from smallest set with cumulative prob ≥ p
    TopP = 1,
}

/// Activation push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ActivationPushConstants {
    pub num_tokens: u32,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub scale: f32,
}

/// Softmax push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SoftmaxPushConstants {
    pub batch_size: u32,
    pub num_heads: u32,
    pub seq_len: u32,
    pub vocab_size: u32,
    pub default_temp: f32,
}

/// Sampling push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SamplingPushConstants {
    pub batch_size: u32,
    pub vocab_size: u32,
    pub num_penalty_tokens: u32,
    pub seed: u32,
}

/// Quantized matrix multiplication configuration
#[derive(Debug, Clone, Copy)]
pub struct QuantizedMatmulConfig {
    pub weight_format: QuantizedWeightFormat,
    pub activation_format: QuantizedActivationFormat,
    pub group_size: u32,  // For grouped quantization
}

/// Quantized weight storage formats for efficient inference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedWeightFormat {
    /// 8-bit symmetric quantization (zero-centered)
    Int8Symmetric = 0,
    /// 8-bit asymmetric quantization (with zero-point)
    Int8Asymmetric = 1,
    /// 16-bit floating point (half precision)
    Fp16 = 2,
    /// 4-bit grouped quantization (2x compression)
    Int4Grouped = 3,
}

/// Quantized activation/activation storage formats
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedActivationFormat {
    /// 32-bit floating point (full precision)
    Fp32 = 0,
    /// 16-bit floating point (half precision)
    Fp16 = 1,
    /// Dynamic 8-bit quantization (per-token calibration)
    DynamicInt8 = 2,
}

/// Quantized matmul push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QuantizedMatmulPushConstants {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lda: u32,
    pub ldb: u32,
    pub ldc: u32,
    pub alpha: f32,
    pub beta: f32,
}

/// Quantization configuration
#[derive(Debug, Clone, Copy)]
pub struct QuantizationConfig {
    pub operation: QuantizationOp,
    pub hidden_dim: u32,
    pub group_size: u32,
}

/// Quantization operation types for weight/activation quantization
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationOp {
    /// Symmetric quantization: scale * x
    Symmetric = 0,
    /// Asymmetric quantization: scale * (x - zero_point)
    Asymmetric = 1,
    /// Per-token dynamic quantization (runtime calibration)
    PerToken = 2,
    /// Dequantize back to floating point
    Dequantize = 4,
}

/// Quantization push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QuantizationPushConstants {
    pub num_tokens: u32,
    pub hidden_dim: u32,
    pub group_size: u32,
    pub clamp_max: f32,
}

/// LLM operations trait
pub trait LLMOp {
    /// Flash Attention: O = softmax(Q*K^T/sqrt(D)) * V
    fn flash_attention(
        &self,
        q: &Arc<dyn Buffer>,
        k: &Arc<dyn Buffer>,
        v: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &AttentionConfig,
    ) -> Result<()>;

    /// RMSNorm: y = x / sqrt(mean(x^2) + eps) * gamma
    fn rmsnorm(
        &self,
        input: &Arc<dyn Buffer>,
        gamma: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &RMSNormConfig,
    ) -> Result<()>;

    /// RMSNorm with residual: y = rmsnorm(x) + residual
    fn rmsnorm_fused_residual(
        &self,
        input: &Arc<dyn Buffer>,
        residual: &Arc<dyn Buffer>,
        gamma: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &RMSNormConfig,
    ) -> Result<()>;

    /// Apply RoPE to Q or K
    fn apply_rope(
        &self,
        input: &Arc<dyn Buffer>,
        positions: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &RoPEConfig,
        is_key: bool,
    ) -> Result<()>;

    /// KV Cache append: add new K/V to cache
    fn kv_cache_append(
        &self,
        new_kv: &Arc<dyn Buffer>,
        cache: &Arc<dyn Buffer>,
        config: &KVCacheConfig,
        current_len: u32,
        new_tokens: u32,
        is_key: bool,
    ) -> Result<()>;
}

impl ComputeContext {
    /// Flash Attention forward pass
    pub fn flash_attention(
        &self,
        q: &Arc<dyn Buffer>,
        k: &Arc<dyn Buffer>,
        v: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &AttentionConfig,
    ) -> Result<()> {
        let batch_size = 1u32; // Assume single batch for now
        
        let push_constants = FlashAttentionPushConstants {
            batch_size,
            num_heads: config.num_heads,
            seq_len: config.seq_len,
            kv_len: config.seq_len, // KV same length as Q for now
            q_stride: config.seq_len * config.head_dim,
            k_stride: config.seq_len * config.head_dim,
            v_stride: config.seq_len * config.head_dim,
            o_stride: config.seq_len * config.head_dim,
        };

        // Workgroup size: one per attention block
        let workgroup_size = WorkgroupSize::new_1d(128);
        let dispatch = DispatchSize::new(
            (config.seq_len + 63) / 64,  // Q tiles
            batch_size,
            config.num_heads,
        );

        // Specialization constants for head dimension
        let spec = crate::shader::SpecializationConstants::new()
            .with_u32(0, 128)  // WORKGROUP_X
            .with_u32(3, 64)   // BLOCK_M
            .with_u32(4, 64)   // BLOCK_N
            .with_u32(5, config.head_dim)
            .with_u32(6, if config.causal { 1 } else { 0 })
            .with_u32(8, (config.scale * 65536.0) as u32); // SCALE as fixed-point

        let _stats = self.execute_kernel(
            "flash_attention",
            &[q.clone(), k.clone(), v.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// RMSNorm without residual
    pub fn rmsnorm(
        &self,
        input: &Arc<dyn Buffer>,
        gamma: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &RMSNormConfig,
    ) -> Result<()> {
        let num_tokens = (input.size() / 4) / config.hidden_dim as u64;

        let push_constants = RMSNormPushConstants {
            batch_size: 1,
            seq_len: num_tokens as u32,
            num_tokens: num_tokens as u32,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d(num_tokens as u32);

        let _stats = self.execute_kernel(
            "rmsnorm",
            &[input.clone(), gamma.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Fused RMSNorm + residual add
    pub fn rmsnorm_fused(
        &self,
        input: &Arc<dyn Buffer>,
        residual: &Arc<dyn Buffer>,
        gamma: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &RMSNormConfig,
    ) -> Result<()> {
        let num_tokens = (input.size() / 4) / config.hidden_dim as u64;

        let push_constants = RMSNormPushConstants {
            batch_size: 1,
            seq_len: num_tokens as u32,
            num_tokens: num_tokens as u32,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d(num_tokens as u32);

        // Use operation 2 for RMSNorm + residual
        let spec = crate::shader::SpecializationConstants::new()
            .with_u32(0, 256)  // WORKGROUP_X
            .with_u32(3, config.hidden_dim)
            .with_u32(4, 2)    // OPERATION = 2 (RMSNorm + residual)
            .with_u32(5, (config.eps * 65536.0) as u32);

        let _stats = self.execute_kernel(
            "normalization",
            &[input.clone(), residual.clone(), gamma.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Apply RoPE to query or key tensor
    pub fn apply_rope(
        &self,
        input: &Arc<dyn Buffer>,
        positions: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &RoPEConfig,
        is_key: bool,
    ) -> Result<()> {
        let num_tokens = (input.size() / 4) / (config.head_dim as u64 * config.num_heads as u64);

        let push_constants = RoPEPushConstants {
            batch_size: 1,
            num_heads: config.num_heads,
            seq_len: num_tokens as u32,
            num_tokens: num_tokens as u32,
            qk_stride: num_tokens as u32 * config.head_dim,
            head_stride: num_tokens as u32 * config.head_dim,
            is_key: if is_key { 1 } else { 0 },
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let total_pairs = num_tokens * config.num_heads as u64 * (config.head_dim / 2) as u64;
        let dispatch = DispatchSize::new_1d(((total_pairs + 255) / 256) as u32);

        let _stats = self.execute_kernel(
            "rope",
            &[input.clone(), output.clone(), positions.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Transformer block (fused where possible)
    /// Executes: norm → attention → residual → norm → ffn → residual
    pub fn transformer_block(
        &self,
        input: &Arc<dyn Buffer>,
        weights: &TransformerWeights,
        config: &TransformerConfig,
    ) -> Result<()> {
        // This would orchestrate multiple kernels with fusion
        // For now, placeholder showing the pattern
        let _ = (input, weights, config);
        Err(VulkanKernelError::Execution("Transformer block not yet fully implemented".into()))
    }

    /// Apply activation function (SiLU, GELU, SwiGLU, etc.)
    pub fn activation(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        gate: Option<&Arc<dyn Buffer>>,
        config: &ActivationConfig,
    ) -> Result<()> {
        let num_tokens = (input.size() / 4) / config.hidden_dim as u64;

        let push_constants = ActivationPushConstants {
            num_tokens: num_tokens as u32,
            hidden_dim: config.hidden_dim,
            intermediate_dim: config.hidden_dim * 2, // Typical expansion
            scale: 1.0,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d(((num_tokens * config.hidden_dim as u64 + 255) / 256) as u32);

        // Set operation type via specialization constant
        let spec = crate::shader::SpecializationConstants::new()
            .with_u32(0, 256)  // WORKGROUP_X
            .with_u32(3, config.operation as u32);

        let buffers: Vec<Arc<dyn Buffer>> = if let Some(g) = gate {
            vec![input.clone(), g.clone(), output.clone()]
        } else {
            vec![input.clone(), output.clone()]
        };

        let _stats = self.execute_kernel(
            "activations",
            &buffers,
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// SiLU activation: x * sigmoid(x)
    pub fn silu(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        hidden_dim: u32,
    ) -> Result<()> {
        self.activation(input, output, None, &ActivationConfig {
            hidden_dim,
            operation: ActivationOp::SiLU,
        })
    }

    /// SwiGLU activation: SiLU(gate) * up (fused gate-up)
    pub fn swiglu(
        &self,
        up: &Arc<dyn Buffer>,
        gate: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        hidden_dim: u32,
    ) -> Result<()> {
        self.activation(up, output, Some(gate), &ActivationConfig {
            hidden_dim,
            operation: ActivationOp::SwiGLU,
        })
    }

    /// Softmax with optional temperature
    pub fn softmax(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        temperature: Option<f32>,
        batch_size: u32,
        num_heads: u32,
        seq_len: u32,
    ) -> Result<()> {
        let push_constants = SoftmaxPushConstants {
            batch_size,
            num_heads,
            seq_len,
            vocab_size: seq_len, // For attention softmax
            default_temp: temperature.unwrap_or(1.0),
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d(batch_size * num_heads);

        let _stats = self.execute_kernel(
            "softmax",
            &[input.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Sample from logits (greedy or multinomial)
    pub fn sample(
        &self,
        logits: &Arc<dyn Buffer>,
        output_token: &Arc<dyn Buffer>,
        config: &SamplingConfig,
        batch_size: u32,
        seed: u32,
    ) -> Result<()> {
        self.sample_with_penalty(logits, output_token, config, batch_size, seed, None)
    }

    /// Sample with repetition penalty support
    ///
    /// The `penalty_tokens` buffer contains previously generated token IDs
    /// that should be penalized to avoid repetition.
    pub fn sample_with_penalty(
        &self,
        logits: &Arc<dyn Buffer>,
        output_token: &Arc<dyn Buffer>,
        config: &SamplingConfig,
        batch_size: u32,
        seed: u32,
        penalty_tokens: Option<&Arc<dyn Buffer>>,
    ) -> Result<()> {
        let num_penalty_tokens = penalty_tokens.as_ref()
            .map(|pt| (pt.size() / 4) as u32) // u32 tokens
            .unwrap_or(0);

        let push_constants = SamplingPushConstants {
            batch_size,
            vocab_size: config.vocab_size,
            num_penalty_tokens,
            seed,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d(batch_size);

        // Build buffer list with optional penalty tokens
        let mut buffers = vec![logits.clone(), output_token.clone()];
        if let Some(pt) = penalty_tokens {
            buffers.push(pt.clone());
        }

        let _stats = self.execute_kernel(
            "sampling",
            &buffers,
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Greedy sampling (argmax)
    pub fn greedy_sample(
        &self,
        logits: &Arc<dyn Buffer>,
        output_token: &Arc<dyn Buffer>,
        vocab_size: u32,
        batch_size: u32,
    ) -> Result<()> {
        self.sample(
            logits,
            output_token,
            &SamplingConfig {
                vocab_size,
                temperature: 1.0,
                top_k: 1,
                top_p: 1.0,
                repetition_penalty: 1.0,
                operation: SamplingOp::Greedy,
            },
            batch_size,
            0,
        )
    }

    /// Quantized matrix multiplication
    /// weights: packed INT8 or FP16 weights
    /// scales: per-channel scales for dequantization
    pub fn quantized_matmul(
        &self,
        input: &Arc<dyn Buffer>,
        weights: &Arc<dyn Buffer>,
        scales: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        config: &QuantizedMatmulConfig,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        let push_constants = QuantizedMatmulPushConstants {
            m,
            n,
            k,
            lda: k,
            ldb: n,
            ldc: n,
            alpha: 1.0,
            beta: 0.0,
        };

        let workgroup_size = WorkgroupSize::new_2d(16, 8);
        let dispatch = DispatchSize::new_2d(
            (m + 63) / 64,
            (n + 63) / 64,
        );

        let spec = crate::shader::SpecializationConstants::new()
            .with_u32(0, 128)  // WORKGROUP_X
            .with_u32(3, 64)   // BLOCK_M
            .with_u32(4, 64)   // BLOCK_N
            .with_u32(6, config.weight_format as u32)
            .with_u32(7, config.activation_format as u32);

        let _stats = self.execute_kernel(
            "quantized_matmul",
            &[input.clone(), weights.clone(), scales.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Dynamic quantization: quantize FP32 activations to INT8
    pub fn quantize(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        scales: &Arc<dyn Buffer>,
        config: &QuantizationConfig,
    ) -> Result<()> {
        let num_tokens = (input.size() / 4) / config.hidden_dim as u64;

        let push_constants = QuantizationPushConstants {
            num_tokens: num_tokens as u32,
            hidden_dim: config.hidden_dim,
            group_size: config.group_size,
            clamp_max: 127.0,
        };

        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d(num_tokens as u32);

        let spec = crate::shader::SpecializationConstants::new()
            .with_u32(0, 256)
            .with_u32(3, config.operation as u32)
            .with_u32(4, config.hidden_dim);

        let _stats = self.execute_kernel(
            "quantize",
            &[input.clone(), output.clone(), scales.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Dequantize INT8 back to FP32
    pub fn dequantize(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        scales: &Arc<dyn Buffer>,
        config: &QuantizationConfig,
    ) -> Result<()> {
        self.quantize(input, output, scales, &QuantizationConfig {
            operation: QuantizationOp::Dequantize,
            hidden_dim: config.hidden_dim,
            group_size: config.group_size,
        })
    }
}

/// Transformer block weights (placeholder)
pub struct TransformerWeights {
    /// Attention Q, K, V, O projections
    pub q_proj: Arc<dyn Buffer>,
    pub k_proj: Arc<dyn Buffer>,
    pub v_proj: Arc<dyn Buffer>,
    pub o_proj: Arc<dyn Buffer>,
    /// FFN weights
    pub gate_up: Arc<dyn Buffer>,
    pub down: Arc<dyn Buffer>,
    /// Normalization weights
    pub attn_norm: Arc<dyn Buffer>,
    pub ffn_norm: Arc<dyn Buffer>,
}

/// Transformer configuration (placeholder)
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub hidden_dim: u32,
    pub num_heads: u32,
    pub num_layers: u32,
    pub intermediate_dim: u32,
    pub vocab_size: u32,
}
