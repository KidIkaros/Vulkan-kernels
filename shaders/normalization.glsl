#version 450

// RMSNorm and LayerNorm kernels with fusion support
// Includes residual connection fusion for transformer blocks
//
// Operations:
// 0: RMSNorm (x / sqrt(mean(x^2) + eps))
// 1: LayerNorm ((x - mean) / sqrt(var + eps))
// 2: RMSNorm + residual add (output = rms_norm(x) + residual)
// 3: LayerNorm + residual add
// 4: RMSNorm + linear projection (fused with weight multiply)
// 5: Pre-LN: (x + attn(rms_norm(x))) RMSNorm pattern

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint HIDDEN_DIM = 4096;
layout(constant_id = 4) const uint OPERATION = 0;
layout(constant_id = 5) const float EPS = 1e-6;

layout(set = 0, binding = 0) readonly buffer Input {
    float data[];
} input_x;

layout(set = 0, binding = 1) readonly buffer Residual {
    float data[];
} residual;

layout(set = 0, binding = 2) readonly buffer Gamma {
    float data[];
} gamma;  // RMSNorm/LayerNorm weight

layout(set = 0, binding = 3) readonly buffer Beta {
    float data[];
} beta;   // LayerNorm bias (only for LayerNorm)

layout(set = 0, binding = 4) writeonly buffer Output {
    float data[];
} output;

layout(set = 0, binding = 5) writeonly buffer OutputResidual {
    float data[];
} output_residual;  // For storing x + residual if fused

// Push constants
layout(push_constant) uniform PushConstants {
    uint batch_size;      // Number of sequences
    uint seq_len;         // Sequence length
    uint num_tokens;      // Total tokens (batch * seq)
} params;

// Shared memory for reduction
shared float smem_mean[256];
shared float smem_var[256];

// Compute sum and sum-of-squares for a row
void compute_stats(uint token_idx, uint tid, out float mean, out float var_rms) {
    float sum = 0.0;
    float sum_sq = 0.0;
    
    // Each thread processes part of the hidden dimension
    for (uint d = tid; d < HIDDEN_DIM; d += WORKGROUP_X) {
        float x = input_x.data[token_idx * HIDDEN_DIM + d];
        sum += x;
        sum_sq += x * x;
    }
    
    // Warp-level reduction using shuffle
    for (uint offset = 16; offset > 0; offset /= 2) {
        sum += shuffleXorNV(sum, offset, 32);
        sum_sq += shuffleXorNV(sum_sq, offset, 32);
    }
    
    // Store to shared memory
    if (tid % 32 == 0) {
        smem_mean[tid / 32] = sum;
        smem_var[tid / 32] = sum_sq;
    }
    
    barrier();
    
    // Final reduction across warps
    if (tid < 8) {
        float s = smem_mean[tid];
        float sq = smem_var[tid];
        for (uint i = tid + 8; i < 32; i += 8) {
            s += smem_mean[i];
            sq += smem_var[i];
        }
        smem_mean[tid] = s;
        smem_var[tid] = sq;
    }
    
    barrier();
    
    // Broadcast result
    float total_sum = smem_mean[0];
    float total_sum_sq = smem_var[0];
    
    mean = total_sum / float(HIDDEN_DIM);
    
    // For RMSNorm: variance is mean of squares
    // For LayerNorm: variance is E[x^2] - E[x]^2
    if (OPERATION == 0 || OPERATION == 2 || OPERATION == 4) {
        // RMSNorm
        var_rms = total_sum_sq / float(HIDDEN_DIM);
    } else {
        // LayerNorm
        var_rms = (total_sum_sq / float(HIDDEN_DIM)) - (mean * mean);
    }
}

// Apply normalization
float apply_norm(float x, float mean, float rms, uint dim_idx) {
    float g = gamma.data[dim_idx];
    float normalized = x / sqrt(rms + EPS);
    
    if (OPERATION == 1 || OPERATION == 3) {
        // LayerNorm: subtract mean
        normalized = (x - mean) / sqrt(rms + EPS);
        // Add bias if present
        normalized += beta.data[dim_idx];
    }
    
    return normalized * g;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    
    // Each workgroup processes one token
    uint token_idx = wid;
    if (token_idx >= params.num_tokens) return;
    
    float mean, var_rms;
    compute_stats(token_idx, tid, mean, var_rms);
    
    // Compute and write normalized output
    for (uint d = tid; d < HIDDEN_DIM; d += WORKGROUP_X) {
        float x = input_x.data[token_idx * HIDDEN_DIM + d];
        float normalized = apply_norm(x, mean, var_rms, d);
        
        // Handle residual connections
        if (OPERATION == 2 || OPERATION == 3) {
            // Fused: normalized + residual
            float r = residual.data[token_idx * HIDDEN_DIM + d];
            output.data[token_idx * HIDDEN_DIM + d] = normalized + r;
        } else if (OPERATION == 5) {
            // Pre-LN pattern: store both normalized (for attn) and x + residual
            float r = residual.data[token_idx * HIDDEN_DIM + d];
            output.data[token_idx * HIDDEN_DIM + d] = normalized;  // For attention input
            output_residual.data[token_idx * HIDDEN_DIM + d] = x + r;  // For residual
        } else {
            // Standard norm
            output.data[token_idx * HIDDEN_DIM + d] = normalized;
        }
    }
}
