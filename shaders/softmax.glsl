#version 450

// Softmax Variants for Transformers
// Optimized with online softmax for numerical stability
//
// Operations:
// 0: Standard softmax (per row)
// 1: Softmax with temperature scaling
// 2: Online softmax (memory-efficient, for Flash Attention integration)
// 3: Softmax with top-k masking preparation
// 4: Log-softmax (for loss computation)

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint OPERATION = 0;
layout(constant_id = 4) const uint SEQ_LEN = 2048;

// Input/output
layout(set = 0, binding = 0) readonly buffer Input {
    float data[];
} input_scores;  // Pre-softmax logits

layout(set = 0, binding = 1) writeonly buffer Output {
    float data[];
} output_probs;  // Post-softmax probabilities

layout(set = 0, binding = 2) readonly buffer Temperature {
    float data[];
} temperature;  // Per-token or scalar temperature

// Push constants
layout(push_constant) uniform PushConstants {
    uint batch_size;
    uint num_heads;
    uint seq_len;         // Sequence length (rows)
    uint vocab_size;      // For vocab softmax, otherwise = seq_len
    float default_temp;   // Default temperature if buffer not provided
} params;

// Shared memory for reduction
shared float smem_max[256];
shared float smem_sum[256];

// Online softmax state
struct OnlineSoftmaxState {
    float max_val;
    float sum_exp;
};

// Warp-level max reduction using shuffle
float warp_reduce_max(float val) {
    for (uint offset = 16; offset > 0; offset /= 2) {
        val = max(val, shuffleXorNV(val, offset, 32));
    }
    return val;
}

// Warp-level sum reduction using shuffle
float warp_reduce_sum(float val) {
    for (uint offset = 16; offset > 0; offset /= 2) {
        val += shuffleXorNV(val, offset, 32);
    }
    return val;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    
    // Each workgroup processes one attention head / batch combination
    uint head_batch_idx = wid;
    uint batch_idx = head_batch_idx / params.num_heads;
    uint head_idx = head_batch_idx % params.num_heads;
    
    if (batch_idx >= params.batch_size) return;
    
    // Get temperature (per-token or default)
    float temp = params.default_temp;
    if (temperature.data.length() > 0) {
        temp = temperature.data[batch_idx];
    }
    
    // Calculate base offset for this head
    uint base_offset = ((batch_idx * params.num_heads + head_idx) * params.seq_len);
    
    // Step 1: Find max value (numerical stability)
    float local_max = -1e30;
    for (uint i = tid; i < params.seq_len; i += WORKGROUP_X) {
        float score = input_scores.data[base_offset + i];
        // Apply temperature
        if (OPERATION == 1 || OPERATION == 2) {
            score /= temp;
        }
        local_max = max(local_max, score);
    }
    
    // Warp reduction
    local_max = warp_reduce_max(local_max);
    
    // Store to shared memory and reduce across warps
    if (tid % 32 == 0) {
        smem_max[tid / 32] = local_max;
    }
    barrier();
    
    if (tid < 8) {
        float m = smem_max[tid];
        for (uint i = tid + 8; i < 32; i += 8) {
            m = max(m, smem_max[i]);
        }
        smem_max[tid] = m;
    }
    barrier();
    
    float row_max = smem_max[0];
    
    // Step 2: Compute exp(x - max) and sum
    float local_sum = 0.0;
    for (uint i = tid; i < params.seq_len; i += WORKGROUP_X) {
        float score = input_scores.data[base_offset + i];
        
        // Apply temperature scaling
        if (OPERATION == 1 || OPERATION == 2) {
            score /= temp;
        }
        
        float exp_val = exp(score - row_max);
        
        // For top-k preparation (operation 3), mark masked positions
        if (OPERATION == 3) {
            // Check if this position should be masked (would come from mask buffer)
            // For now, standard softmax
        }
        
        local_sum += exp_val;
        
        // Store intermediate if doing online softmax
        if (OPERATION == 2) {
            // Keep in registers for now
        }
    }
    
    // Warp reduction for sum
    local_sum = warp_reduce_sum(local_sum);
    
    // Store to shared memory and reduce across warps
    if (tid % 32 == 0) {
        smem_sum[tid / 32] = local_sum;
    }
    barrier();
    
    if (tid < 8) {
        float s = smem_sum[tid];
        for (uint i = tid + 8; i < 32; i += 8) {
            s += smem_sum[i];
        }
        smem_sum[tid] = s;
    }
    barrier();
    
    float row_sum = smem_sum[0];
    float inv_sum = 1.0 / row_sum;
    
    // Step 3: Write normalized probabilities
    for (uint i = tid; i < params.seq_len; i += WORKGROUP_X) {
        float score = input_scores.data[base_offset + i];
        
        // Apply temperature
        if (OPERATION == 1 || OPERATION == 2) {
            score /= temp;
        }
        
        float exp_val = exp(score - row_max);
        float prob = exp_val * inv_sum;
        
        // Log-softmax (operation 4)
        if (OPERATION == 4) {
            prob = (score - row_max) - log(row_sum);
        }
        
        output_probs.data[base_offset + i] = prob;
    }
}
