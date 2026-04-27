#version 450

// RoPE (Rotary Position Embedding) Kernel
// Applies rotary embeddings to Q and K matrices
//
// For each head dimension pair (i, i+D/2):
//   [q_i]   [cos(m*theta_i)  -sin(m*theta_i)] [q_i]
//   [q_i'] = [sin(m*theta_i)   cos(m*theta_i)] [q_i']
//
// Where m is position, theta_i = base^(-2i/D)

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint HEAD_DIM = 64;
layout(constant_id = 4) const float ROPE_BASE = 10000.0;
layout(constant_id = 5) const float ROPE_SCALE = 1.0;  // For longer contexts (e.g., 8k)

layout(set = 0, binding = 0) readonly buffer Input {
    float data[];
} input_qk;

layout(set = 0, binding = 1) writeonly buffer Output {
    float data[];
} output_qk;

layout(set = 0, binding = 2) readonly buffer Positions {
    uint data[];
} positions;  // Position indices for each token

// Push constants
layout(push_constant) uniform PushConstants {
    uint batch_size;
    uint num_heads;
    uint seq_len;
    uint num_tokens;
    uint qk_stride;     // Stride between Q/K matrices
    uint head_stride;   // Stride between heads
    uint is_key;        // 0 = Q, 1 = K (different position handling)
} params;

// Precompute inverse frequencies (theta_i values)
// theta_i = base^(-2i/D) for i in [0, D/2)
float get_theta(uint i) {
    // Apply scaling factor for extended contexts (e.g., Llama 3.1)
    float scale_factor = ROPE_SCALE;
    return pow(ROPE_BASE, -(2.0 * float(i)) / float(HEAD_DIM)) * scale_factor;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    
    // Each thread processes one head dimension pair
    uint head_dim_half = HEAD_DIM / 2;
    uint total_threads = params.num_tokens * params.num_heads * head_dim_half;
    
    for (uint idx = wid * WORKGROUP_X + tid; idx < total_threads; idx += WORKGROUP_X) {
        // Decode indices
        uint pair_idx = idx % head_dim_half;
        uint head_idx = (idx / head_dim_half) % params.num_heads;
        uint token_idx = idx / (head_dim_half * params.num_heads);
        uint batch_idx = token_idx / params.seq_len;
        uint seq_idx = token_idx % params.seq_len;
        
        // Get position for this token
        uint position;
        if (params.is_key == 1) {
            // For keys, position is just the sequence index
            position = seq_idx;
        } else {
            // For queries, can use custom positions (for speculative decoding)
            position = positions.data[token_idx];
        }
        
        // Compute rotation angle
        float theta = get_theta(pair_idx);
        float angle = float(position) * theta;
        float cos_val = cos(angle);
        float sin_val = sin(angle);
        
        // Compute base offset
        uint base_offset = batch_idx * params.qk_stride +
                          head_idx * params.head_stride +
                          seq_idx * HEAD_DIM;
        
        // Load pair
        uint i = pair_idx;
        uint j = pair_idx + head_dim_half;
        
        float x_i = input_qk.data[base_offset + i];
        float x_j = input_qk.data[base_offset + j];
        
        // Apply rotation
        float rotated_i = x_i * cos_val - x_j * sin_val;
        float rotated_j = x_i * sin_val + x_j * cos_val;
        
        // Store
        output_qk.data[base_offset + i] = rotated_i;
        output_qk.data[base_offset + j] = rotated_j;
    }
}
