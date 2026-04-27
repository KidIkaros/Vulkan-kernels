#version 450

// Flash Attention v2 - Memory-Efficient Attention with Online Softmax
// Supports both causal (autoregressive) and non-causal attention
//
// Algorithm (per block):
// 1. Load Q tile to shared memory (once per block)
// 2. Loop over KV in tiles:
//    a. Load K, V tiles to shared memory
//    b. Compute S = Q * K^T (attention scores)
//    c. Online softmax: track max and sum_exp for numerical stability
//    d. Compute O += softmax(S) * V (accumulate output)
// 3. Normalize O by final sum_exp
//
// Workgroup organization:
// - Each workgroup processes BLOCK_M queries
// - BLOCK_N keys are loaded at a time (iterative over full sequence)
// - Threads within workgroup cooperate on matmul

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 128;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;

// Tile sizes - tuned for different head dimensions
layout(constant_id = 3) const uint BLOCK_M = 64;   // Queries per block
layout(constant_id = 4) const uint BLOCK_N = 64;   // Keys per iteration
layout(constant_id = 5) const uint HEAD_DIM = 64;  // D - head dimension
layout(constant_id = 6) const uint USE_CAUSAL = 1; // 1 = causal mask, 0 = full
layout(constant_id = 7) const uint SMEM_KV = 1;    // Stages for pipeline

// Scale factor (1 / sqrt(D))
layout(constant_id = 8) const float SCALE = 0.125; // 1/sqrt(64) = 0.125

// Input/output buffers
layout(set = 0, binding = 0) readonly buffer Query {
    float data[];
} Q;

layout(set = 0, binding = 1) readonly buffer Key {
    float data[];
} K;

layout(set = 0, binding = 2) readonly buffer Value {
    float data[];
} V;

layout(set = 0, binding = 3) writeonly buffer Output {
    float data[];
} O;

// Optional mask buffer (for non-causal or custom masks)
layout(set = 0, binding = 4) readonly buffer Mask {
    float data[];
} mask;

// Push constants for dynamic dimensions
layout(push_constant) uniform PushConstants {
    uint batch_size;      // Number of sequences in batch
    uint num_heads;       // Number of attention heads
    uint seq_len;         // Sequence length (Q length)
    uint kv_len;          // KV cache length (may differ for incremental)
    uint q_stride;        // Strides for indexing
    uint k_stride;
    uint v_stride;
    uint o_stride;
} params;

// Shared memory layout
// Q tile: BLOCK_M x HEAD_DIM
// K tile: BLOCK_N x HEAD_DIM
// V tile: BLOCK_N x HEAD_DIM
// S scores: BLOCK_M x BLOCK_N (register tile per thread)
shared float smem_q[BLOCK_M][HEAD_DIM];
shared float smem_k[BLOCK_N][HEAD_DIM];
shared float smem_v[BLOCK_N][HEAD_DIM];

// Per-row online softmax state
struct OnlineState {
    float m;      // max score seen so far
    float l;      // sum of exp(score - m)
    float o[HEAD_DIM]; // accumulated output
};

// Load Q tile from global to shared memory
void load_q_tile(uint batch_idx, uint head_idx, uint q_tile_idx, uint tid) {
    uint q_offset = batch_idx * params.q_stride + head_idx * seq_len * HEAD_DIM;
    
    for (uint i = tid; i < BLOCK_M * HEAD_DIM; i += WORKGROUP_X) {
        uint row = i / HEAD_DIM;
        uint col = i % HEAD_DIM;
        uint q_idx = q_tile_idx * BLOCK_M + row;
        
        if (q_idx < params.seq_len && row < BLOCK_M) {
            smem_q[row][col] = Q.data[q_offset + q_idx * HEAD_DIM + col];
        } else {
            smem_q[row][col] = 0.0;
        }
    }
}

// Load K tile from global to shared memory
void load_k_tile(uint batch_idx, uint head_idx, uint kv_tile_idx, uint tid) {
    uint k_offset = batch_idx * params.k_stride + head_idx * params.kv_len * HEAD_DIM;
    
    for (uint i = tid; i < BLOCK_N * HEAD_DIM; i += WORKGROUP_X) {
        uint row = i / HEAD_DIM;
        uint col = i % HEAD_DIM;
        uint k_idx = kv_tile_idx * BLOCK_N + row;
        
        if (k_idx < params.kv_len && row < BLOCK_N) {
            smem_k[row][col] = K.data[k_offset + k_idx * HEAD_DIM + col];
        } else {
            smem_k[row][col] = 0.0;
        }
    }
}

// Load V tile from global to shared memory
void load_v_tile(uint batch_idx, uint head_idx, uint kv_tile_idx, uint tid) {
    uint v_offset = batch_idx * params.v_stride + head_idx * params.kv_len * HEAD_DIM;
    
    for (uint i = tid; i < BLOCK_N * HEAD_DIM; i += WORKGROUP_X) {
        uint row = i / HEAD_DIM;
        uint col = i % HEAD_DIM;
        uint v_idx = kv_tile_idx * BLOCK_N + row;
        
        if (v_idx < params.kv_len && row < BLOCK_N) {
            smem_v[row][col] = V.data[v_offset + v_idx * HEAD_DIM + col];
        } else {
            smem_v[row][col] = 0.0;
        }
    }
}

// Compute dot product of two vectors from shared memory
float dot_qk(uint q_row, uint k_row) {
    float sum = 0.0;
    for (uint d = 0; d < HEAD_DIM; d += 4) {
        // Manual unroll for better instruction scheduling
        sum += smem_q[q_row][d] * smem_k[k_row][d];
        sum += smem_q[q_row][d + 1] * smem_k[k_row][d + 1];
        sum += smem_q[q_row][d + 2] * smem_k[k_row][d + 2];
        sum += smem_q[q_row][d + 3] * smem_k[k_row][d + 3];
    }
    return sum;
}

// Compute weighted sum of V rows
void weighted_sum_v(float weight, uint v_row, inout float o[HEAD_DIM]) {
    for (uint d = 0; d < HEAD_DIM; d++) {
        o[d] += weight * smem_v[v_row][d];
    }
}

// Online softmax update
void online_softmax_update(
    inout float m_prev, inout float l_prev, inout float o[HEAD_DIM],
    float s_max, float l_new, float o_new[HEAD_DIM]
) {
    float m_new = max(m_prev, s_max);
    float alpha = exp(m_prev - m_new);
    float beta = exp(s_max - m_new);
    
    l_prev = alpha * l_prev + beta * l_new;
    
    for (uint d = 0; d < HEAD_DIM; d++) {
        o[d] = alpha * o[d] + beta * o_new[d];
    }
    
    m_prev = m_new;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    uint bid = gl_WorkGroupID.y;  // Batch index
    uint hid = gl_WorkGroupID.z;  // Head index
    
    // Calculate which Q tile this workgroup processes
    uint q_tile_idx = wid;
    uint q_start = q_tile_idx * BLOCK_M;
    
    // Check bounds
    if (q_start >= params.seq_len) return;
    
    // Initialize online softmax state per Q row
    float m[BLOCK_M];
    float l[BLOCK_M];
    float o[BLOCK_M][HEAD_DIM];
    
    for (uint i = 0; i < BLOCK_M; i++) {
        m[i] = -1e30;  // Negative infinity
        l[i] = 0.0;
        for (uint d = 0; d < HEAD_DIM; d++) {
            o[i][d] = 0.0;
        }
    }
    
    // Load Q tile (persist in shared memory)
    load_q_tile(bid, hid, q_tile_idx, tid);
    barrier();
    
    // Loop over KV tiles
    uint num_kv_tiles = (params.kv_len + BLOCK_N - 1) / BLOCK_N;
    
    for (uint kv_tile = 0; kv_tile < num_kv_tiles; kv_tile++) {
        uint kv_start = kv_tile * BLOCK_N;
        
        // Load K and V tiles
        load_k_tile(bid, hid, kv_tile, tid);
        load_v_tile(bid, hid, kv_tile, tid);
        barrier();
        
        // Compute attention scores and accumulate
        for (uint q_idx = 0; q_idx < BLOCK_M; q_idx++) {
            uint global_q = q_start + q_idx;
            if (global_q >= params.seq_len) continue;
            
            // Find max score in this tile for numerical stability
            float s_max = -1e30;
            float scores[BLOCK_N];
            
            for (uint k_idx = 0; k_idx < BLOCK_N; k_idx++) {
                uint global_k = kv_start + k_idx;
                
                // Causal mask: Q can only attend to K at same or earlier position
                if (USE_CAUSAL == 1 && global_k > global_q) {
                    scores[k_idx] = -1e30;
                } else if (global_k >= params.kv_len) {
                    scores[k_idx] = -1e30;
                } else {
                    scores[k_idx] = dot_qk(q_idx, k_idx) * SCALE;
                }
                
                s_max = max(s_max, scores[k_idx]);
            }
            
            // Compute exp and sum for this tile
            float sum_exp = 0.0;
            float p[BLOCK_N];  // softmax probabilities
            
            for (uint k_idx = 0; k_idx < BLOCK_N; k_idx++) {
                p[k_idx] = exp(scores[k_idx] - s_max);
                sum_exp += p[k_idx];
            }
            
            // Compute weighted sum of V for this tile
            float o_new[HEAD_DIM];
            for (uint d = 0; d < HEAD_DIM; d++) {
                o_new[d] = 0.0;
            }
            
            for (uint k_idx = 0; k_idx < BLOCK_N; k_idx++) {
                weighted_sum_v(p[k_idx], k_idx, o_new);
            }
            
            // Online softmax: merge tile result into accumulator
            float alpha = exp(m[q_idx] - max(m[q_idx], s_max));
            float beta = exp(s_max - max(m[q_idx], s_max));
            
            m[q_idx] = max(m[q_idx], s_max);
            l[q_idx] = alpha * l[q_idx] + beta * sum_exp;
            
            for (uint d = 0; d < HEAD_DIM; d++) {
                o[q_idx][d] = alpha * o[q_idx][d] + beta * o_new[d];
            }
        }
        
        barrier();
    }
    
    // Normalize and write output
    uint o_offset = bid * params.o_stride + hid * params.seq_len * HEAD_DIM;
    
    for (uint q_idx = 0; q_idx < BLOCK_M; q_idx++) {
        uint global_q = q_start + q_idx;
        if (global_q >= params.seq_len) continue;
        
        // Final normalization
        float norm = 1.0 / l[q_idx];
        
        for (uint d = tid; d < HEAD_DIM; d += WORKGROUP_X) {
            O.data[o_offset + global_q * HEAD_DIM + d] = o[q_idx][d] * norm;
        }
    }
}
