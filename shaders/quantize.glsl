#version 450

// Dynamic Quantization Kernels
// Quantize FP32 activations to INT8 on-the-fly for memory efficiency
//
// Operations:
// 0: Per-row symmetric quantization (find max, scale to [-127, 127])
// 1: Per-row asymmetric quantization (find min/max, scale to [-128, 127])
// 2: Per-token quantization for attention (per sequence element)
// 3: Per-channel quantization for weights (already done offline, but shown)
// 4: Dequantize INT8 back to FP32
// 5: Quantize + pack to INT8 storage (4 values per uint32)

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint OPERATION = 0;
layout(constant_id = 4) const uint HIDDEN_DIM = 4096;

// Input/output buffers
layout(set = 0, binding = 0) readonly buffer InputFP32 {
    float data[];
} input_fp32;

layout(set = 0, binding = 1) writeonly buffer OutputINT8 {
    uint data[];  // Packed 4 per uint32
} output_int8;

layout(set = 0, binding = 2) writeonly buffer OutputFP32 {
    float data[];
} output_fp32;  // For dequantize

// Scales and zero-points (output)
layout(set = 0, binding = 3) writeonly buffer Scales {
    float data[];
} scales;

layout(set = 0, binding = 4) writeonly buffer ZeroPoints {
    int data[];
} zero_points;

// Push constants
layout(push_constant) uniform PushConstants {
    uint num_tokens;      // Number of rows/tokens
    uint hidden_dim;      // Elements per row
    uint group_size;      // For grouped quantization
    float clamp_max;      // Max quantization range
} params;

// Shared memory for reduction
shared float smem_max[256];
shared float smem_min[256];

// Warp shuffle for reduction (if available)
float warp_reduce_max(float val) {
    for (uint offset = 16; offset > 0; offset /= 2) {
        val = max(val, shuffleXorNV(val, offset, 32));
    }
    return val;
}

float warp_reduce_min(float val) {
    for (uint offset = 16; offset > 0; offset /= 2) {
        val = min(val, shuffleXorNV(val, offset, 32));
    }
    return val;
}

// Find max absolute value for symmetric quantization
float find_absmax(uint row_idx, uint tid) {
    float local_max = 0.0;
    
    for (uint i = tid; i < params.hidden_dim; i += WORKGROUP_X) {
        float val = abs(input_fp32.data[row_idx * params.hidden_dim + i]);
        local_max = max(local_max, val);
    }
    
    // Warp reduction
    local_max = warp_reduce_max(local_max);
    
    // Store to shared memory
    if (tid % 32 == 0) {
        smem_max[tid / 32] = local_max;
    }
    barrier();
    
    // Reduce across warps
    if (tid < 8) {
        float m = smem_max[tid];
        for (uint i = tid + 8; i < 32; i += 8) {
            m = max(m, smem_max[i]);
        }
        smem_max[tid] = m;
    }
    barrier();
    
    return smem_max[0];
}

// Find min and max for asymmetric quantization
void find_minmax(uint row_idx, uint tid, out float min_val, out float max_val) {
    float local_min = 1e30;
    float local_max = -1e30;
    
    for (uint i = tid; i < params.hidden_dim; i += WORKGROUP_X) {
        float val = input_fp32.data[row_idx * params.hidden_dim + i];
        local_min = min(local_min, val);
        local_max = max(local_max, val);
    }
    
    // Warp reduction
    local_min = warp_reduce_min(local_min);
    local_max = warp_reduce_max(local_max);
    
    // Store to shared memory
    if (tid % 32 == 0) {
        smem_min[tid / 32] = local_min;
        smem_max[tid / 32] = local_max;
    }
    barrier();
    
    // Reduce across warps
    if (tid < 8) {
        float m = smem_min[tid];
        float mx = smem_max[tid];
        for (uint i = tid + 8; i < 32; i += 8) {
            m = min(m, smem_min[i]);
            mx = max(mx, smem_max[i]);
        }
        smem_min[tid] = m;
        smem_max[tid] = mx;
    }
    barrier();
    
    min_val = smem_min[0];
    max_val = smem_max[0];
}

// Quantize FP32 to INT8 symmetric
int quantize_symmetric(float val, float scale) {
    return int(clamp(round(val / scale), -127.0, 127.0));
}

// Quantize FP32 to INT8 asymmetric
int quantize_asymmetric(float val, float scale, int zero_point) {
    return int(clamp(round(val / scale) + zero_point, -128.0, 127.0));
}

// Pack 4 INT8 values into uint32
uint pack_int8(int v0, int v1, int v2, int v3) {
    return (uint(v0 & 0xFF) | 
            (uint(v1 & 0xFF) << 8) | 
            (uint(v2 & 0xFF) << 16) | 
            (uint(v3 & 0xFF) << 24));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    uint row_idx = wid;  // Each workgroup processes one row/token
    
    if (row_idx >= params.num_tokens) return;
    
    switch (OPERATION) {
        case 0: {
            // Per-row symmetric quantization
            float absmax = find_absmax(row_idx, tid);
            float scale = absmax / 127.0;
            
            if (tid == 0) {
                scales.data[row_idx] = scale;
            }
            
            // Quantize and pack
            for (uint i = tid; i < params.hidden_dim; i += WORKGROUP_X * 4) {
                // Process 4 elements per thread
                int q[4];
                for (uint j = 0; j < 4 && i + j < params.hidden_dim; j++) {
                    float val = input_fp32.data[row_idx * params.hidden_dim + i + j];
                    q[j] = quantize_symmetric(val, scale);
                }
                
                uint packed = pack_int8(q[0], q[1], q[2], q[3]);
                output_int8.data[(row_idx * params.hidden_dim + i) / 4] = packed;
            }
            break;
        }
        
        case 1: {
            // Per-row asymmetric quantization
            float min_val, max_val;
            find_minmax(row_idx, tid, min_val, max_val);
            
            float scale = (max_val - min_val) / 255.0;
            int zero_point = int(round(-min_val / scale)) - 128;
            
            if (tid == 0) {
                scales.data[row_idx] = scale;
                zero_points.data[row_idx] = zero_point;
            }
            barrier();
            
            float s = scales.data[row_idx];
            int zp = zero_points.data[row_idx];
            
            // Quantize
            for (uint i = tid; i < params.hidden_dim; i += WORKGROUP_X * 4) {
                int q[4];
                for (uint j = 0; j < 4 && i + j < params.hidden_dim; j++) {
                    float val = input_fp32.data[row_idx * params.hidden_dim + i + j];
                    q[j] = quantize_asymmetric(val, s, zp);
                }
                
                uint packed = pack_int8(q[0], q[1], q[2], q[3]);
                output_int8.data[(row_idx * params.hidden_dim + i) / 4] = packed;
            }
            break;
        }
        
        case 4: {
            // Dequantize INT8 back to FP32
            float scale = scales.data[row_idx];
            
            for (uint i = tid; i < params.hidden_dim; i += WORKGROUP_X) {
                uint packed_idx = (row_idx * params.hidden_dim + i) / 4;
                uint byte_idx = (i % 4);
                uint packed = output_int8.data[packed_idx];
                
                int val = int((packed >> (byte_idx * 8)) & 0xFFu);
                if (val > 127) val -= 256;
                
                float dequant = float(val) * scale;
                output_fp32.data[row_idx * params.hidden_dim + i] = dequant;
            }
            break;
        }
        
        default:
            break;
    }
}
