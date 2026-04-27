#version 450

// KV Cache Management Kernels
// Optimized for transformer incremental decoding
//
// Operations:
// 0: Cache update (append new K/V to cache)
// 1: Cache compaction (remove invalid entries for speculative decoding)
// 2: Cache reorder (for beam search)
// 3: Multi-query attention cache expansion (broadcast to multiple heads)

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint HEAD_DIM = 64;
layout(constant_id = 4) const uint OPERATION = 0;

// Buffers
layout(set = 0, binding = 0) readonly buffer NewKV {
    float data[];
} new_kv;

layout(set = 0, binding = 1) buffer Cache {
    float data[];
} cache;

layout(set = 0, binding = 2) readonly buffer CacheIndices {
    uint data[];
} cache_indices;  // For compaction/reorder

layout(set = 0, binding = 3) readonly buffer CacheConfig {
    uint max_seq_len;
    uint current_len;
    uint num_heads;
    uint batch_size;
    uint head_stride;
    uint batch_stride;
} config;

// Push constants for dynamic update
layout(push_constant) uniform PushConstants {
    uint new_tokens;      // Number of new tokens to append
    uint is_key;          // 0 = Value, 1 = Key
    uint operation;       // Override specialization constant
} params;

// Operation 0: Append new K/V to cache
void cache_update(uint tid, uint wid) {
    uint num_new = params.new_tokens;
    uint cache_len = config.current_len;
    uint total_elements = config.batch_size * config.num_heads * num_new * HEAD_DIM;
    
    for (uint idx = wid * WORKGROUP_X + tid; idx < total_elements; idx += WORKGROUP_X) {
        // Decode indices
        uint d = idx % HEAD_DIM;
        uint t = (idx / HEAD_DIM) % num_new;
        uint h = (idx / (HEAD_DIM * num_new)) % config.num_heads;
        uint b = idx / (HEAD_DIM * num_new * config.num_heads);
        
        // Source: new_kv at position t
        uint src_offset = ((b * config.num_heads + h) * num_new + t) * HEAD_DIM + d;
        
        // Dest: cache at position cache_len + t
        uint dst_offset = ((b * config.num_heads + h) * config.max_seq_len + cache_len + t) * HEAD_DIM + d;
        
        cache.data[dst_offset] = new_kv.data[src_offset];
    }
}

// Operation 1: Cache compaction (remove rejected tokens from speculative decoding)
void cache_compaction(uint tid, uint wid) {
    uint cache_len = config.current_len;
    uint valid_tokens = params.new_tokens;  // Number of accepted tokens
    
    // Copy valid entries to compact the cache
    uint total_elements = config.batch_size * config.num_heads * cache_len * HEAD_DIM;
    
    for (uint idx = wid * WORKGROUP_X + tid; idx < total_elements; idx += WORKGROUP_X) {
        // Use cache_indices to map old positions to new positions
        uint old_pos = idx / (config.num_heads * HEAD_DIM);
        uint new_pos = cache_indices.data[old_pos];
        
        if (new_pos != 0xFFFFFFFFu) {  // Valid mapping
            uint offset_in_seq = idx % (config.num_heads * HEAD_DIM);
            uint dst_idx = new_pos * config.num_heads * HEAD_DIM + offset_in_seq;
            
            cache.data[dst_idx] = cache.data[idx];
        }
    }
}

// Operation 2: Cache reorder (for beam search)
void cache_reorder(uint tid, uint wid) {
    uint cache_len = config.current_len;
    uint total_elements = config.batch_size * config.num_heads * cache_len * HEAD_DIM;
    
    // Temporary storage in shared memory for small caches
    // For large caches, we do in-place reorder with index mapping
    
    for (uint idx = wid * WORKGROUP_X + tid; idx < total_elements; idx += WORKGROUP_X) {
        uint old_batch = idx / (config.num_heads * cache_len * HEAD_DIM);
        uint new_batch = cache_indices.data[old_batch];
        
        if (new_batch != old_batch) {
            uint offset = idx % (config.num_heads * cache_len * HEAD_DIM);
            uint src_idx = ((old_batch * config.num_heads * cache_len) + offset) * HEAD_DIM + (idx % HEAD_DIM);
            uint dst_idx = ((new_batch * config.num_heads * cache_len) + offset) * HEAD_DIM + (idx % HEAD_DIM);
            
            // Read from source, write to dest
            float val = cache.data[src_idx];
            cache.data[dst_idx] = val;
        }
    }
}

// Operation 3: Multi-query attention (MQA) / Grouped-query attention (GQA)
// Broadcast single key/value head to multiple query heads
void mqa_broadcast(uint tid, uint wid) {
    uint num_query_heads = config.num_heads;
    uint num_kv_heads = params.new_tokens;  // New tokens = num kv heads here
    uint heads_per_group = num_query_heads / num_kv_heads;
    
    uint cache_len = config.current_len;
    uint total_elements = config.batch_size * num_query_heads * cache_len * HEAD_DIM;
    
    for (uint idx = wid * WORKGROUP_X + tid; idx < total_elements; idx += WORKGROUP_X) {
        uint d = idx % HEAD_DIM;
        uint pos = (idx / HEAD_DIM) % cache_len;
        uint q_head = (idx / (HEAD_DIM * cache_len)) % num_query_heads;
        uint b = idx / (HEAD_DIM * cache_len * num_query_heads);
        
        // Map query head to KV head
        uint kv_head = q_head / heads_per_group;
        
        // Load from KV cache
        uint kv_offset = ((b * num_kv_heads + kv_head) * config.max_seq_len + pos) * HEAD_DIM + d;
        
        // Store to expanded view (in-place or separate)
        uint expanded_offset = ((b * num_query_heads + q_head) * config.max_seq_len + pos) * HEAD_DIM + d;
        
        cache.data[expanded_offset] = cache.data[kv_offset];
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    
    uint op = (OPERATION != 0) ? OPERATION : params.operation;
    
    switch (op) {
        case 0:
            cache_update(tid, wid);
            break;
        case 1:
            cache_compaction(tid, wid);
            break;
        case 2:
            cache_reorder(tid, wid);
            break;
        case 3:
            mqa_broadcast(tid, wid);
            break;
    }
}
