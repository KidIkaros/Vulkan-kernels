#version 450

// Tiled GEMM kernel with shared memory
// Supports C = A * B + C (accumulate mode) or C = A * B
//
// Specialization constants for tuning:
// - WORKGROUP_X, WORKGROUP_Y: workgroup dimensions (default 16x16)
// - TILE_M, TILE_N: tile dimensions (default 32x32)
// - TILE_K: K-dimension tile (default 32)

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 16;
layout(constant_id = 1) const uint WORKGROUP_Y = 16;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint TILE_M = 32;
layout(constant_id = 4) const uint TILE_N = 32;
layout(constant_id = 5) const uint TILE_K = 32;

layout(set = 0, binding = 0) readonly buffer MatrixA {
    float data[];
} matrix_a;

layout(set = 0, binding = 1) readonly buffer MatrixB {
    float data[];
} matrix_b;

layout(set = 0, binding = 2) buffer MatrixC {
    float data[];
} matrix_c;

// Uniforms
layout(push_constant) uniform PushConstants {
    uint M;      // Rows of A and C
    uint N;      // Cols of B and C
    uint K;      // Cols of A and rows of B
    uint lda;    // Leading dimension of A
    uint ldb;    // Leading dimension of B
    uint ldc;    // Leading dimension of C
    float alpha; // Scale for A*B
    float beta;  // Scale for C (0.0 for overwrite)
} params;

// Shared memory tiles
shared float tile_A[TILE_M][TILE_K];
shared float tile_B[TILE_K][TILE_N];

void main() {
    uint row = gl_GlobalInvocationID.x;
    uint col = gl_GlobalInvocationID.y;

    uint local_row = gl_LocalInvocationID.x;
    uint local_col = gl_LocalInvocationID.y;

    uint wg_rows = WORKGROUP_X * (TILE_M / WORKGROUP_X);
    uint wg_cols = WORKGROUP_Y * (TILE_N / WORKGROUP_Y);

    float acc = 0.0;

    // Loop over K dimension in tiles
    for (uint tile_k = 0; tile_k < params.K; tile_k += TILE_K) {
        // Load tile of A into shared memory
        // Each thread loads multiple elements
        for (uint r = local_row; r < TILE_M; r += WORKGROUP_X) {
            for (uint c = local_col; c < TILE_K; c += WORKGROUP_Y) {
                uint global_row = (gl_WorkGroupID.x * TILE_M) + r;
                uint global_col = tile_k + c;

                if (global_row < params.M && global_col < params.K) {
                    tile_A[r][c] = matrix_a.data[global_row * params.lda + global_col];
                } else {
                    tile_A[r][c] = 0.0;
                }
            }
        }

        // Load tile of B into shared memory
        for (uint r = local_row; r < TILE_K; r += WORKGROUP_X) {
            for (uint c = local_col; c < TILE_N; c += WORKGROUP_Y) {
                uint global_row = tile_k + r;
                uint global_col = (gl_WorkGroupID.y * TILE_N) + c;

                if (global_row < params.K && global_col < params.N) {
                    tile_B[r][c] = matrix_b.data[global_row * params.ldb + global_col];
                } else {
                    tile_B[r][c] = 0.0;
                }
            }
        }

        barrier();

        // Compute partial dot products
        uint k_max = min(TILE_K, params.K - tile_k);
        for (uint k = 0; k < k_max; k++) {
            // Find our position within the tile
            uint tile_row = local_row + (gl_LocalInvocationID.x / WORKGROUP_X) * WORKGROUP_X;
            uint tile_col = local_col + (gl_LocalInvocationID.y / WORKGROUP_Y) * WORKGROUP_Y;

            if (tile_row < TILE_M && tile_col < TILE_N) {
                acc += tile_A[tile_row][k] * tile_B[k][tile_col];
            }
        }

        barrier();
    }

    // Write result
    if (row < params.M && col < params.N) {
        uint c_idx = row * params.ldc + col;
        float result = params.alpha * acc;

        if (params.beta != 0.0) {
            result += params.beta * matrix_c.data[c_idx];
        }

        matrix_c.data[c_idx] = result;
    }
}
