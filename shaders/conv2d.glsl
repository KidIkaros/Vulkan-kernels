#version 450

// 2D convolution kernel
// Supports arbitrary kernel sizes with specialization constants
// Optimized for GPU with shared memory tiling

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 16;
layout(constant_id = 1) const uint WORKGROUP_Y = 16;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint KERNEL_H = 3;
layout(constant_id = 4) const uint KERNEL_W = 3;
layout(constant_id = 5) const uint PADDING_H = 1;
layout(constant_id = 6) const uint PADDING_W = 1;
layout(constant_id = 7) const uint STRIDE_H = 1;
layout(constant_id = 8) const uint STRIDE_W = 1;

// Shared memory tile (includes halo for kernel overlap)
// TILE_H = WORKGROUP_Y * STRIDE_H + 2 * PADDING_H + KERNEL_H - 1
// TILE_W = WORKGROUP_X * STRIDE_W + 2 * PADDING_W + KERNEL_W - 1
const uint TILE_H = WORKGROUP_Y * STRIDE_H + 2 * PADDING_H + KERNEL_H - 1;
const uint TILE_W = WORKGROUP_X * STRIDE_W + 2 * PADDING_W + KERNEL_W - 1;

layout(set = 0, binding = 0) readonly buffer InputImage {
    float data[];
} input_image;

layout(set = 0, binding = 1) readonly buffer Kernel {
    float data[];
} kernel;

layout(set = 0, binding = 2) writeonly buffer OutputImage {
    float data[];
} output_image;

layout(push_constant) uniform PushConstants {
    uint batch_size;
    uint in_channels;
    uint out_channels;
    uint in_height;
    uint in_width;
    uint out_height;
    uint out_width;
    uint groups;
    float alpha; // Output scale
    float beta;  // Bias addition
} params;

// Shared memory tile for input
shared float tile[TILE_H][TILE_W];

// Helper: Get input index
uint input_idx(uint b, uint c, uint h, uint w) {
    return ((b * params.in_channels + c) * params.in_height + h) * params.in_width + w;
}

// Helper: Get kernel index
uint kernel_idx(uint oc, uint ic, uint kh, uint kw) {
    return ((oc * (params.in_channels / params.groups) + ic) * KERNEL_H + kh) * KERNEL_W + kw;
}

// Helper: Get output index
uint output_idx(uint b, uint c, uint h, uint w) {
    return ((b * params.out_channels + c) * params.out_height + h) * params.out_width + w;
}

void main() {
    uint out_x = gl_GlobalInvocationID.x;
    uint out_y = gl_GlobalInvocationID.y;
    uint out_c = gl_GlobalInvocationID.z;

    uint local_x = gl_LocalInvocationID.x;
    uint local_y = gl_LocalInvocationID.y;

    // Early exit if out of bounds
    if (out_x >= params.out_width || out_y >= params.out_height || out_c >= params.out_channels)
        return;

    // Calculate group
    uint group = out_c / (params.out_channels / params.groups);
    uint channel_in_group = out_c % (params.out_channels / params.groups);

    // Base input position (top-left of kernel footprint)
    int in_y_base = int(out_y * STRIDE_H) - int(PADDING_H);
    int in_x_base = int(out_x * STRIDE_W) - int(PADDING_W);

    // Load input tile into shared memory
    // Each thread loads multiple elements if needed
    for (uint y = local_y; y < TILE_H; y += WORKGROUP_Y) {
        for (uint x = local_x; x < TILE_W; x += WORKGROUP_X) {
            int in_y = in_y_base + int(y);
            int in_x = in_x_base + int(x);

            // Clamp to valid input region
            in_y = clamp(in_y, 0, int(params.in_height) - 1);
            in_x = clamp(in_x, 0, int(params.in_width) - 1);

            // For simplicity, use first input channel (channels processed sequentially below)
            tile[y][x] = input_image.data[input_idx(0, group * (params.in_channels / params.groups), uint(in_y), uint(in_x))];
        }
    }

    barrier();

    // Compute convolution
    float sum = 0.0;

    // Loop over input channels in this group
    for (uint in_c = 0; in_c < params.in_channels / params.groups; in_c++) {
        // Reload tile for this channel
        for (uint y = local_y; y < TILE_H; y += WORKGROUP_Y) {
            for (uint x = local_x; x < TILE_W; x += WORKGROUP_X) {
                int in_y = in_y_base + int(y);
                int in_x = in_x_base + int(x);
                in_y = clamp(in_y, 0, int(params.in_height) - 1);
                in_x = clamp(in_x, 0, int(params.in_width) - 1);

                tile[y][x] = input_image.data[input_idx(0, group * (params.in_channels / params.groups) + in_c, uint(in_y), uint(in_x))];
            }
        }

        barrier();

        // Apply kernel
        for (uint ky = 0; ky < KERNEL_H; ky++) {
            for (uint kx = 0; kx < KERNEL_W; kx++) {
                float k_val = kernel.data[kernel_idx(out_c, in_c, ky, kx)];
                float i_val = tile[local_y * STRIDE_H + ky][local_x * STRIDE_W + kx];
                sum += i_val * k_val;
            }
        }

        barrier();
    }

    // Apply alpha and beta, store result
    float result = params.alpha * sum + params.beta;
    output_image.data[output_idx(0, out_c, out_y, out_x)] = result;
}
