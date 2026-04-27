#version 450

// Generic element-wise fused operations kernel
// Supports multiple operations selectable via specialization constant
//
// Operations:
// 0: copy (C = A)
// 1: add (C = A + B)
// 2: mul (C = A * B)
// 3: sub (C = A - B)
// 4: div (C = A / B)
// 5: fma (C = A * B + C)
// 6: scale (C = alpha * A)
// 7: relu (C = max(0, A))
// 8: tanh (C = tanh(A))
// 9: sigmoid (C = 1/(1+exp(-A)))
// 10: gelu (C = A * 0.5 * (1 + tanh(sqrt(2/π) * (A + 0.044715 * A^3))))
// 11: square (C = A * A)
// 12: sqrt (C = sqrt(A))
// 13: exp (C = exp(A))
// 14: log (C = log(A))
// 15: abs (C = abs(A))

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint OPERATION = 0;

layout(set = 0, binding = 0) readonly buffer BufferA {
    float data[];
} buffer_a;

layout(set = 0, binding = 1) readonly buffer BufferB {
    float data[];
} buffer_b;

layout(set = 0, binding = 2) readonly buffer BufferC {
    float data[];
} buffer_c;

layout(set = 0, binding = 3) buffer BufferOut {
    float data[];
} buffer_out;

layout(push_constant) uniform PushConstants {
    uint count;      // Number of elements
    float alpha;     // Scale factor
    float beta;      // Secondary factor
} params;

const float PI = 3.14159265359;
const float GELU_COEF = 0.044715;
const float SQRT_2_OVER_PI = 0.7978845608;

void main() {
    uint idx = gl_GlobalInvocationID.x;

    if (idx >= params.count) return;

    float a = buffer_a.data[idx];
    float b = 0.0;
    float c = 0.0;

    // Load additional operands if needed
    if (OPERATION == 1 || OPERATION == 2 || OPERATION == 3 ||
        OPERATION == 4 || OPERATION == 5) {
        b = buffer_b.data[idx];
    }

    if (OPERATION == 5) {
        c = buffer_c.data[idx];
    }

    float result = 0.0;

    switch (OPERATION) {
        case 0: // copy
            result = a;
            break;
        case 1: // add
            result = a + b;
            break;
        case 2: // mul
            result = a * b;
            break;
        case 3: // sub
            result = a - b;
            break;
        case 4: // div
            result = a / b;
            break;
        case 5: // fma
            result = a * b + c;
            break;
        case 6: // scale
            result = params.alpha * a;
            break;
        case 7: // relu
            result = max(0.0, a);
            break;
        case 8: // tanh
            result = tanh(a);
            break;
        case 9: // sigmoid
            result = 1.0 / (1.0 + exp(-a));
            break;
        case 10: // gelu
            result = a * 0.5 * (1.0 + tanh(SQRT_2_OVER_PI * (a + GELU_COEF * a * a * a)));
            break;
        case 11: // square
            result = a * a;
            break;
        case 12: // sqrt
            result = sqrt(a);
            break;
        case 13: // exp
            result = exp(a);
            break;
        case 14: // log
            result = log(a);
            break;
        case 15: // abs
            result = abs(a);
            break;
        default:
            result = a;
    }

    buffer_out.data[idx] = result;
}
