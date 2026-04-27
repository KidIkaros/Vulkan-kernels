#version 450

// Advanced Activation Functions for Transformers
// Including SiLU/SwiGLU, GELU approximations, and fused variants
//
// Operations (via specialization constant):
// 0: SiLU (Sigmoid Linear Unit) = x * sigmoid(x)
// 1: SwiGLU = SiLU(gate) * up  (fused gate-up projection)
// 2: GELU tanh approximation
// 3: GELU sigmoid approximation (faster)
// 4: QuickGELU (piecewise linear, very fast)
// 5: Fused: linear → activation → multiply (for FFN)
// 6: GLU (Gated Linear Unit): gate * value
// 7: Bilinear: x * y (for fused ops)

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 256;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;
layout(constant_id = 3) const uint OPERATION = 0;
layout(constant_id = 4) const uint HIDDEN_DIM = 4096;
layout(constant_id = 5) const uint INTERMEDIATE_DIM = 11008; // 4096 * 2.6875 (Llama ratio)

// Input buffers
layout(set = 0, binding = 0) readonly buffer InputX {
    float data[];
} input_x;

layout(set = 0, binding = 1) readonly buffer InputY {
    float data[];
} input_y;  // For bilinear/SwiGLU second input

layout(set = 0, binding = 2) readonly buffer Gate {
    float data[];
} gate;  // For SwiGLU/GLU gating

layout(set = 0, binding = 3) writeonly buffer Output {
    float data[];
} output;

// Push constants
layout(push_constant) uniform PushConstants {
    uint num_tokens;      // Total tokens to process
    uint hidden_dim;      // Hidden dimension
    uint intermediate_dim; // For FFN expansion
    float scale;          // Optional scale factor
} params;

// Sigmoid function
float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

// SiLU (Sigmoid Linear Unit)
float silu(float x) {
    return x * sigmoid(x);
}

// GELU using tanh approximation (HuggingFace default)
// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
float gelu_tanh(float x) {
    const float sqrt_2_over_pi = 0.7978845608;
    const float coef = 0.044715;
    float x_cubed = x * x * x;
    float inner = sqrt_2_over_pi * (x + coef * x_cubed);
    return 0.5 * x * (1.0 + tanh(inner));
}

// GELU using sigmoid approximation (slightly faster, very close)
float gelu_sigmoid(float x) {
    const float sqrt_2_over_pi = 0.7978845608;
    return x * sigmoid(1.702 * x);
}

// QuickGELU - piecewise linear approximation (fastest)
// Used in some production models like Stable Diffusion
float quick_gelu(float x) {
    return x * sigmoid(1.702 * x);  // Same as gelu_sigmoid but with intention of speed
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint wid = gl_WorkGroupID.x;
    
    // Each thread processes one element
    uint total_elements = params.num_tokens * params.hidden_dim;
    
    for (uint idx = wid * WORKGROUP_X + tid; idx < total_elements; idx += WORKGROUP_X) {
        uint token_idx = idx / params.hidden_dim;
        uint dim_idx = idx % params.hidden_dim;
        
        float result = 0.0;
        
        switch (OPERATION) {
            case 0: {
                // SiLU: x * sigmoid(x)
                float x = input_x.data[idx];
                result = silu(x);
                break;
            }
            
            case 1: {
                // SwiGLU: SiLU(gate) * up
                // For FFN: gate_proj(x) gives gate, up_proj(x) gives up
                // This assumes gate and up are already computed
                float g = gate.data[idx];
                float u = input_x.data[idx];  // up projection
                result = silu(g) * u;
                break;
            }
            
            case 2: {
                // GELU tanh approximation
                float x = input_x.data[idx];
                result = gelu_tanh(x);
                break;
            }
            
            case 3: {
                // GELU sigmoid approximation (fast GELU)
                float x = input_x.data[idx];
                result = gelu_sigmoid(x);
                break;
            }
            
            case 4: {
                // QuickGELU (fastest)
                float x = input_x.data[idx];
                result = quick_gelu(x);
                break;
            }
            
            case 5: {
                // Fused: x * y (bilinear, for elementwise multiply after activation)
                float x = input_x.data[idx];
                float y = input_y.data[idx];
                result = x * y;
                break;
            }
            
            case 6: {
                // GLU (Gated Linear Unit): gate * value
                // gate = sigmoid(gate_input), value = input
                float g = sigmoid(gate.data[idx]);
                float v = input_x.data[idx];
                result = g * v;
                break;
            }
            
            case 7: {
                // Bilinear with scale: (x * y) * scale
                float x = input_x.data[idx];
                float y = input_y.data[idx];
                result = x * y * params.scale;
                break;
            }
            
            default: {
                result = input_x.data[idx];
            }
        }
        
        output.data[idx] = result;
    }
}
