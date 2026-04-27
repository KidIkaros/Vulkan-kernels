//! Code generation for fused kernels
//!
//! Generates GLSL code for fused operations.

use crate::fusion::FusedKernel;

/// Generate GLSL code for a fused kernel
pub fn generate_fused_kernel(kernel: &FusedKernel) -> String {
    let mut code = String::new();

    // Header
    code.push_str("#version 450\n\n");

    // Workgroup size
    code.push_str(&format!(
        "layout(local_size_x = {}, local_size_y = {}, local_size_z = {}) in;\n\n",
        kernel.workgroup_size.x,
        kernel.workgroup_size.y,
        kernel.workgroup_size.z
    ));

    // Buffer bindings would be generated here
    // For now, just emit placeholders
    for (i, _) in kernel.buffers.iter().enumerate() {
        code.push_str(&format!(
            "layout(set = 0, binding = {}) buffer Buffer{} {{\n",
            i, i
        ));
        code.push_str("    float data[];\n");
        code.push_str(&format!("}} buffer_{};\n\n", i));
    }

    // Push constants
    if !kernel.push_constants.is_empty() {
        code.push_str("layout(push_constant) uniform PushConstants {\n");
        code.push_str("    // Generated from kernel spec\n");
        code.push_str("} params;\n\n");
    }

    // Main function
    code.push_str("void main() {\n");
    code.push_str("    uint idx = gl_GlobalInvocationID.x;\n");
    code.push_str("    // Fused operations would be inserted here\n");
    code.push_str("}\n");

    code
}

/// Generate specialization constant declarations
pub fn generate_spec_constants(spec_values: &[(u32, u32)]) -> String {
    let mut code = String::new();

    for (id, value) in spec_values {
        code.push_str(&format!(
            "layout(constant_id = {}) const uint SPEC_{} = {};\n",
            id, id, value
        ));
    }

    code
}
