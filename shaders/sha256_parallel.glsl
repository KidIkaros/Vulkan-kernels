#version 450

// Parallel SHA-256 for batch hashing
// Each workgroup processes multiple hashes in parallel
// Optimized for GPU execution with shared memory for message schedule

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;
layout(constant_id = 0) const uint WORKGROUP_X = 64;
layout(constant_id = 1) const uint WORKGROUP_Y = 1;
layout(constant_id = 2) const uint WORKGROUP_Z = 1;

// SHA-256 constants
const uint K[64] = uint[](
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
);

// Initial hash values
const uint H0[8] = uint[](
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
);

// Right rotate
uint rotr(uint x, uint n) {
    return (x >> n) | (x << (32 - n));
}

// SHA-256 functions
uint ch(uint x, uint y, uint z) {
    return (x & y) ^ (~x & z);
}

uint maj(uint x, uint y, uint z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

uint ep0(uint x) {
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
}

uint ep1(uint x) {
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
}

uint sig0(uint x) {
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}

uint sig1(uint x) {
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

layout(set = 0, binding = 0) readonly buffer InputMessages {
    uint data[];
} input_messages;

layout(set = 0, binding = 1) writeonly buffer OutputHashes {
    uint data[];
} output_hashes;

layout(push_constant) uniform PushConstants {
    uint num_hashes;     // Total number of hashes to compute
    uint message_words;  // Words per message (16 for 512-bit block)
} params;

// Shared message schedule (64 words)
shared uint w_shared[64];

void sha256_transform(uint msg[16], inout uint h[8]) {
    // Initialize message schedule
    for (int i = 0; i < 16; i++) {
        w_shared[i] = msg[i];
    }

    // Extend message schedule
    for (int i = 16; i < 64; i++) {
        w_shared[i] = sig1(w_shared[i - 2]) + w_shared[i - 7] +
                      sig0(w_shared[i - 15]) + w_shared[i - 16];
    }

    // Initialize working variables
    uint a = h[0];
    uint b = h[1];
    uint c = h[2];
    uint d = h[3];
    uint e = h[4];
    uint f = h[5];
    uint g = h[6];
    uint h_ = h[7];

    // Main loop
    for (int i = 0; i < 64; i++) {
        uint t1 = h_ + ep1(e) + ch(e, f, g) + K[i] + w_shared[i];
        uint t2 = ep0(a) + maj(a, b, c);
        h_ = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    // Add compressed chunk to hash
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += h_;
}

void main() {
    uint hash_idx = gl_GlobalInvocationID.x;

    if (hash_idx >= params.num_hashes) return;

    // Initialize hash values
    uint h[8];
    for (int i = 0; i < 8; i++) {
        h[i] = H0[i];
    }

    // Load message
    uint msg[16];
    uint base_idx = hash_idx * params.message_words;
    for (int i = 0; i < 16; i++) {
        msg[i] = input_messages.data[base_idx + i];
    }

    // Transform
    sha256_transform(msg, h);

    // Store result (8 words = 256 bits)
    uint out_idx = hash_idx * 8;
    for (int i = 0; i < 8; i++) {
        output_hashes.data[out_idx + i] = h[i];
    }
}
