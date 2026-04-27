# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Mock runtime for headless testing without GPU hardware
- Comprehensive test suite for runtime, buffer operations
- CI/CD pipeline with GitHub Actions
- Documentation for all public APIs

## [0.1.0] - 2026-04-27

### Added
- Initial release with core Vulkan compute functionality
- **Matrix Operations**: GEMM, batch matmul, vector operations with tiled implementation
- **Cryptographic Primitives**: Parallel SHA-256, Merkle tree, field arithmetic (add/mul/montgomery)
- **Image Processing**: 2D convolution, Gaussian blur, Sobel filters, channel extract/combine
- **LLM Kernels**: Flash Attention, RMSNorm (fused with residual), RoPE, activations (GELU, SiLU, ReLU), softmax, sampling
- **Fusion Engine**: Pattern detection for transformer blocks, aggressive fusion optimizer
- **Dual Backend Support**: Ash (Vulkan) and WGPU runtimes
- **Buffer Management**: Host-visible and device-local memory with proper lifecycle
- **Examples**: Procedural terrain, particle physics, AI pathfinding, basic compute, LLM inference
- **Platform Support**: Desktop (dedicated GPUs) and Mobile (Android via WGPU)
- **Quality Tools**: cargo clippy integration, complexity checks

### Technical Details
- Vulkan 1.0+ compatibility (universal GPU support)
- Subgroup operations for wave-level parallelism
- Memory alignment for coalesced access patterns
- Pipeline caching for repeated kernel launches
- Specialization constants for kernel parameterization

[Unreleased]: https://github.com/origin/vulkan-kernels/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/origin/vulkan-kernels/releases/tag/v0.1.0
