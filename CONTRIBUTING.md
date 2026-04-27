# Contributing to vulkan-kernels

Thank you for your interest in contributing to vulkan-kernels! This document provides guidelines and information for contributors.

## Development Setup

### Prerequisites

- Rust 1.75+ (see `rust-toolchain.toml` for exact version)
- Vulkan SDK 1.3+ (for runtime)
- GPU with Vulkan 1.0+ support (for GPU tests)
- For headless CI testing, mock runtime works without GPU

### Building

```bash
# Clone the repository
git clone https://github.com/origin/vulkan-kernels.git
cd vulkan-kernels

# Build with Ash backend
cargo build --features ash

# Build all examples
cargo build --features ash --examples

# Run tests (headless with mock runtime)
cargo test --features ash
```

### Running Examples

```bash
# Basic compute demo
cargo run --example basic_compute --features ash

# LLM inference simulation
cargo run --example llm_inference --features ash

# Procedural terrain generation
cargo run --example procedural_terrain --features ash
```

## Coding Standards

### Rust Code Style

- Follow standard Rust naming conventions
- Use `cargo fmt` for formatting
- Use `cargo clippy` for linting (zero warnings policy)
- Document all public APIs with rustdoc

### Vulkan Best Practices

- Always check for device capability support before using features
- Use pipeline caches for repeated kernel launches
- Properly synchronize with fences and semaphores
- Clean up all Vulkan resources (no leaks)

### Testing Requirements

- Add unit tests for new functionality
- Use mock runtime for tests that don't need GPU
- Add integration tests for GPU-specific features
- Maintain test coverage above 80%

## Pull Request Process

1. **Fork and Branch**: Create a feature branch from `develop`
2. **Code**: Implement your changes with tests
3. **Quality Checks**:
   ```bash
   cargo fmt -- --check
   cargo clippy --features ash -- -D warnings
   cargo test --features ash
   ```
4. **Documentation**: Update README, CHANGELOG, and API docs
5. **Submit PR**: Target the `develop` branch

### PR Checklist

- [ ] Code compiles without warnings
- [ ] All tests pass
- [ ] New functionality has tests
- [ ] Documentation is updated
- [ ] CHANGELOG.md is updated
- [ ] Commit messages are clear and descriptive

## Project Structure

```
vulkan-kernels/
├── src/
│   ├── api/           # Public API (matrix, crypto, image, llm)
│   ├── device/        # Device enumeration and capabilities
│   ├── fusion/        # Kernel fusion optimizer
│   ├── runtime/       # Runtime abstractions (ash, wgpu, mock)
│   ├── shader/        # Shader management and pipeline caching
│   └── lib.rs         # Library entry point
├── examples/          # Usage examples
├── tests/             # Integration tests
├── benches/           # Criterion benchmarks
└── .github/           # CI/CD workflows
```

## Adding New Kernels

1. **Define the API** in the appropriate `src/api/` module
2. **Implement the kernel** dispatch using `execute_kernel`
3. **Add tests** in the corresponding test file
4. **Update documentation** with usage examples
5. **Add to CHANGELOG**

### Kernel Implementation Pattern

```rust
pub fn my_kernel(
    &self,
    input: &Arc<dyn Buffer>,
    output: &Arc<dyn Buffer>,
    count: u64,
) -> Result<()> {
    #[repr(C)]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct PushConstants {
        count: u32,
    }

    let push_constants = PushConstants { count: count as u32 };
    let workgroup_size = WorkgroupSize::new_1d(256);
    let dispatch = DispatchSize::new_1d((count as u32 + 255) / 256);

    self.execute_kernel(
        "my_kernel",
        &[input.clone(), output.clone()],
        bytemuck::bytes_of(&push_constants),
        workgroup_size,
        dispatch,
    )
}
```

## Performance Guidelines

- Use workgroup sizes that are multiples of 32 (warp/wave size)
- Minimize buffer transfers between CPU and GPU
- Batch operations when possible
- Profile with vendor tools (NVIDIA Nsight, Radeon GPU Profiler)

## Security

- Never commit secrets, API keys, or credentials
- Validate all buffer bounds before GPU operations
- Report security vulnerabilities privately to maintainers

## Questions?

- Open an issue for bugs or feature requests
- Join discussions in GitHub Discussions
- Check existing examples for usage patterns

## License

By contributing, you agree that your contributions will be licensed under the MIT OR Apache-2.0 license.
