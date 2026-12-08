<p align="center">
  <!-- Logo concept swap: replace "cart" with "monolith", "prism" or "lanes" below (see assets/README.md) -->
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/perence-cart-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/perence-cart-light.svg">
    <img alt="Perence" src="assets/perence-cart-light.svg" height="72">
  </picture>
</p>

<p align="center">
Perence is an open source, MIT licensed inference engine for <code>Qwen4-35B-A3B-NVFP4</code> on NVIDIA Blackwell GPUs, written from scratch in Rust with custom CUDA kernels.
</p>

## Quick start

```bash
git clone https://github.com/PcificLtd/perence.git
cd perence

# Tests and lint run on any machine, no GPU needed
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

On a Linux host with a Blackwell GPU and the CUDA toolkit:

```bash
cargo build --release --workspace --features cuda

# DGX Spark GB10 (sm_121a)
nvcc -cubin -arch=sm_121a -O3 crates/qwen4-kernels/kernels/qwen4_sm121.cu -o target/qwen4_sm121.cubin

./target/release/qwen4_live_server \
  --host 0.0.0.0 \
  --port 8000 \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --cubin target/qwen4_sm121.cubin
```

More build options, server flags and supported hardware: [docs/BUILDING.md](docs/BUILDING.md).

## Benchmarks

Perence V12 vs Basalt v0.7.1 on two matched DGX Sparks: see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for where each engine is ahead.

## Docs

- [Building and running](docs/BUILDING.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [PCIFIC benchmark suite](benchmarks/README.md)
- [Experiment log](experiments/INDEX.md)

## Contributing

PRs, issues and discussions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Perence and the PCIFIC benchmark suite are licensed under the **MIT License**. See [LICENSE](LICENSE) for full text (Copyright (c) 2026 Pcific Marketplaces Ltd).
