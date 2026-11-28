# Hardware Benchmark

Full source in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs). Run it with `cargo run --release --example benchmark`.

## What This Shows

- Switching hardware backends at runtime with `use_backend(...)`
- Separating one-time XLA compile time from steady-state execution time
- Verifying numerical parity between CPU and installed GPU or TPU accelerators

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50
```
