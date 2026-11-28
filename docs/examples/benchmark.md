# Hardware Benchmark

Full source in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs) and cross-framework runner in [`benchmark.sh`](https://github.com/HenryNdubuaku/jacobi/blob/main/benchmark.sh). Run it with `cargo run --release --example benchmark`.

## What This Shows

- Switching hardware backends at runtime with `use_backend(...)`
- Separating one-time XLA compile time from steady-state execution time
- Verifying numerical parity across CPU, accelerators, JAX, and PyTorch

## Reference Results

200 full-batch training steps of a `1-1024-1024-1` tanh network on 2,048 points of `sin(x)` (`f32`), median of 5 runs after 1 warm-up. All frameworks start from identical weights and produce identical losses (`0.3586 -> 0.0133`).

| Hardware | Framework | Backend | Loss | Median Time |
| --- | --- | --- | --- | --- |
| NVIDIA B200 | Jacobi 0.1.0 (`jit` + `for_loop`) | CUDA | `0.3586 -> 0.0133` | `0.0175s` |
| NVIDIA B200 | JAX 0.11.1 (`jax.jit` + `fori_loop`) | CUDA | `0.3586 -> 0.0133` | `0.0175s` |
| Apple M5 Max | Jacobi 0.1.0 (`jit` + `for_loop`) | Metal | `0.3586 -> 0.0133` | `0.29s` |
| Apple M5 Max | PyTorch 2.15.0 (eager) | MPS | `0.3586 -> 0.0133` | `0.31s` |
| Apple M5 Max | JAX 0.12.1 (`jax.jit` + `fori_loop`) | CPU | `0.3586 -> 0.0133` | `1.22s` |
| Apple M5 Max | Jacobi 0.1.0 (`jit` + `for_loop`) | CPU | `0.3586 -> 0.0133` | `1.58s` |
| Apple M5 Max | PyTorch 2.15.0 (eager) | CPU | `0.3586 -> 0.0133` | `2.23s` |
| Linux x86_64 | Jacobi 0.1.0 (`jit` + `for_loop`) | CPU | `0.3586 -> 0.0133` | `2.66s` |
| Linux x86_64 | JAX 0.11.1 (`jax.jit` + `fori_loop`) | CPU | `0.3586 -> 0.0133` | `2.67s` |

At 2,000 steps on NVIDIA B200 (loss `0.3586 -> 0.0006`), Jacobi runs in `0.1726s` and JAX runs in `0.1716s`.

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
