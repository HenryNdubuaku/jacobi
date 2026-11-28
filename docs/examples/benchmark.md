# Hardware Benchmark

Full source in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs) and cross-framework runner in [`benchmark.sh`](https://github.com/HenryNdubuaku/jacobi/blob/main/benchmark.sh). Run it with `cargo run --release --example benchmark`.

## What This Shows

- Switching hardware backends at runtime with `use_backend(...)`
- Separating one-time XLA compile time from steady-state execution time
- Verifying numerical parity across CPU, accelerators, JAX, and PyTorch

## Reference Results (Apple M5 Max)

200 full-batch training steps of a `1-1024-1024-1` tanh network on 2,048 points of `sin(x)` (`f32`), median of 5 runs after 1 warm-up on Apple M5 Max (36 GB). All frameworks start from identical weights and produce identical losses (`0.3586 -> 0.0133`).

| Framework | Backend | Loss | Median Time |
| --- | --- | --- | --- |
| Jacobi 0.1.0 (`jit` + `for_loop`) | Metal (experimental) | `0.3586 -> 0.0133` | `0.29s` |
| PyTorch 2.15.0 (eager) | MPS | `0.3586 -> 0.0133` | `0.31s` |
| JAX 0.12.1 (`jax.jit` + `fori_loop`) | CPU | `0.3586 -> 0.0133` | `1.22s` |
| Jacobi 0.1.0 (`jit` + `for_loop`) | CPU | `0.3586 -> 0.0133` | `1.58s` |
| PyTorch 2.15.0 (eager) | CPU | `0.3586 -> 0.0133` | `2.23s` |

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
