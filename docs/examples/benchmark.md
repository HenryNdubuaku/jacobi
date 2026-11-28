# Hardware Benchmark

Full source in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs) and cross-framework runner in [`benchmark.sh`](https://github.com/HenryNdubuaku/jacobi/blob/main/benchmark.sh). Run it with `cargo run --release --example benchmark`.

## What This Shows

- Switching hardware backends at runtime with `use_backend(...)`
- Separating one-time XLA compile time from steady-state execution time
- Verifying numerical parity across CPU, accelerators, JAX, and PyTorch

## Reference Results

200 full-batch training steps of a `1-1024-1024-1` tanh network on 2,048 points of `sin(x)` (`f32`), median of 5 runs after 1 warm-up. All frameworks start from identical weights and produce identical losses (`0.3586 -> 0.0133`).

| Framework | Nvidia B300 | Nvidia B300 CPU | Nvidia B200 | Nvidia B200 CPU | Apple M5 Max GPU | Apple M5 Max CPU |
| --- | --- | --- | --- | --- | --- | --- |
| **Jacobi 0.1.0 (`jit` + `for_loop`)** | **`0.0139s`** | `8.07s` | **`0.0175s`** | **`2.66s`** | `0.29s` | `1.58s` |
| **JAX 0.12.1 (`jax.jit` + `fori_loop`)** | `0.0147s` | **`3.31s`** | **`0.0175s`** | `2.67s` | `N/A` | **`1.22s`** |
| **PyTorch 2.15.0 (eager)** | `0.0856s` | `24.29s` | `0.1042s` | `2.73s` | `0.31s` | `2.23s` |
| **Burn 0.22.1** | `0.3168s` | `46.68s` | `0.3480s` | `51.34s` | `0.63s` | `26.63s` |
| **dfdx 0.13.0** | `0.1054s` | `15.07s` | `0.1164s` | `24.14s` | `N/A` | `19.25s` |
| **MLX 0.32.5** | `N/A` | `677.31s` | `0.0639s` | `692.62s` | **`0.15s`** | `3.86s` |

JAX ran `0.12.1` on Nvidia B300 and Apple M5 Max, and `0.11.1` on Nvidia B200. `N/A` marks unsupported backends (`jax-metal 0.1.1` with JAX 0.12, `dfdx 0.13.0` on Metal, and `mlx-cuda-13 0.32.5` on B300 `sm_103`). MLX CPU on Linux x86_64 reflects 1 timed run. At 2,000 steps on Nvidia B200 (loss `0.3586 -> 0.0006`), Jacobi runs in `0.1726s` and JAX runs in `0.1716s`.

## Distributed Cluster Benchmarks

Measured directly in Jacobi using `pmap`, `shard_map`, and AOT `compile_for` with [`examples/inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs) and [`examples/deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs).

| Model / Workload | Hardware | Setup | Median Latency | Throughput | Peak Memory / GPU |
| --- | --- | --- | --- | --- | --- |
| 200-step MLP (2,048 pts/step) | 1x RTX PRO 6000 MIG 24GB | Single GPU | `0.1159s` | 1.0x baseline | `< 1 GB` |
| 200-step MLP (32,768 pts/step) | 16x RTX PRO 6000 MIG 24GB | `pmap` DP=16 | `0.2098s` | 8.8x throughput | `< 1 GB` |
| **Inkling-2-Mini (25.85B, 48 logical layers)** | 4x RTX PRO 6000 MIG 24GB | `EP=4`, `b=1, s=64` | `0.3456s` | `185.2 tok/s` | `14.23 GB` |
| **Inkling-2-Mini (25.85B, 48 logical layers)** | 8x RTX PRO 6000 MIG 24GB | `EP=8`, `b=1, s=64` | `0.0725s` | `883.0 tok/s` | `7.38 GB` |
| **Inkling-2-Mini (25.85B, 48 logical layers)** | 16x RTX PRO 6000 MIG 24GB | `EP=16`, `b=1, s=64` | `0.0452s` | `1,415.7 tok/s` | `4.16 GB` |
| **Inkling-2-Mini (25.85B, 48 logical layers)** | 16x RTX PRO 6000 MIG 24GB | `EP=16`, `b=4, s=128` | `0.1341s` | `3,818.3 tok/s` | `5.43 GB` |
| **Inkling-2-Mini (25.85B, BF16 train step)** | 16x RTX PRO 6000 MIG 24GB | `EP=16`, fwd+bwd+SGD | `0.3438s` | `186.2 tok/s` | `4.16 GB` fwd |
| **DeepSeek-V4-Flash (282.64B, 43 layers, FP8)** | 16x RTX PRO 6000 MIG 24GB | `TP+EP=16`, `b=1, s=64` | `0.1087s` | `588.7 tok/s` | `18.72 GB` |
| **DeepSeek-V4-Flash (282.64B, 43 layers, FP8)** | 16x RTX PRO 6000 MIG 24GB | `TP+EP=16`, `b=1, s=1` | `0.0696s` | `14.4 tok/s` | `18.61 GB` |
| **DeepSeek-V4-Flash (8 layers, 53.45B FP8)** | 1x Nvidia H100 80GB | Sparse top-6, `s=1` | `0.0049s` | `205.3 tok/s` (`0.61 ms/L`) | `55.52 GB` |
| **DeepSeek-V4-Flash (8 layers, 53.45B FP8)** | 1x Nvidia H100 80GB | Tiled prefill, `s=64` | `0.1216s` | `526.5 tok/s` (`15.20 ms/L`) | `61.97 GB` |

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
