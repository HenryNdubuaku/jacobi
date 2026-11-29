# Hardware Benchmark

Full source in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs) and cross-framework runner in [`benchmark.sh`](https://github.com/HenryNdubuaku/jacobi/blob/main/benchmark.sh). Run it with `cargo run --release --example benchmark`.

## What This Shows

- Switching hardware backends at runtime with `use_backend(...)`
- Separating one-time XLA compile time from steady-state execution time
- Verifying numerical parity across CPU, accelerators, JAX, and PyTorch

## Reference Results

All frameworks train the same `1-1024-1024-1` tanh network for 200 full-batch steps on 2,048 points of `sin(x)` in `f32`, reporting the median of 5 runs after 1 warm-up with identical initial weights and matching convergence (`0.3586 -> 0.0133` for full-rank training, `0.3586 -> 0.0098` for `efficient_grad`). Reproduce with `./benchmark.sh`. JAX ran `0.12.1` on B300 and M5 Max and `0.11.1` on B200. `N/A` marks unsupported backends (`jax-metal` on JAX 0.12, `dfdx` on Metal, `mlx-cuda-13` on B300 `sm_103`).

| Framework | Nvidia B300 | Nvidia B300 CPU | Nvidia B200 | Nvidia B200 CPU | Apple M5 Max GPU | Apple M5 Max CPU |
| --- | --- | --- | --- | --- | --- | --- |
| **Jacobi 0.1.0 (jit + for_loop)** | **0.0139s** | **2.98s** | **0.0171s** | **2.66s** | **0.14s** | **1.13s** |
| **Jacobi 0.1.0 (efficient_grad, rank 32)** | 0.0221s | 3.38s | 0.0251s | 2.97s | 0.30s | 1.22s |
| **JAX 0.12.1 (jax.jit + fori_loop)** | 0.0147s | 3.31s | 0.0175s | 2.67s | N/A | 1.22s |
| **PyTorch 2.15.0 (eager)** | 0.0856s | 24.29s | 0.1042s | 2.73s | 0.31s | 2.23s |
| **Burn 0.22.1** | 0.3168s | 46.68s | 0.3480s | 51.34s | 0.63s | 26.63s |
| **dfdx 0.13.0** | 0.1054s | 15.07s | 0.1164s | 24.14s | N/A | 19.25s |
| **MLX 0.32.5** | N/A | N/A | N/A | N/A | 0.15s | 3.86s |

At 2,000 steps on Nvidia B200 (`0.3586 -> 0.0006`), Jacobi runs in `0.1682s` and JAX runs in `0.1716s`.

## How `efficient_grad` Saves Training Memory

Standard AdamW training stores three full-size copies of every large weight matrix (`M x N`) in addition to the weights themselves, one for the gradient, one for the running mean (momentum), and one for the running variance. Those three buffers consume 3x as much memory as the model weights.

Jacobi's `efficient_grad` and `EfficientAdamW` shrink all three buffers directly inside `jit` and `for_loop` without leaving XLA. Instead of storing a dense `M x N` gradient, Jacobi compresses it into two thin matrices `left` (`M x r`) and `right` (`r x N`) whose product `left @ right` reconstructs the update direction. The running mean stays inside the compact `r x N` projection, and the running variance is factorized into two 1D vectors (`r x 1` and `1 x N`) instead of a full 2D table. Every few steps, the basis `left` refreshes and smoothly rotates the optimizer state so training tracks full-rank convergence while cutting total training RAM (weights, gradients, and optimizer state combined) by up to 71.7%. Measured with `cargo run --release --example efficient_grad`.

| Model | Method | Rank | Weights | Gradients | Optimizer | Total RAM | Total RAM Saved | Final Loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4-Layer MLP (`1-1024-1024-1024-1`) | Full-Rank `grad` + `AdamW` | Full | 8.02 MB | 8.02 MB | 16.04 MB | 32.08 MB | 0.0% | 0.1460 |
| 4-Layer MLP (`1-1024-1024-1024-1`) | `efficient_grad` + `EfficientAdamW` | 32 | 8.02 MB | 0.52 MB | 0.55 MB | 9.09 MB | **71.7%** | **0.1460** |
| 4-Layer Transformer LM (`d=512, ff=1536`) | Full-Rank `grad` + `AdamW` | Full | 53.10 MB | 53.10 MB | 106.21 MB | 212.41 MB | 0.0% | 0.0001 |
| 4-Layer Transformer LM (`d=512, ff=1536`) | `efficient_grad` + `EfficientAdamW` | 32 | 53.10 MB | 5.29 MB | 5.51 MB | 63.90 MB | **69.9%** | 0.0010 |

## Large-Model Max-Throughput Benchmarks

Best-configuration throughput (`tokens/sec`) for Forward, Train, and Efficient Train using pure-Rust `shard_map` and AOT `compile_for` with zero Python overhead. Models are [`inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs) and [`deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs).

| Model | Hardware | Parallelism | Mode | Precision | Batch | Sequence | Total Peak RAM | Latency | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inkling-2-Mini (25.85B, 48L) | 16x Nvidia RTX PRO 6000 MIG 24GB | Expert Parallel (16 GPUs) | Forward | BF16 | 32 | 512 | 81.44 GB | 2.7174s | 6,029.3 tok/s |
| Inkling-2-Mini (25.85B, 48L) | 16x Nvidia RTX PRO 6000 MIG 24GB | Expert Parallel (16 GPUs) | Train | BF16 | 8 | 128 | 329.44 GB | 0.9562s | 1,070.9 tok/s |
| Inkling-2-Mini (25.85B, 48L) | 1x Nvidia B200 180GB | Single GPU | Forward | BF16 | 64 | 256 | 58.41 GB | 1.5215s | 10,768.6 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia B200 180GB | Single GPU | Forward | BF16 | 64 | 512 | 23.99 GB | 0.3588s | 91,334.3 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia B200 180GB | Single GPU | Train | BF16 | 32 | 512 | 157.40 GB | 0.5491s | 29,838.9 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia B200 180GB | Single GPU | Efficient Train (rank 32) | BF16 | 64 | 512 | 153.75 GB | 1.0610s | **30,884.4 tok/s** |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia H100 80GB | Single GPU | Forward | BF16 | 32 | 512 | 19.64 GB | 0.3677s | 44,557.2 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia H100 80GB | Single GPU | Train | BF16 | 16 | 256 | 69.64 GB | 0.4302s | 9,522.1 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia H100 80GB | Single GPU | Efficient Train (rank 32) | BF16 | 32 | 256 | 64.77 GB | 0.7611s | **10,763.8 tok/s** |

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
