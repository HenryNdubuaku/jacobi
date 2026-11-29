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

## Production Training

Standard AdamW training consumes 3x as much memory as the model weights due to gradients, momentum, and variance. Jacobi's `efficient_grad` and `EfficientAdamW` shrink all three buffers directly inside `jit` and `for_loop` by compressing each large weight gradient into two thin matrices `left` (`M x r`) and `right` (`r x N`) whose product `left @ right` reconstructs the update direction, cutting total training RAM so larger batches fit on the same GPUs. Models are [`inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs) and [`deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs).

| Model | Hardware | Parallelism | Mode | Precision | Batch | Sequence | Total Peak RAM | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inkling-2-Mini (26B) | 1x B200 180GB | Single GPU | Forward | FP8 | 128 | 512 | 53.48 GB | 15,982.7 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Forward | FP8 | 128 | 512 | 119.04 GB | 53,936.9 tok/s |
| Inkling-2-Mini (26B) | 16x RTX PRO 6000 24GB | Expert Parallel | Forward | FP8 | 64 | 512 | 95.20 GB | 7,389.0 tok/s |
| Inkling-2-Mini (26B) | 16x RTX PRO 6000 24GB | Expert Parallel | Train | FP8 | 16 | 256 | 312.64 GB | 1,705.8 tok/s |
| Inkling-2-Mini (26B) | 16x RTX PRO 6000 24GB | Expert Parallel | Efficient Train (rank 32) | BF16 | 16 | 256 | 311.68 GB | **1,341.1 tok/s** |
| DeepSeek-V4-Flash (283B) | 8x H200 141GB | Tensor + Expert Parallel | Forward | FP8 | 128 | 512 | 428.00 GB | 11,978.8 tok/s |
| DeepSeek-V4-Flash (283B) | 8x H200 141GB | Tensor + Expert Parallel | Train | FP8 | 16 | 256 | 948.40 GB | 1,582.2 tok/s |
| DeepSeek-V4-Flash (283B) | 16x RTX PRO 6000 24GB | Tensor + Expert Parallel | Forward | FP8 | 32 | 256 | 328.32 GB | 1,861.5 tok/s |

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
