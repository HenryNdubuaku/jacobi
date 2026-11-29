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

All production benchmarks run at 4,096 token context length in FP8 using native Jacobi primitives (`nn::moe_swiglu_dispatch` for sparse capacity-bounded MoE routing, causal block-tiled `nn::flash_attention`, `nn::chunked_lm_head_loss` for constant-HBM large-vocabulary projections, `Mesh::hybrid_dp_ep` for topology-aware 2D multi-node parallelism, and `EfficientAdamW::value_and_grad_dp` for low-rank optimizer state and inter-node gradient synchronization). Models are [`gemma4_e4b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gemma4_e4b.rs), [`inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs), and [`deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs).

| Model | Hardware | Parallelism | Mode | Precision | Batch (4k Context) | Peak RAM | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Forward | FP8 | 400 | 135.64 GB | 105,540.4 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW) | FP8 | 64 | 181.60 GB | 22,178.4 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (EfficientAdamW rank 32) | FP8 | 64 | 153.43 GB | 23,159.5 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Forward | FP8 | 256 | 949.60 GB | 58,358.0 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW) | FP8 | 48 | 1,017.36 GB | 11,984.8 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 48 | 948.24 GB | 12,386.7 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Tensor + Expert Parallel | Forward | FP8 | 256 | 1,963.04 GB | 74,574.9 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Tensor + Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 2 | 2,250.08 GB | 8,585.7 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Tensor + Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 6 | 1,779.20 GB | 8,556.1 tok/s |

At matched batch sizes, `EfficientAdamW` (rank 32) cuts optimizer state by 96.0% to 98.7% (`0.20 GB` vs `16.20 GB` on Gemma-4-E4B, `0.30 GB/GPU` vs `7.55 GB/GPU` on Inkling-2-Mini, and `0.95 GB/GPU` vs `37.15 GB/GPU` on DeepSeek-V4-Flash where full AdamW OOMs even at batch 1) while training faster and converging cleanly (`1.0220 -> 0.5259` on Gemma-4-E4B, `0.9196 -> 0.6394` on Inkling-2-Mini, and `1.6407 -> 1.4764` on DeepSeek-V4-Flash over 10 steps).

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
