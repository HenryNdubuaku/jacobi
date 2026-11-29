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

All production benchmarks run at 4,096 token context length in FP8 using native Jacobi primitives (`nn::moe_swiglu_dispatch_all_to_all` with `all_to_all_axis` for token-sharded O(SK) Expert Parallelism, automatic NVIDIA cuDNN FlashAttention-2/3 via `nn::flash_attention`, `nn::chunked_lm_head_loss` for constant-HBM large-vocabulary projections, `Mesh::hybrid_dp_ep` for topology-aware 2D multi-node parallelism, hardware-aware dynamic FP8 backward GEMMs, O(1) in-place scatter-add and scaled `F8E5M2` loop gradient accumulation, and `EfficientAdamW::value_and_grad_hybrid` for low-rank optimizer state and inter-node gradient synchronization). Models are [`gemma4_e4b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gemma4_e4b.rs), [`inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs), and [`deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs).

| Model | Hardware | Parallelism | Mode | Precision | Batch (4k Context) | Peak RAM | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Forward | FP8 | 400 | 135.64 GB | 157,371.9 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW) | FP8 | 48 | 139.03 GB | 30,923.6 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (EfficientAdamW rank 32) | FP8 | 64 | 142.24 GB | 30,847.9 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (EfficientAdamW rank 32) | FP8 | 80 | 164.25 GB | 28,004.6 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Forward | FP8 | 256 | 178.88 GB | 175,064.6 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW) | FP8 | 192 | 775.36 GB | 53,765.1 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW) | FP8 | 256 | 926.00 GB | 53,475.6 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 256 | 810.24 GB | 51,786.8 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 320 | 983.04 GB | 51,897.5 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Forward | FP8 | 256 | 1,520.96 GB | 146,888.0 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 16 | 2,219.20 GB | 22,023.3 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Expert Parallel | Train (EfficientAdamW rank 32) | FP8 | 32 | 1,848.16 GB | 12,448.8 tok/s |

At matched batch sizes, `EfficientAdamW` (rank 32) cuts optimizer state by 97.0% to 98.7% (`0.20 GB` vs `16.20 GB` on Gemma-4-E4B, `0.32 GB/GPU` vs `10.79 GB/GPU` on Inkling-2-Mini, and `1.99 GB/GPU` vs `82.69 GB/GPU` on DeepSeek-V4-Flash where full AdamW OOMs even at batch 1) while converging cleanly (`1.0220 -> 0.7187` on Gemma-4-E4B, `0.9197 -> 0.5092` on Inkling-2-Mini, and `1.6379 -> 1.6223` on DeepSeek-V4-Flash).

### Model FLOPs Utilization (MFU) and 1T-Token Efficiency

Model FLOPs per token follow both the exact causal formula (`6 * N_active + 6 * L * H_q * D * S`) and the standard PaLM/Megatron reporting convention (`6 * N_active + 12 * L * H_q * D * S`). Peak dense hardware rates are `2,250 TFLOP/s` BF16 (`4,500` FP8) on B200 and `989 TFLOP/s` BF16 (`1,979` FP8) on H200. Reference Megatron-Core and DeepSpeed figures use published H100/H200/B200 MFU ranges at 4K context on the same PaLM FLOPs/token convention and representative cloud pricing (`$5.00/GPU-hr` B200, `$3.50/GPU-hr` H200).

| Model | Active Params | Jacobi Throughput | Achieved TFLOP/s/GPU (Causal / PaLM) | Jacobi BF16 MFU (Causal / PaLM) | Jacobi GPU-hrs / 1T | Est. Cost / 1T (Jacobi) | Est. Cost / 1T (DeepSpeed) | Est. Cost / 1T (Megatron-Core) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (1x B200) | 4.61B | 30,923.6 tok/s | 920.2 / 985.6 | 40.9% / 43.8% | 8,983 | $44.9k | $49.2k (~40% MFU) | $39.3k (~50% MFU) |
| Inkling-2-Mini (8x H200) | 4.45B | 53,765.1 tok/s | 203.9 / 228.2 | 20.6% / 23.1% | 41,332 | $144.7k | $123.6k (~27% MFU) | $83.5k (~40% MFU) |
| DeepSeek-V4-Flash (16x H200) | 11.58B | 22,023.3 tok/s | 143.3 / 190.9 | 14.5% / 19.3% | 201,806 | $706.3k | $592.9k (~23% MFU) | $378.8k (~36% MFU) |

On dense `Gemma-4-E4B` (1x B200), Jacobi achieves `43.8%` PaLM BF16 MFU (`21.9%` FP8 MFU) out of the box in pure Rust + XLA, beating typical DeepSpeed MFU and landing within ~12% of Megatron-Core without custom CUDA kernels. On fine-grained 128- and 256-expert MoE models (`Inkling-2-Mini` and `DeepSeek-V4-Flash`), Jacobi sits within ~17% to 19% of DeepSpeed-MoE; closing the remaining gap to Megatron-Core + DeepEP requires custom fused grouped-GEMM CUDA kernels and overlapped RDMA dispatch/combine outside standard StableHLO.

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
