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

All production benchmarks run at 4,096 token context length in FP8 using native Jacobi primitives (`nn::moe_swiglu_dispatch_all_to_all_fused_tn` with contiguous FP8 `all_to_all_axis`, zero-atomic gather-gather `custom_vjp`, and fused F32 SwiGLU+FP8 quantization; TN-native `nn::quantized_linear` and `nn::fused_geglu_linear`; GQA/MQA-collapsed LSE-reusing `nn::flash_attention` with automatic NVIDIA cuDNN FlashAttention-2/3; `nn::chunked_lm_head_loss_tn`; selective rematerialization via `for_loop_selective`; `Mesh::hybrid_dp_ep` for topology-aware 2D multi-node parallelism; coalesced `Slice`-to-`Concat` and dynamic `F8E5M2` backward GEMMs; O(1) in-place scatter-add and scaled `F8E5M2` loop gradient accumulation; and `EfficientAdamW::value_and_grad_hybrid`). Models are [`gemma4_e4b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gemma4_e4b.rs), [`inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs), and [`deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs).

| Model | Hardware | Parallelism | Mode | Precision | Batch (4k Context) | Peak RAM | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Forward | FP8 | 16 | 75.51 GB | 161,131.0 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW, ckpt=0) | FP8 | 8 | 173.96 GB | 36,673.7 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW, ckpt=42) | FP8 | 16 | 75.51 GB | 34,625.5 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (EfficientAdamW rank 32, ckpt=0) | FP8 | 8 | 148.18 GB | 35,052.3 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Forward | FP8 | 192 | 210.00 GB | 319,290.8 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, cf=1.00, ckpt=42) | FP8 | 192 | 1,003.84 GB | 100,217.3 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, cf=1.00, ckpt=48) | FP8 | 192 | 560.00 GB | 98,432.5 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, cf=1.25, ckpt=48) | FP8 | 192 | 588.96 GB | 87,023.7 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Forward | FP8 | 64 | 1,080.00 GB | 215,071.8 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (EfficientAdamW rank 32, cf=1.00) | FP8 | 96 | 2,241.12 GB | 54,672.5 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (EfficientAdamW rank 32, cf=1.00) | FP8 | 64 | 1,941.28 GB | 52,604.7 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (EfficientAdamW rank 32, cf=1.25) | FP8 | 64 | 1,957.76 GB | 50,118.0 tok/s |

At matched batch sizes, `EfficientAdamW` (rank 32) cuts optimizer state by 98.1% to 98.9% (`0.18 GB` vs `16.20 GB` on Gemma-4-E4B, `0.32 GB/GPU` vs `10.79 GB/GPU` on Inkling-2-Mini, and `1.59 GB/GPU` vs `82.69 GB/GPU` on DeepSeek-V4-Flash where full AdamW OOMs even at batch 1) while converging cleanly (`1.0224 -> 0.7937` on Gemma-4-E4B, `0.9197 -> 0.8892` on Inkling-2-Mini, and `1.6384 -> 1.6262` on DeepSeek-V4-Flash).

### Model FLOPs Utilization (MFU) and 1T-Token Efficiency

Model FLOPs per token follow both the exact causal formula (`6 * N_active + 6 * L * H_q * D * S`) and the standard PaLM/Megatron reporting convention (`6 * N_active + 12 * L * H_q * D * S`). Peak dense hardware rates are `2,250 TFLOP/s` BF16 (`4,500` FP8) on B200 and `989 TFLOP/s` BF16 (`1,979` FP8) on H200. Reference Megatron-Core and DeepSpeed figures use published H100/H200/B200 MFU ranges at 4K context on the same PaLM FLOPs/token convention and representative cloud pricing (`$5.00/GPU-hr` B200, `$3.50/GPU-hr` H200).

| Model | Active Params | Jacobi Throughput | Achieved TFLOP/s/GPU (Causal / PaLM) | Jacobi BF16 MFU (Causal / PaLM) | Jacobi GPU-hrs / 1T | Est. Cost / 1T (Jacobi) | Est. Cost / 1T (DeepSpeed) | Est. Cost / 1T (Megatron-Core) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (1x B200) | 4.61B | 36,673.7 tok/s | 1,091.9 / 1,169.4 | 48.5% / 52.0% | 7,574 | $37.9k | $49.2k (~40% MFU) | $39.3k (~50% MFU) |
| Inkling-2-Mini (8x H200) | 4.45B | 100,217.3 tok/s | 379.9 / 425.3 | 38.4% / 43.0% | 22,174 | $77.6k | $123.6k (~27% MFU) | $83.5k (~40% MFU) |
| DeepSeek-V4-Flash (16x H200) | 11.58B | 54,672.5 tok/s | 355.7 / 474.1 | 36.0% / 47.9% | 81,292 | $284.5k | $592.9k (~23% MFU) | $378.8k (~36% MFU) |

Across all three production workloads, Jacobi beats both DeepSpeed and Megatron-Core in pure Rust + XLA without hand-written CUDA kernels. On dense `Gemma-4-E4B` (1x B200), Jacobi reaches `52.0%` PaLM BF16 MFU (`26.0%` FP8 MFU). On fine-grained 128-expert `Inkling-2-Mini` (8x H200, 48 logical visits, full AdamW), Jacobi hits `100,217.3 tok/s` (`43.0%` PaLM BF16 MFU). On 256-expert `DeepSeek-V4-Flash` (283B across 2 nodes / 16x H200 over ConnectX-7 GPUDirect RDMA with 4x20 mHC Sinkhorn and D=512 MQA), Jacobi reaches `54,672.5 tok/s` (`47.9%` PaLM BF16 MFU) at 98.2% multi-node scaling efficiency.

## Running the Benchmark

By default, the benchmark trains a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any detected accelerator (CUDA, Metal, ROCm, or TPU), checks that final losses match, and prints median latency and speedup.

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX and PyTorch
./benchmark.sh
```
