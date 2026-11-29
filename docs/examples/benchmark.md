# Hardware Benchmarks

Full MLP benchmark source is in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs) with the side-by-side runner in [`benchmark.sh`](https://github.com/HenryNdubuaku/jacobi/blob/main/benchmark.sh). Run with `cargo run --release --example benchmark`.

## MLP Reference Benchmark

All frameworks train the same `1-1024-1024-1` tanh network for 200 full-batch steps on 2,048 points of `sin(x)` in `f32`, reporting the median of 5 runs after 1 warm-up with identical initial weights and matching convergence (`0.3586 -> 0.0133` for full-rank SGD, `0.3586 -> 0.0098` for `efficient_grad`).

- `./benchmark.sh` directly reproduces Jacobi, JAX, PyTorch (both eager and `torch.compile`), and MLX on the same machine with matching 4-decimal formatting for sub-second timings.
- Burn and dfdx were measured separately in standalone Rust harnesses with identical weights and verified matching final loss.
- On Apple Silicon, Jacobi uses native AMX/SME2 CPU kernels and native Metal GPU shaders; on CUDA, ROCm, TPU, and x86/ARM CPUs, Jacobi compiles via XLA/PJRT.
- `N/A` marks unsupported backends (`jax-metal` on JAX 0.12, `dfdx` on Metal, `mlx-cuda-13` on B300 `sm_103`).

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

## Architecture Throughput Benchmarks

These rows measure throughput on random-weight architecture replicas at 4,096 token context length in FP8 (without HuggingFace checkpoint weight-parity checks). Examples are [`gemma4_e4b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gemma4_e4b.rs), [`inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs), and [`deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs), updated to minimize next-token cross-entropy loss (`nn::chunked_cross_entropy` / `nn::chunked_cross_entropy_tn`).

Methodology notes:

- **Cluster Peak RAM**: reported as `device-0 peak HBM x GPU count` for symmetric SPMD shards.
- **Low-rank gradients**: `DeepSeek-V4-Flash` training rows use rank-32 low-rank gradients (`EfficientAdamW::value_and_grad_hybrid`), which reduces optimizer state from `82.69 GB/GPU` to `1.59 GB/GPU` so 283B fits on 16x H200. `Gemma-4-E4B` and `Inkling-2-Mini` headline training rows use full-rank `AdamW`.
- **FP8 master weights**: `AdamW` and `EfficientAdamW` maintain FP32 master weight copies for FP8/FP4 parameters so small learning-rate updates accumulate cleanly before quantization.

| Model | Hardware | Parallelism | Mode | Precision | Batch (4k Context) | Peak RAM (dev0 x N) | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Forward | FP8 | 16 | 75.51 GB | 161,131.0 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW, ckpt=0) | FP8 | 8 | 173.96 GB | 36,673.7 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW, ckpt=42) | FP8 | 16 | 75.51 GB | 34,625.5 tok/s |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (rank-32 EfficientAdamW, ckpt=0) | FP8 | 8 | 148.18 GB | 35,052.3 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Forward | FP8 | 192 | 210.00 GB | 319,290.8 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, cf=1.00, ckpt=42) | FP8 | 192 | 1,003.84 GB | 100,217.3 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, cf=1.00, ckpt=48) | FP8 | 192 | 560.00 GB | 98,432.5 tok/s |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, cf=1.25, ckpt=48) | FP8 | 192 | 588.96 GB | 87,023.7 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Forward | FP8 | 64 | 1,080.00 GB | 215,071.8 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (rank-32 EfficientAdamW, cf=1.00) | FP8 | 96 | 2,241.12 GB | 54,672.5 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (rank-32 EfficientAdamW, cf=1.00) | FP8 | 64 | 1,941.28 GB | 52,604.7 tok/s |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (rank-32 EfficientAdamW, cf=1.25) | FP8 | 64 | 1,957.76 GB | 50,118.0 tok/s |

At matched batch sizes, rank-32 `EfficientAdamW` cuts optimizer state memory by 98.1% to 98.9% (`0.18 GB` vs `16.20 GB` on Gemma-4-E4B, `0.32 GB/GPU` vs `10.79 GB/GPU` on Inkling-2-Mini, and `1.59 GB/GPU` vs `82.69 GB/GPU` on DeepSeek-V4-Flash).

### Model FLOPs Utilization (MFU) and 1T-Token Estimates

Model FLOPs per token follow both the exact causal formula (`6 * N_active + 6 * L * H_q * D * S`) and the standard PaLM reporting convention (`6 * N_active + 12 * L * H_q * D * S`). Peak dense hardware rates are `2,250 TFLOP/s` BF16 (`4,500` FP8) on B200 and `989 TFLOP/s` BF16 (`1,979` FP8) on H200. Estimated 1T-token costs use `$5.00/GPU-hr` (B200) and `$3.50/GPU-hr` (H200).

| Model | Active Params | Mode | Throughput | Achieved TFLOP/s/GPU (Causal / PaLM) | BF16 MFU (Causal / PaLM) | GPU-hrs / 1T | Est. Cost / 1T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (1x B200) | 4.61B | Full AdamW | 36,673.7 tok/s | 1,091.9 / 1,169.4 | 48.5% / 52.0% | 7,574 | $37.9k |
| Inkling-2-Mini (8x H200) | 4.45B | Full AdamW | 100,217.3 tok/s | 379.9 / 425.3 | 38.4% / 43.0% | 22,174 | $77.6k |
| DeepSeek-V4-Flash (16x H200) | 11.58B | rank-32 EfficientAdamW | 54,672.5 tok/s | 355.7 / 474.1 | 36.0% / 47.9% | 81,292 | $284.5k |

## RL Rollout Benchmark

For on-policy RL training (GRPO / PPO), Jacobi provides static-shape multi-layer KV caching (`nn::rl::RolloutKvCache`), group-expanded prompt prefill, `for_loop`-compiled autoregressive rollout (`nn::rl::batched_rollout_loop`), and policy-gradient objectives (`nn::rl::grpo_loss`, `nn::rl::ppo_clipped_loss`, `nn::rl::gae_advantages`, `nn::rl::dpo_loss`).

Run the batched rollout and GRPO update example:

```sh
cargo run --release --example rl_rollout
```

## Running the Benchmarks

```sh
cargo run --release --example benchmark

# Customize the number of fused training steps
cargo run --release --example benchmark -- 50

# Side-by-side comparison against Python JAX, PyTorch (eager + torch.compile), and MLX
./benchmark.sh
```
