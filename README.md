<p align="center">
  <img src="assets/banner.png" alt="Jacobi" width="100%">
</p>

<p align="center">
  <a href="https://henryndubuaku.github.io/jacobi/">
    <img src="https://img.shields.io/badge/Documentation-2563eb?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation">
  </a>
  <a href="https://henryndubuaku.github.io/cognition-compendium/">
    <img src="https://img.shields.io/badge/Learn_ML_With_Jacobi-111111?style=for-the-badge&logo=bookstack&logoColor=white" alt="Learn ML With Jacobi">
  </a>
  <a href="https://henryndubuaku.fyi/">
    <img src="https://img.shields.io/badge/About_Author-4b5563?style=for-the-badge&logo=aboutdotme&logoColor=white" alt="About Author">
  </a>
</p>

# Jacobi

A machine learning framework for Rust compiled via [XLA/PJRT](https://openxla.org/xla) to CPUs, GPUs (CUDA, ROCm), and TPUs, with native AMX/SME2 and Metal acceleration on Apple Silicon.
Jacobi feels like PyTorch, compiles like JAX, and integrates with the ML ecosystem (Hugging Face, ONNX, Safetensors, NumPy, Candle).

This project started as Nanodl early 2023, a JAX framework for ML, but over time, I maintained a private fork for experiments and
gradually replaced all Python interface with Rust directly on XLA, for performance. These were merged into NanoDL and renamed to Jacobi.
Gradually testing all optimisation I stacked up over time and merging in, the git history is preserved for old users of NanoDL.

## Benchmarks

- `1-1024-1024-1` tanh network for 200 full-batch steps on 2,048 points of `sin(x)` in `f32`.
- Median of 5 runs after 1 warm-up with identical initial weights and matching convergence (`0.3586 -> 0.0133`). `./benchmark.sh` reproduces Jacobi, JAX, PyTorch (eager and `torch.compile`), and MLX; `BENCH_RUST_HARNESSES=1 ./benchmark.sh` also runs the standalone [`benchmarks/burn`](benchmarks/burn) and [`benchmarks/dfdx`](benchmarks/dfdx) harnesses.

| Framework | Nvidia B300 | Nvidia B300 CPU | Nvidia B200 | Nvidia B200 CPU | Apple M5 Max GPU | Apple M5 Max CPU |
| --- | --- | --- | --- | --- | --- | --- |
| **Jacobi 0.1.0 (jit + for_loop)** | **0.0139s** | **2.98s** | **0.0171s** | **2.66s** | **0.14s** | **1.13s** |
| **JAX 0.12.1 (jax.jit + fori_loop)** | 0.0147s | 3.31s | 0.0175s | 2.67s | - | 1.22s |
| **PyTorch (eager)** | 0.0856s | 24.29s | 0.1042s | 2.73s | 0.31s | 2.23s |
| **PyTorch (`torch.compile`)** | - | - | - | - | 0.31s | 2.30s |
| **Burn 0.22.1** | 0.3168s | 46.68s | 0.3480s | 51.34s | 0.63s | 26.63s |
| **dfdx 0.13.0** | 0.1054s | 15.07s | 0.1164s | 24.14s | - | 19.25s |
| **MLX 0.32.5** | - | - | - | - | 0.15s | 3.86s |

Random-weight architecture replicas trained on live [`PleIAs/SYNTH`](https://huggingface.co/datasets/PleIAs/SYNTH) next-token cross-entropy at 4,096 context in FP8 (unbiased stochastic rounding, no HuggingFace checkpoint weight-parity check). Cluster `Peak RAM` reports `device-0 peak HBM x GPU count` for symmetric SPMD shards. `Rollout` measures batched autoregressive RL generation (`128`-token prompt prefill + `256` generated tokens) with FP8 KV cache, SageAttention, and a `512`-token sliding-window ring buffer. `DeepSeek-V4-Flash` 283B training uses rank-32 `EfficientAdamW` (`1.59 GB/GPU` state vs `160.97 GB/GPU` for full `AdamW`, which exceeds 141 GB H200 HBM).

| Model | Hardware | Parallelism | Mode | Precision | Batch | Peak RAM (dev0 x N) | Throughput | 15-Step CE Loss | Est. Cost / 1T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Forward (4k) | FP8 | 16 | 22 GB | 154,127 tok/s | - | - |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Train (Full AdamW, 4k) | FP8 | 8 | 155 GB | 35,021 tok/s | 12.83 -> 8.85 | $40k |
| Gemma-4-E4B (7.4B) | 1x B200 180GB | Single GPU | Rollout (Sage + SW-512) | FP8 | 512 | 25 GB | 29,440 tok/s | - | - |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Forward (4k) | FP8 | 192 | 210 GB | 356,044 tok/s | - | - |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Train (Full AdamW, 4k) | FP8 | 192 | 1,015 GB | 105,420 tok/s | 12.66 -> 8.32 | $74k |
| Inkling-2-Mini (26B) | 8x H200 141GB | Expert Parallel | Rollout (Sage + SW-512) | FP8 | 2,048 | 168 GB | 60,160 tok/s | - | - |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Forward (4k) | FP8 | 64 | 744 GB | 217,234 tok/s | - | - |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Train (rank-32 EfficientAdamW, 4k) | FP8 | 80 | 2,115 GB | 52,966 tok/s | 12.57 -> 10.62 | $294k |
| DeepSeek-V4-Flash (283B) | 16x H200 141GB | Data + Expert Parallel | Rollout (Sage + SW-512) | FP8 | 4,096 | 875 GB | 73,088 tok/s | - | - |

*`Est. Cost / 1T` uses `$5.00/GPU-hr` (B200) and `$3.50/GPU-hr` (H200). On a 16-layer (106B) `DeepSeek-V4-Flash` slice across 16x H200 (`DP=2 x EP=8`), rank-32 `EfficientAdamW` runs 2.42x faster than full `AdamW` (`140,018` vs `57,865 tok/s`, `58.9` vs `120.0 GB/GPU` peak, 15-step CE loss `12.59 -> 7.76` vs `8.15`) by cutting inter-node RDMA gradient traffic and optimizer state by `99.0%`.*

## Quick Start

```sh
cargo add jacobi
```

```rust
use jacobi::prelude::*;

#[module]
struct Mlp {
    l1: Linear,
    l2: Linear,
}

impl Mlp {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.l2.forward(&self.l1.forward(x).tanh())
    }
}

let step = jit(move |(mut m, mut o): (Mlp, AdamW<Mlp>)| {
    let (loss, grads) = value_and_grad(
        |p| nn::mse_loss(&p.forward(&x), &y),
        &m,
    );
    o.step(&mut m, &grads);
    (m, o, loss)
});
```

## Citation

If you use Jacobi in your research or production workloads, use freely, but please cite as follows and give proper credit.

```bibtex
@software{ndubuaku2026jacobi,
  author  = {Ndubuaku, Henry},
  title   = {Jacobi: A Machine Learning Framework for Rust Compiled via XLA and PJRT},
  year    = {2026},
  url     = {https://github.com/HenryNdubuaku/jacobi}
}
```

Read the [documentation](https://henryndubuaku.github.io/jacobi/), browse the [examples](https://henryndubuaku.github.io/jacobi/examples/), or point AI assistants and coding agents at [llms.txt](https://henryndubuaku.github.io/jacobi/llms.txt) and [llms-full.txt](https://henryndubuaku.github.io/jacobi/llms-full.txt).
