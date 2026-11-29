<p align="center">
  <img src="assets/banner.png" alt="Jacobi" width="100%">
</p>

<p align="center">
  <a href="https://henryndubuaku.github.io/jacobi/">
    <img src="https://img.shields.io/badge/Documentation-2563eb?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation">
  </a>
</p>

# Jacobi

A machine learning framework for Rust compiled via [XLA/PJRT](https://openxla.org/xla) to CPUs, GPUs (CUDA, Metal, ROCm), and TPUs. 
Jacobi feels like PyTorch, compiles like JAX, and integrates with the ML ecosystem (Hugging Face, ONNX, Safetensors, NumPy, Candle). 
XLA is powerful and high coverage, reinventing that is redundant, Jacobi like JAX is designed to get out of XLAs way. 

## History

This project started as Nanodl early 2023, a JAX framework for ML, but over time, I maintained a private fork for experiments and
gradually replaced all Python interface with Rust directly on XLA, for performance. These were merged into NanoDL and renamed to Jacobi.
The git history is preserved for old users of NanoDL and PRs should avoid rebase that breaks that.

## Benchmark

- **Workload** 200 full-batch steps of a `1-1024-1024-1` tanh MLP on 2,048 points of `sin(x)` (`f32`)
- **Methodology** median of 5 runs after 1 warm-up, identical initial weights and final loss (`0.3586 -> 0.0133`), reproducible via `./benchmark.sh`
- **Notes** JAX ran `0.12.1` on B300 and M5 Max and `0.11.1` on B200, MLX Linux CPU is 1 timed run, and `N/A` marks unsupported backends (`jax-metal` on JAX 0.12, `dfdx` on Metal, `mlx-cuda-13` on B300 `sm_103`)

| Framework | Nvidia B300 | Nvidia B300 CPU | Nvidia B200 | Nvidia B200 CPU | Apple M5 Max GPU | Apple M5 Max CPU |
| --- | --- | --- | --- | --- | --- | --- |
| **Jacobi 0.1.0 (`jit` + `for_loop`)** | **`0.0139s`** | `8.07s` | **`0.0175s`** | **`2.66s`** | `0.29s` | `1.58s` |
| **JAX 0.12.1 (`jax.jit` + `fori_loop`)** | `0.0147s` | **`3.31s`** | **`0.0175s`** | `2.67s` | `N/A` | **`1.22s`** |
| **PyTorch 2.15.0 (eager)** | `0.0856s` | `24.29s` | `0.1042s` | `2.73s` | `0.31s` | `2.23s` |
| **Burn 0.22.1** | `0.3168s` | `46.68s` | `0.3480s` | `51.34s` | `0.63s` | `26.63s` |
| **dfdx 0.13.0** | `0.1054s` | `15.07s` | `0.1164s` | `24.14s` | `N/A` | `19.25s` |
| **MLX 0.32.5** | `N/A` | `677.31s` | `0.0639s` | `692.62s` | **`0.15s`** | `3.86s` |

At 2,000 steps on Nvidia B200 (`0.3586 -> 0.0006`), Jacobi runs in `0.1726s` and JAX runs in `0.1716s`.

### Distributed Cluster Benchmarks

- **Parallelism** pure-Rust `pmap` and `shard_map` over PJRT with AOT `compile_for` and zero Python overhead
- **Models** full 25.85B Inkling-2-Mini (48 logical layers, 128 BF16 experts) and full 282.64B DeepSeek-V4-Flash (43 layers, 256 FP8 experts, 4-stream mHC)
- **Clusters** 16x Nvidia RTX PRO 6000 Blackwell MIG 24GB (384 GB total VRAM) and 1x Nvidia H100 80GB HBM3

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
    fn new(hidden: usize) -> Self {
        Self {
            l1: Linear::new(1, hidden),
            l2: Linear::new(hidden, 1),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.l2.forward(&self.l1.forward(x).tanh())
    }

    fn loss(&self, x: &Tensor, targets: &Tensor) -> Tensor {
        nn::mse_loss(&self.forward(x), targets)
    }
}

fn main() -> Result<()> {
    manual_seed(42);
    let n = 4096;
    let inputs = Tensor::linspace(-std::f64::consts::PI, std::f64::consts::PI, n).reshape(&[n, 1]);
    let targets = inputs.sin();

    let mut model = Mlp::new(128);
    let mut opt = Sgd::new(&model, 0.03);

    // Entire epoch (shuffle + minibatch loop + grad + SGD step) compiles to one XLA op
    let train_epoch = jit(move |(mut model, mut opt): (Mlp, Sgd<Mlp>)| {
        let perm = Tensor::randperm(n);
        let xs = inputs.take(&perm);
        let ts = targets.take(&perm);

        (model, opt) = for_loop(64, (model, opt), |step, (mut m, mut o)| {
            let x = xs.dynamic_slice(&(step * 64.0), 64);
            let t = ts.dynamic_slice(&(step * 64.0), 64);
            let grads = grad(|p| p.loss(&x, &t), &m);
            o.step(&mut m, &grads);
            (m, o)
        });

        let loss = model.loss(&inputs, &targets);
        (model, opt, loss)
    });

    for epoch in 0..20 {
        let loss;
        (model, opt, loss) = train_epoch.call((model, opt))?;
        println!("epoch {epoch:2} loss = {:.6}", loss.item()?);
    }

    // Save PyTorch-compatible safetensors (l1.w, l1.b, l2.w, l2.b)
    model.save("mlp.safetensors")?;

    // Export standalone StableHLO MLIR or ONNX with weights baked in
    let eval_x = Tensor::linspace(-3.14, 3.14, 9).reshape(&[9, 1]);
    model.export(&eval_x, |m, x| m.forward(&x), "mlp.mlir")?;
    model.export_onnx(&eval_x, |m, x| m.forward(&x), "mlp.onnx")?;
    Ok(())
}
```

Primitive config fields (`usize`, `f64`, `bool`, `String`, arrays, tuples) inside `#[module]` structs pass through automatically, with no skip attributes needed.

```rust
#[module]
struct Block {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    heads: usize,
    head_dim: usize,
}
```

## Examples

Run any included example (set `JACOBI_BACKEND=cpu` to force CPU).

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example qwen
cargo run --release --example inkling_mini_2_26b -- --small
cargo run --release --example deepseek_v4_flash -- --small
cargo run --release --example benchmark
```

Interactive Jupyter notebooks for VS Code and JupyterLab are in [`notebooks/`](notebooks/).

## Testing

```sh
cargo test --workspace -- --test-threads=1
```

Read the [documentation](https://henryndubuaku.github.io/jacobi/), browse the [examples](https://henryndubuaku.github.io/jacobi/examples/), or point coding agents at [llms.txt](https://henryndubuaku.github.io/jacobi/llms.txt).
