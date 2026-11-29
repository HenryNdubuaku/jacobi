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

## Benchmarks

- `1-1024-1024-1` tanh network for 200 full-batch steps on 2,048 points of `sin(x)` in `f32`.
- median of 5 runs after 1 warm-up with identical initial weights and matching convergence (`0.3586 -> 0.0133`). 

| Framework | Nvidia B300 | Nvidia B300 CPU | Nvidia B200 | Nvidia B200 CPU | Apple M5 Max GPU | Apple M5 Max CPU |
| --- | --- | --- | --- | --- | --- | --- |
| **Jacobi 0.1.0 (jit + for_loop)** | **0.0139s** | **2.98s** | **0.0171s** | **2.66s** | **0.14s** | **1.13s** |
| **JAX 0.12.1 (jax.jit + fori_loop)** | 0.0147s | 3.31s | 0.0175s | 2.67s | N/A | 1.22s |
| **PyTorch 2.15.0 (eager)** | 0.0856s | 24.29s | 0.1042s | 2.73s | 0.31s | 2.23s |
| **Burn 0.22.1** | 0.3168s | 46.68s | 0.3480s | 51.34s | 0.63s | 26.63s |
| **dfdx 0.13.0** | 0.1054s | 15.07s | 0.1164s | 24.14s | N/A | 19.25s |
| **MLX 0.32.5** | N/A | N/A | N/A | N/A | 0.15s | 3.86s |

## Efficient Training

Standard AdamW training consumes 3x as much memory as the model weights due to gradients, momentum, and variance. Jacobi's `efficient_grad` and `EfficientAdamW` shrink all three buffers directly inside `jit` and `for_loop`, so instead of storing a dense `M x N` gradient, Jacobi compresses it into two thin matrices `left` (`M x r`) and `right` (`r x N`) whose product `left @ right` reconstructs the update direction.

| Model | Method | Weights | Gradients | Optimizer | Total RAM | Total RAM Saved | Final Loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4-Layer Transformer LM (`d=512, ff=1536`) | Full Train | 53.10 MB | 53.10 MB | 106.21 MB | 212.41 MB | 0.0% | 0.0001 |
| 4-Layer Transformer LM (`d=512, ff=1536`) | Efficient Train (rank 32)| 53.10 MB | 5.29 MB | 5.51 MB | 63.90 MB | **69.9%** | 0.0010 |


## Production Training 

| Model | Hardware | Parallelism | Mode | Precision | Batch | Sequence | Total Peak RAM | Latency | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Inkling-2-Mini (25.85B) | 1x Nvidia B200 180GB | Single GPU | Forward | BF16 | 64 | 256 | 58.41 GB | 1.5215s | 10,768.6 tok/s |
| Inkling-2-Mini (25.85B) | 16x Nvidia RTX PRO 6000 24GB | Expert Parallel | Forward | BF16 | 32 | 512 | 81.44 GB | 2.7174s | 6,029.3 tok/s |
| Inkling-2-Mini (25.85B) | 16x Nvidia RTX PRO 6000 24GB | Expert Parallel | Train | BF16 | 8 | 128 | 329.44 GB | 0.9562s | 1,070.9 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia B200 180GB | Single GPU | Forward | BF16 | 64 | 512 | 23.99 GB | 0.3588s | 91,334.3 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia B200 180GB | Single GPU | Train | BF16 | 32 | 512 | 157.40 GB | 0.5491s | 29,838.9 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia B200 180GB | Single GPU | Efficient Train (rank 32) | BF16 | 64 | 512 | 153.75 GB | 1.0610s | **30,884.4 tok/s** |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia H100 80GB | Single GPU | Forward | BF16 | 32 | 512 | 19.64 GB | 0.3677s | 44,557.2 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia H100 80GB | Single GPU | Train | BF16 | 16 | 256 | 69.64 GB | 0.4302s | 9,522.1 tok/s |
| DeepSeek-V4-Flash (7.61B, 1L of 284B) | 1x Nvidia H100 80GB | Single GPU | Efficient Train (rank 32) | BF16 | 32 | 256 | 64.77 GB | 0.7611s | **10,763.8 tok/s** |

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
cargo run --release --example efficient_grad
cargo run --release --example benchmark
```

Interactive Jupyter notebooks for VS Code and JupyterLab are in [`notebooks/`](notebooks/).

## Testing

```sh
cargo test --workspace -- --test-threads=1
```

Read the [documentation](https://henryndubuaku.github.io/jacobi/), browse the [examples](https://henryndubuaku.github.io/jacobi/examples/), or point coding agents at [llms.txt](https://henryndubuaku.github.io/jacobi/llms.txt).
