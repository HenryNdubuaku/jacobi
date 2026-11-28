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

## Benchmark

200 full-batch training steps of a `1-1024-1024-1` tanh MLP on 2,048 points of `sin(x)` (`f32`), median of 5 runs after 1 warm-up. All frameworks start from identical weights and reach the exact same loss (`0.3586 -> 0.0133`). Reproduce with `./benchmark.sh`.

| Hardware | Framework | Backend | Loss | Median Time |
| --- | --- | --- | --- | --- |
| NVIDIA B200 | Jacobi 0.1.0 (`jit` + `for_loop`) | CUDA | `0.3586 -> 0.0133` | `0.0175s` |
| NVIDIA B200 | JAX 0.11.1 (`jax.jit` + `fori_loop`) | CUDA | `0.3586 -> 0.0133` | `0.0175s` |
| Apple M5 Max | Jacobi 0.1.0 (`jit` + `for_loop`) | Metal | `0.3586 -> 0.0133` | `0.29s` |
| Apple M5 Max | PyTorch 2.15.0 (eager) | MPS | `0.3586 -> 0.0133` | `0.31s` |
| Apple M5 Max | JAX 0.12.1 (`jax.jit` + `fori_loop`) | CPU | `0.3586 -> 0.0133` | `1.22s` |
| Apple M5 Max | Jacobi 0.1.0 (`jit` + `for_loop`) | CPU | `0.3586 -> 0.0133` | `1.58s` |
| Apple M5 Max | PyTorch 2.15.0 (eager) | CPU | `0.3586 -> 0.0133` | `2.23s` |
| Linux x86_64 | Jacobi 0.1.0 (`jit` + `for_loop`) | CPU | `0.3586 -> 0.0133` | `2.66s` |
| Linux x86_64 | JAX 0.11.1 (`jax.jit` + `fori_loop`) | CPU | `0.3586 -> 0.0133` | `2.67s` |

At 2,000 steps on NVIDIA B200 (loss `0.3586 -> 0.0006`), Jacobi runs in `0.1726s` and JAX runs in `0.1716s`.

## History

This project started as Nanodl early 2023, a JAX framework for ML, but over time, I maintained a private fork for experiments and
gradually replaced all Python interface with Rust directly on XLA, for performance. These were merged into NanoDL and renamed to Jacobi.
The git history is preserved for old users of NanoDL and PRs should avoid rebase that breaks that. 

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
cargo run --release --example benchmark
```

Interactive Jupyter notebooks for VS Code and JupyterLab are in [`notebooks/`](notebooks/).

## Testing

```sh
cargo test --workspace -- --test-threads=1
```

Read the [documentation](https://henryndubuaku.github.io/jacobi/), browse the [examples](https://henryndubuaku.github.io/jacobi/examples/), or point coding agents at [llms.txt](https://henryndubuaku.github.io/jacobi/llms.txt).
