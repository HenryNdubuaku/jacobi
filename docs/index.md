<p align="center">
  <img src="assets/banner.png" alt="Jacobi" width="100%">
</p>

# Jacobi

A minimalist ML framework for Rust compiled via [XLA/PJRT](https://openxla.org/xla) to CPUs, GPUs (CUDA, Metal, ROCm), and TPUs.

- **Zero runtime setup** — `cargo add jacobi` and run; PJRT plugins download automatically on first use (no `protoc` or `libclang`).
- **PyTorch ergonomics, XLA speed** — `jit`, `grad`, `vmap`, `for_loop`, stateful optimizers (`Sgd`, `Adam`, `AdamW`), implicit RNG, and native `BF16` / `FP16` / `FP8` / `FP4` mixed-precision training.
- **Hugging Face ecosystem native** — Official `tokenizers`, `safetensors` (including sharded checkpoints), `hf-hub`, and HF Datasets (`hub::load_dataset`), plus `.npy`, `.png`, `.wav`, `.csv`, StableHLO export, and HTTP serving.

## Installation

```sh
cargo add jacobi
```

No `protoc`, `libclang`, or manual runtime installation is required. On first run, Jacobi detects your hardware and caches the matching PJRT plugin in `~/.jacobi/` (set `JACOBI_OFFLINE=1` to disable downloads).

## Quick Start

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
        println!("epoch {epoch:2}: loss = {:.6}", loss.item()?);
    }

    model.save("mlp.safetensors")?;
    Ok(())
}
```

## Supported Backends

| Backend | Platform | Selection |
| --- | --- | --- |
| CPU | Linux x86_64/arm64, macOS arm64 | Auto fallback / `Backend::Cpu` |
| Apple Metal | macOS Apple Silicon | Auto-detected / `Backend::Metal` |
| NVIDIA CUDA | Linux x86_64 | Auto-detected / `Backend::Cuda` |
| AMD ROCm | Linux x86_64 | Auto-detected / `Backend::Rocm` |
| Google TPU | Linux Cloud TPU | Auto-detected / `Backend::Tpu` |
| Custom Plugin | Any | `PJRT_PLUGIN_PATH=/path/to/plugin` |

## Next Steps

- Read the [Framework Guide](guide.md) for tensors, transforms, implicit RNG, `#[module]`, optimizers, and I/O.
- Browse the [Examples](examples.md) for MLP, CNN, ViT, GPT, and benchmarks.
- Explore the generated [Rust API Reference](https://henryndubuaku.github.io/jacobi/api/jacobi/).
