# Jacobi

A minimalist, zero-dependency machine learning framework for Rust with PyTorch-style ergonomics, compiled to CPUs, GPUs (NVIDIA CUDA, Apple Metal, AMD ROCm), and TPUs via [XLA/PJRT](https://openxla.org/xla).

- **Zero external dependencies & zero setup:** Direct PJRT C ABI bindings (`dlopen`/`dlsym`), hand-written StableHLO emitter, reverse-mode autodiff, `vmap`, neural network layers, optimizers, zero-dependency `#[module]` macro, and ML I/O (`.safetensors`, `.npy`, `.png`, `.wav`, `.csv`, byte-level BPE, SVG plots, StableHLO export, HTTP serving). No `protoc`, `libclang`, or manual setup—just `cargo add jacobi` and run.
- **PyTorch-style ergonomics, XLA speed:** No `&engine` arguments, no `<B: Backend>` generics, and no manual JAX RNG key splitting. Call `manual_seed(42)`, `Tensor::rand`, `Tensor::randn`, `Tensor::randint`, `Tensor::randperm`, `nn::dropout`, and `logits.sample()` anywhere—Jacobi automatically threads PRNG state through `jit`, `for_loop`, `while_loop`, and `vmap` on device with zero host sync.
- **Stateful optimizers & `#[module]`:** Use `Sgd::new(&model, lr)`, `Adam::new(&model, lr)`, `AdamW::new(&model, lr)` with `opt.step(&mut model, &grads)` and `opt.set_lr(new_lr)`—works identically eagerly and inside `jit`/`for_loop`.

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
        println!("epoch {epoch:2}: loss = {:.6}", loss.item()?);
    }

    // Save PyTorch-compatible safetensors (l1.w, l1.b, l2.w, l2.b)
    model.save("mlp.safetensors")?;

    // Export standalone StableHLO MLIR with weights baked in
    let eval_x = Tensor::linspace(-3.14, 3.14, 9).reshape(&[9, 1]);
    model.export(&eval_x, |m, x| m.forward(&x), "mlp.mlir")?;
    Ok(())
}
```

Primitive config fields (`usize`, `f64`, `bool`, `String`, arrays, tuples) inside `#[module]` structs pass through automatically—no skip attributes needed:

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

Run any included example (set `JACOBI_BACKEND=cpu` to force CPU):

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example benchmark
```

## Architecture

- **`crates/jacobi-macros`** — Zero-dependency `#[module]` and `#[derive(Module)]` proc macros.
- **`src/pjrt.rs` & `src/runtime.rs`** — Zero-dependency PJRT C ABI bindings (`dlopen`/`dlsym`), implicit thread-local backend with automatic plugin download (`~/.jacobi/`), and in-memory + on-disk executable caching.
- **`src/graph.rs` & `src/emit.rs`** — SSA tensor IR with full NumPy/PyTorch broadcasting, convolutions, pooling, padding, gather/scatter, sort, `StopGrad` (`detach`), and `while` regions lowered to StableHLO MLIR.
- **`src/grad.rs`** — Graph-to-graph reverse-mode autodiff supporting higher-order derivatives and `vmap(grad(...))`.
- **`src/tensor.rs` & `src/transform.rs`** — Unified `Tensor` (eager + traced), `jit`, `eval`, `grad`, `value_and_grad`, `jacobian`, `vmap`, `for_loop`, `while_loop`.
- **`src/rng.rs`** — Implicit PyTorch-style Threefry PRNG (`manual_seed`, `Tensor::rand`, `randn`, `randint`, `randperm`, `dropout`, `sample`) automatically threaded through XLA graphs and `while` loops (plus optional explicit `rng::Key`).
- **`src/nn.rs` & `src/optim.rs`** — PyTorch-style `Linear`, `Conv2d`, `LayerNorm`, `RmsNorm`, `Embedding`, `Dropout`, `scaled_dot_product_attention`, `Sgd`, `Adam`, `AdamW`, `clip_grad_norm`, and LR schedules.
- **`src/io/`** — Zero-dependency `.safetensors`, `.npy`, gzipped IDX (MNIST), `.png`, `.wav`, `.csv`, HuggingFace byte-level BPE tokenizer, SVG `Figure` plotting, `.mlir` export, and HTTP inference server.

## Testing

```sh
cargo test --workspace -- --test-threads=1
```

See [docs/guide.md](docs/guide.md) for the API guide and [todo.md](todo.md) for the roadmap.
