---
title: Jacobi
hide:
  - navigation
  - toc
---

# Jacobi { .jacobi-sr-only }

<div class="jacobi-home" markdown>

<div class="jacobi-intro" markdown>

<div markdown>

<div class="jacobi-wordmark">
  <img src="assets/banner.png" alt="Jacobi">
</div>

<p class="jacobi-lead">
A machine learning framework for Rust compiled via XLA and PJRT to CPUs, GPUs (CUDA, Metal, ROCm), and TPUs.
</p>

<div class="jacobi-install-row">
  <div class="jacobi-cmd"><span class="jacobi-cmd-prompt">$</span><span>cargo add jacobi</span></div>
</div>

<div class="jacobi-links">
  <a href="getting-started/">Get started &rarr;</a>
  <a href="guide/">User guide</a>
  <a href="examples/">Examples</a>
  <a href="api-reference/">API reference</a>
</div>

</div>

<div class="jacobi-intro-code" markdown>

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

</div>

</div>

<div class="jacobi-columns" markdown>

<div class="jacobi-col" markdown>
### Zero runtime setup

Run `cargo add jacobi` and go. PJRT plugins download automatically on first use, with no `protoc` or `libclang` required.
</div>

<div class="jacobi-col" markdown>
### Composable transforms

Combine `jit`, `grad`, `vmap`, `for_loop`, and `scan` across plain Rust functions and structs, with buffer donation and async dispatch.
</div>

<div class="jacobi-col" markdown>
### PyTorch ergonomics

Define models with `#[module]`, `Linear`, `Conv1d`/`2d`/`3d`, `BatchNorm2d`, `LayerNorm`, stateful `AdamW`, and implicit device RNG.
</div>

<div class="jacobi-col" markdown>
### Mixed precision

Use `jit_autocast` for `BF16` and `FP16`, or train with dynamically scaled `FP8` and `FP4` matmuls while keeping norms and losses in `f32`.
</div>

<div class="jacobi-col" markdown>
### Hugging Face native

Built on the official Rust `tokenizers`, `safetensors`, and `hf-hub` crates, plus Hugging Face Datasets streaming.
</div>

<div class="jacobi-col" markdown>
### Export and notebooks

Save PyTorch-compatible `.safetensors`, export standalone `.onnx` or StableHLO `.mlir`, or run interactive notebooks in VS Code.
</div>

</div>

## Code Patterns

=== "Autodiff and Loops"

    ```rust
    use jacobi::prelude::*;

    // Checkpointed reverse-mode differentiation without unrolling
    let (final_h, ys) = scan(&xs, h0, |h, x_t| {
        let next = (h.matmul(&wh) + x_t).tanh();
        (next.clone(), next)
    });

    let grads = grad(|w| scan(&xs, h0.clone(), |h, x_t| {
        let next = (h.matmul(&w) + x_t).tanh();
        (next.clone(), next)
    }).0.sum(), &wh);
    ```

=== "Autocast and Prefetch"

    ```rust
    use jacobi::prelude::*;

    // BF16 matmuls and convs with f32 master weights, norms, and losses
    let train_step = jit_autocast(Dtype::BF16, move |(mut m, mut o): (Net, AdamW<Net>)| {
        let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &y), &m);
        o.step(&mut m, &grads);
        (m, o, loss)
    });

    // Overlap host data loading with async device execution
    let pending = train_step.call_async((model, opt))?;
    let (model, opt, loss) = pending.wait()?;
    ```

=== "Checkpoints and ONNX"

    ```rust
    // Save and reload PyTorch-compatible safetensors
    model.save("model.safetensors")?;
    let reloaded = model.load("model.safetensors")?;

    // Export standalone ONNX (IR v9, Opset 18) with named weights
    reloaded.export_onnx(&sample_x, |m, x| m.forward(&x), "model.onnx")?;

    // Export standalone StableHLO MLIR
    reloaded.export(&sample_x, |m, x| m.forward(&x), "model.mlir")?;
    ```

## Documentation

<div class="jacobi-index" markdown>

<div class="jacobi-index-group" markdown>
### Start Here

- [Getting Started](getting-started.md)<span>Install Jacobi and train your first neural network.</span>
- [Notebooks](guide/notebooks.md)<span>Run interactive Rust notebooks in VS Code and JupyterLab.</span>
- [Hardware Backends](guide/backends.md)<span>Configure CPU, CUDA, Metal, ROCm, TPU, and caching.</span>
</div>

<div class="jacobi-index-group" markdown>
### Core Guide

- [Tensors and Randomness](guide/tensors.md)<span>Tensor creation, `einsum`, `gather`, `cumsum`, and RNG.</span>
- [Transforms](guide/transforms.md)<span>`jit`, `grad`, `vmap`, `for_loop`, `scan`, and async dispatch.</span>
- [Models and Optimizers](guide/models.md)<span>`#[module]`, built-in layers, `BatchNorm2d`, and optimizers.</span>
- [Mixed Precision](guide/precision.md)<span>`jit_autocast`, `BF16`, `FP16`, `FP8`, and `FP4` training.</span>
</div>

<div class="jacobi-index-group" markdown>
### Ecosystem and Examples

- [Hugging Face](guide/huggingface.md)<span>Pretrained tokenizers, safetensors, and Datasets.</span>
- [Export and Serving](guide/export.md)<span>Safetensors, ONNX, StableHLO MLIR, and HTTP serving.</span>
- [Examples](examples/index.md)<span>Complete MLP, CNN, ViT, Mini GPT, and benchmark walkthroughs.</span>
- [API Reference](api-reference/index.md)<span>Module index and generated Rustdoc reference.</span>
</div>

</div>

</div>
