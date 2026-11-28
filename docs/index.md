---
title: Jacobi
hide:
  - navigation
  - toc
---

# Jacobi { .jacobi-sr-only }

<div class="jacobi-hero" markdown>

<div class="jacobi-banner-frame">
  <img src="assets/banner.png" alt="Jacobi">
</div>

<p class="jacobi-hero-lead">
A machine learning framework for Rust compiled via XLA and PJRT to CPUs, GPUs (CUDA, Metal, ROCm), and TPUs.
</p>

<div class="jacobi-hero-actions">
  <a class="md-button md-button--primary" href="getting-started/">Get Started</a>
  <a class="md-button" href="guide/">Read the Guide</a>
  <a class="md-button" href="api-reference/">API Reference</a>
</div>

<div class="jacobi-install">
  <span>$</span><code>cargo add jacobi</code>
</div>

</div>

<div class="grid cards jacobi-cards-3col" markdown>

-   :material-flash-outline: **Zero Runtime Setup**

    ---

    Add the crate and run. PJRT plugins download automatically on first use, with no `protoc` or `libclang` needed.

-   :material-function-variant: **Composable Transforms**

    ---

    Combine `jit`, `grad`, `vmap`, `for_loop`, and `while_loop` freely across plain Rust functions and structs.

-   :material-layers-outline: **PyTorch Ergonomics**

    ---

    Build models with `#[module]`, `Linear`, `Conv2d`, `LayerNorm`, `Embedding`, stateful `AdamW`, and implicit device RNG.

-   :material-chip: **Low-Precision Training**

    ---

    Train natively in `BF16`, `FP16`, `FP8`, and `FP4` with automatic `f32` stability for norms, softmax, and losses.

-   :material-hub-outline: **Hugging Face Native**

    ---

    Built on the official Rust `tokenizers`, `safetensors`, and `hf-hub` crates, plus Hugging Face Datasets streaming.

-   :material-export-variant: **Export Anywhere**

    ---

    Save PyTorch-compatible `.safetensors`, export standalone `.onnx` or StableHLO `.mlir`, or serve over HTTP.

</div>

## A Quick Look { .jacobi-section-title }

=== "Training Step"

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

    let mut model = Mlp { l1: Linear::new(1, 128), l2: Linear::new(128, 1) };
    let mut opt = AdamW::new(&model, 1e-3);

    let train_step = jit(move |(mut m, mut o): (Mlp, AdamW<Mlp>)| {
        let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &y), &m);
        o.step(&mut m, &grads);
        (m, o, loss)
    });
    ```

=== "Autodiff"

    ```rust
    use jacobi::prelude::*;

    fn main() -> Result<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
        let (y, dx) = value_and_grad(|t| (&t * &t).sum(), &x);

        println!("y  = {}", y.item()?);          // 14
        println!("dx = {:?}", dx.to_vec_f32()?); // [2.0, 4.0, 6.0]
        Ok(())
    }
    ```

=== "ONNX and StableHLO Export"

    ```rust
    // Save weights as PyTorch-compatible safetensors
    model.save("model.safetensors")?;

    // Export standalone ONNX (IR v9, Opset 18) with named weights
    model.export_onnx(&sample_x, |m, x| m.forward(&x), "model.onnx")?;

    // Export standalone StableHLO MLIR
    model.export(&sample_x, |m, x| m.forward(&x), "model.mlir")?;
    ```

## Explore the Docs { .jacobi-section-title }

<div class="grid cards jacobi-cards-2col" markdown>

-   :material-rocket-launch-outline: **[Getting Started](getting-started.md)**

    ---

    Install Jacobi and train your first compiled neural network in a few minutes.

-   :material-book-open-outline: **[User Guide](guide/index.md)**

    ---

    Deep dives on tensors, transforms, `#[module]`, mixed precision, Hugging Face, and export.

-   :material-code-braces: **[Examples](examples/index.md)**

    ---

    Walkthroughs of complete MLP, CNN, Vision Transformer, Mini GPT, and benchmark programs.

-   :material-api: **[API Reference](api-reference/index.md)**

    ---

    Structured index of every module and direct links to full Rustdoc documentation.

</div>
