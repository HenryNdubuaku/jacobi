<p align="center">
  <img src="assets/banner.png" alt="Jacobi" width="100%">
</p>

# Welcome to Jacobi

Jacobi is a friendly, fast machine learning framework for Rust. If you have ever used PyTorch, you will feel right at home, and under the hood [XLA/PJRT](https://openxla.org/xla) compiles your code for CPUs, GPUs (CUDA, Metal, ROCm), and TPUs.

- **Zero setup.** Run `cargo add jacobi` and go. Jacobi downloads the right hardware plugin automatically on first run.
- **Familiar Rust.** Plain structs with `#[module]`, stateful optimizers (`Sgd`, `Adam`, `AdamW`), and effortless randomness with no backend generics or manual RNG keys.
- **Ready for real models.** `jit`, `grad`, `vmap`, `BF16` / `FP8` / `FP4` mixed precision, and official Hugging Face `tokenizers`, `safetensors`, `hf-hub`, and Datasets support.

## A Quick Taste

```rust
use jacobi::prelude::*;

fn main() -> Result<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
    let y = (&x * &x).sum();

    // Reverse-mode autodiff in one line
    let dx = grad(|t| (&t * &t).sum(), &x);

    println!("y  = {}", y.item()?);          // 14
    println!("dx = {:?}", dx.to_vec_f32()?); // [2.0, 4.0, 6.0]
    Ok(())
}
```

## Where to Go Next

- **[Getting Started](getting-started.md)** walks you through installing Jacobi and training your first neural network in 5 minutes.
- **[Guide](guide.md)** covers tensors, `jit`/`grad`/`vmap`, `#[module]`, mixed precision, and Hugging Face tools.
- **[Examples](examples.md)** walks through runnable MLP, CNN, Vision Transformer, GPT, and benchmark programs.
- **[API Reference](https://henryndubuaku.github.io/jacobi/api/jacobi/)** is the generated `rustdoc` reference for every type and function.
