<p align="center">
  <img src="assets/banner.png" alt="Jacobi" width="100%">
</p>

# Welcome to Jacobi

Jacobi is a machine learning framework for Rust compiled via [XLA/PJRT](https://openxla.org/xla) to CPUs, GPUs (CUDA, Metal, ROCm), and TPUs.

- Downloads PJRT plugins automatically on first run with no `protoc` or `libclang` required.
- Supports `jit`, `grad`, `vmap`, `for_loop`, stateful optimizers (`Sgd`, `Adam`, `AdamW`), implicit RNG, and `BF16` / `FP16` / `FP8` / `FP4` mixed-precision training.
- Integrates with Hugging Face `tokenizers`, `safetensors` (including sharded checkpoints), `hf-hub`, and Datasets, plus `.npy`, `.png`, `.wav`, `.csv`, StableHLO export, and HTTP serving.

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
- **[Guide](guide/tensors.md)** covers tensors, `jit`/`grad`/`vmap`, `#[module]`, mixed precision, and Hugging Face tools.
- **[Examples](examples.md)** walks through runnable MLP, CNN, Vision Transformer, GPT, and benchmark programs.
- **[Rustdoc](https://henryndubuaku.github.io/jacobi/api/jacobi/)** is the generated API reference for every type and function.
