# Examples

All runnable examples live in the [`examples/`](https://github.com/HenryNdubuaku/jacobi/tree/main/examples) directory. Run any example with `cargo run --release --example <name>` (set `JACOBI_BACKEND=cpu` to force CPU):

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example benchmark
```

## MLP (`examples/mlp.rs`)

Trains a 2-layer MLP on `sin(x)` by compiling an entire epoch—`Tensor::randperm` shuffling, `for_loop` over 64 minibatches, reverse-mode `grad`, and `Sgd` updates—into a single XLA executable. Also demonstrates `.safetensors` checkpointing and standalone StableHLO `.mlir` export.

## Convolutional Neural Network (`examples/cnn.rs`)

```rust
#[module]
struct TinyCnn {
    c1: Conv2d,
    c2: Conv2d,
    head: Linear,
}

impl TinyCnn {
    fn new(classes: usize) -> Self {
        Self {
            c1: Conv2d::new(1, 8, 3).stride(2),
            c2: Conv2d::new(8, 16, 3).stride(2),
            head: Linear::new(16, classes),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.c1.forward(x).relu();
        let h = self.c2.forward(&h).relu();
        self.head.forward(&h.mean_axes(&[1, 2]))
    }
}
```

Trains with `AdamW::new(&model, 1e-2).weight_decay(1e-4)` and `value_and_grad` inside `jit`.

## Vision Transformer (`examples/vit.rs`)

Implements patch projection, learnable `[CLS]` token and positional embeddings (`Tensor::randn`), multi-head `nn::scaled_dot_product_attention`, `LayerNorm`, and GELU MLP blocks trained with `Adam`.

## Autoregressive GPT (`examples/gpt.rs`)

Demonstrates:

- `Vec<Block>` inside a `#[module]` struct (zero boilerplate)
- Multi-head causal self-attention via `nn::causal_mask`
- Implicit RNG (`Tensor::randint`) inside a compiled `for_loop` training chunk
- Compiled autoregressive token generation with `logits.sample()` inside `for_loop`

```rust
let generate = jit(|(model, window): (Gpt, Tensor)| {
    let generated = Tensor::zeros(&[64]).to_i32();
    let (_win, generated) = for_loop(64, (window, generated), |step, (win, out)| {
        let logits = model.forward(&win.reshape(&[1, block_size])).index(0).index(-1);
        let next_tok = logits.sample();
        let next_win = Tensor::concat(&[&win.slice_axis(0, 1, block_size), &next_tok.reshape(&[1])], 0);
        let next_out = out + step.one_hot(64).to_i32() * next_tok;
        (next_win, next_out)
    });
    generated
});
```

## Hardware Benchmark (`examples/benchmark.rs`)

Benchmarks a fused `1-1024-1024-1` tanh network across CPU and any installed accelerator (CUDA, Metal, ROCm, TPU), checking convergence and reporting median training times and speedup.
