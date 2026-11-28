# Examples

Every example below is a complete, runnable program in [`examples/`](https://github.com/HenryNdubuaku/jacobi/tree/main/examples). Clone the repo and try any of them out.

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example benchmark
```

Put `JACOBI_BACKEND=cpu` in front of any command if you want to run on CPU.

---

## 1. MLP (Fused Epochs and Export)

Find the full code in [`examples/mlp.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/mlp.rs). You will see `#[module]`, `Sgd`, `Tensor::randperm`, `for_loop`, `.safetensors` checkpointing, and `.mlir` export in action.

This example fits a 2-layer MLP to `sin(x)`. Instead of bouncing back into Rust for each minibatch, the entire epoch compiles into a single XLA program that shuffles 4,096 points, slices 64 minibatches, computes gradients, and updates weights on device.

```rust
let mut model = Mlp::new(128);
let mut opt = Sgd::new(&model, 0.03);

let train_epoch = jit(move |(mut model, mut opt): (Mlp, Sgd<Mlp>)| {
    let perm = Tensor::randperm(n);
    let xs = inputs.take(&perm);
    let ts = targets.take(&perm);

    (model, opt) = for_loop(batches, (model, opt), |step, (mut m, mut o)| {
        let start = step * (batch_size as f64);
        let x = xs.dynamic_slice(&start, batch_size);
        let t = ts.dynamic_slice(&start, batch_size);
        let grads = grad(|p| p.loss(&x, &t), &m);
        o.step(&mut m, &grads);
        (m, o)
    });

    let epoch_loss = model.loss(&inputs, &targets);
    (model, opt, epoch_loss)
});
```

After 20 epochs, the script saves the trained weights to `.safetensors`, reloads them, prints predictions, and exports a standalone StableHLO `.mlir` file.

---

## 2. CNN (Image Classification)

Find the full code in [`examples/cnn.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/cnn.rs). This example introduces `Conv2d`, global average pooling, `nn::cross_entropy`, `value_and_grad`, and `AdamW`.

It classifies synthetic horizontal vs. vertical bar images (`NHWC` layout) with two strided convolutions.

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

A single `jit`-compiled `AdamW` step brings cross-entropy loss from `0.696` down to `0.000` in 40 steps.

---

## 3. Vision Transformer (ViT)

Find the full code in [`examples/vit.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/vit.rs). This shows how to patchify images, declare learnable `Tensor` parameters (`cls_token`, `pos_emb`), use multi-head `nn::scaled_dot_product_attention`, and mix config fields (`heads`, `patch`) cleanly inside `#[module]`.

```rust
#[module]
struct TinyViT {
    patch_proj: Linear,
    cls_token: Tensor,
    pos_emb: Tensor,
    block: TransformerBlock,
    norm: LayerNorm,
    head: Linear,
    patch: usize, // plain config field that passes through automatically
}
```

Inside `TransformerBlock::forward`, QKV projections are reshaped into heads and passed straight to `nn::scaled_dot_product_attention`.

```rust
let qkv = self.qkv.forward(&h)
    .reshape(&[b, t, 3, self.heads, self.head_dim])
    .permute(&[2, 0, 3, 1, 4]);
let attn = nn::scaled_dot_product_attention(&qkv.index(0), &qkv.index(1), &qkv.index(2), None)
    .permute(&[0, 2, 1, 3])
    .reshape(&[b, t, dim]);
```

---

## 4. Mini GPT (Training and Generation)

Find the full code in [`examples/gpt.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gpt.rs). It combines `Vec<Block>` stacks, `Embedding`, `nn::causal_mask`, `Tensor::randint` inside `for_loop`, and compiled token sampling with `logits.sample()`.

First, it trains a 2-layer causal Transformer on Shakespeare text in fused 20-step chunks with zero manual RNG key plumbing.

```rust
let train_chunk = jit(move |(mut model, mut opt): (Gpt, Adam<Gpt>)| {
    (model, opt) = for_loop(20, (model, opt), |_step, (mut m, mut o)| {
        let starts = Tensor::randint(0, (data_len - block_size - 1) as i64, &[batch_size]);
        let bx = train_data.dynamic_slice(&starts, block_size);
        let by = train_data.dynamic_slice(&(&starts + 1.0), block_size);
        let grads = grad(|p| p.loss(&bx, &by), &m);
        o.step(&mut m, &grads);
        (m, o)
    });
    let loss = model.loss(&eval_x, &eval_y);
    (model, opt, loss)
});
```

Then it compiles 64 steps of autoregressive sampling into a single XLA loop.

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

---

## 5. Hardware Benchmark

Find the full code in [`examples/benchmark.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/benchmark.rs). This shows how to switch backends at runtime with `use_backend(...)` and measure compile time vs. execution time.

It runs a fused `1-1024-1024-1` tanh network for 200 steps on CPU and on any installed accelerator (CUDA, Metal, ROCm, or TPU), checks that losses match, and prints median training time and speedup.

```sh
cargo run --release --example benchmark
# Or customize the step count
cargo run --release --example benchmark -- 50
```
