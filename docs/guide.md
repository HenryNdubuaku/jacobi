# Guide

A short tour of Jacobi's building blocks. Everything works the same way eagerly and inside `jit`.

## Tensors

Create tensors on the active device and combine them with standard Rust operators (`+`, `-`, `*`, `/`, `-x`) and NumPy/PyTorch broadcasting.

| Category | Common operations |
| --- | --- |
| **Create** | `from_f32`, `from_i32`, `scalar`, `zeros`, `ones`, `full`, `arange`, `linspace` |
| **Random** | `rand`, `randn`, `randint`, `randperm` |
| **Math** | `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `sigmoid`, `relu`, `gelu`, `silu`, `clamp` |
| **Reduce** | `sum`, `mean`, `max`, `min`, `var`, `std`, `softmax`, `logsumexp` (and `*_axis` / `*_axes`) |
| **Shape** | `matmul`, `matmul_in`, `reshape`, `unsqueeze`, `squeeze`, `transpose`, `permute`, `concat`, `stack`, `slice_axis`, `pad` |
| **Index & Sort** | `take`, `index` (supports `-1`), `dynamic_slice`, `sort`, `argsort`, `argmax`, `argmin`, `one_hot`, `cumsum` |
| **Vision** | `conv2d`, `max_pool2d`, `avg_pool2d`, `resize_bilinear`, `crop` |
| **Control & Read** | `detach`, `item`, `to_vec_f32`, `to_host`, `shape`, `dtype`, `numel` |

## Transforms

Jacobi compiles plain Rust functions into fused XLA programs, and all transforms compose freely.

- **`jit(|x| ...)`** traces once per `(shape, dtype)` signature and caches the compiled executable in memory and on disk.
- **`eval(|| ...)`** compiles and runs a block in one shot.
- **`grad(|p| loss, &p)`** and **`value_and_grad(...)`** compute reverse-mode gradients over any `#[module]`. Higher-order derivatives work out of the box, and `x.detach()` stops gradients.
- **`jacobian(|x| f(x), &x)`** computes the full Jacobian for a 1D vector function.
- **`vmap(|x| f(x), &batch)`** vectorizes a function over axis 0. Composing `vmap(grad(...))` gives per-example gradients.
- **`for_loop(n, state, |step, s| ...)`** compiles an entire training or generation loop into one `stablehlo.while` op on device, and unrolls automatically inside `grad`.
- **`while_loop(state, |s| cond, |s| body)`** runs a condition-driven compiled loop on device.

## Randomness

Set a seed once with `manual_seed(42)` and sample anywhere without manual key splitting.

```rust
manual_seed(42);

let noise = Tensor::randn(&[32, 64]);
let perm = Tensor::randperm(32);
let idx = Tensor::randint(0, 100, &[8]);
let dropped = nn::dropout(&noise, 0.1);
let token = logits.sample();
```

Jacobi keeps a Threefry PRNG state on device and threads it automatically through `jit`, `for_loop`, `while_loop`, and `vmap`, so every call and loop step gets fresh, reproducible draws.

## Modules, Layers, and Optimizers

Put `#[module]` on any model struct. Config fields like `usize`, `f64`, `bool`, and `String` pass through automatically with no skip attributes needed.

```rust
#[module]
struct Block {
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    dropout: f64,
}
```

In `jacobi::nn`, you get `Linear`, `Conv2d::new(in_ch, out_ch, kernel).stride(2)`, `LayerNorm`, `RmsNorm`, `Embedding`, `Dropout`, `scaled_dot_product_attention`, `causal_mask`, `mse_loss`, and `cross_entropy`.

In `jacobi::optim`, you get `Sgd`, `Adam`, `AdamW`, `clip_grad_norm`, `clip_grad_value`, `cosine_decay`, and `warmup_cosine`.

```rust
let mut opt = AdamW::new(&model, 1e-3).weight_decay(1e-2);
let (loss, mut grads) = value_and_grad(|m| m.loss(&x, &y), &model);
optim::clip_grad_norm(&mut grads, 1.0);
opt.step(&mut model, &grads);
opt.set_lr(optim::cosine_decay(1e-3, step, total_steps)); // no recompile
```

Every `#[module]` also gives you `.num_params()`, `.save("model.safetensors")`, `.load("model.safetensors")`, and `.export(...)`.

## Mixed Precision (BF16, FP16, FP8, FP4)

Keep master weights and optimizer moments in `f32`, and run forward and backward passes in low precision.

```rust
// BF16 mixed-precision step
let (loss, grads) = value_and_grad(
    |m| nn::mse_loss(&m.to_bf16().forward(&x.to_bf16()).to_f32(), &y),
    &model,
);
opt.step(&mut model, &grads);

// Dynamically scaled FP8 (f8E4M3FN) and Blackwell FP4 (f4E2M1FN)
let y_fp8 = nn::fp8_linear(&layer, &x);
let y_fp4 = nn::fp4_linear(&layer, &x);
```

`LayerNorm`, `RmsNorm`, `cross_entropy`, and `scaled_dot_product_attention` automatically upcast reductions and softmax to `f32` when given low-precision inputs.

## Hugging Face and I/O

Jacobi integrates directly with official `tokenizers`, `safetensors`, and `hf-hub` crates (enabled by default; disable with `default-features = false`).

```rust
// Load any HF tokenizer (BPE, SentencePiece/Unigram, WordPiece)
let tok = Tokenizer::from_pretrained("gpt2")?;
let ids = tok.encode_tensor("Hello from Jacobi!")?;

// Load single or sharded safetensors checkpoints from HF Hub
let weights = hub::load_safetensors("Qwen/Qwen2.5-0.5B")?;

// Stream rows or tokenized text from any HF dataset
let ds = hub::load_dataset("roneneldan/TinyStories", "default", "train");
let tokens = ds.tokenize_column(&tok, "text", 0, 100)?;
```

Built-in I/O in `jacobi::io` also covers `.npy` and gzipped IDX (`io::npy`), `.png` (`io::image`), `.wav` (`io::audio`), `.csv` (`io::table`), SVG plots (`io::plot`), StableHLO export (`io::export`), and HTTP serving (`io::serve`).

## Backends and Environment Variables

| Variable | Effect |
| --- | --- |
| `JACOBI_BACKEND` | Force `cpu`, `cuda`, `metal`, `tpu`, `rocm`, or `oneapi` |
| `PJRT_PLUGIN_PATH` | Use a specific PJRT `.so` / `.dylib` file |
| `JACOBI_OFFLINE=1` | Disable automatic PJRT plugin downloads |
| `JACOBI_SEED` | Set the initial default RNG seed |
| `JACOBI_LOGS=1` | Show verbose XLA C++ logs |
| `HF_TOKEN` | Authenticate with gated Hugging Face repos and datasets |
