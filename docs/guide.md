# Jacobi Framework Guide

## 1. Backends & Configuration

Jacobi initializes a thread-local default PJRT backend lazily on first use and automatically downloads the right plugin into `~/.jacobi/` if not yet cached.

```rust
use jacobi::prelude::*;

// Optional overrides:
use_backend(Backend::Cpu)?;
manual_seed(42);
println!("backend: {}", backend_name()?);
```

Environment variables:
- `JACOBI_BACKEND=cpu|cuda|metal|tpu|rocm|oneapi`
- `PJRT_PLUGIN_PATH=/path/to/libpjrt_*.so`
- `JACOBI_OFFLINE=1` (disable automatic plugin downloads)
- `JACOBI_SEED=<u64>` (sets the initial default RNG seed)
- `JACOBI_LOGS=1` (shows XLA C++ logs)
- `XLA_FLAGS=...`

## 2. Tensors & Operations

`Tensor` supports both eager execution and whole-graph tracing inside `jit` / `grad` / `vmap` / `for_loop` / `while_loop`.

- **Constructors:** `Tensor::from_f32`, `from_f64`, `from_i32`, `from_i64`, `from_u32`, `scalar`, `zeros`, `ones`, `full`, `arange`, `linspace`, `rand`, `randn`, `randint`, `randperm`.
- **Elementwise & operators:** `+`, `-`, `*`, `/`, unary `-`, `pow`, `powf`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `relu`, `gelu`, `silu`, `sin`, `cos`, `floor`, `ceil`, `round`, `maximum`, `minimum`, `clamp`, `modulo`.
- **Comparisons & select:** `eq_tensor`, `ne_tensor`, `lt`, `le`, `gt`, `ge`, `*_scalar`, `Tensor::where_select`, `where_scalars`.
- **Reductions:** `sum`, `sum_axis`, `sum_axes`, `mean`, `mean_axis`, `mean_axes`, `max`, `max_axis`, `min`, `min_axis`, `var`, `std`, `norm`, `logsumexp`, `logsumexp_axis`, `softmax`, `softmax_axis`.
- **Shape & linear algebra:** `matmul` (1D/2D/batched N-D with broadcasting), `reshape`, `flatten`, `unsqueeze`, `squeeze`, `broadcast_to`, `transpose`, `permute`, `concat`, `stack`, `slice_axis`, `dynamic_slice`, `pad`, `reverse`.
- **Indexing, sampling & autodiff control:** `take`, `index` (supports negative indices like `-1`), `sort`, `argsort`, `argmax`, `argmin`, `one_hot`, `bincount`, `cumsum`, `dropout`, `sample`, `sample_temperature`, `random_windows`, `detach`, `item`, `numel`.
- **Vision:** `conv2d`, `max_pool2d`, `avg_pool2d`, `resize_bilinear`, `crop`.

Errors propagate lazily on `Tensor` (never panicking inside arithmetic expressions) and surface cleanly as `Err(jacobi::Error)` from `jit(...).call(...)`, `eval(...)`, `to_host()`, `item()`, or `check()`.

## 3. Randomness (PyTorch-Style, XLA-Compiled)

Unlike JAX, you never need to split or pass PRNG keys manually:

```rust
manual_seed(42);

let x = Tensor::randn(&[32, 64]);
let perm = Tensor::randperm(32);
let idx = Tensor::randint(0, 100, &[8]);
let dropped = nn::dropout(&x, 0.1);
let tok = logits.sample();
```

Under the hood, Jacobi keeps a Threefry PRNG state on device and automatically threads it as a hidden input/output through `jit`, `eval`, `for_loop`, `while_loop`, and `vmap`—so repeated `jit` calls and loop iterations always produce fresh, statistically independent draws with zero host sync and full determinism under `manual_seed`. (Explicit functional `jacobi::rng::Key` remains available if you ever want manual key control.)

## 4. Composable Transforms

- **`jit(|input| ...)`** — Traces and compiles once per unique `(shape, dtype)` signature. Cached in memory and on disk (`~/.jacobi/cache`).
- **`eval(|| ...)`** — One-shot compile & execute helper.
- **`grad(|params| loss, &params)`** & **`value_and_grad(...)`** — Reverse-mode autodiff over any `Module`. Supports higher-order derivatives and `x.detach()` to stop gradients.
- **`jacobian(|x| f(x), &x)`** — Full Jacobian for 1D vector functions.
- **`vmap(|x| f(x), &batch)`** — Vectorizes over axis 0. Nestable and composable with `grad` (`vmap(grad(...))` for per-example gradients, `grad(vmap(...))` for batched loss gradients).
- **`for_loop(steps, init, |step, state| ...)`** — Fused `stablehlo.while` loop; automatically unrolls inside `grad` and automatically carries RNG state when random ops are used.
- **`while_loop(init, |state| cond, |state| ...)`** — Condition-driven `stablehlo.while` loop.

## 5. `#[module]`, Layers, Low-Precision Training & Optimizers

```rust
#[module]
struct MyModel {
    conv: Conv2d,
    norm: LayerNorm,
    head: Linear,
    dropout_rate: f64, // primitives pass through automatically
}

let mut model = MyModel {
    conv: Conv2d::new(3, 16, 3).stride(2),
    norm: LayerNorm::new(16),
    head: Linear::new(16, 10),
    dropout_rate: 0.1,
};
let mut opt = AdamW::new(&model, 1e-3).weight_decay(1e-2);

// Works eagerly OR inside jit / for_loop:
let (loss, mut grads) = value_and_grad(|m| m.loss(&x, &y), &model);
optim::clip_grad_norm(&mut grads, 1.0);
opt.step(&mut model, &grads);
opt.set_lr(optim::cosine_decay(1e-3, step, total_steps)); // no XLA recompile
```

### BF16, FP16, FP8 & FP4 Training

Jacobi supports native XLA/StableHLO low-precision dtypes (`Dtype::BF16`, `Dtype::F16`, `Dtype::F8E4M3FN`, `Dtype::F8E5M2`, `Dtype::F4E2M1FN`) with explicit accumulation (`matmul_in`) and FP32-safe `LayerNorm`, `RmsNorm`, `cross_entropy`, and `scaled_dot_product_attention`:

```rust
// BF16 mixed-precision training with FP32 master weights & AdamW:
let (loss, grads) = value_and_grad(|m| {
    nn::mse_loss(&m.to_bf16().forward(&x.to_bf16()).to_f32(), &y)
}, &model);
opt.step(&mut model, &grads);

// Dynamically scaled FP8 (f8E4M3FN) & Blackwell FP4 (f4E2M1FN) matmuls with f32 accumulation:
let y_fp8 = nn::fp8_linear(&layer, &x);
let y_fp4 = nn::fp4_linear(&layer, &x);
```

Every `#[module]` automatically derives `Clone` and gains `num_params`, `to_bf16`, `to_f16`, `to_f32`, `to_dtype`, `map`, `zip_map`, `update`, `update_in_place`, `zeros_like`, `save`, `load`, and `export`.

## 6. Hugging Face Ecosystem & I/O (`jacobi::hub`, `jacobi::io`)

Jacobi integrates directly with the official Rust [`tokenizers`](https://crates.io/crates/tokenizers), [`safetensors`](https://crates.io/crates/safetensors), and [`hf-hub`](https://crates.io/crates/hf-hub) crates (enabled by default via the `hf` feature; disable with `default-features = false` for a minimal core):

```rust
// Load any Hugging Face tokenizer (BPE, Unigram/SentencePiece, WordPiece)
let tok = Tokenizer::from_pretrained("gpt2")?;
let ids = tok.encode_tensor("Hello from Jacobi!")?;

// Download single or sharded safetensors weights from HF Hub
let weights = hub::load_safetensors("Qwen/Qwen2.5-0.5B")?;

// Stream rows or tokenized text from any Hugging Face dataset
let ds = hub::load_dataset("roneneldan/TinyStories", "default", "train");
let train_tokens = ds.tokenize_column(&tok, "text", 0, 100)?;
```

All I/O modules:
- `hub::{download, dataset_file, load_tokenizer, load_config, load_safetensors, load_into, load_dataset}`
- `io::text::{Tokenizer, load_bytes, decode_bytes}`
- `io::safetensors::{save, load_map, load_sharded, load_into, load_from_map}`
- `io::npy::{load_npy, save_npy, load_idx_gz}`
- `io::image::{load_png, save_png}`
- `io::audio::{load_wav, save_wav}`
- `io::table::{load_csv, save_csv}`
- `io::plot::Figure` (renders `.svg` line, scatter, and `imshow` plots)
- `io::export::{export_mlir, trace_export_mlir}`
- `io::serve::serve_mlir`
- `io::net::fetch`
