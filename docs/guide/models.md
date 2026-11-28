# Models and Optimizers

## Defining Models with `#[module]`

Apply `#[module]` to any Rust struct. Jacobi derives `Clone` and teaches `jit`, `grad`, `jvp`, `vmap`, optimizers, and checkpointing how to walk your struct's tensors.

Plain config fields (`usize`, `f64`, `bool`, `String`, arrays, tuples, `Option<T>`, `Vec<T>`) pass through automatically with no skip attributes needed.

```rust
#[module]
struct TransformerBlock {
    norm: RmsNorm,
    attn: MultiheadAttention,
    proj: Linear,
    heads: usize,
    head_dim: usize,
}
```

Every `#[module]` gains helper methods out of the box.

- `model.num_params()` returns total scalar parameter count.
- `model.save("model.safetensors")?` and `model.load("model.safetensors")?` save and reload PyTorch-compatible checkpoints.
- `model.export(&sample_x, |m, x| m.forward(&x), "model.mlir")?` exports standalone StableHLO MLIR with weights baked in.
- `model.export_onnx(&sample_x, |m, x| m.forward(&x), "model.onnx")?` exports a standalone ONNX model (IR v9, Opset 18) with named weights.
- `model.to_bf16()`, `model.to_f16()`, `model.to_f32()`, and `model.to_dtype(dtype)` cast all floating-point parameters.
- `ravel_module(&model)` packs all leaves into a single flat 1D `Tensor` alongside an `Unravel<M>` handle for L-BFGS, Hessian analysis, or evolutionary algorithms.

## Sequential Pipelines (`Sequential` and `Layer`)

For fast prototyping without boilerplate structs, compose any built-in or custom `Layer` and stateless closures in `Sequential`. It implements `Module` and `Layer` directly with no nested generic tuple types, so it works with `jit`, `grad`, `AdamW`, `.save()`, and `.load()`.

```rust
let net = Sequential::new()
    .add(Linear::new(784, 256))
    .add_fn(|x| x.gelu())
    .add(LayerNorm::new(256))
    .add_residual(
        Sequential::new()
            .add(Linear::new(256, 256))
            .add_fn(|x| x.silu())
            .add(Linear::new(256, 256)),
    )
    .add(Linear::new(256, 10));

let y = net.forward(&x);
```

## Built-in Layers (`jacobi::nn`)

| Layer or function | Usage |
| --- | --- |
| `Linear` | `Linear::new(in_features, out_features)` |
| `LoraLinear` | `LoraLinear::from_linear(linear, rank, alpha)` with frozen base weights and `.merge()` |
| `Sequential` | `Sequential::new().add(layer).add_fn(\|x\| x.gelu()).add_residual(block)` |
| `Conv1d` / `Conv2d` / `Conv3d` | `Conv2d::new(in_ch, out_ch, k).stride(2)`, `Conv2d::grouped(...)`, `Conv2d::depthwise(ch, k)` |
| `ConvTranspose1d` / `ConvTranspose2d` | `ConvTranspose2d::new(in_ch, out_ch, k).stride(2).padding(1).output_padding(1)` |
| `BatchNorm2d` | `BatchNorm2d::new(channels)` with functional `forward_train`, `apply_stats`, and `forward_eval` |
| `GroupNorm` | `GroupNorm::new(num_groups, num_channels).eps(1e-5)` (channels-last `[B, ..., C]`) |
| `LayerNorm` / `RmsNorm` | `LayerNorm::new(dim)` / `RmsNorm::new(dim)` |
| `Embedding` | `Embedding::new(vocab_size, embed_dim)` |
| `RoPE` | `RoPE::new(head_dim, max_seq_len)` or `RoPE::with_base(...)` with `.apply` and `.apply_dynamic` |
| `MultiheadAttention` | `MultiheadAttention::new(dim, heads)` or `MultiheadAttention::gqa(dim, heads, kv_heads)` |
| `KvCache` | `KvCache::new(batch, kv_heads, max_seq, head_dim)` with `.append(&k, &v)` and `.reset()` |
| `Dropout` / `nn::dropout` | `nn::dropout(&x, 0.1)` |
| Activations | `relu`, `leaky_relu`, `elu`, `softplus`, `mish`, `swiglu`, `gelu`, `silu`, `sigmoid`, `log_sigmoid`, `softmax`, `log_softmax` |
| Attention & Sampling | `nn::scaled_dot_product_attention`, `nn::causal_mask`, `nn::sample`, `nn::sample_top_k`, `nn::sample_top_p` |
| Losses | `mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `bce_with_logits`, `kl_div`, `cosine_similarity`, `cross_entropy`, `cross_entropy_with_options` |

## Transformers, RoPE, and KV Caching

`MultiheadAttention` supports standard MHA, grouped-query attention (GQA), and multi-query attention (MQA), with built-in rotary embeddings (`RoPE`) and fixed-shape device-side `KvCache` updates via `dynamic_update_slice`.

```rust
let rope = RoPE::new(64, 2048);
let attn = MultiheadAttention::gqa(512, 8, 2);
let mut cache = KvCache::new(1, 2, 2048, 64);

// Prefill or decode without recompiling XLA shapes
let out = attn.forward_with_cache(&x, Some(&rope), &mut cache, None);
```

## Optimizers, EMA, and Schedules (`jacobi::optim`)

Optimizers own only their internal state (like Adam moments) and update your model in place with `opt.step(&mut model, &grads)`. Your model always stays a plain `M`.

```rust
let mut model = MyNet::new();
let mut opt = AdamW::new(&model, 1e-3).weight_decay(1e-2);
let mut ema = Ema::new(&model, 0.999);

let train_step = jit(move |(mut m, mut o): (MyNet, AdamW<MyNet>)| {
    let (loss, mut grads) = value_and_grad(|p| p.loss(&x, &y), &m);
    optim::clip_grad_norm(&mut grads, 1.0);
    o.step(&mut m, &grads);
    (m, o, loss)
});

for step in 0..100 {
    opt.set_lr(optim::warmup_cosine(1e-3, step, 10, 100)); // no recompile
    let loss;
    (model, opt, loss) = train_step.call((model, opt))?;
    ema.step(&model);
}
```

Available optimizers are `Sgd` (with optional momentum and weight decay), `Adam`, `AdamW`, `RMSprop`, and `Muon` (Newton-Schulz orthogonalized momentum for 2D matrix weights). Use `.no_decay_1d(&model)` or `.weight_decay_filter(&model, |name, t| ...)` on `Adam` and `AdamW` to skip weight decay on biases and normalization scales. `Ema` tracks exponential moving averages of any `#[module]`.

Gradient utilities include `optim::clip_grad_norm`, `optim::clip_grad_value`, and `optim::global_norm`. Built-in schedules are `optim::linear_warmup`, `optim::step_decay`, `optim::one_cycle`, `optim::cosine_decay`, `optim::warmup_cosine`, and `optim::wsd_schedule`.

## Data Loading (`Dataset` and `DataLoader`)

Implement `Dataset` (`len` and `get`) and pass it to `DataLoader` for deterministic per-epoch shuffling, batching, custom collation, and background prefetching over `Prefetcher`.

```rust
use std::sync::Arc;

let loader = DataLoader::new(Arc::new(my_dataset), 64, collate_fn)
    .shuffle(true)
    .drop_last(true)
    .prefetch(2)
    .seed(42);

for batch in loader.iter_epoch(epoch) {
    // Runs on background prefetch queue while accelerator executes previous batch
}
```
