# Models and Optimizers

## Defining Models with `#[module]`

Apply `#[module]` to any Rust struct. Jacobi derives `Clone` and teaches `jit`, `grad`, `vmap`, optimizers, and checkpointing how to walk your struct's tensors.

Plain config fields (`usize`, `f64`, `bool`, `String`, arrays, tuples) pass through automatically with no skip attributes needed.

```rust
#[module]
struct TransformerBlock {
    norm: LayerNorm,
    qkv: Linear,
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

## Built-in Layers (`jacobi::nn`)

| Layer or function | Usage |
| --- | --- |
| `Linear` | `Linear::new(in_features, out_features)` |
| `Conv1d` / `Conv2d` / `Conv3d` | `Conv2d::new(in_ch, out_ch, k).stride(2)`, `Conv2d::grouped(...)`, `Conv2d::depthwise(ch, k)` |
| `BatchNorm2d` | `BatchNorm2d::new(channels)` with functional `forward_train`, `apply_stats`, and `forward_eval` |
| `LayerNorm` / `RmsNorm` | `LayerNorm::new(dim)` / `RmsNorm::new(dim)` |
| `Embedding` | `Embedding::new(vocab_size, embed_dim)` |
| `Dropout` / `nn::dropout` | `nn::dropout(&x, 0.1)` |
| Attention | `nn::scaled_dot_product_attention(&q, &k, &v, Some(&mask))` and `nn::causal_mask(seq_len)` |
| Losses | `nn::mse_loss(&pred, &target)` and `nn::cross_entropy(&logits, &targets)` |

## Optimizers (`jacobi::optim`)

Optimizers own only their internal state (like Adam moments) and update your model in place with `opt.step(&mut model, &grads)`. Your model always stays a plain `M`.

```rust
let mut model = MyNet::new();
let mut opt = AdamW::new(&model, 1e-3).weight_decay(1e-2);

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
}
```

Available optimizers are `Sgd::new(&model, lr)` (or `Sgd::with_momentum(&model, lr, 0.9)`), `Adam::new(&model, lr)`, and `AdamW::new(&model, lr)`. Gradient utilities include `optim::clip_grad_norm`, `optim::clip_grad_value`, `optim::global_norm`, `optim::cosine_decay`, and `optim::warmup_cosine`.
