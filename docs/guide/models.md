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
- `model.to_device(idx)?` (or `to_device(&model, idx)?`) moves every tensor leaf of a module to target `device_idx`.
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
| `LayerNorm` / `RmsNorm` | `LayerNorm::new(dim)` / `RmsNorm::new(dim)` (functional `nn::layer_norm`, `nn::rms_norm`) |
| `Embedding` | `Embedding::new(vocab_size, embed_dim)` |
| `RoPE` | `RoPE::new(head_dim, max_seq_len)` or `RoPE::with_base(...)` with `.apply`, `.apply_dynamic` and `.apply_positions` |
| `MultiheadAttention` | `MultiheadAttention::new(dim, heads)` or `MultiheadAttention::gqa(dim, heads, kv_heads)`, with `.forward_documents` for packed documents |
| `KvCache` | `KvCache::new(batch, kv_heads, max_seq, head_dim)` with `.append(&k, &v)` and `.reset()` |
| `Dropout` / `nn::dropout` | `nn::dropout(&x, 0.1)` |
| Activations and Norms | `relu`, `leaky_relu`, `elu`, `softplus`, `mish`, `swiglu`, `softcap`, `gelu`, `silu`, `sigmoid`, `log_sigmoid`, `softmax`, `log_softmax`, `rms_norm`, `layer_norm` |
| Attention and Sampling | `nn::flash_attention`, `nn::flash_attention_varlen`, `nn::scaled_dot_product_attention`, `nn::causal_mask`, `nn::kv_cache_mask`, `nn::sample`, `nn::sample_top_k`, `nn::sample_top_p` |
| MoE and Large Vocab | `nn::moe_swiglu_dispatch`, `nn::moe_swiglu_dispatch_local`, `nn::moe_swiglu_dispatch_all_to_all`, `MoeDispatchConfig`, `nn::chunked_lm_head_loss`, `nn::chunked_cross_entropy`, `nn::chunked_cross_entropy_indexed`, `nn::chunked_cross_entropy_indexed_tn`, `nn::batch_fused_apply` |
| Losses | `mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `bce_with_logits`, `kl_div`, `cosine_similarity`, `cross_entropy`, `cross_entropy_with_options`, `chunked_cross_entropy`, `chunked_lm_head_loss` |

## Large-Scale LLM Primitives (FlashAttention, Sparse MoE, and Chunked LM Head)

For 4K+ context and large-vocabulary LLMs, Jacobi provides native differentiable primitives that absorb HBM and routing complexity directly inside `nn`.

- `nn::flash_attention(&q, &k, &v, causal, scale)` automatically dispatches to cuDNN FlashAttention-2/3 on CUDA (`BF16`/`F16`, `16 <= D <= 256`) and causal lower-triangular block-tiled FlashAttention for larger head dims or other backends.
- `nn::moe_swiglu_dispatch_all_to_all` and `nn::moe_swiglu_dispatch` implement O(SK) capacity-bounded sparse SwiGLU MoE routing for both `[S, H]` and `[B, T, H]` inputs, with automatic backend FP8 Tensor Core detection via `MoeDispatchConfig::default()`.
- `nn::chunked_cross_entropy(&hidden, &lm_head_w, &targets, chunk_tokens)` and `nn::chunked_lm_head_loss(&hidden, &lm_head_w, chunk_tokens, loss_fn)` stream large vocabularies (128k to 262k+) through a checkpointed `for_loop` without materializing `[B * T, V]` logits in HBM (handling non-divisible token counts automatically).

```rust
// Constant-HBM cross-entropy over a 262k vocabulary at 4K context
let loss = nn::chunked_cross_entropy(&hidden, &lm_head_w, &targets, 2048);
```

## Transformers, RoPE, and KV Caching

`MultiheadAttention` supports standard MHA, grouped-query attention (GQA), and multi-query attention (MQA), with built-in rotary embeddings (`RoPE`) and fixed-shape device-side `KvCache` updates via `dynamic_update_slice`.

```rust
let rope = RoPE::new(64, 2048);
let attn = MultiheadAttention::gqa(512, 8, 2);
let mut cache = KvCache::new(1, 2, 2048, 64);

// Prefill or decode without recompiling XLA shapes
let out = attn.forward_with_cache(&x, Some(&rope), &mut cache, None);
```

### Packed Documents and Prefix-LM Training

To train on documents packed back to back into fixed rows, describe them with `nn::Documents` and call the attention layer's `forward_documents`; give the loss per-token weights to train on part of each document. Each document is a flat `(start, prefix_len, len)`: its first `prefix_len` tokens (a prompt, an encoded image, a transcript to condition on) attend to each other in both directions, and the rest attend causally to the prefix and earlier tokens. Nothing attends across documents, and RoPE runs at positions within each document.

```rust
// Two rows of 4,096 tokens holding three documents; the first two have prefixes.
let docs = [(0, 300, 1_800), (1_800, 120, 2_296), (4_096, 0, 4_096)];
let layout = nn::Documents::new(2, 4_096, &docs, 8); // room for 8 documents, fixed across batches

let (loss, grads) = value_and_grad(|m| {
    let mut h = m.embed.forward(&tokens);
    for block in &m.blocks {
        h = &h + block.attn.forward_documents(&nn::rms_norm(&h, &block.norm, 1e-6), Some(&m.rope), &layout);
        // ... feed-forward ...
    }
    // Loss on output tokens only: weights are 1 after each prefix and 0 on prefixes and padding.
    nn::chunked_cross_entropy_weighted_tn(&h, &m.lm_head, &targets, &weights, 4_096) * (1.0 / n_out)
}, &model);
```

A prefix can also be read in chunks, in order, so that a model trained this way can encode an input while it streams in (an image band by band, speech as it is heard). `nn::Documents::chunked` takes the lengths of each document's prefix chunks: a prefix token attends to its own chunk in both directions and to the chunks before it, never to later ones, and the output tokens still see the whole prefix. Documents with an empty list keep a whole prefix, so one batch can mix both. Chunks of at most `band` tokens are computed as small dense blocks, whose cost does not grow with the number of chunks; longer chunks (image bands of a few hundred patches) go to cuDNN calls over `chunk_buckets`. On a B200 with 8 rows of 8,192 tokens, 12 query heads of 64 and 2 KV heads, attention's forward and backward take 3.8 ms over mixed documents with whole prefixes and 4.3 ms with every prefix in chunks of 8; when prefixes fill the rows, chunks of 8 take 6.4 ms against 12.1 ms whole, as each token sees fewer keys.

```rust
// The first document's 300-token prefix streams in 8-token chunks (the last one 4 tokens).
let mut first = vec![8; 37];
first.push(4);
let chunks = [first, vec![], vec![]];
let buckets = [(4_096, 8)];
// Chunks of up to 16 tokens take the band; no chunk is longer, so no chunk buckets.
let layout = nn::Documents::chunked(2, 4_096, &docs, &chunks, 16, &buckets, &buckets, &[]);
```

### What the Standard Layers Do Under the Hood

The plain layers and losses pick faster implementations on their own, each falling back to the straightforward one wherever it does not apply (CPU and Metal, f32, higher-order derivatives), with the same values and gradients:

- Matmuls of `[..., M, K]` activations by a `[K, N]` matrix run as one GEMM over all rows, so a weight gradient is one GEMM rather than a batched one plus a sum.
- `MultiheadAttention` computes its query, key and value projections as one matmul.
- `forward_documents` and `nn::flash_attention_documents` run cuDNN's ragged flash attention on CUDA, so attention costs follow the documents' lengths rather than the row length squared; a bidirectional prefix costs one extra call over the prefixes, a prefix split into chunks one call over its chunks.
- Under `value_and_grad`, `nn::chunked_cross_entropy_tn` and `nn::chunked_cross_entropy_weighted_tn` form the loss gradients while each chunk's logits are live (three matmuls per chunk instead of four). With an FP8 output table the three matmuls run in FP8, logits and softmax staying in f32.
- `nn::gelu`, `nn::rms_norm` and `nn::geglu` on bf16 inputs keep only their inputs for the backward pass and recompute the rest when the gradient arrives, so no f32 intermediates stay in memory between the passes.

`runtime::set_deterministic(true)` trades speed for bitwise-reproducible attention (masked attention instead of cuDNN's, whose backward accumulates in a nondeterministic order), for parity tests and debugging.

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

Available optimizers are `Sgd` (with optional momentum and weight decay), `Adam`, `AdamW`, `EfficientAdamW` (low-rank subspace AdamW cutting optimizer HBM by 96% to 98.7% with layer-streamed projections and updates, periodic basis refresh via `.update_proj_gap(k)`, and distributed low-rank gradient sync via `.value_and_grad_dp` / `.value_and_grad_hybrid`), `RMSprop`, and `Muon` (Newton-Schulz orthogonalized momentum for 2D matrix weights). Use `.no_decay_1d(&model)` or `.weight_decay_filter(&model, |name, t| ...)` on `Adam` and `AdamW` to skip weight decay on biases and normalization scales, and `Adam::spec_for` / `AdamW::spec_for` / `EfficientAdamW::spec_for` for zero-HBM AOT compilation. `Ema` tracks exponential moving averages of any `#[module]`.

```rust
// Low-rank memory-efficient AdamW (rank 32)
let mut opt = EfficientAdamW::new(&model, 1e-3, 32)
    .weight_decay(1e-2)
    .update_proj_gap(10);
let (loss, eff_grads) = opt.value_and_grad(|p| p.loss(&x, &y), &model);
opt.step(&mut model, &eff_grads);
```

Gradient utilities include `optim::clip_grad_norm`, `optim::clip_grad_value`, and `optim::global_norm`. Built-in schedules are `optim::linear_warmup`, `optim::step_decay`, `optim::one_cycle`, `optim::cosine_decay`, `optim::warmup_cosine`, and `optim::wsd_schedule`.

## Data Loading (`Dataset`, `DataLoader`, and `Prefetcher`)

Implement `Dataset` (`len` and `get`) and pass it to `DataLoader` for deterministic per-epoch shuffling, lazy batch indexing (no epoch-wide index vector copies), multi-worker parallel collation (`.num_workers(n)`), distributed sharding (`.shard(rank, world_size)`), mid-epoch checkpoint resumption (`.start_batch(step)` / `.iter_epoch_from(epoch, step)`), and background prefetching over `Prefetcher`. For zero-allocation host pipelines that reuse large batch buffers across steps, use `Prefetcher::pooled(buffers, fill)` and return each consumed buffer with `prefetcher.recycle(buf)`. For multi-worker CPU preprocessing pipelines with explicit step indices or multi-stage curricula, use `Prefetcher::parallel(start_step, end_step, num_workers, depth, make_batch)` or `Prefetcher::staged(stages, begin, end, num_workers, depth)`.

```rust
use std::sync::Arc;

let loader = DataLoader::new(Arc::new(my_dataset), 64, collate_fn)
    .shuffle(true)
    .drop_last(true)
    .num_workers(4)
    .shard(process_index(), num_processes())
    .prefetch(2)
    .seed(42);

for batch in loader.iter_epoch_from(epoch, resume_batch) {
    // Runs across 4 background workers in strict order while the accelerator runs the previous batch
}
```

The loader builds host batches. Uploads and calls return without waiting for the device: an upload runs after the work already queued, and a call's outputs come back while it runs, so the loop can upload the next batches and dispatch step `n + 1` before reading step `n`'s loss, and the device always has queued work (see [Transforms](transforms.md)). Upload large inputs with `Tensor::from_host_owned_on`, which hands the `HostTensor` to the transfer instead of copying it on the host.
