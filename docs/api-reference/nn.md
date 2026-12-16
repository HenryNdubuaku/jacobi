# Modules and Neural Networks

Reference for `jacobi::module`, the `#[module]` macro, and `jacobi::nn`.

## `#[module]` and `Module` Trait (`jacobi::module`)

Annotate any Rust struct with `#[module]` to automatically derive `Clone` and implement `Module`. Non-tensor config fields (`usize`, `i32`, `i64`, `f32`, `f64`, `bool`, `String`, arrays, tuples, `Option<T>`, `Vec<T>`) pass through untouched.

| Method / Function | Signature | Description |
| --- | --- | --- |
| Parameter count | `model.num_params() -> usize` | Total scalar element count across all tensor leaves |
| Checkpointing | `model.save(path) -> Result<()>`, `model.load(path) -> Result<Self>` | Memory-mapped PyTorch-compatible `.safetensors` serialization |
| Export | `model.export(&sample_x, \|m, x\| ..., path)`, `model.export_onnx(&sample_x, \|m, x\| ..., path)` | Export standalone StableHLO `.mlir` or ONNX (IR v9, Opset 18) |
| Dtype casting | `model.to_bf16()`, `to_f16()`, `to_f32()`, `to_dtype(Dtype)` | Cast all floating-point tensor leaves |
| Device placement | `model.to_device(device_idx: usize) -> Result<Self>`, `to_device(&m, device_idx)` | Move all tensor leaves of a module to `device_idx` |
| Tree utilities | `leaves(&m)`, `named_leaves(&m)`, `unflatten(&template, &leaves)`, `module_map(&m, f)`, `module_zip_map(&a, &b, f)` | Functional pytree traversal and reconstruction |
| Flat parameter vector | `ravel_module(&m) -> (Tensor, Unravel<M>)` | Pack all parameters into one 1D `Tensor` with an inverse `Unravel<M>` handle |

## Built-In Layers (`jacobi::nn`)

### Core and Parameter-Efficient Layers

| Layer | Constructors & Builders | Forward & Helpers |
| --- | --- | --- |
| `Linear` | `Linear::new(in_f, out_f)` | `.forward(&x)` (fields `w`, `b`) |
| `LoraLinear` | `LoraLinear::from_linear(linear, rank, alpha)` | `.forward(&x)`, `.merge() -> Linear` (freezes `base_w`/`base_b`; exposes only `a`, `b` as `Module` leaves) |
| `Sequential` | `Sequential::new().add(layer).add_fn(\|x\| ...).add_residual(block)` | Implements `Module` and `Layer` (`.push`, `.push_fn`, `.push_residual`, `.forward(&x)`) |
| `Embedding` | `Embedding::new(num_embeddings, embed_dim)` | `.forward(&token_ids)` (field `w`) |
| `Dropout` | `Dropout::new(p: f64)` | `.forward(&x, training: bool)` |

### Normalization Layers

| Layer | Constructors & Builders | Forward & Notes |
| --- | --- | --- |
| `LayerNorm` | `LayerNorm::new(dim).eps(1e-5)` | `.forward(&x)` (auto `f32` stats for low-precision inputs) |
| `RmsNorm` | `RmsNorm::new(dim).eps(1e-5)` | `.forward(&x)` (auto `f32` stats via `nn::rms_norm`) |
| `GroupNorm` | `GroupNorm::new(num_groups, num_channels).eps(1e-5)` | `.forward(&x)` on channels-last `[B, ..., C]` |
| `BatchNorm2d` | `BatchNorm2d::new(channels).momentum(0.1).eps(1e-5)` | Functional `.forward_train(&x) -> (Tensor, BatchNormStats)`, `.apply_stats(stats)`, `.forward_eval(&x)`, `.forward(&x, training)`, and `.forward_mut(&mut self, &x, training)` |

### Convolutions (Channels-Last)

| Layer | Constructors & Builders | Layout |
| --- | --- | --- |
| `Conv1d` | `new(in_c, out_c, k)`, `grouped(..., groups)`, `depthwise(c, k)`, `.stride(s)`, `.padding(p)` | `[B, L, C]` |
| `Conv2d` | `new(in_c, out_c, k)`, `new_2d(in_c, out_c, [kh, kw])`, `grouped`, `depthwise`, `.stride`, `.stride_2d`, `.padding`, `.padding_2d` | `[B, H, W, C]` |
| `Conv3d` | `new(in_c, out_c, k)`, `grouped`, `depthwise`, `.stride`, `.stride_3d`, `.padding` | `[B, D, H, W, C]` |
| `ConvTranspose1d` | `new(in_c, out_c, k)`, `.stride`, `.padding`, `.output_padding` | `[B, L, C]` |
| `ConvTranspose2d` | `new(in_c, out_c, k)`, `new_2d`, `.stride`, `.padding`, `.output_padding` | `[B, H, W, C]` |

### Attention, RoPE, and KV Caching

| Layer | Constructors | Methods |
| --- | --- | --- |
| `RoPE` | `RoPE::new(head_dim, max_seq_len)`, `RoPE::with_base(head_dim, max_seq_len, base)` | `.apply(&x, offset)`, `.apply_dynamic(&x, &pos)` (symbolic O(1) MLIR), `.apply_positions(&x, &positions)` (`[B, T]` per-token positions) |
| `KvCache` | `KvCache::new(b, kv_heads, max_seq, head_dim)`, `KvCache::with_dtype(..., dtype)` | `.append(&k, &v)`, `.update_dynamic(&k, &v, &pos)`, `.reset()` |
| `MultiheadAttention` | `MultiheadAttention::new(dim, heads)`, `MultiheadAttention::gqa(dim, heads, kv_heads)` | `.forward(&x, mask)`, `.forward_with_rope(&x, &rope, offset, mask)`, `.forward_documents(&x, rope, &documents)` (packed documents, see below), `.forward_with_cache(&x, rope, &mut cache, mask)`, `.forward_with_dynamic_cache(&x, rope, &mut cache, &pos, mask)`; the query, key and value projections run as one matmul |

## Large-Scale LLM Primitives (`jacobi::nn`)

### FlashAttention

```rust
pub fn flash_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    scale: Option<f64>,
) -> Tensor
```

- Expects 4D `[B, H_q, S_q, D]` queries and `[B, H_kv, S_kv, D]` keys/values (`H_q % H_kv == 0` for MHA, GQA, and MQA).
- On CUDA (`BF16`/`F16`, `16 <= D <= 256` multiple of 8, `S >= 64`), automatically lowers to cuDNN FlashAttention-2/3 (`__cudnn$fmhaSoftmax` + `__cudnn$fmhaSoftmaxBackward`, or exact analytical lower-triangular tiled backward for `128 < D <= 256` on Blackwell). Disable with `JACOBI_CUDNN_FMHA=0`.
- On `D > 256` (such as `D = 512`), CPU, Metal, TPU, or `F32`, runs causal lower-triangular block-tiled FlashAttention (`Q_TILE = 512` under `remat`) for `S >= 1024`.
- Related functions `nn::flash_attention_varlen(&q, &k, &v, &q_lens, &kv_lens, causal, scale)`, `nn::cudnn_fmha_custom_call(&q, &k, &v, causal, scale)`, `nn::scaled_dot_product_attention(&q, &k, &v, mask)`, `nn::causal_mask(seq_len)`, and `nn::kv_cache_mask(max_seq, step_len, &pos)`.

### Packed Documents

- `nn::Documents::new(batch, seq_len, &documents, max_documents)` describes documents packed back to back into `[batch, seq_len]` rows, each a flat `(start, prefix_len, len)`: tokens attend only within their document, the first `prefix_len` tokens (an input prefix, possibly empty) to the whole prefix, the rest causally to the prefix and earlier tokens. `prefix_len == len` gives a bidirectional document, `0` a causal one. Keep `max_documents` fixed across batches so compiled steps are reused. `Documents::bucketed(batch, seq_len, &documents, &prefix_buckets, &document_buckets)` splits them into `(virtual_row_len, capacity)` length buckets, which cuts the CUDA backward cost (it scales with rows x slots x row length); cuDNN runs at most 4,096 segment slots in one call, so a bucket that needs more runs as several calls over at most 2,048 virtual rows; `.positions()` is each token's `[B, T]` position within its document.
- `nn::Documents::chunked(batch, seq_len, &documents, &chunks, band, &prefix_buckets, &document_buckets, &chunk_buckets)` also splits prefixes into chunks read in order, as when an input is encoded while it streams in: `chunks[i]` lists the lengths of document `i`'s prefix chunks (summing to its prefix; an empty list leaves the prefix whole), and a prefix token in chunk `c` attends to chunks `0..=c`, both ways within its own chunk. Output tokens still attend to the whole prefix and causally to each other. On CUDA a split prefix runs in the causal call over its document plus each token's attention to the tokens after it in its chunk: for chunks of at most `band` tokens that part runs as dense blocks over the whole batch (a fixed cost, however many chunks), for longer chunks as cuDNN calls over `chunk_buckets`, `(virtual_row_len, capacity)` buckets with one sequence a chunk. Every bucket, and the band when `band > 0`, is laid out even when empty, so the structure is the same from batch to batch whichever prefixes are split. `nn::Documents::chunked_in_room(batch, seq_len, &documents, &chunks, band, band_room, &prefix_buckets, &document_buckets, &chunk_buckets)` computes the band over `band_room` blocks of `band.next_power_of_two()` tokens, gathering the blocks that hold its chunks, instead of over every block of the batch: the same attention, at a cost that follows the room. It panics if a batch needs more; `nn::Documents::band_blocks(&documents, &chunks, band)` counts the blocks a batch needs, so a caller can choose another layout first.
- `MultiheadAttention::forward_documents(&x, rope, &documents)` is self-attention over such a batch, with RoPE at in-document positions; `nn::flash_attention_documents(&q, &k, &v, &documents, scale)` is the attention alone (`BTNH` layout). On CUDA with bf16/f16 they run cuDNN's ragged flash attention, whose cost follows the documents' lengths rather than `T^2` (one call over the prefixes without a causal mask, one over the documents with one, each query taken from the right one; a split prefix takes the causal call merged by softmax statistics with one call over its chunks in reverse order, so it costs less than a whole prefix); elsewhere, and in deterministic mode, masked attention. Values and gradients equal attention under the dense document mask.

### Sparse Capacity-Bounded MoE

```rust
let cfg = MoeDispatchConfig::default()
    .capacity_factor(1.25)
    .swiglu_clamp(10.0);

let y = nn::moe_swiglu_dispatch_all_to_all(
    &x, &top_idx, &top_weights,
    &w_gate, &w_up, &w_down,
    n_experts_total, ep_size, Some("ep"), cfg,
);
```

- `MoeDispatchConfig` builder methods `.capacity_factor(f64)` (default `1.25`), `.softcap(gate, up)`, `.swiglu_clamp(limit)`, and `.native_fp8_dot(bool)` (auto-detects CUDA/TPU by default).
- `nn::moe_swiglu_dispatch_all_to_all` token-sharded O(SK) `argsort` + prefix-sum slot packing with `all_to_all_axis` dispatch/combine across Expert-Parallel ranks. Accepts `[S, H]` or `[B, T, H]`.
- `nn::moe_swiglu_dispatch` and `nn::moe_swiglu_dispatch_local` replicated-token capacity-bounded MoE dispatch (with optional deferred `psum_axis` for fused TP+EP shared experts).

### Chunked Large-Vocabulary LM Head and Multi-Stream Fusion

- `nn::chunked_lm_head_loss(&hidden, &lm_head_w, chunk_tokens, |logits| ...)` and `nn::chunked_lm_head_loss_tn` stream `chunk_tokens` tokens at a time through `[H, V]` or `[V, H]` heads inside a checkpointed `for_loop` with mixed-dtype alignment, `F32` logit accumulation, and exact token-weighted remainder handling.
- `nn::chunked_cross_entropy(&hidden, &lm_head_w, &targets, chunk_tokens)`, `nn::chunked_cross_entropy_with_softcap`, and `nn::chunked_cross_entropy_tn` exact drop-in replacements for dense cross-entropy at 16x to 150x lower peak HBM.
- Under `grad`/`value_and_grad`, `chunked_cross_entropy_tn` (and `nn::chunked_cross_entropy_weighted_tn(&hidden, &lm_head_w_tn, &targets, &weights, chunk_tokens)`, the token-weighted sum, for example over output tokens only) forms the gradients while each chunk's f32 logits are live: three matmuls per chunk instead of autodiff's four and one pass over the logits fewer. With an `F8E4M3FN` head on CUDA/TPU the three matmuls run in FP8 (hidden states clamp-cast to E4M3, logits and softmax in f32, the softmax gradient in E5M2 with a scale bounded by the token weights, so no amax pass). Evaluation, higher-order derivatives, a logit softcap or a token count that the chunk does not divide take the plain chunked path.
- `nn::chunked_cross_entropy_indexed(&hidden, &lm_head_w, &flat_indices, &targets, chunk_tokens, softcap)` and `nn::chunked_cross_entropy_indexed_tn` gather only supervised `flat_indices` before projecting into vocabulary space for MLM, masked reconstruction, or assistant-only SFT.
- `nn::batch_fused_apply(&[&x1, &x2, ...], |merged| ...)` concatenates multiple streams along batch axis 0, evaluates a shared encoder once for larger GEMMs and fewer kernel launches, and slices every output leaf matching `sum(B_i)` back into per-stream outputs.

### Activation Memory

- `nn::gelu` and `nn::rms_norm` on bf16/f16 inputs, and `nn::fused_geglu_linear`, keep only their inputs (and the norm's per-row scale) for the backward pass and recompute the rest behind `optimization_barrier_after` on the incoming gradient, so no f32 intermediates stay alive between the passes. `nn::geglu(&gate_up, bias)` is `gelu(gate + bias) * up` over a fused `[..., 2H]` gate|up tensor with the same kind of backward. Values and gradients are those of the plain expressions.

### Quantized Linear & Matmul Helpers

- `nn::quantized_matmul(&x, &w)` and `nn::quantized_linear(&x, &w_out_in)` multiply against weights stored natively in `F8E4M3FN`, `F8E5M2`, `F4E2M1FN`, `BF16`, `F16`, or `F32` (aligning mixed input/weight dtypes automatically). FP8 weights run native Tensor Core GEMMs on CUDA/TPU with a per-tensor power-of-two scale on `x` and a `BF16` product; FP4 weights, and every weight on CPU/Metal, multiply in `BF16`.
- `nn::fp8_matmul(&x, &w)` / `nn::fp8_linear(&linear, &x)` FP8 (`F8E4M3FN`) GEMMs with one power-of-two scale per operand and straight-through gradients to master weights; with bf16 `x` on CUDA/TPU the backward GEMMs run in FP8 too. Returns `x`'s dtype.
- `nn::fp4_matmul(&x, &w)` / `nn::fp4_linear(&linear, &x)` NVFP4 with the NVFP4 pretraining recipe through `nn::block_scaled_matmul`, on any shape (zero-padded to 16-element blocks). Returns `x`'s dtype.
- `nn::block_scaled_matmul(&x, &w, &recipe)` MXFP8, NVFP4 or MXFP4 training matmul with all three GEMMs block-scaled per `BlockScaledRecipe` (`nvfp4()`, `plain(format)`, fields `weight_2d`, `hadamard`, `stochastic`), emitting `__op$block_scaled_dot` on CUDA (cuDNN block-scaled GEMMs for MXFP8 and NVFP4 on Blackwell) and an exact dequantize-and-multiply elsewhere. The pieces are public: `nn::block_quantize`, `nn::block_quantize_transposed`, `nn::block_dequantize`, `nn::block_scaled_dot`, `nn::random_hadamard_transform`.

## Functional Activations, Norms, Losses, and Sampling

- **Activations and norms** `nn::relu`, `nn::gelu`, `nn::gelu_exact`, `nn::silu`, `nn::sigmoid`, `nn::log_sigmoid`, `nn::leaky_relu(&x, slope)`, `nn::elu(&x, alpha)`, `nn::softplus`, `nn::mish`, `nn::swiglu(&gate, &up)`, `nn::softcap(&x, cap)`, `nn::softmax`, `nn::log_softmax`, `nn::log_softmax_axis(&x, axis)`, `nn::layer_norm(&x, &gain, &bias, eps)`, `nn::rms_norm(&x, &gain, eps)`, `nn::dropout(&x, p)`.
- **Losses** `nn::mse` / `nn::mse_loss`, `nn::l1_loss`, `nn::smooth_l1_loss(&pred, &target, beta)`, `nn::huber_loss(&pred, &target, delta)`, `nn::bce_with_logits(&logits, &targets)`, `nn::kl_div(&log_probs, &target_probs)`, `nn::cosine_similarity(&a, &b, axis, eps)`, `nn::cross_entropy(&logits, &targets)`, `nn::cross_entropy_with_options(&logits, &targets, label_smoothing, ignore_index)`.
- **Sampling** `nn::sample(&logits)`, `nn::sample_top_k(&logits, k, temp)`, `nn::sample_top_p(&logits, p, temp)`.
