# Jacobi Todo

Ordered from lowest-hanging fruit to deeper runtime work. Kept focused on what real ML workloads actually need.

## Tier 1 (Pure Rust on Existing Ops)

- [x] **Activations and losses (`nn`)**
  Add `log_softmax`, `log_sigmoid`, `leaky_relu`, `elu`, `softplus`, `mish`, `swiglu`, `bce_with_logits`, `l1_loss`, `smooth_l1_loss`, `huber_loss`, `kl_div`, `cosine_similarity`, plus `ignore_index` and `label_smoothing` on `cross_entropy`.
- [x] **Everyday tensor helpers (`tensor`)**
  Add `triu`, `tril`, `diag`, `eye`, `chunk`, `split`, `repeat`, `roll`, `masked_fill`, `all`, `any`, `prod`, `cumprod`, `is_nan`, `is_inf`, and `is_finite`.
- [x] **Schedules, EMA, and optimizers (`optim`)**
  Add `linear_warmup`, `step_decay`, `one_cycle`, `Ema` (exponential moving average weights), `RMSprop`, and `Muon`.
- [x] **Sampling and initializers (`rng`)**
  Add `kaiming_normal`, `kaiming_uniform`, `bernoulli`, `truncated_normal`, and `sample_top_k` / `sample_top_p` (temperature and nucleus sampling).
- [x] **Shape-only tracing and flat packing (`transform`, `module`)**
  Add `eval_shape` (trace shapes and dtypes without compiling or allocating) and `ravel_module` (pack any `#[module]` into one flat 1D vector).
- [x] **LLM layers and data loading (`nn`, `runtime`)**
  Add `RoPE`, `GroupNorm`, `MultiheadAttention` (with GQA/MQA), `KvCache`, and a `Dataset` + `DataLoader` wrapper over `Prefetcher`.

## Tier 2 (Small StableHLO Op Additions)

- [x] **Special math (`tensor`)**
  Add `erf` (`stablehlo.erf` for exact GELU), `expm1`, `log1p`, and `atan2`.
- [x] **`top_k` with VJP (`tensor`, `ir`)**
  Needed for LLM top-k / top-p sampling and Mixture-of-Experts routing.
- [x] **8-bit integer dtypes (`I8`, `U8`)**
  Needed for INT8 quantization and compact image or weight buffers.
- [x] **Transposed convs and extra pooling (`tensor`, `nn`)**
  Add `ConvTranspose1d` / `ConvTranspose2d`, `max_pool1d`, `avg_pool1d`, `adaptive_avg_pool2d`, and `upsample_nearest`.
- [x] **Linear algebra and FFT (`tensor`, `ir`)**
  Add `cholesky` (`stablehlo.cholesky`), `triangular_solve` (`stablehlo.triangular_solve`), `solve`, and `fft` / `rfft` / `irfft` (`stablehlo.fft`).

## Tier 2b (Cactux Production Ops and I/O)

- [x] **Boolean ops and multi-axis indexing (`tensor`, `ir`)**
  Add `logical_and`, `logical_or`, `logical_xor`, `logical_not` on `I1`, plus `argsort_axis`, `argmax_axis`, `argmin_axis`, `scatter_set`, `segment_sum`, `repeat_interleave`, `cumlogsumexp`, `searchsorted`, and fixed-size `unique`.
- [x] **Precision controls and optimizer filters (`tensor`, `optim`)**
  Add `einsum_in(..., out_dtype)`, `precision = HIGHEST` control on matmul/conv (disable TF32), per-parameter weight decay mask on `AdamW`, and `optim::wsd_schedule`.
- [x] **`Dtype::I16`, F16/BF16 safetensors metadata, and SentencePiece (`ir`, `io`)**
  Add `I16` (PCM audio), `F16` / `BF16` + `__metadata__` saving in `io::safetensors`, and raw SentencePiece `.model` loading with byte offsets.

## Tier 3 (Autodiff and Control Flow)

- [x] **Activation checkpointing (`remat` / `checkpoint`)**
  Recompute forward activations during backward on arbitrary blocks (such as deep Transformer layers) outside loops.
- [x] **Custom derivatives (`custom_vjp`)**
  Let users attach custom backward rules for straight-through estimators and custom kernels.
- [x] **Compiled conditionals (`cond`, `switch`)**
  Lower to `stablehlo.if` / `stablehlo.case` for MoE routing and branching inside `jit`.
- [x] **Forward-mode autodiff (`jvp`, `jacfwd`, `hvp`)**
  Fast Hessian-vector products and tall Jacobians.

## Tier 4 (Multi-Device and Hardware Interop)

- [x] **Multi-GPU data parallelism (`devices`, `pmap`, collectives)**
  Expose all addressable PJRT devices and add `psum`, `pmean`, and `all_gather` over PJRT without external NCCL bindings.
- [ ] **SPMD sharding (`Mesh`, `NamedSharding`, `shard_map`, AOT compile)**
  Enable FSDP, data-parallel `shard_map` with `axis_index` / `all_gather` / `pmean` / `psum`, multi-host barrier, and shape-spec pre-compilation (`JitFn::compile_for`).
- [ ] **cuDNN FlashAttention and custom kernels (`nn`, `ffi_call`)**
  Wire `PJRT_FFI_Extension` and `stablehlo.custom_call` (including `__cudnn$fmha` variable-length FlashAttention) so custom CUDA/PTX/C++ kernels run directly on the active device stream with zero host copies.
- [ ] **DLPack interop (`from_dlpack`, `to_dlpack`)**
  Zero-copy GPU buffer sharing with PyTorch or other runtimes.
- [ ] **Debugging and memory profiling**
  Add `debug_nans`, inside-`jit` `debug_print`, and `PJRT_Device_MemoryStats`.
