# API Reference

Jacobi publishes complete generated Rustdoc alongside this guide. Use the module map below to jump straight to any type or function in [Rustdoc](https://henryndubuaku.github.io/jacobi/api/jacobi/index.html).

## Core Modules

| Module | Key items | Rustdoc |
| --- | --- | --- |
| `jacobi::prelude` | Re-exports `Tensor`, `Dtype`, `Precision`, `with_precision`, `#[module]`, `jit`, `grad`, `jvp`, `hvp`, `checkpoint`, `custom_vjp`, `vmap`, `for_loop`, `scan`, `cond`, `switch`, `nn`, `optim`, `DataLoader`, `SentencePiece`, `hub`, `Result` | [`jacobi::prelude`](https://henryndubuaku.github.io/jacobi/api/jacobi/prelude/index.html) |
| `jacobi::tensor` | `Tensor` creation, elementwise and special math, boolean ops, reductions, `matmul`, `einsum`/`einsum_in`, `cholesky`, `solve`, `rfft`/`fft`, `top_k`, `segment_sum`, `searchsorted`, `unique`, convolutions, pooling, `gather`, `scatter_add`/`scatter_set`, `cumsum`/`cumprod`/`cumlogsumexp`, RNG | [`jacobi::tensor`](https://henryndubuaku.github.io/jacobi/api/jacobi/tensor/index.html) |
| `jacobi::transform` | `jit`, `jit_autocast`, `PendingCall`, `eval`, `eval_shape`, `grad`, `value_and_grad`, `jvp`, `jacfwd`, `hvp`, `jacobian`, `checkpoint`, `remat`, `custom_vjp`, `vmap`, `for_loop`, `scan`, `while_loop`, `cond`, `switch` | [`jacobi::transform`](https://henryndubuaku.github.io/jacobi/api/jacobi/transform/index.html) |
| `jacobi::module` | `Module` trait, `num_params`, `save`, `load`, `export`, `export_onnx`, `to_bf16`, `to_f16`, `to_f32`, `ravel_module`, `Unravel` | [`jacobi::module`](https://henryndubuaku.github.io/jacobi/api/jacobi/module/index.html) |
| `jacobi::nn` | `Linear`, `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`, `BatchNorm2d`, `GroupNorm`, `LayerNorm`, `RmsNorm`, `Embedding`, `RoPE`, `MultiheadAttention`, `KvCache`, `Dropout`, activations, losses, sampling, `fp8_linear`, `fp4_linear` | [`jacobi::nn`](https://henryndubuaku.github.io/jacobi/api/jacobi/nn/index.html) |
| `jacobi::optim` | `Sgd`, `Adam`, `AdamW` (with `weight_decay_filter` / `no_decay_1d`), `RMSprop`, `Muon`, `Ema`, `clip_grad_norm`, `clip_grad_value`, `global_norm`, `linear_warmup`, `step_decay`, `one_cycle`, `cosine_decay`, `warmup_cosine`, `wsd_schedule` | [`jacobi::optim`](https://henryndubuaku.github.io/jacobi/api/jacobi/optim/index.html) |

## Runtime, Hub, and I/O

| Module | Key items | Rustdoc |
| --- | --- | --- |
| `jacobi::runtime` | `Backend`, `Engine`, `EngineConfig`, `Prefetcher`, `Dataset`, `DataLoader`, `use_backend`, `set_engine`, `backend_name`, `HostTensor` | [`jacobi::runtime`](https://henryndubuaku.github.io/jacobi/api/jacobi/runtime/index.html) |
| `jacobi::rng` | `manual_seed`, `bernoulli`, `truncated_normal`, `kaiming_normal`, `kaiming_uniform`, and implicit device PRNG state | [`jacobi::rng`](https://henryndubuaku.github.io/jacobi/api/jacobi/rng/index.html) |
| `jacobi::hub` | `download`, `load_safetensors`, `load_into`, `load_config`, `load_dataset`, `Dataset` | [`jacobi::hub`](https://henryndubuaku.github.io/jacobi/api/jacobi/hub/index.html) |
| `jacobi::io` | `safetensors`, `onnx`, `export`, `serve`, `text`, `npy`, `image`, `audio`, `table`, `plot` | [`jacobi::io`](https://henryndubuaku.github.io/jacobi/api/jacobi/io/index.html) |
| `jacobi::error` | `Error` and `Result<T>` | [`jacobi::error`](https://henryndubuaku.github.io/jacobi/api/jacobi/error/index.html) |

## LLM and Coding Agent Reference

Point coding agents directly to [`llms.txt`](https://henryndubuaku.github.io/jacobi/llms.txt) for a single-file reference with every public signature, anti-hallucination rule, and canonical pattern.

## Building Rustdoc Locally

```sh
cargo doc --workspace --no-deps --open
```
