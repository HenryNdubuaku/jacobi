# API Reference

Jacobi publishes complete generated Rustdoc alongside this guide. Use the module map below to jump straight to any type or function in [Rustdoc](https://henryndubuaku.github.io/jacobi/api/jacobi/index.html).

## Core Modules

| Module | Key items | Rustdoc |
| --- | --- | --- |
| `jacobi::prelude` | Re-exports `Tensor`, `Dtype`, `Precision`, `with_precision`, `#[module]`, `jit`, `sync`, `grad`, `efficient_grad`, `value_and_efficient_grad`, `jvp`, `hvp`, `checkpoint`, `custom_vjp`, `vmap`, `pmap`, `Mesh`, `NamedSharding`, `shard_map`, `all_to_all_axis`, `init_distributed`, `for_loop`, `scan`, `cond`, `switch`, `ffi_call`, `to_dlpack`, `from_dlpack`, `WeightLoader`, `HfExporter`, `Sequential`, `Layer`, `LoraLinear`, `MoeDispatchConfig`, `moe_swiglu_dispatch_all_to_all`, `chunked_cross_entropy`, `chunked_lm_head_loss`, `EfficientAdamW`, `debug_print`, `with_debug_nans`, `memory_stats`, `nn`, `optim`, `DataLoader`, `SentencePiece`, `hub`, `Result` | [`jacobi::prelude`](https://henryndubuaku.github.io/jacobi/api/jacobi/prelude/index.html) |
| `jacobi::tensor` | `Tensor` creation, `Tensor::spec`, `eval`, `to_device`, `to_dlpack`, `from_dlpack`, `debug_print`, elementwise and special math, boolean ops, reductions, `matmul`, `matmul_in`, `einsum`/`einsum_in`, `cholesky`, `solve`, `rfft`/`fft`, `top_k`, `segment_sum`, `searchsorted`, `unique`, convolutions, pooling, `gather`, `scatter_add`/`scatter_set`, `cumsum`/`cumprod`/`cumlogsumexp`, RNG | [`jacobi::tensor`](https://henryndubuaku.github.io/jacobi/api/jacobi/tensor/index.html) |
| `jacobi::transform` | `jit`, `jit_autocast`, `JitFn::compile_for`, `PendingCall`, `eval`, `eval_shape`, `grad`, `value_and_grad`, `efficient_grad`, `value_and_efficient_grad`, `value_and_efficient_grad_warm`, `EfficientGrad`, `EfficientGradConfig`, `FactoredTensor`, `jvp`, `jacfwd`, `hvp`, `jacobian`, `checkpoint`, `remat`, `custom_vjp`, `vmap`, `pmap`, `replicate`, `shard_batch`, `psum`, `pmean`, `all_gather`, `Mesh` (`hybrid_dp_ep`), `PartitionSpec`, `NamedSharding`, `shard_map`, `with_sharding_constraint`, `axis_index`, `psum_axis`, `pmean_axis`, `all_gather_axis`, `all_to_all_axis`, `barrier`, `for_loop`, `scan`, `while_loop`, `cond`, `switch` | [`jacobi::transform`](https://henryndubuaku.github.io/jacobi/api/jacobi/transform/index.html) |
| `jacobi::module` | `Module` trait, `num_params`, `save`, `load`, `export`, `export_onnx`, `to_bf16`, `to_f16`, `to_f32`, `ravel_module`, `Unravel` | [`jacobi::module`](https://henryndubuaku.github.io/jacobi/api/jacobi/module/index.html) |
| `jacobi::nn` | `Linear`, `LoraLinear`, `Sequential`, `Layer`, `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`, `BatchNorm2d`, `GroupNorm`, `LayerNorm`, `RmsNorm`, `Embedding`, `RoPE` (`with_base`), `MultiheadAttention`, `KvCache`, `Dropout`, `flash_attention`, `flash_attention_varlen`, `cudnn_fmha_custom_call`, `moe_swiglu_dispatch`, `moe_swiglu_dispatch_local`, `moe_swiglu_dispatch_all_to_all`, `MoeDispatchConfig`, `chunked_lm_head_loss`, `chunked_cross_entropy`, `rms_norm`, `softcap`, `quantized_matmul`, activations, losses, sampling, `fp8_linear`, `fp4_linear` | [`jacobi::nn`](https://henryndubuaku.github.io/jacobi/api/jacobi/nn/index.html) |
| `jacobi::optim` | `Sgd`, `Adam`, `AdamW` (with `spec_for`, `weight_decay_filter`, `no_decay_1d`), `EfficientAdamW` (with `spec_for`, `value_and_grad`, `value_and_grad_dp`, `value_and_grad_hybrid`, `update_proj_gap`, `factorized_v`), `RMSprop`, `Muon`, `Ema`, `clip_grad_norm`, `clip_grad_value`, `global_norm`, `linear_warmup`, `step_decay`, `one_cycle`, `cosine_decay`, `warmup_cosine`, `wsd_schedule` | [`jacobi::optim`](https://henryndubuaku.github.io/jacobi/api/jacobi/optim/index.html) |

## Runtime, FFI, Hub, and I/O

| Module | Key items | Rustdoc |
| --- | --- | --- |
| `jacobi::runtime` | `Backend`, `DeviceInfo`, `MemoryStats`, `Engine`, `EngineConfig`, `Prefetcher`, `Dataset`, `DataLoader`, `use_backend`, `set_engine`, `backend_name`, `devices`, `num_devices`, `num_global_devices`, `num_processes`, `process_index`, `init_distributed`, `memory_stats`, `all_memory_stats`, `HostTensor` | [`jacobi::runtime`](https://henryndubuaku.github.io/jacobi/api/jacobi/runtime/index.html) |
| `jacobi::ffi` | `register_ffi_handler`, `ffi_call`, `ffi_call_one`, `custom_call`, `custom_call_with_layouts`, `ffi_call_with_vjp`, `XlaFfiCallFrame`, `XlaFfiBuffer` | [`jacobi::ffi`](https://henryndubuaku.github.io/jacobi/api/jacobi/ffi/index.html) |
| `jacobi::rng` | `manual_seed`, `bernoulli`, `truncated_normal`, `kaiming_normal`, `kaiming_uniform`, and implicit device PRNG state | [`jacobi::rng`](https://henryndubuaku.github.io/jacobi/api/jacobi/rng/index.html) |
| `jacobi::hub` | `weights`, `weights_revision`, `download`, `load_safetensors`, `load_into`, `load_config`, `load_dataset`, `Dataset` | [`jacobi::hub`](https://henryndubuaku.github.io/jacobi/api/jacobi/hub/index.html) |
| `jacobi::io` | `dlpack`, `safetensors`, `onnx`, `export`, `serve`, `text`, `npy`, `image`, `audio`, `table`, `plot` | [`jacobi::io`](https://henryndubuaku.github.io/jacobi/api/jacobi/io/index.html) |
| `jacobi::error` | `Error` and `Result<T>` | [`jacobi::error`](https://henryndubuaku.github.io/jacobi/api/jacobi/error/index.html) |

## LLM and Coding Agent Reference

Point chat models and coding agents (Claude, Gemini, ChatGPT, Grok, Muse, Cursor) at [`llms.txt`](https://henryndubuaku.github.io/jacobi/llms.txt) for the concise index and exact API reference, or [`llms-full.txt`](https://henryndubuaku.github.io/jacobi/llms-full.txt) for the complete single-file documentation bundle.

## Building Rustdoc Locally

```sh
cargo doc --workspace --no-deps --open
```
