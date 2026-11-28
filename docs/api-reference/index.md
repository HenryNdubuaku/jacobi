# API Reference

Jacobi publishes complete generated Rustdoc alongside this guide. Use the module map below to jump straight to any type or function in [Rustdoc](https://henryndubuaku.github.io/jacobi/api/jacobi/index.html).

## Core Modules

| Module | Key items | Rustdoc |
| --- | --- | --- |
| `jacobi::prelude` | Re-exports `Tensor`, `Dtype`, `#[module]`, `jit`, `grad`, `vmap`, `for_loop`, `nn`, `optim`, `hub`, `io`, `Result` | [`jacobi::prelude`](https://henryndubuaku.github.io/jacobi/api/jacobi/prelude/index.html) |
| `jacobi::tensor` | `Tensor` creation, elementwise ops, reductions, `matmul`, `einsum`, `conv1d`/`2d`/`3d`, `gather`, `scatter_add`, `cumsum`, RNG | [`jacobi::tensor`](https://henryndubuaku.github.io/jacobi/api/jacobi/tensor/index.html) |
| `jacobi::transforms` | `jit`, `jit_autocast`, `PendingCall`, `eval`, `grad`, `value_and_grad`, `jacobian`, `vmap`, `for_loop`, `scan`, `while_loop` | [`jacobi::transforms`](https://henryndubuaku.github.io/jacobi/api/jacobi/transform/index.html) |
| `jacobi::module` | `Module` trait, `num_params`, `save`, `load`, `export`, `export_onnx`, `to_bf16`, `to_f16`, `to_f32` | [`jacobi::module`](https://henryndubuaku.github.io/jacobi/api/jacobi/module/index.html) |
| `jacobi::nn` | `Linear`, `Conv1d`, `Conv2d`, `Conv3d`, `BatchNorm2d`, `LayerNorm`, `RmsNorm`, `Embedding`, `Dropout`, attention, losses, `fp8_linear`, `fp4_linear` | [`jacobi::nn`](https://henryndubuaku.github.io/jacobi/api/jacobi/nn/index.html) |
| `jacobi::optim` | `Sgd`, `Adam`, `AdamW`, `clip_grad_norm`, `clip_grad_value`, `global_norm`, `cosine_decay`, `warmup_cosine` | [`jacobi::optim`](https://henryndubuaku.github.io/jacobi/api/jacobi/optim/index.html) |

## Runtime, Hub, and I/O

| Module | Key items | Rustdoc |
| --- | --- | --- |
| `jacobi::runtime` | `Backend`, `Engine`, `EngineConfig`, `Prefetcher`, `use_backend`, `set_engine`, `backend_name`, `HostTensor` | [`jacobi::runtime`](https://henryndubuaku.github.io/jacobi/api/jacobi/runtime/index.html) |
| `jacobi::rng` | `manual_seed` and implicit device PRNG state | [`jacobi::rng`](https://henryndubuaku.github.io/jacobi/api/jacobi/rng/index.html) |
| `jacobi::hub` | `download`, `load_safetensors`, `load_into`, `load_config`, `load_dataset`, `Dataset` | [`jacobi::hub`](https://henryndubuaku.github.io/jacobi/api/jacobi/hub/index.html) |
| `jacobi::io` | `safetensors`, `onnx`, `export`, `serve`, `text`, `npy`, `image`, `audio`, `table`, `plot` | [`jacobi::io`](https://henryndubuaku.github.io/jacobi/api/jacobi/io/index.html) |
| `jacobi::error` | `Error` and `Result<T>` | [`jacobi::error`](https://henryndubuaku.github.io/jacobi/api/jacobi/error/index.html) |

## LLM and Coding Agent Reference

Point coding agents directly to the plain-text references below so they use exact Jacobi signatures.

- [`llms.txt`](https://henryndubuaku.github.io/jacobi/llms.txt) is a compact index and pitfall checklist.
- [`llms-full.txt`](https://henryndubuaku.github.io/jacobi/llms-full.txt) contains every public signature and canonical pattern in one file.

## Building Rustdoc Locally

```sh
cargo doc --workspace --no-deps --open
```
