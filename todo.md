# Roadmap & To-Do

Jacobi is a minimalist JAX-style ML framework for Rust built on StableHLO + PJRT.

## Runtime & Performance
- [ ] **PJRT buffer donation (`tf.aliasing_output`):** Emit input/output aliasing attributes in `emit.rs` for uniquely-owned `jit` inputs so weight/optimizer updates happen in-place without extra device allocations.
- [ ] **Async dispatch & host prefetch:** Expose async execution futures via `pjrt-rs` so host data loading overlaps with device execution.
- [ ] **Mixed precision (`bf16` / `f16`):** Add a compilation policy / autocast pass (keeping params and reductions in `f32`, matmuls/convs in `bf16`) and verify speedup on CUDA/TPU.
- [ ] **Metal multi-compile stability:** Apple's `jax-metal` PJRT plugin corrupts state across multiple sequential compiles in one client; track upstream plugin fixes.

## Ops & Autodiff
- [ ] **Log-depth `cumsum`:** Replace the $O(n^2)$ triangular-matmul `cumsum` with a log-depth Blelloch scan for long sequences.
- [ ] **Einsum & general `gather`/`scatter` VJP:** Add `einsum` and full N-D gather/scatter differentiation.
- [ ] **Checkpointed `scan` / `for_loop` VJP:** Support reverse-mode differentiation through compiled `for_loop` without unrolling (using gradient checkpointing / rematerialization).
- [ ] **1D & 3D convolutions / grouped & depthwise conv:** Generalize `OpKind::Conv` beyond `feature_group_count = 1`.
- [ ] **BatchNorm:** Add functional running-stat updates for `BatchNorm2d`.

## Distributed ML
- [ ] **Multi-device PJRT enumeration:** Expose `Engine::devices()` and replicated execution across multi-GPU / multi-chip TPU hosts.
- [ ] **GSPMD sharding annotations:** Attach `mhlo.sharding` attributes to inputs/intermediates so XLA auto-partitions large models and inserts collectives.

## Ecosystem & Packaging
- [ ] **Publish `jacobi-macros` then `jacobi` to crates.io** (`cargo publish -p jacobi-macros && cargo publish -p jacobi`).
- [ ] **SentencePiece / Unigram tokenizer support** in `io::text` (Llama/Gemma family).
- [ ] **mmap `.safetensors` and `.npy` loading** for multi-GB checkpoints.
- [ ] **CI on Linux + macOS runners:** Run `cargo test --workspace` and example smoke tests on every PR.
