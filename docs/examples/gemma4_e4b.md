# Gemma-4-E4B (7.4B FP8)

Full source in [`examples/gemma4_e4b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gemma4_e4b.rs). Run a CPU-friendly smoke test with `JACOBI_BACKEND=cpu cargo run --release --example gemma4_e4b -- --small --fp8 --adamw`.

## What This Shows

- Training the 42-layer, 262,144-vocabulary `Gemma-4-E4B` dense architecture (`7.43B` total parameters, `4.61B` effective) in native FP8 (`F8E4M3FN` weights and dynamic `F8E5M2` backward GEMMs)
- Per-Layer Embeddings (PLE) with fused QKV projections, TN-native `nn::quantized_linear`, and `nn::fused_geglu_linear`
- `D=256` grouped-query attention (`8` query heads, `2` KV heads) via `nn::flash_attention` with `RoPE` and QK RMSNorm
- Constant-HBM 262k-vocab projection using `nn::chunked_lm_head_loss_tn` with logit softcapping (`30.0`)
- Selective activation checkpointing via `for_loop_selective` (`JACOBI_CKPT_LAYERS`) and zero-HBM AOT compilation with `compile_for`
- Side-by-side support for SGD (`--train`), full `AdamW` (`--adamw`), and low-rank `EfficientAdamW` (`--efficient-train`)

## Architecture and Core Layer

Each layer stores weights stacked along axis 0 (`[L, out, in]`) in TN-native layout and executes inside a single compiled `for_loop_selective` without unrolling checkpointed layers.

```rust
let qkv = nn::quantized_linear(&h_in, &wqkv);
let q = rope.apply(&nn::rms_norm(&q, &qn_g, cfg.rms_norm_eps), 0);
let k = rope.apply(&nn::rms_norm(&k, &kn_g, cfg.rms_norm_eps), 0);
let ctx = nn::flash_attention(&q, &k, &v, true, Some(scale))
    .permute(&[0, 2, 1, 3])
    .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim]);
let attn = nn::quantized_linear(&ctx, &wo).reshape(&[b, t, h]);
let x = x + &nn::rms_norm(&attn, &post_a_g, cfg.rms_norm_eps);

let gu = nn::quantized_linear(&f_in, &w_gu);
let mlp = nn::fused_geglu_linear(&gu, &wd).reshape(&[b, t, h]);
let x = &x + &nn::rms_norm(&mlp, &post_f_g, cfg.rms_norm_eps);
```

At the output head, `chunked_lm_head_loss_tn` projects directly against the `[vocab_size, hidden_size]` embedding table without transposing or materializing full `[B * T, 262144]` logits.

```rust
let h_final = for_loop_selective(l, ckpt_layers, h0, |layer_idx, st| {
    self.run_layer(cfg, &rope, &ple_all, &layer_idx, &st)
});
let h_norm = nn::rms_norm(&h_final, &self.final_norm_g, cfg.rms_norm_eps);

chunked_lm_head_loss_tn(&h_norm, &self.embed_w, lm_chunk, |logits| {
    let l = nn::softcap(&logits.to_f32(), cap);
    if squared { (&l * &l).mean() } else { l.mean() }
})
```

## Running and Tuning

```sh
# Fast local CPU smoke test (4 layers, 4096 vocab, FP8 + full AdamW)
JACOBI_BACKEND=cpu cargo run --release --example gemma4_e4b -- --small --fp8 --adamw

# Full 7.43B FP8 training on 1x B200 180GB (4K context, no layer checkpointing)
JACOBI_CKPT_LAYERS=0 JACOBI_FMHA_Q_TILE=1024 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example gemma4_e4b -- --fp8 --skip-fwd --adamw --batch 8 --seq 4096

# Full checkpointing for larger microbatches (75.5 GB peak HBM)
JACOBI_CKPT_LAYERS=42 JACOBI_FMHA_Q_TILE=1024 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example gemma4_e4b -- --fp8 --skip-fwd --adamw --batch 16 --seq 4096

# Low-rank EfficientAdamW (cuts optimizer state from 16.20 GB to 0.18 GB)
JACOBI_CKPT_LAYERS=0 JACOBI_FMHA_Q_TILE=1024 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example gemma4_e4b -- --fp8 --skip-fwd --efficient-train --rank 32 --batch 8 --seq 4096
```

## Verified 1x B200 180GB Results (4K Context, FP8)

| Mode | Batch | Checkpointed Layers | Peak HBM | Throughput | BF16 MFU (Causal / PaLM) |
| --- | --- | --- | --- | --- | --- |
| Forward | 16 | N/A | 75.51 GB | 161,131.0 tok/s | N/A |
| Train (Full AdamW) | 8 | 0 of 42 | 173.96 GB | 36,673.7 tok/s | 48.5% / 52.0% |
| Train (Full AdamW) | 16 | 42 of 42 | 75.51 GB | 34,625.5 tok/s | 45.8% / 49.1% |
| Train (EfficientAdamW rank 32) | 8 | 0 of 42 | 148.18 GB | 35,052.3 tok/s | 46.4% / 49.7% |
