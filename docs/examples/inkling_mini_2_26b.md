# Distributed Inkling-2-Mini (26B MoE)

Full source in [`examples/inkling_mini_2_26b.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs). Run a multi-device CPU smoke test with `JACOBI_BACKEND=cpu cargo run --release --example inkling_mini_2_26b -- --small --fp8 --adamw`.

## What This Shows

- Distributed Expert Parallelism (`EP=8`) across 8x H200 GPUs using `Mesh::new(&["ep"], &[ep_size])` and `shard_map`
- Token-sharded FP8 `all_to_all_axis` routing across 128 fine-grained experts (16 local experts per GPU, top-8 routing) via `nn::moe_swiglu_dispatch_all_to_all_fused_tn`
- Looped-core weight-sharing Transformer (`24` physical layers executing `48` logical visits across 3 core passes with low-rank pass gates)
- Causal depthwise short convolution, L2-clipped `RoPE` QK heads, gamma-free V RMSNorm, and cuDNN FlashAttention-3 (`D=128`, `24/8` GQA)
- Replicated dense parameter gradient synchronization with `psum_axis(&grad, "ep")` and sharded expert gradients with zero cross-GPU expert AllReduce
- Selective checkpointing across logical visits (`JACOBI_CKPT_LAYERS`) and tunable MoE capacity factor (`JACOBI_MOE_CF`)

## Expert Parallel Mesh and Routing

Each GPU owns `128 / EP` routed experts and processes its local token shard (`batch` sequences per GPU, `batch * EP` global sequences). Inside each logical layer visit, `moe_swiglu_dispatch_all_to_all_fused_tn` performs contiguous FP8 dispatch AllToAll, local fused SwiGLU expert MLP, and zero-atomic FP8 combine AllToAll.

```rust
let mesh = Mesh::new(&["ep"], &[ep_size])?;

let r_logits = m_in.matmul(&rw.to_bf16()).to_f32() + &rb;
let (top_vals, top_idx) = r_logits.top_k(cfg.num_experts_per_tok);
let r_weights = top_vals.softmax() * cfg.route_scale;

let moe_cfg = MoeDispatchConfig::default().softcap(cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
let moe_out = moe_swiglu_dispatch_all_to_all_fused_tn(
    &m_in,
    &top_idx,
    &r_weights,
    &wgu,
    &wd,
    cfg.n_routed_experts,
    ep_size,
    (ep_size > 1).then_some("ep"),
    moe_cfg,
)
.reshape(&[b, t, h]);
```

During the distributed training step, replicated dense weights synchronize across `"ep"` while sharded expert weights (`w_gate_up`, `w_down`) stay local to each GPU.

```rust
let adamw_step = shard_map(
    mesh.clone(),
    vec![PartitionSpec::replicated()],
    vec![PartitionSpec::replicated()],
    move |(mut shard, mut opt, ids): (InklingShard, AdamW<InklingShard>, Tensor)| {
        let (loss, mut grads) = value_and_grad(
            |p: InklingShard| p.forward_loss(&cfg_t, ep_size, &ids, true),
            &shard,
        );
        grads = sync_replicated_inkling_grads(grads, ep_size);
        opt.step(&mut shard, &grads);
        (shard, opt, loss)
    },
);
```

## Running and Tuning

```sh
# Local 4-device CPU smoke test (6 physical layers / 10 visits, 16 experts, FP8 + AdamW)
JACOBI_BACKEND=cpu cargo run --release --example inkling_mini_2_26b -- --small --fp8 --adamw

# Full 25.85B FP8 training on 8x H200 (global batch 192, 4K context, full AdamW)
JACOBI_MOE_CF=1.00 JACOBI_CKPT_LAYERS=42 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example inkling_mini_2_26b -- --fp8 --skip-fwd --adamw --batch 24 --seq 4096

# Low-HBM full checkpointing (70 GB/GPU peak at cf=1.00, 73.6 GB/GPU at cf=1.25)
JACOBI_MOE_CF=1.25 JACOBI_CKPT_LAYERS=48 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example inkling_mini_2_26b -- --fp8 --skip-fwd --adamw --batch 24 --seq 4096

# Low-rank EfficientAdamW (cuts optimizer state from 10.79 GB/GPU to 0.32 GB/GPU)
JACOBI_MOE_CF=1.00 JACOBI_CKPT_LAYERS=48 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example inkling_mini_2_26b -- --fp8 --skip-fwd --efficient-train --rank 32 --batch 24 --seq 4096
```

## Verified 8x H200 141GB Results (4K Context, FP8, `EP=8`)

| Mode | Global Batch | Capacity Factor / Ckpt | Peak HBM (Per GPU / Cluster) | Throughput | BF16 MFU (Causal / PaLM) |
| --- | --- | --- | --- | --- | --- |
| Forward | 192 | 1.25 / N/A | 26.25 GB / 210.00 GB | 319,290.8 tok/s | N/A |
| Train (Full AdamW) | 192 | 1.00 / 42 of 48 | 125.48 GB / 1,003.84 GB | 100,217.3 tok/s | 38.4% / 43.0% |
| Train (Full AdamW) | 192 | 1.00 / 48 of 48 | 70.00 GB / 560.00 GB | 98,432.5 tok/s | 37.7% / 42.3% |
| Train (Full AdamW) | 192 | 1.25 / 48 of 48 | 73.62 GB / 588.96 GB | 87,023.7 tok/s | 33.4% / 37.4% |
