# Multi-Node DeepSeek-V4-Flash (283B MoE)

Full source in [`examples/deepseek_v4_flash.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs). Run a local 4-device CPU smoke test with `JACOBI_BACKEND=cpu cargo run --release --example deepseek_v4_flash -- --small --fp8 --efficient-train`.

## What This Shows

- Topology-aware 2D multi-node parallelism (`Mesh::hybrid_dp_ep()`, `DP=2 x EP=8`) across 2 nodes / 16x H200 GPUs over ConnectX-7 GPUDirect RDMA
- 282.64B-parameter architecture (`43` layers, `256` routed FP8 experts at `32` experts/GPU with top-6 routing, plus shared expert)
- Low-rank MQA (`64` query heads, `1` KV head, `D=512`, `64`-dim partial `RoPE`) accelerated by GQA/MQA-collapsed tiled `nn::flash_attention`
- Manifold-Constrained Hyper-Connections (`mHC`, `4` residual streams with hoisted batched 20-iteration Sinkhorn doubly stochastic mixing and unrolled stream updates)
- `EfficientAdamW::value_and_grad_hybrid` reducing per-GPU optimizer state by 98.1% (`1.59 GB/GPU` vs `82.69 GB/GPU` for full AdamW) and syncing low-rank gradient factors across nodes over RDMA

## 2D Hybrid Mesh (`DP x EP`) and Gradient Sync

When launched across multiple nodes (`JACOBI_NUM_PROCESSES > 1`), `Mesh::hybrid_dp_ep()` automatically keeps high-bandwidth Expert Parallel AllToAll inside each 8-GPU NVLink node (`"ep"`) and runs Data Parallel gradient reduction across nodes (`"dp"`).

```rust
let mesh = Mesh::hybrid_dp_ep()?;

let eff_step = shard_map(
    mesh.clone(),
    vec![PartitionSpec::replicated()],
    vec![PartitionSpec::replicated()],
    move |(mut shard, mut opt, ids): (DeepSeekV4Shard, EfficientAdamW<DeepSeekV4Shard>, Tensor)| {
        let (loss, grads) = opt.value_and_grad_hybrid(
            |p: DeepSeekV4Shard| p.forward_loss(&cfg_t, ep_size, &ids, true),
            &shard,
            (ep_size > 1).then_some("ep"),
            (dp_size > 1).then_some("dp"),
            |name| !name.starts_with("w_gate_up") && !name.starts_with("w_down"),
        );
        opt.step(&mut shard, &grads);
        (shard, opt, loss)
    },
);
```

## Running on Single Node or Multi-Node RDMA Clusters

```sh
# Local 4-device CPU smoke test (4 layers, 16 experts, FP8 + EfficientAdamW)
JACOBI_BACKEND=cpu cargo run --release --example deepseek_v4_flash -- --small --fp8 --efficient-train

# Single-node 8x H200 (EP=8 only)
JACOBI_MOE_CF=1.00 JACOBI_FMHA_Q_TILE=512 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example deepseek_v4_flash -- --fp8 --skip-fwd --ep-only --efficient-train --batch 4 --seq 4096
```

To launch across 2 nodes (16x H200, `DP=2 x EP=8`), run the same binary on both nodes with `JACOBI_COORDINATOR_ADDR` pointing to node 0.

```sh
# Node 0 (coordinator, rank 0)
JACOBI_NUM_PROCESSES=2 JACOBI_PROCESS_ID=0 JACOBI_COORDINATOR_ADDR=10.0.2.6:29500 \
  NCCL_SOCKET_IFNAME=enp0s28 JACOBI_MOE_CF=1.00 JACOBI_FMHA_Q_TILE=512 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example deepseek_v4_flash -- --fp8 --skip-fwd --efficient-train --batch 6 --seq 4096

# Node 1 (worker, rank 1)
JACOBI_NUM_PROCESSES=2 JACOBI_PROCESS_ID=1 JACOBI_COORDINATOR_ADDR=10.0.2.6:29500 \
  NCCL_SOCKET_IFNAME=enp0s28 JACOBI_MOE_CF=1.00 JACOBI_FMHA_Q_TILE=512 JACOBI_LM_CHUNK=8192 \
  cargo run --release --example deepseek_v4_flash -- --fp8 --skip-fwd --efficient-train --batch 6 --seq 4096
```

See the [Distributed Training guide](../guide/distributed.md) for NCCL, RoCE/InfiniBand, and PJRT coordinator details.

## Verified 16x H200 141GB Results (4K Context, FP8, `DP=2 x EP=8`)

| Mode | Global Batch | Capacity Factor | Peak HBM (Per GPU / Cluster) | Throughput | BF16 MFU (Causal / PaLM) |
| --- | --- | --- | --- | --- | --- |
| Forward | 64 | 1.25 | 67.50 GB / 1,080.00 GB | 215,071.8 tok/s | N/A |
| Train (EfficientAdamW rank 32) | 96 | 1.00 | 140.07 GB / 2,241.12 GB | 54,672.5 tok/s | 36.0% / 47.9% |
| Train (EfficientAdamW rank 32) | 80 | 1.00 | 132.65 GB / 2,122.40 GB | 53,715.5 tok/s | 35.3% / 47.1% |
| Train (EfficientAdamW rank 32) | 64 | 1.00 | 121.33 GB / 1,941.28 GB | 52,604.7 tok/s | 34.6% / 46.2% |
| Train (EfficientAdamW rank 32) | 64 | 1.25 | 122.36 GB / 1,957.76 GB | 50,118.0 tok/s | 33.0% / 44.0% |
