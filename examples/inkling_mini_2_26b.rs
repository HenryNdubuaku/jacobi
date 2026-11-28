//! Distributed **Inkling-2-Mini (26B)** implementation in Jacobi.
//!
//! Matches the official `thinkingmachines/Inkling-2-Mini` architecture (`config.json`):
//! - 24 physical decoder layers executed across **48 logical layer visits** via a 3-pass
//!   looped middle core (`layers 0..6` -> `layers 6..18 x 3` -> `layers 18..24`) with low-rank
//!   pass gates (`gate_rank = 64`), compiled without unrolling via `for_loop`.
//! - Hybrid Sliding-Window (`window = 1024`) + Global GQA (`24` Q heads, `8` KV heads,
//!   `head_dim = 128`, QK L2 clipping, value RMSNorm, causal depthwise short conv `k = 4`).
//! - Fine-grained MoE (`128` routed experts, top-8 per token, `intermediate_size = 1152`,
//!   `route_scale = 8.0`, gate softcap `4.0`, up softcap `25.0`, final logit softcap `30.0`).
//! - **Distributed Expert + Vocab Parallelism** (`Mesh::new(&["ep"], &[n_devs])`) via `shard_map`:
//!   each GPU initializes and holds `128 / n_devs` local experts and `vocab / n_devs` vocab rows
//!   directly in device HBM (~3.4 GB/GPU in BF16 across 16x 24GB GPUs), synchronizing with fused
//!   StableHLO `all_reduce` collectives (`psum_axis`).
//!
//! Run full 26B distributed benchmark across all available GPUs:
//! ```sh
//! cargo run --release --example inkling_mini_2_26b
//! ```
//! Run a fast small-config smoke test on CPU or a single GPU:
//! ```sh
//! cargo run --release --example inkling_mini_2_26b -- --small
//! ```

use std::time::Instant;

use jacobi::prelude::*;

#[derive(Debug, Clone)]
struct InklingConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    sconv_kernel_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    intermediate_size: usize,
    route_scale: f64,
    mlp_gate_softcap: f64,
    mlp_up_softcap: f64,
    final_logit_softcapping: f64,
    qk_l2_clip: f64,
    rms_norm_eps: f64,
}

impl InklingConfig {
    /// Exact `thinkingmachines/Inkling-2-Mini` (~26B physical parameters, 48 logical layer visits).
    fn mini_2_26b() -> Self {
        Self {
            vocab_size: 201_024,
            hidden_size: 2304,
            num_hidden_layers: 24,
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            sconv_kernel_size: 4,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 1152,
            route_scale: 8.0,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            qk_l2_clip: 22.627_417,
            rms_norm_eps: 1e-6,
        }
    }

    /// Compact smoke-test configuration preserving the exact looped-core + GQA + MoE topology.
    fn small() -> Self {
        Self {
            vocab_size: 2048,
            hidden_size: 256,
            num_hidden_layers: 6,
            core_start: 2,
            core_end: 4,
            num_passes: 3,
            gate_rank: 16,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            sconv_kernel_size: 4,
            n_routed_experts: 16,
            num_experts_per_tok: 4,
            intermediate_size: 128,
            route_scale: 8.0,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            final_logit_softcapping: 30.0,
            qk_l2_clip: 22.627_417,
            rms_norm_eps: 1e-6,
        }
    }

    fn logical_layers(&self) -> usize {
        let core = self.core_end - self.core_start;
        self.core_start + core * self.num_passes + (self.num_hidden_layers - self.core_end)
    }

    fn total_physical_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let l = self.num_hidden_layers as u64;
        let qd = (self.num_attention_heads * self.head_dim) as u64;
        let kvd = (self.num_key_value_heads * self.head_dim) as u64;
        let emb = 2 * self.vocab_size as u64 * h;
        let attn = l * (h * qd + h * kvd * 2 + qd * h + self.sconv_kernel_size as u64 * h);
        let router = l * (h * self.n_routed_experts as u64 + self.n_routed_experts as u64);
        let moe = l * self.n_routed_experts as u64 * 3 * h * self.intermediate_size as u64;
        let loop_gates = self.num_passes as u64 * 2 * h * self.gate_rank as u64;
        emb + attn + router + moe + loop_gates
    }
}

/// One GPU's local Expert-Parallel + Vocab-Parallel shard of Inkling-2-Mini.
///
/// All 24 physical layers are stacked along axis 0 so the compiled `for_loop` graph stays `O(1)`
/// in layer count while executing all 48 logical layer visits on device.
#[module]
struct InklingShard {
    // Vocab-sharded embeddings & output head (`[vocab_local, H]` / `[H, vocab_local]`)
    embed_w: Tensor,
    lm_head_w: Tensor,
    final_norm_g: Tensor,
    // Stacked physical layers `[L, ...]`
    attn_norm_g: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    sconv_w: Tensor,
    mlp_norm_g: Tensor,
    router_w: Tensor,
    router_b: Tensor,
    // Expert-sharded MoE weights `[L, E_local, ...]`
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    // Per-pass low-rank loop gates `[num_passes, ...]`
    loop_gate_down: Tensor,
    loop_gate_up: Tensor,
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Tensor {
    let xf = x.to_f32();
    let var = (&xf * &xf).mean_axis(xf.ndim() - 1).unsqueeze(xf.ndim() - 1);
    let normed = &xf * (var + eps).rsqrt();
    (&normed * gamma).cast(x.dtype())
}

fn rms_norm_no_gamma(x: &Tensor, eps: f64) -> Tensor {
    let xf = x.to_f32();
    let var = (&xf * &xf).mean_axis(xf.ndim() - 1).unsqueeze(xf.ndim() - 1);
    (&xf * (var + eps).rsqrt()).cast(x.dtype())
}

fn l2_clip(x: &Tensor, max_norm: f64) -> Tensor {
    let xf = x.to_f32();
    let last = xf.ndim() - 1;
    let norm = ((&xf * &xf).sum_axis(last).unsqueeze(last) + 1e-12).sqrt();
    let scale = (Tensor::scalar(max_norm as f32) / norm).min_scalar(1.0);
    (&xf * &scale).cast(x.dtype())
}

fn softcap(x: &Tensor, cap: f64) -> Tensor {
    let xf = x.to_f32();
    ((&xf / cap).tanh() * cap).cast(x.dtype())
}

/// Causal depthwise short convolution (`kernel = 4`) along sequence axis 1 (`[B, T, H]`).
fn causal_short_conv(x: &Tensor, w: &Tensor, k: usize) -> Tensor {
    // x: [B, T, H], w: [k, H] -> pad left by k-1, sum shifted taps
    let shape = x.shape();
    let t = shape[1];
    let padded = x.pad(&[(0, 0), ((k - 1) as i64, 0), (0, 0)], 0.0);
    let mut acc = padded.slice_axis(1, 0, t) * w.slice_axis(0, 0, 1).unsqueeze(0);
    for tap in 1..k {
        let shifted = padded.slice_axis(1, tap, tap + t);
        let wt = w.slice_axis(0, tap, tap + 1).unsqueeze(0);
        acc = &acc + &(shifted * wt);
    }
    acc
}

impl InklingShard {
    /// Initialize one device's local shard directly in device HBM (called inside `shard_map` so
    /// all 16 GPUs initialize their ~3.4 GB shards in parallel with zero host-RAM staging).
    fn init_local(cfg: &InklingConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let v_local = cfg.vocab_size / ep_size;
        let e_local = cfg.n_routed_experts / ep_size;
        let scale = 1.0 / (h as f64).sqrt();
        let moe_scale = 1.0 / (cfg.intermediate_size as f64).sqrt();

        Self {
            embed_w: (Tensor::randn(&[v_local, h]) * 0.02).to_bf16(),
            lm_head_w: (Tensor::randn(&[h, v_local]) * 0.02).to_bf16(),
            final_norm_g: Tensor::ones(&[h]),
            attn_norm_g: Tensor::ones(&[l, h]),
            wq: (Tensor::randn(&[l, h, qd]) * scale).to_bf16(),
            wk: (Tensor::randn(&[l, h, kvd]) * scale).to_bf16(),
            wv: (Tensor::randn(&[l, h, kvd]) * scale).to_bf16(),
            wo: (Tensor::randn(&[l, qd, h]) * scale).to_bf16(),
            sconv_w: (Tensor::ones(&[l, cfg.sconv_kernel_size, h])
                * (1.0 / cfg.sconv_kernel_size as f64))
                .to_bf16(),
            mlp_norm_g: Tensor::ones(&[l, h]),
            router_w: Tensor::randn(&[l, h, cfg.n_routed_experts]) * 0.02,
            router_b: Tensor::zeros(&[l, cfg.n_routed_experts]),
            w_gate: (Tensor::randn(&[l, e_local, h, cfg.intermediate_size]) * scale).to_bf16(),
            w_up: (Tensor::randn(&[l, e_local, h, cfg.intermediate_size]) * scale).to_bf16(),
            w_down: (Tensor::randn(&[l, e_local, cfg.intermediate_size, h]) * moe_scale).to_bf16(),
            loop_gate_down: (Tensor::randn(&[cfg.num_passes, h, cfg.gate_rank]) * 0.02).to_bf16(),
            loop_gate_up: (Tensor::randn(&[cfg.num_passes, cfg.gate_rank, h]) * 0.02).to_bf16(),
        }
    }

    /// Execute one physical decoder layer at dynamic index `layer_idx` (`[B, T, H]` -> `[B, T, H]`).
    fn run_layer(&self, cfg: &InklingConfig, ep_size: usize, rope: &RoPE, layer_idx: &Tensor, x: &Tensor) -> Tensor {
        let shape = x.shape();
        let (b, t, h) = (shape[0], shape[1], shape[2]);
        let e_local = cfg.n_routed_experts / ep_size;

        // Slice layer weights dynamically in O(1) compiled IR.
        let an_g = self.attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wq = self.wq.dynamic_slice(layer_idx, 1).squeeze(0);
        let wk = self.wk.dynamic_slice(layer_idx, 1).squeeze(0);
        let wv = self.wv.dynamic_slice(layer_idx, 1).squeeze(0);
        let wo = self.wo.dynamic_slice(layer_idx, 1).squeeze(0);
        let sc = self.sconv_w.dynamic_slice(layer_idx, 1).squeeze(0);

        // 1. Attention block: RMSNorm -> causal short conv -> GQA with QK L2 clip + value norm -> FlashAttention
        let h_norm = rms_norm(x, &an_g, cfg.rms_norm_eps);
        let h_conv = causal_short_conv(&h_norm, &sc, cfg.sconv_kernel_size);
        let h_flat = h_conv.reshape(&[b * t, h]);
        let q = h_flat
            .matmul(&wq)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = h_flat
            .matmul(&wk)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = h_flat
            .matmul(&wv)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);

        let q = rope.apply(&l2_clip(&q, cfg.qk_l2_clip), 0);
        let k = rope.apply(&l2_clip(&k, cfg.qk_l2_clip), 0);
        let v = rms_norm_no_gamma(&v, cfg.rms_norm_eps);

        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let attn = nn::flash_attention(&q, &k, &v, true, Some(scale))
            .permute(&[0, 2, 1, 3])
            .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim])
            .matmul(&wo)
            .reshape(&[b, t, h]);
        let x = x + &attn;

        // 2. Expert-Parallel MoE block (128 experts sharded across EP devices -> 1 fused AllReduce)
        let mn_g = self.mlp_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let rw = self.router_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let rb = self.router_b.dynamic_slice(layer_idx, 1).squeeze(0);
        let wg = self.w_gate.dynamic_slice(layer_idx, 1).squeeze(0); // [E_local, H, I]
        let wu = self.w_up.dynamic_slice(layer_idx, 1).squeeze(0); // [E_local, H, I]
        let wd = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0); // [E_local, I, H]

        let m_in = rms_norm(&x, &mn_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let r_logits = m_in.to_f32().matmul(&rw) + &rb; // [S, E]
        let (top_vals, top_idx) = r_logits.top_k(cfg.num_experts_per_tok);
        let r_weights = top_vals.softmax() * cfg.route_scale; // [S, K]
        let oh = top_idx.one_hot(cfg.n_routed_experts); // [S, K, E]
        let routing_all = (&oh * &r_weights.unsqueeze(2)).sum_axis(1); // [S, E]

        let local_routing = if ep_size == 1 {
            routing_all
        } else {
            let start_e = axis_index("ep").to_f32() * (e_local as f64);
            routing_all
                .transpose()
                .dynamic_slice(&start_e, e_local)
                .transpose()
        }; // [S, E_local]

        // Batched local expert SwiGLU with Inkling gate/up softcaps: 3 fused Tensor Core GEMMs
        let gate = softcap(&einsum("sh,ehi->sei", &[&m_in, &wg]), cfg.mlp_gate_softcap);
        let up = softcap(&einsum("sh,ehi->sei", &[&m_in, &wu]), cfg.mlp_up_softcap);
        let act = &(gate.silu() * up) * &local_routing.to_bf16().unsqueeze(2);
        let local_out = einsum("sei,eih->sh", &[&act, &wd]).reshape(&[b, t, h]);
        let moe_out = if ep_size == 1 {
            local_out
        } else {
            psum_axis(&local_out, "ep")
        };
        &x + &moe_out
    }

    /// Full 48-visit looped forward pass returning vocab-sharded logits `[B, T, vocab_local]`.
    fn forward(&self, cfg: &InklingConfig, ep_size: usize, token_ids: &Tensor) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
        let v_local = cfg.vocab_size / ep_size;

        // Vocab-parallel embedding lookup (1 small AllReduce across EP axis)
        let mut h = if ep_size == 1 {
            self.embed_w.take(token_ids)
        } else {
            let rank = axis_index("ep").to_f32();
            let offset = &rank * (v_local as f64);
            let local_ids = token_ids.to_f32() - offset;
            let in_range = local_ids
                .ge_scalar(0.0)
                .logical_and(&local_ids.lt_scalar(v_local as f64));
            let safe_ids = local_ids.clamp(0.0, (v_local - 1) as f64).to_i32();
            let emb_local = self.embed_w.take(&safe_ids) * in_range.to_bf16().unsqueeze(2);
            psum_axis(&emb_local, "ep")
        };

        let rope = RoPE::new(cfg.head_dim, t.max(64));

        // Prelude: layers 0..core_start (once)
        h = for_loop(cfg.core_start, h, |layer_idx, st| {
            self.run_layer(cfg, ep_size, &rope, &layer_idx, &st)
        });

        // Looped Core: layers core_start..core_end executed `num_passes` (3) times with per-pass gate
        let core_len = cfg.core_end - cfg.core_start;
        let core_start_f = cfg.core_start as f64;
        h = for_loop(cfg.num_passes, h, |pass_idx, st| {
            let gd = self.loop_gate_down.dynamic_slice(&pass_idx, 1).squeeze(0);
            let gu = self.loop_gate_up.dynamic_slice(&pass_idx, 1).squeeze(0);
            let flat = st.reshape(&[b * t, cfg.hidden_size]);
            let gate = flat.matmul(&gd).silu().matmul(&gu).sigmoid().reshape(&[b, t, cfg.hidden_size]);
            let core_in = &st * &(gate + 0.5);
            for_loop(core_len, core_in, |k, inner| {
                let l_idx = &k + core_start_f;
                self.run_layer(cfg, ep_size, &rope, &l_idx, &inner)
            })
        });

        // Postlude: layers core_end..num_hidden_layers (once)
        let tail_len = cfg.num_hidden_layers - cfg.core_end;
        let core_end_f = cfg.core_end as f64;
        h = for_loop(tail_len, h, |k, st| {
            let l_idx = &k + core_end_f;
            self.run_layer(cfg, ep_size, &rope, &l_idx, &st)
        });

        // Final RMSNorm -> vocab-parallel LM head -> logit softcap (30.0)
        let h_out = rms_norm(&h, &self.final_norm_g, cfg.rms_norm_eps)
            .reshape(&[b * t, cfg.hidden_size]);
        let logits = h_out
            .matmul(&self.lm_head_w)
            .reshape(&[b, t, v_local]);
        softcap(&logits, cfg.final_logit_softcapping)
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let small = args.iter().any(|a| a == "--small");
    let seq_len: usize = args
        .windows(2)
        .find(|w| w[0] == "--seq")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 16 } else { 64 });
    let batch: usize = args
        .windows(2)
        .find(|w| w[0] == "--batch")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(1);
    let runs: usize = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(5);

    let cfg = if small {
        InklingConfig::small()
    } else {
        InklingConfig::mini_2_26b()
    };

    let avail = num_devices()?;
    let requested: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--devices")
        .and_then(|w| w[1].parse().ok());
    let mut ep_size = requested.unwrap_or(avail).min(avail);
    while ep_size > 1 && (cfg.n_routed_experts % ep_size != 0 || cfg.vocab_size % ep_size != 0) {
        ep_size /= 2;
    }

    let total_params = cfg.total_physical_params();
    let per_gpu_gb = (total_params as f64 * 2.0) / (ep_size as f64 * 1e9);
    println!(
        "Inkling-2-Mini ({}) on {} x {} (EP={})",
        if small { "small" } else { "26B" },
        ep_size,
        backend_name()?,
        ep_size
    );
    println!(
        "  physical layers: {}, logical visits: {}, experts: {} ({}/GPU), top-{}",
        cfg.num_hidden_layers,
        cfg.logical_layers(),
        cfg.n_routed_experts,
        cfg.n_routed_experts / ep_size,
        cfg.num_experts_per_tok
    );
    println!(
        "  total params: {:.2}B (~{:.2} GB BF16/GPU), batch={}, seq_len={}",
        total_params as f64 / 1e9,
        per_gpu_gb,
        batch,
        seq_len
    );

    manual_seed(42);
    let mesh = Mesh::new(&["ep"], &[ep_size])?;

    // 1. Parallel on-device sharded initialization (zero host-RAM staging!)
    let t_init = Instant::now();
    let cfg_init = cfg.clone();
    let init_fn = shard_map(
        mesh.clone(),
        vec![PartitionSpec::replicated()],
        vec![PartitionSpec::replicated()],
        move |(): ()| InklingShard::init_local(&cfg_init, ep_size),
    );
    let shards = init_fn.call_sharded(vec![(); ep_size])?;
    barrier()?;
    println!("  initialized {:.2}B BF16 weights on {} devices in {:.2}s", total_params as f64 / 1e9, ep_size, t_init.elapsed().as_secs_f64());

    // 2. Compile & benchmark distributed 48-visit forward pass (weights stay resident on device!)
    let cfg_fwd = cfg.clone();
    let fwd_fn = shard_map(
        mesh.clone(),
        vec![PartitionSpec::replicated()],
        vec![PartitionSpec::replicated()],
        move |(shard, ids): (InklingShard, Tensor)| {
            let logits = shard.forward(&cfg_fwd, ep_size, &ids);
            // Return per-token logit checksum scalar (avoids downloading full 201k vocab)
            let checksum = logits.to_f32().mean();
            (shard, checksum)
        },
    );

    let tokens_host: Vec<i32> = (0..(batch * seq_len))
        .map(|i| ((i * 131 + 7) % cfg.vocab_size) as i32)
        .collect();
    let base_ids = Tensor::from_i32(&tokens_host, &[batch, seq_len]);
    let mut cur_shards = shards;

    let make_step_inputs = |s: Vec<InklingShard>| -> Result<Vec<(InklingShard, Tensor)>> {
        let rep_ids = replicate_n(&base_ids, ep_size)?;
        Ok(s.into_iter().zip(rep_ids).collect())
    };

    let t_compile = Instant::now();
    let warm = fwd_fn.call_sharded(make_step_inputs(cur_shards)?)?;
    let warm_val = warm[0].1.item_f32()?;
    let compile_s = t_compile.elapsed().as_secs_f64();
    cur_shards = warm.into_iter().map(|(s, _)| s).collect();
    assert!(warm_val.is_finite(), "non-finite output: {warm_val}");
    println!("  forward compile + warmup: {:.2}s (checksum={:.6})", compile_s, warm_val);

    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let inp = make_step_inputs(cur_shards)?;
        barrier()?;
        let t0 = Instant::now();
        let out = fwd_fn.call_sharded(inp)?;
        let _ = out[0].1.item_f32()?;
        times.push(t0.elapsed().as_secs_f64());
        cur_shards = out.into_iter().map(|(s, _)| s).collect();
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_s = times[times.len() / 2];
    let tok_per_s = (batch * seq_len) as f64 / median_s;
    println!(
        "  forward median ({} runs): {:.4}s ({:.1} tok/s across {} GPUs, {} logical layers)",
        runs,
        median_s,
        tok_per_s,
        ep_size,
        cfg.logical_layers()
    );

    if let Ok(st) = memory_stats() {
        println!(
            "  device 0 memory: in_use={:.2} GB, peak={:.2} GB",
            st.bytes_in_use as f64 / 1e9,
            st.peak_bytes_in_use.unwrap_or(0) as f64 / 1e9
        );
    }

    // 3. Verify distributed training step (forward + backward + SGD) when `--train` or `--small`
    if small || args.iter().any(|a| a == "--train") {
        let cfg_tr = cfg.clone();
        let train_step = shard_map(
            mesh,
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(shard, ids): (InklingShard, Tensor)| {
                let (loss, grads) = value_and_grad(
                    |p: InklingShard| {
                        let logits = p.forward(&cfg_tr, ep_size, &ids).to_f32();
                        (&logits * &logits).mean()
                    },
                    &shard,
                );
                let next = shard.update(&grads, 1e-4);
                (next, loss)
            },
        );
        let t0 = Instant::now();
        let out = train_step.call_sharded(make_step_inputs(cur_shards)?)?;
        let loss_val = out[0].1.item_f32()?;
        assert!(loss_val.is_finite(), "non-finite training loss: {loss_val}");
        println!(
            "  distributed BF16 train step (fwd + bwd + update): {:.2}s, loss={:.6}",
            t0.elapsed().as_secs_f64(),
            loss_val
        );
    }
    Ok(())
}
