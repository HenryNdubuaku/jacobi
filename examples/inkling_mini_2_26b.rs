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
    use_fp8: bool,
    native_fp8_dot: bool,
}

impl InklingConfig {
    /// Exact `thinkingmachines/Inkling-2-Mini` (~26B physical parameters, 48 logical layer visits).
    fn mini_2_26b(use_fp8: bool, native_fp8_dot: bool) -> Self {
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
            use_fp8,
            native_fp8_dot,
        }
    }

    /// Compact smoke-test configuration preserving the exact looped-core + GQA + MoE topology.
    fn small(use_fp8: bool, native_fp8_dot: bool) -> Self {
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
            use_fp8,
            native_fp8_dot,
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
#[derive(Clone)]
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
    /// Zero-allocation shape/dtype specification for AOT `shard_map::compile_for` before weight
    /// materialization so XLA autotunes on empty GPU HBM.
    fn spec_local(cfg: &InklingConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let v_local = cfg.vocab_size / ep_size;
        let e_local = cfg.n_routed_experts / ep_size;
        let w_dt = if cfg.use_fp8 { Dtype::F8E4M3FN } else { Dtype::BF16 };
        Self {
            embed_w: Tensor::spec(&[v_local, h], Dtype::BF16),
            lm_head_w: Tensor::spec(&[h, v_local], Dtype::BF16),
            final_norm_g: Tensor::spec(&[h], Dtype::F32),
            attn_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            wq: Tensor::spec(&[l, h, qd], w_dt),
            wk: Tensor::spec(&[l, h, kvd], w_dt),
            wv: Tensor::spec(&[l, h, kvd], w_dt),
            wo: Tensor::spec(&[l, qd, h], w_dt),
            sconv_w: Tensor::spec(&[l, cfg.sconv_kernel_size, h], Dtype::BF16),
            mlp_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            router_w: Tensor::spec(&[l, h, cfg.n_routed_experts], Dtype::F32),
            router_b: Tensor::spec(&[l, cfg.n_routed_experts], Dtype::F32),
            w_gate: Tensor::spec(&[l, e_local, h, cfg.intermediate_size], w_dt),
            w_up: Tensor::spec(&[l, e_local, h, cfg.intermediate_size], w_dt),
            w_down: Tensor::spec(&[l, e_local, cfg.intermediate_size, h], w_dt),
            loop_gate_down: Tensor::spec(&[cfg.num_passes, h, cfg.gate_rank], Dtype::BF16),
            loop_gate_up: Tensor::spec(&[cfg.num_passes, cfg.gate_rank, h], Dtype::BF16),
        }
    }

    /// Initialize one device's local shard directly in device HBM (called inside `shard_map` so
    /// all 16 GPUs initialize their ~3.2 GB shards in parallel with zero host-RAM staging).
    fn init_local(cfg: &InklingConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let v_local = cfg.vocab_size / ep_size;
        let e_local = cfg.n_routed_experts / ep_size;
        let scale = 1.0 / (h as f64).sqrt();
        let moe_scale = 1.0 / (cfg.intermediate_size as f64).sqrt();
        let w_dt = if cfg.use_fp8 { Dtype::F8E4M3FN } else { Dtype::BF16 };

        Self {
            embed_w: (Tensor::randn(&[v_local, h]) * 0.02).to_bf16(),
            lm_head_w: (Tensor::randn(&[h, v_local]) * 0.02).to_bf16(),
            final_norm_g: Tensor::ones(&[h]),
            attn_norm_g: Tensor::ones(&[l, h]),
            wq: (Tensor::randn(&[l, h, qd]) * scale).cast(w_dt),
            wk: (Tensor::randn(&[l, h, kvd]) * scale).cast(w_dt),
            wv: (Tensor::randn(&[l, h, kvd]) * scale).cast(w_dt),
            wo: (Tensor::randn(&[l, qd, h]) * scale).cast(w_dt),
            sconv_w: (Tensor::ones(&[l, cfg.sconv_kernel_size, h])
                * (1.0 / cfg.sconv_kernel_size as f64))
                .to_bf16(),
            mlp_norm_g: Tensor::ones(&[l, h]),
            router_w: Tensor::randn(&[l, h, cfg.n_routed_experts]) * 0.02,
            router_b: Tensor::zeros(&[l, cfg.n_routed_experts]),
            w_gate: (Tensor::randn(&[l, e_local, h, cfg.intermediate_size]) * scale).cast(w_dt),
            w_up: (Tensor::randn(&[l, e_local, h, cfg.intermediate_size]) * scale).cast(w_dt),
            w_down: (Tensor::randn(&[l, e_local, cfg.intermediate_size, h]) * moe_scale).cast(w_dt),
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
        let lin = |inp: &Tensor, w: &Tensor| -> Tensor {
            if cfg.use_fp8 && cfg.native_fp8_dot {
                let lim = Dtype::F8E4M3FN.max_finite();
                inp.to_f32()
                    .clamp(-lim, lim)
                    .cast(Dtype::F8E4M3FN)
                    .matmul_in(w, Dtype::BF16)
            } else if cfg.use_fp8 {
                inp.matmul(&w.to_bf16())
            } else {
                inp.matmul(w)
            }
        };
        let q = lin(&h_flat, &wq)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = lin(&h_flat, &wk)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = lin(&h_flat, &wv)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);

        let q = rope.apply(&l2_clip(&q, cfg.qk_l2_clip), 0);
        let k = rope.apply(&l2_clip(&k, cfg.qk_l2_clip), 0);
        let v = rms_norm_no_gamma(&v, cfg.rms_norm_eps);

        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let attn_ctx = nn::flash_attention(&q, &k, &v, true, Some(scale))
            .permute(&[0, 2, 1, 3])
            .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim]);
        let attn = lin(&attn_ctx, &wo).reshape(&[b, t, h]);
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

        // Sparse top-k dispatch for single-GPU decode, tiled chunking for large local expert counts
        // (E_local > 16), or single fused Tensor Core einsum when E_local <= 16 (EP=16).
        let s_tok = b * t;
        let moe_dot = |spec: &str, a: &Tensor, w: &Tensor| -> Tensor {
            if cfg.use_fp8 && cfg.native_fp8_dot {
                let lim = Dtype::F8E4M3FN.max_finite();
                let aq = a.to_f32().clamp(-lim, lim).cast(Dtype::F8E4M3FN);
                einsum_in(spec, &[&aq, w], Dtype::BF16)
            } else if cfg.use_fp8 {
                einsum(spec, &[a, &w.to_bf16()])
            } else {
                einsum(spec, &[a, w])
            }
        };
        let local_out = if ep_size == 1 && s_tok <= 4 {
            let flat_idx = top_idx.reshape(&[s_tok * cfg.num_experts_per_tok]);
            let wg_sel = wg
                .take(&flat_idx)
                .reshape(&[s_tok, cfg.num_experts_per_tok, h, cfg.intermediate_size]);
            let wu_sel = wu
                .take(&flat_idx)
                .reshape(&[s_tok, cfg.num_experts_per_tok, h, cfg.intermediate_size]);
            let wd_sel = wd
                .take(&flat_idx)
                .reshape(&[s_tok, cfg.num_experts_per_tok, cfg.intermediate_size, h]);
            let gate = softcap(&moe_dot("sh,skhi->ski", &m_in, &wg_sel), cfg.mlp_gate_softcap);
            let up = softcap(&moe_dot("sh,skhi->ski", &m_in, &wu_sel), cfg.mlp_up_softcap);
            let act = &(gate.silu() * up) * &r_weights.to_bf16().unsqueeze(2);
            moe_dot("ski,skih->sh", &act, &wd_sel).reshape(&[b, t, h])
        } else if e_local > 16 && e_local % 16 == 0 {
            let tiles = e_local / 16;
            let lr_t = local_routing.to_bf16().transpose();
            let mut acc = Tensor::zeros(&[s_tok, h]).to_bf16();
            for tile in 0..tiles {
                let start = tile * 16;
                let end = start + 16;
                let wgt = wg.slice_axis(0, start, end);
                let wut = wu.slice_axis(0, start, end);
                let wdt = wd.slice_axis(0, start, end);
                let rt = lr_t.slice_axis(0, start, end).transpose();
                let gate = softcap(&moe_dot("sh,ehi->sei", &m_in, &wgt), cfg.mlp_gate_softcap);
                let up = softcap(&moe_dot("sh,ehi->sei", &m_in, &wut), cfg.mlp_up_softcap);
                let act = &(gate.silu() * up) * &rt.unsqueeze(2);
                let delta = moe_dot("sei,eih->sh", &act, &wdt);
                acc = &acc + &delta;
            }
            acc.reshape(&[b, t, h])
        } else {
            let gate = softcap(&moe_dot("sh,ehi->sei", &m_in, &wg), cfg.mlp_gate_softcap);
            let up = softcap(&moe_dot("sh,ehi->sei", &m_in, &wu), cfg.mlp_up_softcap);
            let act = &(gate.silu() * up) * &local_routing.to_bf16().unsqueeze(2);
            moe_dot("sei,eih->sh", &act, &wd).reshape(&[b, t, h])
        };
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

        // Unified single-level `for_loop` across all 48 logical layer visits (6 prelude +
        // 3x12 looped core + 6 postlude). Keeping all visits in ONE `for_loop` ensures
        // `vjp_checkpointed_while` allocates only a single outer weight-gradient accumulator
        // instead of 5 copies, slashing training HBM and compilation time by >3x.
        let core_len = cfg.core_end - cfg.core_start;
        let tail_len = cfg.num_hidden_layers - cfg.core_end;
        let total_visits = cfg.logical_layers();
        let mut layer_sched = Vec::with_capacity(total_visits);
        let mut pass_sched = Vec::with_capacity(total_visits);
        let mut gate_mask_vals = Vec::with_capacity(total_visits);
        for l in 0..cfg.core_start {
            layer_sched.push(l as i32);
            pass_sched.push(0i32);
            gate_mask_vals.push(0.0f32);
        }
        for pass in 0..cfg.num_passes {
            for k in 0..core_len {
                layer_sched.push((cfg.core_start + k) as i32);
                pass_sched.push(pass as i32);
                gate_mask_vals.push(if k == 0 { 1.0f32 } else { 0.0f32 });
            }
        }
        for k in 0..tail_len {
            layer_sched.push((cfg.core_end + k) as i32);
            pass_sched.push(0i32);
            gate_mask_vals.push(0.0f32);
        }
        let layer_table = Tensor::from_i32(&layer_sched, &[total_visits]);
        let pass_table = Tensor::from_i32(&pass_sched, &[total_visits]);
        let gate_table = Tensor::from_f32(&gate_mask_vals, &[total_visits]).to_bf16();

        h = for_loop(total_visits, h, |step_idx, st| {
            let s_idx = step_idx.to_i32().reshape(&[1]);
            let l_idx = layer_table.take(&s_idx).squeeze(0).to_f32();
            let p_idx = pass_table.take(&s_idx).squeeze(0).to_f32();
            let g_flag = gate_table.take(&s_idx).squeeze(0);
            let gd = self.loop_gate_down.dynamic_slice(&p_idx, 1).squeeze(0);
            let gu = self.loop_gate_up.dynamic_slice(&p_idx, 1).squeeze(0);
            let flat = st.reshape(&[b * t, cfg.hidden_size]);
            let gate = flat
                .matmul(&gd)
                .silu()
                .matmul(&gu)
                .sigmoid()
                .reshape(&[b, t, cfg.hidden_size]);
            let gated = &st * &(gate + 0.5);
            let layer_in = &st + &(&(&gated - &st) * &g_flag);
            self.run_layer(cfg, ep_size, &rope, &l_idx, &layer_in)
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
    let use_fp8 = args.iter().any(|a| a == "--fp8");
    let do_train = small || args.iter().any(|a| a == "--train");
    let do_adamw = args.iter().any(|a| a == "--adamw");
    let do_efficient_train = args.iter().any(|a| a == "--efficient-train");
    let skip_fwd = args.iter().any(|a| a == "--skip-fwd");
    let eff_rank: usize = args
        .windows(2)
        .find(|w| w[0] == "--rank")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(32);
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

    let bname = backend_name()?;
    let native_fp8_dot = matches!(bname.as_str(), "cuda" | "tpu");
    let cfg = if small {
        InklingConfig::small(use_fp8, native_fp8_dot)
    } else {
        InklingConfig::mini_2_26b(use_fp8, native_fp8_dot)
    };

    let local_avail = num_devices()?;
    let global_avail = jacobi::num_global_devices()?;
    let n_procs = jacobi::num_processes()?;
    let proc_id = jacobi::process_index()?;
    let requested: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--devices")
        .and_then(|w| w[1].parse().ok());
    let mut ep_size = requested.unwrap_or(global_avail).min(global_avail);
    while ep_size > 1 && (cfg.n_routed_experts % ep_size != 0 || cfg.vocab_size % ep_size != 0) {
        ep_size /= 2;
    }
    let local_shards = if n_procs > 1 && ep_size > local_avail {
        local_avail
    } else {
        ep_size
    };

    let total_params = cfg.total_physical_params();
    let bpp = if cfg.use_fp8 { 1.0 } else { 2.0 };
    let per_gpu_gb = (total_params as f64 * bpp) / (ep_size as f64 * 1e9);
    if proc_id == 0 {
        println!(
            "Inkling-2-Mini ({}, {}) on {} x {} (EP={}, nodes={})",
            if small { "small" } else { "26B" },
            if cfg.use_fp8 { "FP8" } else { "BF16" },
            ep_size,
            bname,
            ep_size,
            n_procs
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
            "  total params: {:.2}B (~{:.2} GB {}/GPU), batch={}, seq_len={}",
            total_params as f64 / 1e9,
            per_gpu_gb,
            if cfg.use_fp8 { "FP8" } else { "BF16" },
            batch,
            seq_len
        );
    }

    manual_seed(42);
    let mesh = Mesh::new(&["ep"], &[ep_size])?;

    // 1. AOT-compile distributed forward pass before allocating weights (zero HBM autotune overhead)
    let spec_shard = InklingShard::spec_local(&cfg, ep_size);
    let spec_in = (
        spec_shard.clone(),
        Tensor::spec(&[batch, seq_len], Dtype::I32),
    );
    let fwd_fn = if !skip_fwd {
        let cfg_fwd = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(shard, ids): (InklingShard, Tensor)| {
                let logits = shard.forward(&cfg_fwd, ep_size, &ids);
                // Return per-token logit checksum scalar (avoids downloading full 201k vocab)
                logits.to_f32().mean()
            },
        );
        let t_aot = Instant::now();
        let _mlir = f.compile_for(&spec_in)?;
        println!(
            "  AOT compiled forward pass in {:.2}s (zero HBM used)",
            t_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    // Pre-compile train / efficient-train executables AOT before allocating weights when requested
    let train_step = if do_train {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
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
                let next = jacobi::module_zip_map(&shard, &grads, |p, g| {
                    (p.to_f32() - g.to_f32() * 1e-4).cast(p.dtype())
                })
                .expect("inkling train update match");
                (next, loss)
            },
        );
        let t_aot = Instant::now();
        let _ = f.compile_for(&spec_in)?;
        println!(
            "  AOT compiled train step in {:.2}s (zero HBM used)",
            t_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let adamw_step = if do_adamw {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(mut shard, mut opt, ids): (InklingShard, AdamW<InklingShard>, Tensor)| {
                let (loss, grads) = value_and_grad(
                    |p: InklingShard| {
                        let logits = p.forward(&cfg_tr, ep_size, &ids).to_f32();
                        (&logits * &logits).mean()
                    },
                    &shard,
                );
                opt.step(&mut shard, &grads);
                (shard, opt, loss)
            },
        );
        let t_aot = Instant::now();
        let opt_spec = AdamW::spec_for(&spec_shard);
        let _ = f.compile_for(&(
            spec_shard.clone(),
            opt_spec,
            Tensor::spec(&[batch, seq_len], Dtype::I32),
        ))?;
        println!(
            "  AOT compiled full AdamW train step in {:.2}s (zero HBM used)",
            t_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let eff_train_step = if do_efficient_train {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(mut shard, mut opt, ids): (InklingShard, EfficientAdamW<InklingShard>, Tensor)| {
                let (loss, grads) = opt.value_and_grad(
                    |p: InklingShard| {
                        let logits = p.forward(&cfg_tr, ep_size, &ids).to_f32();
                        (&logits * &logits).mean()
                    },
                    &shard,
                );
                opt.step(&mut shard, &grads);
                (shard, opt, loss)
            },
        );
        let t_aot = Instant::now();
        let opt_spec = EfficientAdamW::spec_for(&spec_shard, 1e-4, eff_rank);
        let _ = f.compile_for(&(
            spec_shard.clone(),
            opt_spec,
            Tensor::spec(&[batch, seq_len], Dtype::I32),
        ))?;
        println!(
            "  AOT compiled efficient train step (rank={}) in {:.2}s (zero HBM used)",
            eff_rank,
            t_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    // 2. Parallel on-device sharded initialization (zero host-RAM staging!)
    let t_init = Instant::now();
    let cfg_init = cfg.clone();
    let init_fn = shard_map(
        mesh.clone(),
        vec![PartitionSpec::replicated()],
        vec![PartitionSpec::replicated()],
        move |(): ()| InklingShard::init_local(&cfg_init, ep_size),
    );
    let mut shards = Some(init_fn.call_sharded(vec![(); local_shards])?);
    barrier()?;
    if proc_id == 0 {
        println!(
            "  initialized {:.2}B weights on {} devices in {:.2}s",
            total_params as f64 / 1e9,
            ep_size,
            t_init.elapsed().as_secs_f64()
        );
    }

    // 3. Benchmark distributed 48-visit forward pass (weights stay resident on device!)
    let tokens_host: Vec<i32> = (0..(batch * seq_len))
        .map(|i| ((i * 131 + 7) % cfg.vocab_size) as i32)
        .collect();
    let base_ids = Tensor::from_i32(&tokens_host, &[batch, seq_len]);
    let rep_ids = replicate_n(&base_ids, local_shards)?;

    if let Some(ref fwd_fn) = fwd_fn {
        let sref = shards.as_ref().unwrap();
        let t_warm = Instant::now();
        let warm_in: Vec<(InklingShard, Tensor)> =
            sref.iter().cloned().zip(rep_ids.iter().cloned()).collect();
        let warm = fwd_fn.call_sharded(warm_in)?;
        let warm_val = warm[0].item_f32()?;
        assert!(warm_val.is_finite(), "non-finite output: {warm_val}");
        println!(
            "  forward warmup: {:.4}s (checksum={:.6})",
            t_warm.elapsed().as_secs_f64(),
            warm_val
        );

        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let inp: Vec<(InklingShard, Tensor)> =
                sref.iter().cloned().zip(rep_ids.iter().cloned()).collect();
            barrier()?;
            let t0 = Instant::now();
            let out = fwd_fn.call_sharded(inp)?;
            let _ = out[0].item_f32()?;
            times.push(t0.elapsed().as_secs_f64());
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
    }

    // 4. Verify & benchmark distributed training step (forward + backward + SGD)
    if let Some(train_step) = train_step {
        let t_warm = Instant::now();
        let mut cur_shards = if eff_train_step.is_none() && adamw_step.is_none() {
            shards.take().unwrap()
        } else {
            shards.as_ref().unwrap().clone()
        };
        let out = train_step.call_sharded(
            cur_shards
                .into_iter()
                .zip(rep_ids.iter().cloned())
                .collect(),
        )?;
        let loss_val = out[0].1.item_f32()?;
        assert!(loss_val.is_finite(), "non-finite training loss: {loss_val}");
        cur_shards = out.into_iter().map(|(s, _)| s).collect();
        println!(
            "  distributed BF16 train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss_val
        );

        let train_runs = runs.min(5);
        let mut tr_times = Vec::with_capacity(train_runs);
        let mut last_loss = loss_val;
        for _ in 0..train_runs {
            let inp: Vec<(InklingShard, Tensor)> = cur_shards
                .into_iter()
                .zip(rep_ids.iter().cloned())
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let step_out = train_step.call_sharded(inp)?;
            last_loss = step_out[0].1.item_f32()?;
            tr_times.push(t0.elapsed().as_secs_f64());
            cur_shards = step_out.into_iter().map(|(s, _)| s).collect();
        }
        drop(cur_shards);
        tr_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let tr_med = tr_times[tr_times.len() / 2];
        println!(
            "  distributed BF16 train median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6})",
            train_runs,
            tr_med,
            (batch * seq_len) as f64 / tr_med,
            last_loss
        );
    }

    // 4b. Verify & benchmark full-rank AdamW training step
    if let Some(adamw_step) = adamw_step {
        let mut cur_shards = if eff_train_step.is_none() {
            shards.take().unwrap()
        } else {
            shards.as_ref().unwrap().clone()
        };
        let opt_init = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |shard: InklingShard| AdamW::new(&shard, 1e-4),
        );
        let mut cur_opts = opt_init.call_sharded(cur_shards.clone())?;
        let t_warm = Instant::now();
        let warm_inp: Vec<(InklingShard, AdamW<InklingShard>, Tensor)> = cur_shards
            .into_iter()
            .zip(cur_opts)
            .zip(rep_ids.iter().cloned())
            .map(|((s, o), ids)| (s, o, ids))
            .collect();
        let warm_out = adamw_step.call_sharded(warm_inp)?;
        let loss0 = warm_out[0].2.item_f32()?;
        assert!(loss0.is_finite(), "non-finite adamw loss: {loss0}");
        cur_shards = Vec::with_capacity(ep_size);
        cur_opts = Vec::with_capacity(ep_size);
        for (s, o, _) in warm_out {
            cur_shards.push(s);
            cur_opts.push(o);
        }
        println!(
            "  full AdamW train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let mut aw_times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for _ in 0..runs {
            let inp: Vec<(InklingShard, AdamW<InklingShard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(rep_ids.iter().cloned())
                .map(|((s, o), ids)| (s, o, ids))
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let step_out = adamw_step.call_sharded(inp)?;
            last_loss = step_out[0].2.item_f32()?;
            aw_times.push(t0.elapsed().as_secs_f64());
            cur_shards = Vec::with_capacity(ep_size);
            cur_opts = Vec::with_capacity(ep_size);
            for (s, o, _) in step_out {
                cur_shards.push(s);
                cur_opts.push(o);
            }
        }
        drop(cur_shards);
        drop(cur_opts);
        aw_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let aw_med = aw_times[aw_times.len() / 2];
        println!(
            "  full AdamW train median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6})",
            runs,
            aw_med,
            (batch * seq_len) as f64 / aw_med,
            last_loss
        );
    }

    // 5. Verify & benchmark distributed memory-efficient training (`efficient_grad` + `EfficientAdamW`)
    if let Some(eff_step) = eff_train_step {
        let mut cur_shards = shards.take().unwrap();
        let opt_init = shard_map(
            mesh,
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |shard: InklingShard| EfficientAdamW::new(&shard, 1e-4, eff_rank),
        );
        let mut cur_opts = opt_init.call_sharded(cur_shards.clone())?;
        let eff_gb = cur_opts[0].state_bytes() as f64 / 1e9;
        let full_gb = EfficientAdamW::dense_adamw_bytes(&cur_shards[0]) as f64 / 1e9;
        let saved_pct = (1.0 - eff_gb / full_gb.max(1e-9)) * 100.0;
        println!(
            "  EfficientAdamW (rank={}) state: {:.2} GB/GPU vs {:.2} GB/GPU full AdamW ({:.1}% saved)",
            eff_rank, eff_gb, full_gb, saved_pct
        );

        let t_warm = Instant::now();
        let warm_inp: Vec<(InklingShard, EfficientAdamW<InklingShard>, Tensor)> = cur_shards
            .into_iter()
            .zip(cur_opts)
            .zip(rep_ids.iter().cloned())
            .map(|((s, o), ids)| (s, o, ids))
            .collect();
        let warm_out = eff_step.call_sharded(warm_inp)?;
        let loss0 = warm_out[0].2.item_f32()?;
        assert!(loss0.is_finite(), "non-finite efficient train loss: {loss0}");
        cur_shards = Vec::with_capacity(ep_size);
        cur_opts = Vec::with_capacity(ep_size);
        for (s, o, _) in warm_out {
            cur_shards.push(s);
            cur_opts.push(o);
        }
        println!(
            "  efficient train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let eff_runs = runs;
        let mut eff_times = Vec::with_capacity(eff_runs);
        let mut last_loss = loss0;
        for _ in 0..eff_runs {
            let inp: Vec<(InklingShard, EfficientAdamW<InklingShard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(rep_ids.iter().cloned())
                .map(|((s, o), ids)| (s, o, ids))
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let step_out = eff_step.call_sharded(inp)?;
            last_loss = step_out[0].2.item_f32()?;
            eff_times.push(t0.elapsed().as_secs_f64());
            cur_shards = Vec::with_capacity(ep_size);
            cur_opts = Vec::with_capacity(ep_size);
            for (s, o, _) in step_out {
                cur_shards.push(s);
                cur_opts.push(o);
            }
        }
        drop(cur_shards);
        drop(cur_opts);
        eff_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let eff_med = eff_times[eff_times.len() / 2];
        println!(
            "  efficient train (rank={}) median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6})",
            eff_rank,
            eff_runs,
            eff_med,
            (batch * seq_len) as f64 / eff_med,
            last_loss
        );
    }

    if let Ok(st) = memory_stats() {
        println!(
            "  device 0 memory: in_use={:.2} GB, peak={:.2} GB",
            st.bytes_in_use as f64 / 1e9,
            st.peak_bytes_in_use.unwrap_or(0) as f64 / 1e9
        );
    }
    Ok(())
}
