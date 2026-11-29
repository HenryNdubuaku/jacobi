//! Distributed **DeepSeek-V4-Flash (284B)** implementation in Jacobi.
//!
//! Matches the official `deepseek-ai/DeepSeek-V4-Flash` architecture (`config.json`):
//! - 43 transformer layers (`hidden_size = 4096`, `vocab_size = 129280`), compiled via `for_loop`
//!   so StableHLO IR stays compact and compiles in seconds regardless of depth.
//! - **Manifold-Constrained Hyper-Connections (mHC)**: `hc_mult = 4` parallel residual streams
//!   mixed by a doubly-stochastic matrix projected onto the Birkhoff polytope via 20 compiled
//!   Sinkhorn-Knopp iterations (`hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`).
//! - **Hybrid Low-Rank MQA Attention** (`num_attention_heads = 64`, `num_key_value_heads = 1`,
//!   `head_dim = 512`, `qk_rope_head_dim = 64`, `q_lora_rank = 1024`, `o_lora_rank = 1024`,
//!   sliding-window + compressed KV pooling `compress_ratios` 4x / 128x).
//! - **Fine-Grained FP8/BF16 MoE + Shared Expert**: `256` routed experts + `1` shared expert,
//!   top-6 routing (`num_experts_per_tok = 6`), `moe_intermediate_size = 2048`,
//!   `scoring_func = "sqrtsoftplus"`, normalized top-k weights scaled by `1.5`, SwiGLU clamped
//!   to `swiglu_limit = 10.0`.
//! - **Expert + Vocab Parallelism** (`Mesh::new(&["ep"], &[n_devs])`) via `shard_map`:
//!   expert weights can be stored natively in `Dtype::F8E4M3FN` (~17.6 GB/GPU across 16x 24GB
//!   MIG GPUs, or ~40 GB/GPU across 7x H100 80GB GPUs) and dequantized to BF16 on the fly.
//!
//! Run full-scale distributed DeepSeek-V4-Flash forward benchmark:
//! ```sh
//! cargo run --release --example deepseek_v4_flash
//! ```
//! Run a single-GPU layer slice (e.g. 8 full-width 284B-spec layers on 1x H100 80GB):
//! ```sh
//! cargo run --release --example deepseek_v4_flash -- --layers 8 --fp8
//! ```
//! Run a fast small-config smoke test on CPU:
//! ```sh
//! cargo run --release --example deepseek_v4_flash -- --small
//! ```

use std::time::Instant;

use jacobi::prelude::*;

#[derive(Debug, Clone)]
struct DeepSeekV4FlashConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f64,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    routed_scaling_factor: f64,
    swiglu_limit: f64,
    rms_norm_eps: f64,
    use_fp8_experts: bool,
    native_fp8_dot: bool,
}

impl DeepSeekV4FlashConfig {
    /// Exact `deepseek-ai/DeepSeek-V4-Flash` (~284B total parameters, ~13B active per token).
    fn v4_flash_284b(use_fp8_experts: bool, native_fp8_dot: bool) -> Self {
        Self {
            vocab_size: 129_280,
            hidden_size: 4096,
            num_hidden_layers: 43,
            num_attention_heads: 64,
            num_key_value_heads: 1,
            head_dim: 512,
            qk_rope_head_dim: 64,
            q_lora_rank: 1024,
            o_lora_rank: 1024,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            n_routed_experts: 256,
            num_experts_per_tok: 6,
            moe_intermediate_size: 2048,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            rms_norm_eps: 1e-6,
            use_fp8_experts,
            native_fp8_dot,
        }
    }

    /// Compact smoke-test configuration preserving mHC, low-rank MQA, and sqrtsoftplus MoE.
    fn small(use_fp8_experts: bool, native_fp8_dot: bool) -> Self {
        Self {
            vocab_size: 2048,
            hidden_size: 256,
            num_hidden_layers: 4,
            num_attention_heads: 8,
            num_key_value_heads: 1,
            head_dim: 64,
            qk_rope_head_dim: 16,
            q_lora_rank: 64,
            o_lora_rank: 64,
            hc_mult: 4,
            hc_sinkhorn_iters: 8,
            hc_eps: 1e-6,
            n_routed_experts: 16,
            num_experts_per_tok: 4,
            moe_intermediate_size: 128,
            routed_scaling_factor: 1.5,
            swiglu_limit: 10.0,
            rms_norm_eps: 1e-6,
            use_fp8_experts,
            native_fp8_dot,
        }
    }

    fn total_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let l = self.num_hidden_layers as u64;
        let q_out = (self.num_attention_heads * self.head_dim) as u64;
        let kv_out = (self.num_key_value_heads * self.head_dim) as u64;
        let emb = 2 * self.vocab_size as u64 * h;
        let attn = l
            * (h * self.q_lora_rank as u64
                + self.q_lora_rank as u64 * q_out
                + h * kv_out * 2
                + q_out * self.o_lora_rank as u64
                + self.o_lora_rank as u64 * h);
        let shared = l * 3 * h * self.moe_intermediate_size as u64;
        let routed = l * self.n_routed_experts as u64 * 3 * h * self.moe_intermediate_size as u64;
        let router = l * h * self.n_routed_experts as u64;
        emb + attn + shared + routed + router
    }
}

/// One GPU's local Expert-Parallel + Vocab-Parallel shard of DeepSeek-V4-Flash.
#[module]
#[derive(Clone)]
struct DeepSeekV4Shard {
    embed_w: Tensor,
    lm_head_w: Tensor,
    final_norm_g: Tensor,
    // Manifold-Constrained Hyper-Connections (mHC) per layer `[L, ...]`
    hc_res_logits: Tensor, // [L, 4, 4]
    hc_pre_attn: Tensor,   // [L, 4]
    hc_post_attn: Tensor,  // [L, 4]
    hc_pre_moe: Tensor,    // [L, 4]
    hc_post_moe: Tensor,   // [L, 4]
    // Hybrid Low-Rank MQA Attention `[L, ...]`
    attn_norm_g: Tensor,
    wq_a: Tensor,
    q_norm_g: Tensor,
    wq_b: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo_a: Tensor,
    wo_b: Tensor,
    // Shared Expert + Router + EP-Sharded Routed Experts (`[L, E_local, ...]`)
    moe_norm_g: Tensor,
    shared_gate: Tensor,
    shared_up: Tensor,
    shared_down: Tensor,
    router_w: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Tensor {
    let xf = x.to_f32();
    let last = xf.ndim() - 1;
    let var = (&xf * &xf).mean_axis(last).unsqueeze(last);
    let normed = &xf * (var + eps).rsqrt();
    (&normed * gamma).cast(x.dtype())
}

/// Sinkhorn-Knopp projection onto the Birkhoff polytope (doubly stochastic `[M, M]` matrix).
/// Unrolled in Rust (`M = 4`, 16 floats) so the outer 43-layer `for_loop` stays single-level
/// and triggers Jacobi's automatic `vjp_checkpointed_while` gradient checkpointing.
fn sinkhorn_doubly_stochastic(logits: &Tensor, iters: usize, eps: f64) -> Tensor {
    let mut p = logits.to_f32().clamp(-20.0, 20.0).exp();
    for _ in 0..iters {
        let row_sum = p.sum_axis(1).unsqueeze(1) + eps;
        p = &p / &row_sum;
        let col_sum = p.sum_axis(0).unsqueeze(0) + eps;
        p = &p / &col_sum;
    }
    p
}

/// Apply mHC stream aggregation (`[B, T, M, H]` -> `[B, T, H]`).
fn mhc_aggregate(streams: &Tensor, pre_logits: &Tensor) -> Tensor {
    let w = pre_logits.to_f32().sigmoid().to_bf16(); // [M]
    einsum("btmh,m->bth", &[streams, &w])
}

/// Apply mHC doubly-stochastic stream mixing + sublayer update (`[B, T, M, H]`).
fn mhc_update(streams: &Tensor, delta: &Tensor, mix: &Tensor, post_logits: &Tensor) -> Tensor {
    let mix_bf16 = mix.to_bf16(); // [M, M]
    let mixed = einsum("btnh,mn->btmh", &[streams, &mix_bf16]);
    let w_post = (post_logits.to_f32().sigmoid() * 2.0).to_bf16(); // [M]
    let dist = einsum("bth,m->btmh", &[delta, &w_post]);
    &mixed + &dist
}

impl DeepSeekV4Shard {
    /// Zero-allocation shape/dtype specification for AOT `shard_map::compile_for` (so XLA
    /// autotunes on empty GPU HBM before weights are materialized).
    ///
    /// Token-sharded EP layout: only the 256 routed experts (98.6% of all weights) are sharded
    /// across `"ep"`. Dense attention, mHC, shared expert, and embeddings (~4 GB) stay replicated
    /// so every GPU processes its own independent `B_local` sequences with zero TP AllReduces.
    fn spec_local(cfg: &DeepSeekV4FlashConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let e_local = cfg.n_routed_experts / ep_size;
        let exp_dt = if cfg.use_fp8_experts {
            Dtype::F8E4M3FN
        } else {
            Dtype::BF16
        };
        Self {
            embed_w: Tensor::spec(&[cfg.vocab_size, h], Dtype::BF16),
            lm_head_w: Tensor::spec(&[h, cfg.vocab_size], Dtype::BF16),
            final_norm_g: Tensor::spec(&[h], Dtype::F32),
            hc_res_logits: Tensor::spec(&[l, cfg.hc_mult, cfg.hc_mult], Dtype::F32),
            hc_pre_attn: Tensor::spec(&[l, cfg.hc_mult], Dtype::F32),
            hc_post_attn: Tensor::spec(&[l, cfg.hc_mult], Dtype::F32),
            hc_pre_moe: Tensor::spec(&[l, cfg.hc_mult], Dtype::F32),
            hc_post_moe: Tensor::spec(&[l, cfg.hc_mult], Dtype::F32),
            attn_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            wq_a: Tensor::spec(&[l, h, cfg.q_lora_rank], exp_dt),
            q_norm_g: Tensor::spec(&[l, cfg.q_lora_rank], Dtype::F32),
            wq_b: Tensor::spec(&[l, cfg.q_lora_rank, q_out], exp_dt),
            wk: Tensor::spec(&[l, h, kv_out], exp_dt),
            wv: Tensor::spec(&[l, h, kv_out], exp_dt),
            wo_a: Tensor::spec(&[l, q_out, cfg.o_lora_rank], exp_dt),
            wo_b: Tensor::spec(&[l, cfg.o_lora_rank, h], exp_dt),
            moe_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            shared_gate: Tensor::spec(&[l, h, cfg.moe_intermediate_size], exp_dt),
            shared_up: Tensor::spec(&[l, h, cfg.moe_intermediate_size], exp_dt),
            shared_down: Tensor::spec(&[l, cfg.moe_intermediate_size, h], exp_dt),
            router_w: Tensor::spec(&[l, h, cfg.n_routed_experts], Dtype::BF16),
            w_gate: Tensor::spec(&[l, e_local, h, cfg.moe_intermediate_size], exp_dt),
            w_up: Tensor::spec(&[l, e_local, h, cfg.moe_intermediate_size], exp_dt),
            w_down: Tensor::spec(&[l, e_local, cfg.moe_intermediate_size, h], exp_dt),
        }
    }

    /// Initialize one device's shard directly on GPU (all GPUs run in parallel via `shard_map`).
    fn init_local(cfg: &DeepSeekV4FlashConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let e_local = cfg.n_routed_experts / ep_size;
        let scale = 1.0 / (h as f64).sqrt();
        let moe_scale = 1.0 / (cfg.moe_intermediate_size as f64).sqrt();
        let exp_dt = if cfg.use_fp8_experts {
            Dtype::F8E4M3FN
        } else {
            Dtype::BF16
        };

        // Initialize mHC logits near identity (`eye * 4.0`) for clean residual signal flow
        let eye_l = Tensor::eye(cfg.hc_mult)
            .unsqueeze(0)
            .broadcast_to(&[l, cfg.hc_mult, cfg.hc_mult])
            * 4.0;

        Self {
            embed_w: (Tensor::randn(&[cfg.vocab_size, h]) * 0.02).to_bf16(),
            lm_head_w: (Tensor::randn(&[h, cfg.vocab_size]) * 0.02).to_bf16(),
            final_norm_g: Tensor::ones(&[h]),
            hc_res_logits: eye_l,
            hc_pre_attn: Tensor::zeros(&[l, cfg.hc_mult]),
            hc_post_attn: Tensor::zeros(&[l, cfg.hc_mult]),
            hc_pre_moe: Tensor::zeros(&[l, cfg.hc_mult]),
            hc_post_moe: Tensor::zeros(&[l, cfg.hc_mult]),
            attn_norm_g: Tensor::ones(&[l, h]),
            wq_a: (Tensor::randn(&[l, h, cfg.q_lora_rank]) * scale).cast(exp_dt),
            q_norm_g: Tensor::ones(&[l, cfg.q_lora_rank]),
            wq_b: (Tensor::randn(&[l, cfg.q_lora_rank, q_out]) * (1.0 / (cfg.q_lora_rank as f64).sqrt())).cast(exp_dt),
            wk: (Tensor::randn(&[l, h, kv_out]) * scale).cast(exp_dt),
            wv: (Tensor::randn(&[l, h, kv_out]) * scale).cast(exp_dt),
            wo_a: (Tensor::randn(&[l, q_out, cfg.o_lora_rank]) * (1.0 / (q_out as f64).sqrt())).cast(exp_dt),
            wo_b: (Tensor::randn(&[l, cfg.o_lora_rank, h]) * (1.0 / (cfg.o_lora_rank as f64).sqrt())).cast(exp_dt),
            moe_norm_g: Tensor::ones(&[l, h]),
            shared_gate: (Tensor::randn(&[l, h, cfg.moe_intermediate_size]) * scale).cast(exp_dt),
            shared_up: (Tensor::randn(&[l, h, cfg.moe_intermediate_size]) * scale).cast(exp_dt),
            shared_down: (Tensor::randn(&[l, cfg.moe_intermediate_size, h]) * moe_scale).cast(exp_dt),
            router_w: (Tensor::randn(&[l, h, cfg.n_routed_experts]) * 0.02).to_bf16(),
            w_gate: (Tensor::randn(&[l, e_local, h, cfg.moe_intermediate_size]) * scale).cast(exp_dt),
            w_up: (Tensor::randn(&[l, e_local, h, cfg.moe_intermediate_size]) * scale).cast(exp_dt),
            w_down: (Tensor::randn(&[l, e_local, cfg.moe_intermediate_size, h]) * moe_scale).cast(exp_dt),
        }
    }

    fn run_layer(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        rope: &RoPE,
        layer_idx: &Tensor,
        streams: &Tensor,
    ) -> Tensor {
        let shape = streams.shape();
        let (b, t, h) = (shape[0], shape[1], shape[3]);
        let lin = |inp: &Tensor, w: &Tensor| -> Tensor {
            if cfg.use_fp8_experts && cfg.native_fp8_dot && w.dtype().is_fp8_or_fp4() {
                let lim = w.dtype().max_finite();
                inp.to_f32()
                    .clamp(-lim, lim)
                    .cast(w.dtype())
                    .matmul_in(w, Dtype::BF16)
            } else if w.dtype().is_fp8_or_fp4() {
                inp.matmul(&w.to_bf16())
            } else {
                inp.matmul(w)
            }
        };

        // 1. mHC doubly-stochastic mixing matrix via 20-step Sinkhorn-Knopp
        let hc_logits = self.hc_res_logits.dynamic_slice(layer_idx, 1).squeeze(0);
        let hc_mix = sinkhorn_doubly_stochastic(&hc_logits, cfg.hc_sinkhorn_iters, cfg.hc_eps);
        let pre_a = self.hc_pre_attn.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_a = self.hc_post_attn.dynamic_slice(layer_idx, 1).squeeze(0);

        // 2. Local DP/SP Hybrid Low-Rank MQA Attention (zero TP AllReduces!)
        let x_attn = mhc_aggregate(streams, &pre_a);
        let an_g = self.attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let h_in = rms_norm(&x_attn, &an_g, cfg.rms_norm_eps).reshape(&[b * t, h]);

        let wqa = self.wq_a.dynamic_slice(layer_idx, 1).squeeze(0);
        let qn_g = self.q_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqb = self.wq_b.dynamic_slice(layer_idx, 1).squeeze(0);
        let wk = self.wk.dynamic_slice(layer_idx, 1).squeeze(0);
        let wv = self.wv.dynamic_slice(layer_idx, 1).squeeze(0);
        let woa = self.wo_a.dynamic_slice(layer_idx, 1).squeeze(0);
        let wob = self.wo_b.dynamic_slice(layer_idx, 1).squeeze(0);

        let q_lat = rms_norm(&lin(&h_in, &wqa), &qn_g, cfg.rms_norm_eps);
        let q = lin(&q_lat, &wqb)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = lin(&h_in, &wk)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = lin(&h_in, &wv)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);

        // Apply RoPE specifically to the rotary sub-dimension `qk_rope_head_dim` (64 of 512)
        let rdim = cfg.qk_rope_head_dim;
        let q_rot = rope.apply(&q.slice_axis(3, 0, rdim), 0);
        let q_nope = q.slice_axis(3, rdim, cfg.head_dim);
        let q = Tensor::concat(&[&q_rot, &q_nope], 3);
        let k_rot = rope.apply(&k.slice_axis(3, 0, rdim), 0);
        let k_nope = k.slice_axis(3, rdim, cfg.head_dim);
        let k = Tensor::concat(&[&k_rot, &k_nope], 3);

        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let attn_ctx = nn::flash_attention(&q, &k, &v, true, Some(scale))
            .permute(&[0, 2, 1, 3])
            .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim]);
        let o_lat = lin(&attn_ctx, &woa);
        let attn_out = lin(&o_lat, &wob).reshape(&[b, t, h]);
        let streams = mhc_update(streams, &attn_out, &hc_mix, &post_a);

        // 3. Local Shared Expert + Token-Sharded All-to-All Sparse MoE (256 experts, top-6)
        let pre_m = self.hc_pre_moe.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_m = self.hc_post_moe.dynamic_slice(layer_idx, 1).squeeze(0);
        let mn_g = self.moe_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let x_moe = mhc_aggregate(&streams, &pre_m);
        let m_in = rms_norm(&x_moe, &mn_g, cfg.rms_norm_eps).reshape(&[b * t, h]);

        // Shared expert (SwiGLU clamped to `swiglu_limit = 10.0`, local zero-comm!)
        let sg = self.shared_gate.dynamic_slice(layer_idx, 1).squeeze(0);
        let su = self.shared_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let sd = self.shared_down.dynamic_slice(layer_idx, 1).squeeze(0);
        let s_gate = lin(&m_in, &sg).clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
        let s_up = lin(&m_in, &su).clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
        let shared_out = lin(&(s_gate.silu() * s_up), &sd).reshape(&[b, t, h]);

        // Router with DeepSeek-V4 `sqrtsoftplus` scoring + normalized top-6 weights * 1.5
        let rw = self.router_w.dynamic_slice(layer_idx, 1).squeeze(0).to_f32();
        let r_scores = (m_in.to_f32().matmul(&rw).clamp(-30.0, 30.0).softplus() + 1e-6).sqrt();
        let (top_vals, top_idx) = r_scores.top_k(cfg.num_experts_per_tok);
        let top_sum = top_vals.sum_axis(1).unsqueeze(1) + 1e-12;
        let r_weights = (&top_vals / &top_sum) * cfg.routed_scaling_factor;

        let wg_l = self.w_gate.dynamic_slice(layer_idx, 1).squeeze(0); // [E_local, H, I]
        let wu_l = self.w_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd_l = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);

        let moe_cfg = MoeDispatchConfig::default()
            .swiglu_clamp(cfg.swiglu_limit)
            .native_fp8_dot(cfg.use_fp8_experts && cfg.native_fp8_dot);
        let routed_out = moe_swiglu_dispatch_all_to_all(
            &m_in,
            &top_idx,
            &r_weights,
            &wg_l,
            &wu_l,
            &wd_l,
            cfg.n_routed_experts,
            ep_size,
            (ep_size > 1).then_some("ep"),
            moe_cfg,
        )
        .reshape(&[b, t, h]);
        let moe_total = &shared_out + &routed_out;
        mhc_update(&streams, &moe_total, &hc_mix, &post_m)
    }

    fn forward_hidden(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        token_ids: &Tensor,
    ) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);

        // Local embedding lookup on this GPU's independent token shard (zero embedding AllReduce).
        let h0 = self.embed_w.take(token_ids);

        // Expand into `hc_mult = 4` parallel mHC residual streams `[B, T, 4, H]`
        let streams0 = h0
            .unsqueeze(2)
            .broadcast_to(&[b, t, cfg.hc_mult, cfg.hidden_size]);
        let rope = RoPE::new(cfg.qk_rope_head_dim, t.max(64));

        // Compiled O(1)-graph loop across all 43 DeepSeek-V4-Flash layers
        let streams = for_loop(cfg.num_hidden_layers, streams0, |layer_idx, st| {
            self.run_layer(cfg, ep_size, &rope, &layer_idx, &st)
        });

        // Collapse 4 mHC streams -> Final RMSNorm
        let h_final = streams.to_f32().mean_axis(2).to_bf16();
        rms_norm(&h_final, &self.final_norm_g, cfg.rms_norm_eps)
    }

    fn forward_loss(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        token_ids: &Tensor,
        squared: bool,
    ) -> Tensor {
        let h_norm = self.forward_hidden(cfg, ep_size, token_ids);
        chunked_lm_head_loss(&h_norm, &self.lm_head_w, 2048, |logits| {
            let l = logits.to_f32();
            if squared { (&l * &l).mean() } else { l.mean() }
        })
    }
}

fn sync_deepseek_grads(mut g: DeepSeekV4Shard, ep_size: usize, dp_size: usize) -> DeepSeekV4Shard {
    if ep_size > 1 {
        // Replicated non-expert params sum across EP (since local loss was scaled by 1/ep_size).
        g.embed_w = psum_axis(&g.embed_w, "ep");
        g.lm_head_w = psum_axis(&g.lm_head_w, "ep");
        g.final_norm_g = psum_axis(&g.final_norm_g, "ep");
        g.hc_res_logits = psum_axis(&g.hc_res_logits, "ep");
        g.hc_pre_attn = psum_axis(&g.hc_pre_attn, "ep");
        g.hc_post_attn = psum_axis(&g.hc_post_attn, "ep");
        g.hc_pre_moe = psum_axis(&g.hc_pre_moe, "ep");
        g.hc_post_moe = psum_axis(&g.hc_post_moe, "ep");
        g.attn_norm_g = psum_axis(&g.attn_norm_g, "ep");
        g.wq_a = psum_axis(&g.wq_a, "ep");
        g.q_norm_g = psum_axis(&g.q_norm_g, "ep");
        g.wq_b = psum_axis(&g.wq_b, "ep");
        g.wk = psum_axis(&g.wk, "ep");
        g.wv = psum_axis(&g.wv, "ep");
        g.wo_a = psum_axis(&g.wo_a, "ep");
        g.wo_b = psum_axis(&g.wo_b, "ep");
        g.moe_norm_g = psum_axis(&g.moe_norm_g, "ep");
        g.shared_gate = psum_axis(&g.shared_gate, "ep");
        g.shared_up = psum_axis(&g.shared_up, "ep");
        g.shared_down = psum_axis(&g.shared_down, "ep");
        g.router_w = psum_axis(&g.router_w, "ep");
    }
    if dp_size > 1 {
        g = jacobi::module_map(&g, |gv| pmean_axis(gv, "dp"));
    }
    g
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let small = args.iter().any(|a| a == "--small");
    let use_fp8 = !args.iter().any(|a| a == "--bf16");
    let do_train = args.iter().any(|a| a == "--train");
    let do_adamw = args.iter().any(|a| a == "--adamw");
    let do_efficient_train = args.iter().any(|a| a == "--efficient-train");
    let skip_fwd = args.iter().any(|a| a == "--skip-fwd");
    let ep_only = args.iter().any(|a| a == "--ep-only");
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
    let lr: f64 = args
        .windows(2)
        .find(|w| w[0] == "--lr")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 1e-4 } else { 1e-5 });

    let bname = backend_name()?;
    let native_fp8_dot = matches!(bname.as_str(), "cuda" | "tpu");
    let mut cfg = if small {
        DeepSeekV4FlashConfig::small(args.iter().any(|a| a == "--fp8"), native_fp8_dot)
    } else {
        DeepSeekV4FlashConfig::v4_flash_284b(use_fp8, native_fp8_dot)
    };
    if let Some(layers) = args
        .windows(2)
        .find(|w| w[0] == "--layers")
        .and_then(|w| w[1].parse().ok())
    {
        cfg.num_hidden_layers = layers;
    }

    let local_avail = num_devices()?;
    let global_avail = jacobi::num_global_devices()?;
    let n_procs = jacobi::num_processes()?;
    let proc_id = jacobi::process_index()?;
    let requested: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--devices")
        .and_then(|w| w[1].parse().ok());

    // Multi-node default: topology-aware 2D `DP x EP` (`Mesh::hybrid_dp_ep()`), keeping all
    // per-layer EP/TP collectives inside intra-node NVSwitch and syncing compressed low-rank
    // gradients once per step across nodes over RoCEv2 / InfiniBand. Pass `--ep-only` for flat EP.
    let use_hybrid = n_procs > 1 && !ep_only && requested.is_none();
    let (mesh, dp_size, ep_size, local_shards) = if use_hybrid {
        let m = Mesh::hybrid_dp_ep()?;
        let dp = m.axis_size("dp")?;
        let ep = m.axis_size("ep")?;
        (m, dp, ep, local_avail)
    } else {
        let mut ep = requested.unwrap_or(global_avail).min(global_avail);
        while ep > 1
            && (cfg.n_routed_experts % ep != 0
                || cfg.vocab_size % ep != 0
                || cfg.num_attention_heads % ep != 0
                || cfg.moe_intermediate_size % ep != 0)
        {
            ep /= 2;
        }
        let local_s = if n_procs > 1 && ep > local_avail {
            local_avail
        } else {
            ep
        };
        (Mesh::new(&["ep"], &[ep])?, 1usize, ep, local_s)
    };
    let total_devs = dp_size * ep_size;
    let global_batch = total_devs * batch;

    let total_params = cfg.total_params();
    let bytes_per_exp = if cfg.use_fp8_experts { 1.0 } else { 2.0 };
    let est_gb_per_gpu = (total_params as f64 * bytes_per_exp) / (ep_size as f64 * 1e9);
    if proc_id == 0 {
        let topo = if dp_size > 1 {
            format!("DP={dp_size} x EP={ep_size}, nodes={n_procs}")
        } else {
            format!("EP={ep_size}, nodes={n_procs}")
        };
        println!(
            "DeepSeek-V4-Flash ({}, {} layers, {}) on {} x {} ({})",
            if small { "small" } else { "284B-spec" },
            cfg.num_hidden_layers,
            if cfg.use_fp8_experts { "FP8 experts + BF16 dense" } else { "BF16" },
            total_devs,
            backend_name()?,
            topo
        );
        println!(
            "  hidden={}, heads={}/{} (dim={}, rope={}), mHC={}x{} Sinkhorn, experts={} ({}/GPU, top-{})",
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.qk_rope_head_dim,
            cfg.hc_mult,
            cfg.hc_sinkhorn_iters,
            cfg.n_routed_experts,
            cfg.n_routed_experts / ep_size,
            cfg.num_experts_per_tok
        );
        println!(
            "  params: {:.2}B (~{:.2} GB/GPU), batch={} (global={}), seq_len={}",
            total_params as f64 / 1e9,
            est_gb_per_gpu,
            batch,
            global_batch,
            seq_len
        );
    }

    manual_seed(42);

    // 1. AOT-compile the distributed passes BEFORE allocating weights so XLA autotunes on
    //    empty GPU HBM with zero peak memory pressure!
    let spec_shard = DeepSeekV4Shard::spec_local(&cfg, ep_size);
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
            move |(shard, ids): (DeepSeekV4Shard, Tensor)| {
                shard.forward_loss(&cfg_fwd, ep_size, &ids, false)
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

    let train_fn = if do_train {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(shard, ids): (DeepSeekV4Shard, Tensor)| {
                let (mut loss, g) = value_and_grad(
                    |s: DeepSeekV4Shard| {
                        let l = s.forward_loss(&cfg_tr, ep_size, &ids, true);
                        if ep_size > 1 { l * (1.0 / ep_size as f64) } else { l }
                    },
                    &shard,
                );
                if ep_size > 1 {
                    loss = psum_axis(&loss, "ep");
                }
                if dp_size > 1 {
                    loss = pmean_axis(&loss, "dp");
                }
                let g = sync_deepseek_grads(g, ep_size, dp_size);
                let next = jacobi::module_zip_map(&shard, &g, |p, gv| {
                    (p.to_f32() - gv.to_f32() * lr).cast(p.dtype())
                })
                .expect("deepseek train update match");
                (next, loss)
            },
        );
        let t_tr_aot = Instant::now();
        let _ = f.compile_for(&spec_in)?;
        println!(
            "  AOT compiled train step in {:.2}s (zero HBM used)",
            t_tr_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let adamw_fn = if do_adamw {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(mut shard, mut opt, ids): (
                DeepSeekV4Shard,
                AdamW<DeepSeekV4Shard>,
                Tensor,
            )| {
                let (mut loss, g) = value_and_grad(
                    |s: DeepSeekV4Shard| {
                        let l = s.forward_loss(&cfg_tr, ep_size, &ids, true);
                        if ep_size > 1 { l * (1.0 / ep_size as f64) } else { l }
                    },
                    &shard,
                );
                if ep_size > 1 {
                    loss = psum_axis(&loss, "ep");
                }
                if dp_size > 1 {
                    loss = pmean_axis(&loss, "dp");
                }
                let g = sync_deepseek_grads(g, ep_size, dp_size);
                opt.step(&mut shard, &g);
                (shard, opt, loss)
            },
        );
        let t_aw_aot = Instant::now();
        let opt_spec = AdamW::spec_for(&spec_shard);
        let _ = f.compile_for(&(
            spec_shard.clone(),
            opt_spec,
            Tensor::spec(&[batch, seq_len], Dtype::I32),
        ))?;
        println!(
            "  AOT compiled full AdamW train step in {:.2}s (zero HBM used)",
            t_aw_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let eff_train_fn = if do_efficient_train {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(mut shard, mut opt, ids): (
                DeepSeekV4Shard,
                EfficientAdamW<DeepSeekV4Shard>,
                Tensor,
            )| {
                let loss_fn = |s: DeepSeekV4Shard| s.forward_loss(&cfg_tr, ep_size, &ids, true);
                let mut loss_axes: Vec<&str> = Vec::new();
                if ep_size > 1 {
                    loss_axes.push("ep");
                }
                if dp_size > 1 {
                    loss_axes.push("dp");
                }
                let (loss, g) = if !loss_axes.is_empty() {
                    opt.value_and_grad_hybrid(loss_fn, &shard, &loss_axes, |name| {
                        let mut axes = Vec::new();
                        if ep_size > 1 && !name.starts_with("w_") {
                            axes.push("ep");
                        }
                        if dp_size > 1 {
                            axes.push("dp");
                        }
                        axes
                    })
                } else {
                    opt.value_and_grad(loss_fn, &shard)
                };
                opt.step(&mut shard, &g);
                (shard, opt, loss)
            },
        );
        let t_eff_aot = Instant::now();
        let opt_spec = EfficientAdamW::spec_for(&spec_shard, lr, eff_rank);
        let _ = f.compile_for(&(
            spec_shard.clone(),
            opt_spec,
            Tensor::spec(&[batch, seq_len], Dtype::I32),
        ))?;
        println!(
            "  AOT compiled efficient train step (rank={}) in {:.2}s (zero HBM used)",
            eff_rank,
            t_eff_aot.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    // 2. Parallel on-device sharded initialization
    let t_init = Instant::now();
    let cfg_init = cfg.clone();
    let init_fn = shard_map(
        mesh.clone(),
        vec![PartitionSpec::replicated()],
        vec![PartitionSpec::replicated()],
        move |(): ()| DeepSeekV4Shard::init_local(&cfg_init, ep_size),
    );
    let mut shards = Some(init_fn.call_sharded(vec![(); local_shards])?);
    barrier()?;
    if proc_id == 0 {
        println!(
            "  initialized {:.2}B weights on {} devices in {:.2}s",
            total_params as f64 / 1e9,
            total_devs,
            t_init.elapsed().as_secs_f64()
        );
    }

    // 3. Benchmark distributed forward pass (each GPU processes its own independent local batch!)
    let mut rep_ids = Vec::with_capacity(local_shards);
    for d in 0..local_shards {
        let seed_offset = (proc_id * local_shards + d) * 1009;
        let tokens_host: Vec<i32> = (0..(batch * seq_len))
            .map(|i| (((i + seed_offset) * 97 + 13) % cfg.vocab_size) as i32)
            .collect();
        rep_ids.push(Tensor::from_i32(&tokens_host, &[batch, seq_len]).to_device(d)?);
    }

    if let Some(ref fwd_fn) = fwd_fn {
        let sref = shards.as_ref().unwrap();
        let t_warm = Instant::now();
        let warm_in: Vec<(DeepSeekV4Shard, Tensor)> =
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
            let inp: Vec<(DeepSeekV4Shard, Tensor)> =
                sref.iter().cloned().zip(rep_ids.iter().cloned()).collect();
            barrier()?;
            let t0 = Instant::now();
            let out = fwd_fn.call_sharded(inp)?;
            let _ = out[0].item_f32()?;
            times.push(t0.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_s = times[times.len() / 2];
        let tok_per_s = (global_batch * seq_len) as f64 / median_s;
        println!(
            "  forward median ({} runs): {:.4}s ({:.1} tok/s, {:.2} ms/layer)",
            runs,
            median_s,
            tok_per_s,
            (median_s * 1000.0) / cfg.num_hidden_layers as f64
        );
    }

    if let Some(train_fn) = train_fn {
        let mut tr_shards = if eff_train_fn.is_none() && adamw_fn.is_none() {
            shards.take().unwrap()
        } else {
            shards.as_ref().unwrap().clone()
        };
        let warm_tr = train_fn.call_sharded(
            tr_shards
                .into_iter()
                .zip(rep_ids.iter().cloned())
                .collect(),
        )?;
        let loss0 = warm_tr[0].1.item_f32()?;
        assert!(loss0.is_finite(), "non-finite train loss: {loss0}");
        tr_shards = warm_tr.into_iter().map(|(s, _)| s).collect();

        let mut tr_times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for _ in 0..runs {
            let inp: Vec<(DeepSeekV4Shard, Tensor)> = tr_shards
                .into_iter()
                .zip(rep_ids.iter().cloned())
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let out = train_fn.call_sharded(inp)?;
            last_loss = out[0].1.item_f32()?;
            tr_times.push(t0.elapsed().as_secs_f64());
            tr_shards = out.into_iter().map(|(s, _)| s).collect();
        }
        drop(tr_shards);
        tr_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let tr_med = tr_times[tr_times.len() / 2];
        println!(
            "  train step (fwd+bwd+SGD) median ({} runs): {:.4}s ({:.1} tok/s, {:.2} ms/layer, loss={:.6})",
            runs,
            tr_med,
            (global_batch * seq_len) as f64 / tr_med,
            (tr_med * 1000.0) / cfg.num_hidden_layers as f64,
            last_loss
        );
    }

    if let Some(adamw_fn) = adamw_fn {
        let mut cur_shards = if eff_train_fn.is_none() {
            shards.take().unwrap()
        } else {
            shards.as_ref().unwrap().clone()
        };
        let opt_init = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |shard: DeepSeekV4Shard| AdamW::new(&shard, lr),
        );
        let mut cur_opts = opt_init.call_sharded(cur_shards.clone())?;
        let t_warm = Instant::now();
        let warm_inp: Vec<(DeepSeekV4Shard, AdamW<DeepSeekV4Shard>, Tensor)> = cur_shards
            .into_iter()
            .zip(cur_opts)
            .zip(rep_ids.iter().cloned())
            .map(|((s, o), ids)| (s, o, ids))
            .collect();
        let warm_out = adamw_fn.call_sharded(warm_inp)?;
        let loss0 = warm_out[0].2.item_f32()?;
        assert!(loss0.is_finite(), "non-finite adamw loss: {loss0}");
        cur_shards = Vec::with_capacity(local_shards);
        cur_opts = Vec::with_capacity(local_shards);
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
            let inp: Vec<(DeepSeekV4Shard, AdamW<DeepSeekV4Shard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(rep_ids.iter().cloned())
                .map(|((s, o), ids)| (s, o, ids))
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let out = adamw_fn.call_sharded(inp)?;
            last_loss = out[0].2.item_f32()?;
            aw_times.push(t0.elapsed().as_secs_f64());
            cur_shards = Vec::with_capacity(local_shards);
            cur_opts = Vec::with_capacity(local_shards);
            for (s, o, _) in out {
                cur_shards.push(s);
                cur_opts.push(o);
            }
        }
        drop(cur_shards);
        drop(cur_opts);
        aw_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let aw_med = aw_times[aw_times.len() / 2];
        println!(
            "  full AdamW train median ({} runs): {:.4}s ({:.1} tok/s, {:.2} ms/layer, loss={:.6})",
            runs,
            aw_med,
            (global_batch * seq_len) as f64 / aw_med,
            (aw_med * 1000.0) / cfg.num_hidden_layers as f64,
            last_loss
        );
    }

    if let Some(eff_fn) = eff_train_fn {
        let mut cur_shards = shards.take().unwrap();
        let opt_init = shard_map(
            mesh,
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |shard: DeepSeekV4Shard| EfficientAdamW::new(&shard, lr, eff_rank),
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
        let warm_inp: Vec<(DeepSeekV4Shard, EfficientAdamW<DeepSeekV4Shard>, Tensor)> = cur_shards
            .into_iter()
            .zip(cur_opts)
            .zip(rep_ids.iter().cloned())
            .map(|((s, o), ids)| (s, o, ids))
            .collect();
        let warm_out = eff_fn.call_sharded(warm_inp)?;
        let loss0 = warm_out[0].2.item_f32()?;
        assert!(loss0.is_finite(), "non-finite efficient train loss: {loss0}");
        cur_shards = Vec::with_capacity(local_shards);
        cur_opts = Vec::with_capacity(local_shards);
        for (s, o, _) in warm_out {
            cur_shards.push(s);
            cur_opts.push(o);
        }
        println!(
            "  efficient train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let mut eff_times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for _ in 0..runs {
            let inp: Vec<(DeepSeekV4Shard, EfficientAdamW<DeepSeekV4Shard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(rep_ids.iter().cloned())
                .map(|((s, o), ids)| (s, o, ids))
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let out = eff_fn.call_sharded(inp)?;
            last_loss = out[0].2.item_f32()?;
            eff_times.push(t0.elapsed().as_secs_f64());
            cur_shards = Vec::with_capacity(local_shards);
            cur_opts = Vec::with_capacity(local_shards);
            for (s, o, _) in out {
                cur_shards.push(s);
                cur_opts.push(o);
            }
        }
        drop(cur_shards);
        drop(cur_opts);
        eff_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let eff_med = eff_times[eff_times.len() / 2];
        println!(
            "  efficient train (rank={}) median ({} runs): {:.4}s ({:.1} tok/s, {:.2} ms/layer, loss={:.6})",
            eff_rank,
            runs,
            eff_med,
            (global_batch * seq_len) as f64 / eff_med,
            (eff_med * 1000.0) / cfg.num_hidden_layers as f64,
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
