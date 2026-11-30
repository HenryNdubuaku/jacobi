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
}

impl DeepSeekV4FlashConfig {
    fn v4_flash_284b(use_fp8_experts: bool) -> Self {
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
        }
    }

    fn small(use_fp8_experts: bool) -> Self {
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

#[module]
#[derive(Clone)]
struct DeepSeekV4Shard {
    embed_w: Tensor,
    lm_head_w: Tensor,
    final_norm_g: Tensor,

    hc_res_logits: Tensor,
    hc_pre_attn: Tensor,
    hc_post_attn: Tensor,
    hc_pre_moe: Tensor,
    hc_post_moe: Tensor,

    attn_norm_g: Tensor,
    wq_a: Tensor,
    q_norm_g: Tensor,
    wq_b: Tensor,
    wkv: Tensor,
    wo_a: Tensor,
    wo_b: Tensor,

    moe_norm_g: Tensor,
    shared_gate_up: Tensor,
    shared_down: Tensor,
    router_w: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Tensor {
    nn::rms_norm(x, gamma, eps)
}

fn sinkhorn_doubly_stochastic_batched(logits: &Tensor, iters: usize, eps: f64) -> Tensor {
    let mut p = logits.to_f32().clamp(-20.0, 20.0).exp();
    for _ in 0..iters {
        let row_sum = p.sum_axis(2).unsqueeze(2) + eps;
        p = &p / &row_sum;
        let col_sum = p.sum_axis(1).unsqueeze(1) + eps;
        p = &p / &col_sum;
    }
    p.to_bf16()
}

fn mhc_aggregate(streams: &Tensor, pre_w: &Tensor) -> Tensor {
    let m = streams.shape()[2];
    let mut acc =
        streams.slice_axis(2, 0, 1).squeeze(2) * pre_w.slice_axis(0, 0, 1).reshape(&[1, 1, 1]);
    for i in 1..m {
        let si = streams.slice_axis(2, i, i + 1).squeeze(2);
        let wi = pre_w.slice_axis(0, i, i + 1).reshape(&[1, 1, 1]);
        acc = &acc + &(si * wi);
    }
    acc
}

fn mhc_update(streams: &Tensor, delta: &Tensor, mix_bf16: &Tensor, post_w: &Tensor) -> Tensor {
    let m = streams.shape()[2];
    let s_slices: Vec<Tensor> = (0..m)
        .map(|j| streams.slice_axis(2, j, j + 1).squeeze(2))
        .collect();
    let mut out_slices: Vec<Tensor> = Vec::with_capacity(m);
    for i in 0..m {
        let wp = post_w.slice_axis(0, i, i + 1).reshape(&[1, 1, 1]);
        let mut row = delta * &wp;
        for (j, sj) in s_slices.iter().enumerate() {
            let mij = mix_bf16
                .slice_axis(0, i, i + 1)
                .slice_axis(1, j, j + 1)
                .reshape(&[1, 1, 1]);
            row = &row + &(sj * mij);
        }
        out_slices.push(row.unsqueeze(2));
    }
    let refs: Vec<&Tensor> = out_slices.iter().collect();
    Tensor::concat(&refs, 2)
}

impl DeepSeekV4Shard {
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
            wq_a: Tensor::spec(&[l, cfg.q_lora_rank, h], exp_dt),
            q_norm_g: Tensor::spec(&[l, cfg.q_lora_rank], Dtype::F32),
            wq_b: Tensor::spec(&[l, q_out, cfg.q_lora_rank], exp_dt),
            wkv: Tensor::spec(&[l, 2 * kv_out, h], exp_dt),
            wo_a: Tensor::spec(&[l, cfg.o_lora_rank, q_out], exp_dt),
            wo_b: Tensor::spec(&[l, h, cfg.o_lora_rank], exp_dt),
            moe_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            shared_gate_up: Tensor::spec(&[l, 2 * cfg.moe_intermediate_size, h], exp_dt),
            shared_down: Tensor::spec(&[l, h, cfg.moe_intermediate_size], exp_dt),
            router_w: Tensor::spec(&[l, h, cfg.n_routed_experts], Dtype::BF16),
            w_gate_up: Tensor::spec(&[l, e_local, 2 * cfg.moe_intermediate_size, h], exp_dt),
            w_down: Tensor::spec(&[l, e_local, h, cfg.moe_intermediate_size], exp_dt),
        }
    }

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

        let eye_l =
            Tensor::eye(cfg.hc_mult)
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
            wq_a: (Tensor::randn(&[l, cfg.q_lora_rank, h]) * scale).cast(exp_dt),
            q_norm_g: Tensor::ones(&[l, cfg.q_lora_rank]),
            wq_b: (Tensor::randn(&[l, q_out, cfg.q_lora_rank])
                * (1.0 / (cfg.q_lora_rank as f64).sqrt()))
            .cast(exp_dt),
            wkv: (Tensor::randn(&[l, 2 * kv_out, h]) * scale).cast(exp_dt),
            wo_a: (Tensor::randn(&[l, cfg.o_lora_rank, q_out]) * (1.0 / (q_out as f64).sqrt()))
                .cast(exp_dt),
            wo_b: (Tensor::randn(&[l, h, cfg.o_lora_rank])
                * (1.0 / (cfg.o_lora_rank as f64).sqrt()))
            .cast(exp_dt),
            moe_norm_g: Tensor::ones(&[l, h]),
            shared_gate_up: (Tensor::randn(&[l, 2 * cfg.moe_intermediate_size, h]) * scale)
                .cast(exp_dt),
            shared_down: (Tensor::randn(&[l, h, cfg.moe_intermediate_size]) * moe_scale)
                .cast(exp_dt),
            router_w: (Tensor::randn(&[l, h, cfg.n_routed_experts]) * 0.02).to_bf16(),
            w_gate_up: (Tensor::randn(&[l, e_local, 2 * cfg.moe_intermediate_size, h]) * scale)
                .cast(exp_dt),
            w_down: (Tensor::randn(&[l, e_local, h, cfg.moe_intermediate_size]) * moe_scale)
                .cast(exp_dt),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        rope: &RoPE,
        hc_mix_all: &Tensor,
        hc_pre_a_all: &Tensor,
        hc_post_a_all: &Tensor,
        hc_pre_m_all: &Tensor,
        hc_post_m_all: &Tensor,
        layer_idx: &Tensor,
        streams: &Tensor,
    ) -> Tensor {
        let shape = streams.shape();
        let (b, t, h) = (shape[0], shape[1], shape[3]);
        let lin = |inp: &Tensor, w: &Tensor| -> Tensor { nn::quantized_linear(inp, w) };

        let hc_mix = hc_mix_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let pre_a = hc_pre_a_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_a = hc_post_a_all.dynamic_slice(layer_idx, 1).squeeze(0);

        let x_attn = mhc_aggregate(streams, &pre_a);
        let an_g = self.attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let h_in = rms_norm(&x_attn, &an_g, cfg.rms_norm_eps).reshape(&[b * t, h]);

        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let wqa = self.wq_a.dynamic_slice(layer_idx, 1).squeeze(0);
        let qn_g = self.q_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqb = self.wq_b.dynamic_slice(layer_idx, 1).squeeze(0);
        let wkv = self.wkv.dynamic_slice(layer_idx, 1).squeeze(0);
        let woa = self.wo_a.dynamic_slice(layer_idx, 1).squeeze(0);
        let wob = self.wo_b.dynamic_slice(layer_idx, 1).squeeze(0);

        let q_lat = rms_norm(&lin(&h_in, &wqa), &qn_g, cfg.rms_norm_eps);
        let q = lin(&q_lat, &wqb)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let kv = lin(&h_in, &wkv);
        let k = kv
            .slice_axis(1, 0, kv_out)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = kv
            .slice_axis(1, kv_out, 2 * kv_out)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);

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

        let pre_m = hc_pre_m_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_m = hc_post_m_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let mn_g = self.moe_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let x_moe = mhc_aggregate(&streams, &pre_m);
        let m_in = rms_norm(&x_moe, &mn_g, cfg.rms_norm_eps).reshape(&[b * t, h]);

        let sgu = self.shared_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let sd = self.shared_down.dynamic_slice(layer_idx, 1).squeeze(0);
        let s_both = lin(&m_in, &sgu).clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
        let s_inter = cfg.moe_intermediate_size;
        let s_gate = s_both.slice_axis(1, 0, s_inter);
        let s_up = s_both.slice_axis(1, s_inter, 2 * s_inter);
        let shared_out = lin(&(s_gate.silu() * s_up), &sd).reshape(&[b, t, h]);

        let rw = self.router_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let r_scores = (m_in.matmul(&rw).to_f32().clamp(-30.0, 30.0).softplus() + 1e-6).sqrt();
        let (top_vals, top_idx) = r_scores.top_k(cfg.num_experts_per_tok);
        let top_sum = top_vals.sum_axis(1).unsqueeze(1) + 1e-12;
        let r_weights = (&top_vals / &top_sum) * cfg.routed_scaling_factor;

        let wgu_l = self.w_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd_l = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);

        let moe_cfg = MoeDispatchConfig::default().swiglu_clamp(cfg.swiglu_limit);
        let routed_out = moe_swiglu_dispatch_all_to_all_fused_tn(
            &m_in,
            &top_idx,
            &r_weights,
            &wgu_l,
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

    #[allow(clippy::too_many_arguments)]
    fn run_layer_cached(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        rope: &RoPE,
        hc_mix_all: &Tensor,
        hc_pre_a_all: &Tensor,
        hc_post_a_all: &Tensor,
        hc_pre_m_all: &Tensor,
        hc_post_m_all: &Tensor,
        layer_idx: &Tensor,
        streams: &Tensor,
        pos: &Tensor,
        cache: nn::RolloutKvCache,
        use_sage: bool,
    ) -> (Tensor, nn::RolloutKvCache) {
        let shape = streams.shape();
        let (b, t, h) = (shape[0], shape[1], shape[3]);
        let lin = |inp: &Tensor, w: &Tensor| -> Tensor { nn::quantized_linear(inp, w) };

        let hc_mix = hc_mix_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let pre_a = hc_pre_a_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_a = hc_post_a_all.dynamic_slice(layer_idx, 1).squeeze(0);

        let x_attn = mhc_aggregate(streams, &pre_a);
        let an_g = self.attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let h_in = rms_norm(&x_attn, &an_g, cfg.rms_norm_eps).reshape(&[b * t, h]);

        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let wqa = self.wq_a.dynamic_slice(layer_idx, 1).squeeze(0);
        let qn_g = self.q_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqb = self.wq_b.dynamic_slice(layer_idx, 1).squeeze(0);
        let wkv = self.wkv.dynamic_slice(layer_idx, 1).squeeze(0);
        let woa = self.wo_a.dynamic_slice(layer_idx, 1).squeeze(0);
        let wob = self.wo_b.dynamic_slice(layer_idx, 1).squeeze(0);

        let q_lat = rms_norm(&lin(&h_in, &wqa), &qn_g, cfg.rms_norm_eps);
        let q = lin(&q_lat, &wqb)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let kv = lin(&h_in, &wkv);
        let k = kv
            .slice_axis(1, 0, kv_out)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = kv
            .slice_axis(1, kv_out, 2 * kv_out)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);

        let rdim = cfg.qk_rope_head_dim;
        let q_rot = rope.apply_dynamic(&q.slice_axis(3, 0, rdim), pos);
        let q_nope = q.slice_axis(3, rdim, cfg.head_dim);
        let q = Tensor::concat(&[&q_rot, &q_nope], 3);
        let k_rot = rope.apply_dynamic(&k.slice_axis(3, 0, rdim), pos);
        let k_nope = k.slice_axis(3, rdim, cfg.head_dim);
        let k = Tensor::concat(&[&k_rot, &k_nope], 3);

        let (next_cache, k_full, v_full) = cache.update_layer(layer_idx, &k, &v, pos);
        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let attn_raw = if t > 1 {
            nn::flash_attention(&q, &k, &v, true, Some(scale))
        } else {
            nn::kv_cache_attention_with_options(
                &q,
                &k_full,
                &v_full,
                pos,
                next_cache.sliding_window,
                use_sage,
                Some(scale),
            )
        };
        let attn_ctx = attn_raw
            .permute(&[0, 2, 1, 3])
            .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim]);
        let o_lat = lin(&attn_ctx, &woa);
        let attn_out = lin(&o_lat, &wob).reshape(&[b, t, h]);
        let streams = mhc_update(streams, &attn_out, &hc_mix, &post_a);

        let pre_m = hc_pre_m_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_m = hc_post_m_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let mn_g = self.moe_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let x_moe = mhc_aggregate(&streams, &pre_m);
        let m_in = rms_norm(&x_moe, &mn_g, cfg.rms_norm_eps).reshape(&[b * t, h]);

        let sgu = self.shared_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let sd = self.shared_down.dynamic_slice(layer_idx, 1).squeeze(0);
        let s_both = lin(&m_in, &sgu).clamp(-cfg.swiglu_limit, cfg.swiglu_limit);
        let s_inter = cfg.moe_intermediate_size;
        let s_gate = s_both.slice_axis(1, 0, s_inter);
        let s_up = s_both.slice_axis(1, s_inter, 2 * s_inter);
        let shared_out = lin(&(s_gate.silu() * s_up), &sd).reshape(&[b, t, h]);

        let rw = self.router_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let r_scores = (m_in.matmul(&rw).to_f32().clamp(-30.0, 30.0).softplus() + 1e-6).sqrt();
        let (top_vals, top_idx) = r_scores.top_k(cfg.num_experts_per_tok);
        let top_sum = top_vals.sum_axis(1).unsqueeze(1) + 1e-12;
        let r_weights = (&top_vals / &top_sum) * cfg.routed_scaling_factor;

        let wgu_l = self.w_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd_l = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);

        let moe_cfg = MoeDispatchConfig::default().swiglu_clamp(cfg.swiglu_limit);
        let routed_out = moe_swiglu_dispatch_all_to_all_fused_tn(
            &m_in,
            &top_idx,
            &r_weights,
            &wgu_l,
            &wd_l,
            cfg.n_routed_experts,
            ep_size,
            (ep_size > 1).then_some("ep"),
            moe_cfg,
        )
        .reshape(&[b, t, h]);
        let moe_total = &shared_out + &routed_out;
        (
            mhc_update(&streams, &moe_total, &hc_mix, &post_m),
            next_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_cached(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        rope: &RoPE,
        hc_mix_all: &Tensor,
        hc_pre_a_all: &Tensor,
        hc_post_a_all: &Tensor,
        hc_pre_m_all: &Tensor,
        hc_post_m_all: &Tensor,
        token_ids: &Tensor,
        pos: &Tensor,
        cache: nn::RolloutKvCache,
        use_sage: bool,
    ) -> (Tensor, nn::RolloutKvCache) {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
        let h0 = self.embed_w.take(&token_ids.to_dtype(Dtype::I32));
        let streams0 = h0
            .unsqueeze(2)
            .broadcast_to(&[b, t, cfg.hc_mult, cfg.hidden_size]);
        let (streams, next_cache) = for_loop(
            cfg.num_hidden_layers,
            (streams0, cache),
            |layer_idx, (st, c)| {
                self.run_layer_cached(
                    cfg,
                    ep_size,
                    rope,
                    hc_mix_all,
                    hc_pre_a_all,
                    hc_post_a_all,
                    hc_pre_m_all,
                    hc_post_m_all,
                    &layer_idx,
                    &st,
                    pos,
                    c,
                    use_sage,
                )
            },
        );
        let last_h = rms_norm(
            &streams
                .slice_axis(1, t - 1, t)
                .squeeze(1)
                .to_f32()
                .mean_axis(1)
                .to_bf16(),
            &self.final_norm_g,
            cfg.rms_norm_eps,
        );
        let logits = last_h.matmul(&self.lm_head_w);
        (logits, next_cache)
    }

    fn forward_hidden(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        token_ids: &Tensor,
    ) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);

        let h0 = self.embed_w.take(token_ids);

        let streams0 = h0
            .unsqueeze(2)
            .broadcast_to(&[b, t, cfg.hc_mult, cfg.hidden_size]);
        let rope = RoPE::new(cfg.qk_rope_head_dim, t.max(64));

        let hc_mix_all = sinkhorn_doubly_stochastic_batched(
            &self.hc_res_logits,
            cfg.hc_sinkhorn_iters,
            cfg.hc_eps,
        );
        let hc_pre_a_all = self.hc_pre_attn.to_f32().sigmoid().to_bf16();
        let hc_post_a_all = (self.hc_post_attn.to_f32().sigmoid() * 2.0).to_bf16();
        let hc_pre_m_all = self.hc_pre_moe.to_f32().sigmoid().to_bf16();
        let hc_post_m_all = (self.hc_post_moe.to_f32().sigmoid() * 2.0).to_bf16();

        let ckpt_layers = std::env::var("JACOBI_CKPT_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(cfg.num_hidden_layers)
            .min(cfg.num_hidden_layers);
        let streams = for_loop_selective(
            cfg.num_hidden_layers,
            ckpt_layers,
            streams0,
            |layer_idx, st| {
                self.run_layer(
                    cfg,
                    ep_size,
                    &rope,
                    &hc_mix_all,
                    &hc_pre_a_all,
                    &hc_post_a_all,
                    &hc_pre_m_all,
                    &hc_post_m_all,
                    &layer_idx,
                    &st,
                )
            },
        );

        let h_final = streams.to_f32().mean_axis(2).to_bf16();
        rms_norm(&h_final, &self.final_norm_g, cfg.rms_norm_eps)
    }

    fn forward_loss(
        &self,
        cfg: &DeepSeekV4FlashConfig,
        ep_size: usize,
        token_ids: &Tensor,
    ) -> Tensor {
        let h_norm = self.forward_hidden(cfg, ep_size, token_ids);
        let t = token_ids.shape()[1];
        let (h_pred, targets) = if t > 1 {
            (
                h_norm.slice_axis(1, 0, t - 1),
                token_ids.slice_axis(1, 1, t),
            )
        } else {
            (h_norm, token_ids.clone())
        };
        let lm_chunk: usize = std::env::var("JACOBI_LM_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(2048);
        chunked_cross_entropy(&h_pred, &self.lm_head_w, &targets, lm_chunk)
    }
}

fn sync_deepseek_grads(mut g: DeepSeekV4Shard, ep_size: usize, dp_size: usize) -> DeepSeekV4Shard {
    if ep_size > 1 {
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
        g.wkv = psum_axis(&g.wkv, "ep");
        g.wo_a = psum_axis(&g.wo_a, "ep");
        g.wo_b = psum_axis(&g.wo_b, "ep");
        g.moe_norm_g = psum_axis(&g.moe_norm_g, "ep");
        g.shared_gate_up = psum_axis(&g.shared_gate_up, "ep");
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
    let do_rollout = args.iter().any(|a| a == "--rollout");
    let skip_fwd = args.iter().any(|a| a == "--skip-fwd");
    let use_sage = !args.iter().any(|a| a == "--no-sage");
    let prompt_len: usize = args
        .windows(2)
        .find(|w| w[0] == "--prompt-len")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 8 } else { 4096 });
    let rollout_len: usize = args
        .windows(2)
        .find(|w| w[0] == "--rollout-len")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 8 } else { 1024 });
    let sliding_window: usize = args
        .windows(2)
        .find(|w| w[0] == "--window")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small {
            16
        } else {
            nn::DEFAULT_SLIDING_WINDOW
        });
    let rollout_group: usize = args
        .windows(2)
        .find(|w| w[0] == "--group")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small {
            1
        } else {
            nn::DEFAULT_ROLLOUT_GROUP_SIZE
        });
    let ep_only = args.iter().any(|a| a == "--ep-only");
    let fp8_mode = match args
        .windows(2)
        .find(|w| w[0] == "--fp8-mode")
        .map(|w| w[1].as_str())
    {
        Some("master-f32") => Fp8UpdateMode::MasterF32,
        Some("master-bf16") => Fp8UpdateMode::MasterBf16,
        _ => Fp8UpdateMode::StochasticRounding,
    };
    let eff_rank: usize = args
        .windows(2)
        .find(|w| w[0] == "--rank")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(32);
    let update_gap: usize = args
        .windows(2)
        .find(|w| w[0] == "--update-gap")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(50);
    let power_iters: usize = args
        .windows(2)
        .find(|w| w[0] == "--power-iters")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(1);
    let eff_scale: f64 = args
        .windows(2)
        .find(|w| w[0] == "--scale")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(1.0);
    let warmup: usize = args
        .windows(2)
        .find(|w| w[0] == "--warmup")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(0);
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
    let max_tokens: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--max-tokens")
        .and_then(|w| w[1].parse().ok());
    let runs_arg: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse().ok());
    let lr: f64 = args
        .windows(2)
        .find(|w| w[0] == "--lr")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 3e-4 } else { 1e-4 });
    let tokens_file: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--tokens-file")
        .map(|w| w[1].clone());
    let dataset_repo: Option<String> = if args.iter().any(|a| a == "--synthetic") || small {
        None
    } else {
        Some(
            args.windows(2)
                .find(|w| w[0] == "--dataset")
                .map(|w| w[1].clone())
                .unwrap_or_else(|| "PleIAs/SYNTH".to_string()),
        )
    };
    let tokenizer_repo: String = args
        .windows(2)
        .find(|w| w[0] == "--tokenizer")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "gpt2".to_string());

    let mut cfg = if small {
        DeepSeekV4FlashConfig::small(args.iter().any(|a| a == "--fp8"))
    } else {
        DeepSeekV4FlashConfig::v4_flash_284b(use_fp8)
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
    let runs: usize = runs_arg.unwrap_or_else(|| {
        max_tokens
            .map(|mt| (mt / (global_batch * seq_len).max(1)).max(1))
            .unwrap_or(5)
    });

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
            if cfg.use_fp8_experts {
                "FP8 experts + BF16 dense"
            } else {
                "BF16"
            },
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
                shard.forward_loss(&cfg_fwd, ep_size, &ids)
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
                        let l = s.forward_loss(&cfg_tr, ep_size, &ids);
                        if ep_size > 1 {
                            l * (1.0 / ep_size as f64)
                        } else {
                            l
                        }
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
                    let u = p.to_f32() - gv.to_f32() * lr;
                    stochastic_round(&u, p.dtype())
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
            move |(mut shard, mut opt, ids): (DeepSeekV4Shard, AdamW<DeepSeekV4Shard>, Tensor)| {
                let (mut loss, g) = value_and_grad(
                    |s: DeepSeekV4Shard| {
                        let l = s.forward_loss(&cfg_tr, ep_size, &ids);
                        if ep_size > 1 {
                            l * (1.0 / ep_size as f64)
                        } else {
                            l
                        }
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
        let opt_spec = AdamW::spec_for_with_fp8_mode(&spec_shard, fp8_mode).betas(0.9, 0.95);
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
                let loss_fn = |s: DeepSeekV4Shard| s.forward_loss(&cfg_tr, ep_size, &ids);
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
        let opt_spec = EfficientAdamW::spec_for_with_fp8_mode(&spec_shard, lr, eff_rank, fp8_mode)
            .update_proj_gap(update_gap)
            .power_iters(power_iters)
            .scale(eff_scale)
            .betas(0.9, 0.95);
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

    let tokens_per_dev = batch * seq_len;
    let tokens_per_step = global_batch * seq_len;
    let needed_tokens = tokens_per_step * (runs + 1);
    #[cfg(feature = "hf")]
    let token_stream: Vec<i32> = if let Some(ref path) = tokens_file {
        let v = jacobi::hub::load_token_bin(path, 0, needed_tokens, cfg.vocab_size)?;
        if v.len() < needed_tokens {
            return Err(jacobi::Error::msg(format!(
                "token file '{}' provided only {} tokens, but {} are needed to avoid repeating data across {} steps",
                path,
                v.len(),
                needed_tokens,
                runs + 1
            )));
        }
        if proc_id == 0 {
            println!("  loaded {} real tokens from {}", v.len(), path);
        }
        v
    } else if let Some(ref repo) = dataset_repo {
        let ds = jacobi::hub::load_dataset(repo, "default", "train");
        let tok = jacobi::hub::load_tokenizer(&tokenizer_repo).map_err(|e| {
            jacobi::Error::msg(format!(
                "failed to load tokenizer '{}' for dataset '{}': {} (pass --synthetic to run without a real dataset)",
                tokenizer_repo, repo, e
            ))
        })?;
        let v = ds
            .collect_tokens(
                &["query", "synthetic_reasoning", "synthetic_answer"],
                Some(&tok),
                0,
                needed_tokens,
                cfg.vocab_size,
            )
            .map_err(|e| {
                jacobi::Error::msg(format!(
                    "failed to stream {} tokens from Hugging Face dataset '{}': {} (pass --synthetic to run without a real dataset, or --tokens <file>)",
                    needed_tokens, repo, e
                ))
            })?;
        if v.len() < needed_tokens {
            return Err(jacobi::Error::msg(format!(
                "dataset '{}' returned only {} tokens, fewer than the {} tokens required for {} unique steps",
                repo,
                v.len(),
                needed_tokens,
                runs + 1
            )));
        }
        if proc_id == 0 {
            println!(
                "  streamed {} real tokens from Hugging Face dataset {}",
                v.len(),
                repo
            );
        }
        v
    } else {
        (0..tokens_per_step)
            .map(|i| ((i * 97 + 13) % cfg.vocab_size) as i32)
            .collect()
    };
    #[cfg(not(feature = "hf"))]
    let token_stream: Vec<i32> = {
        let _ = (&tokenizer_repo, needed_tokens);
        if tokens_file.is_some() || dataset_repo.is_some() {
            return Err(jacobi::Error::msg(
                "real dataset/token loading requires the `hf` crate feature (rebuild with `--features hf` or pass `--synthetic`)",
            ));
        }
        (0..tokens_per_step)
            .map(|i| ((i * 97 + 13) % cfg.vocab_size) as i32)
            .collect()
    };

    let build_step_ids = |step: usize| -> Result<Vec<Tensor>> {
        let mut v = Vec::with_capacity(local_shards);
        let base = step * tokens_per_step;
        for d in 0..local_shards {
            let global_rank = proc_id * local_shards + d;
            let start = (base + global_rank * tokens_per_dev) % token_stream.len();
            let mut host = Vec::with_capacity(tokens_per_dev);
            for i in 0..tokens_per_dev {
                host.push(token_stream[(start + i) % token_stream.len()]);
            }
            v.push(Tensor::from_i32(&host, &[batch, seq_len]).to_device(d)?);
        }
        Ok(v)
    };
    let rep_ids = build_step_ids(0)?;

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
        let warm_tr =
            train_fn.call_sharded(tr_shards.into_iter().zip(rep_ids.iter().cloned()).collect())?;
        let loss0 = warm_tr[0].1.item_f32()?;
        assert!(loss0.is_finite(), "non-finite train loss: {loss0}");
        tr_shards = warm_tr.into_iter().map(|(s, _)| s).collect();

        let mut tr_times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for _ in 0..runs {
            let inp: Vec<(DeepSeekV4Shard, Tensor)> =
                tr_shards.into_iter().zip(rep_ids.iter().cloned()).collect();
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
            move |shard: DeepSeekV4Shard| {
                AdamW::with_fp8_mode(&shard, lr, fp8_mode).betas(0.9, 0.95)
            },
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
        for step in 0..runs {
            if warmup > 0 {
                let cur_lr = jacobi::optim::warmup_cosine(lr, step + 1, warmup, runs + 1);
                for (d, o) in cur_opts.iter_mut().enumerate() {
                    o.set_lr_tensor(Tensor::scalar(cur_lr).to_device(d)?);
                }
            }
            let step_ids = build_step_ids(step + 1)?;
            let inp: Vec<(DeepSeekV4Shard, AdamW<DeepSeekV4Shard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(step_ids)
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
            "  full AdamW train median ({} runs): {:.4}s ({:.1} tok/s, {:.2} ms/layer, loss={:.6} -> {:.6})",
            runs,
            aw_med,
            (global_batch * seq_len) as f64 / aw_med,
            (aw_med * 1000.0) / cfg.num_hidden_layers as f64,
            loss0,
            last_loss
        );
    }

    if let Some(eff_fn) = eff_train_fn {
        let mut cur_shards = shards.take().unwrap();
        let opt_init = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |shard: DeepSeekV4Shard| {
                EfficientAdamW::with_fp8_mode(&shard, lr, eff_rank, fp8_mode)
                    .update_proj_gap(update_gap)
                    .power_iters(power_iters)
                    .scale(eff_scale)
                    .betas(0.9, 0.95)
            },
        );
        let mut cur_opts = opt_init.call_sharded(cur_shards.clone())?;
        let eff_gb = cur_opts[0].state_bytes() as f64 / 1e9;
        let full_gb =
            EfficientAdamW::dense_adamw_bytes_for_mode(&cur_shards[0], fp8_mode) as f64 / 1e9;
        let saved_pct = (1.0 - eff_gb / full_gb.max(1e-9)) * 100.0;
        println!(
            "  EfficientAdamW (rank={}, gap={}, {:?}) state: {:.2} GB/GPU vs {:.2} GB/GPU full AdamW ({:.1}% saved)",
            eff_rank, update_gap, fp8_mode, eff_gb, full_gb, saved_pct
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
        assert!(
            loss0.is_finite(),
            "non-finite efficient train loss: {loss0}"
        );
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
        for step in 0..runs {
            if warmup > 0 {
                let cur_lr = jacobi::optim::warmup_cosine(lr, step + 1, warmup, runs + 1);
                for (d, o) in cur_opts.iter_mut().enumerate() {
                    o.lr = Tensor::scalar(cur_lr).to_device(d)?;
                }
            }
            let step_ids = build_step_ids(step + 1)?;
            let inp: Vec<(DeepSeekV4Shard, EfficientAdamW<DeepSeekV4Shard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(step_ids)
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
            "  efficient train (rank={}, gap={}) median ({} runs): {:.4}s ({:.1} tok/s, {:.2} ms/layer, loss={:.6} -> {:.6})",
            eff_rank,
            update_gap,
            runs,
            eff_med,
            (global_batch * seq_len) as f64 / eff_med,
            (eff_med * 1000.0) / cfg.num_hidden_layers as f64,
            loss0,
            last_loss
        );
    }

    if do_rollout {
        let sref = shards.as_ref().unwrap();
        let kv_dt = if args.iter().any(|a| a == "--bf16-kv") {
            Dtype::BF16
        } else {
            nn::default_kv_cache_dtype()
        };
        let cfg_r = cfg.clone();
        let rollout_fn = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(shard, prompt_ids): (DeepSeekV4Shard, Tensor)| {
                let rope_r = RoPE::new(
                    cfg_r.qk_rope_head_dim,
                    (prompt_len + rollout_len + 16).max(64),
                );
                let hc_mix_all = sinkhorn_doubly_stochastic_batched(
                    &shard.hc_res_logits,
                    cfg_r.hc_sinkhorn_iters,
                    cfg_r.hc_eps,
                );
                let hc_pre_a_all = shard.hc_pre_attn.to_f32().sigmoid().to_bf16();
                let hc_post_a_all = (shard.hc_post_attn.to_f32().sigmoid() * 2.0).to_bf16();
                let hc_pre_m_all = shard.hc_pre_moe.to_f32().sigmoid().to_bf16();
                let hc_post_m_all = (shard.hc_post_moe.to_f32().sigmoid() * 2.0).to_bf16();

                let init_cache = nn::RolloutKvCache::new_sliding_window(
                    cfg_r.num_hidden_layers,
                    batch,
                    cfg_r.num_key_value_heads,
                    sliding_window,
                    cfg_r.head_dim,
                    kv_dt,
                );
                let zero = Tensor::scalar_i32(0);
                let (prefill_logits, prefill_cache) = shard.forward_step_cached(
                    &cfg_r,
                    ep_size,
                    &rope_r,
                    &hc_mix_all,
                    &hc_pre_a_all,
                    &hc_post_a_all,
                    &hc_pre_m_all,
                    &hc_post_m_all,
                    &prompt_ids,
                    &zero,
                    init_cache,
                    use_sage,
                );
                let rollout_batch = batch * rollout_group;
                let group_cache = prefill_cache.repeat_for_group(rollout_group);
                let first_tok = prefill_logits
                    .argmax_axis(1)
                    .unsqueeze(1)
                    .broadcast_to(&[batch, rollout_group])
                    .reshape(&[rollout_batch, 1]);
                let start_pos = Tensor::scalar_i32(prompt_len as i32);
                let (gen_toks, _gen_lps, _final_cache) = nn::batched_rollout_loop(
                    rollout_len,
                    first_tok,
                    group_cache,
                    start_pos,
                    |tok, pos, c| {
                        let (step_logits, next_c) = shard.forward_step_cached(
                            &cfg_r,
                            ep_size,
                            &rope_r,
                            &hc_mix_all,
                            &hc_pre_a_all,
                            &hc_post_a_all,
                            &hc_pre_m_all,
                            &hc_post_m_all,
                            tok,
                            pos,
                            c,
                            use_sage,
                        );
                        let next_tok = step_logits.argmax_axis(1);
                        let lp = Tensor::zeros(&[rollout_batch, 1]);
                        (next_tok.unsqueeze(1), lp, next_c)
                    },
                );
                gen_toks
            },
        );
        let mut prompt_shards = Vec::with_capacity(local_shards);
        for d in 0..local_shards {
            let start = ((proc_id * local_shards + d) * batch * prompt_len) % token_stream.len();
            let host: Vec<i32> = (0..(batch * prompt_len))
                .map(|i| token_stream[(start + i) % token_stream.len()])
                .collect();
            prompt_shards.push(Tensor::from_i32(&host, &[batch, prompt_len]).to_device(d)?);
        }
        let global_rollout_batch = global_batch * rollout_group;
        let t_warm = Instant::now();
        let warm_in: Vec<(DeepSeekV4Shard, Tensor)> = sref
            .iter()
            .cloned()
            .zip(prompt_shards.iter().cloned())
            .collect();
        let warm_out = rollout_fn.call_sharded(warm_in)?;
        let _ = warm_out[0].to_f32().mean().item()?;
        if proc_id == 0 {
            println!(
                "  rollout warmup (prompt={}, decode={}, global={}x{}={}, Sage={}, window={}, kv={:?}): {:.4}s",
                prompt_len,
                rollout_len,
                global_batch,
                rollout_group,
                global_rollout_batch,
                use_sage,
                sliding_window,
                kv_dt,
                t_warm.elapsed().as_secs_f64()
            );
        }
        let mut r_times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let inp: Vec<(DeepSeekV4Shard, Tensor)> = sref
                .iter()
                .cloned()
                .zip(prompt_shards.iter().cloned())
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let out = rollout_fn.call_sharded(inp)?;
            let _ = out[0].to_f32().mean().item()?;
            r_times.push(t0.elapsed().as_secs_f64());
        }
        r_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = r_times[r_times.len() / 2];
        if proc_id == 0 {
            println!(
                "  rollout median ({} runs): {:.4}s ({:.1} tok/s across {} global sequences x {} tokens, prompt={}, Sage={}, window={})",
                runs,
                med,
                (global_rollout_batch * rollout_len) as f64 / med,
                global_rollout_batch,
                rollout_len,
                prompt_len,
                use_sage,
                sliding_window
            );
        }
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
