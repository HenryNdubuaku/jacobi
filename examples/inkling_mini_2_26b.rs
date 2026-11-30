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
}

impl InklingConfig {
    fn mini_2_26b(use_fp8: bool) -> Self {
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
        }
    }

    fn small(use_fp8: bool) -> Self {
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

#[module]
#[derive(Clone)]
struct InklingShard {
    embed_w: Tensor,
    lm_head_w: Tensor,
    final_norm_g: Tensor,

    attn_norm_g: Tensor,
    wqkv: Tensor,
    wo: Tensor,
    sconv_w: Tensor,
    mlp_norm_g: Tensor,
    router_w: Tensor,
    router_b: Tensor,

    w_gate_up: Tensor,
    w_down: Tensor,

    loop_gate_down: Tensor,
    loop_gate_up: Tensor,
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Tensor {
    nn::rms_norm(x, gamma, eps)
}

fn rms_norm_no_gamma(x: &Tensor, eps: f64) -> Tensor {
    let xf = x.to_f32();
    let var = (&xf * &xf)
        .mean_axis(xf.ndim() - 1)
        .unsqueeze(xf.ndim() - 1);
    (&xf * (var + eps).rsqrt()).cast(x.dtype())
}

fn l2_clip(x: &Tensor, max_norm: f64) -> Tensor {
    let xf = x.to_f32();
    let last = xf.ndim() - 1;
    let norm = ((&xf * &xf).sum_axis(last).unsqueeze(last) + 1e-12).sqrt();
    let scale = (Tensor::scalar(max_norm) / norm).min_scalar(1.0);
    (&xf * &scale).cast(x.dtype())
}

fn causal_short_conv(x: &Tensor, w: &Tensor, k: usize) -> Tensor {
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
    fn spec_local(cfg: &InklingConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let e_local = cfg.n_routed_experts / ep_size;
        let w_dt = if cfg.use_fp8 {
            Dtype::F8E4M3FN
        } else {
            Dtype::BF16
        };
        Self {
            embed_w: Tensor::spec(&[cfg.vocab_size, h], Dtype::BF16),
            lm_head_w: Tensor::spec(&[h, cfg.vocab_size], Dtype::BF16),
            final_norm_g: Tensor::spec(&[h], Dtype::F32),
            attn_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            wqkv: Tensor::spec(&[l, qd + 2 * kvd, h], w_dt),
            wo: Tensor::spec(&[l, h, qd], w_dt),
            sconv_w: Tensor::spec(&[l, cfg.sconv_kernel_size, h], Dtype::BF16),
            mlp_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            router_w: Tensor::spec(&[l, h, cfg.n_routed_experts], Dtype::F32),
            router_b: Tensor::spec(&[l, cfg.n_routed_experts], Dtype::F32),
            w_gate_up: Tensor::spec(&[l, e_local, 2 * cfg.intermediate_size, h], w_dt),
            w_down: Tensor::spec(&[l, e_local, h, cfg.intermediate_size], w_dt),
            loop_gate_down: Tensor::spec(&[cfg.num_passes, h, cfg.gate_rank], Dtype::BF16),
            loop_gate_up: Tensor::spec(&[cfg.num_passes, cfg.gate_rank, h], Dtype::BF16),
        }
    }

    fn init_local(cfg: &InklingConfig, ep_size: usize) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let e_local = cfg.n_routed_experts / ep_size;
        let scale = 1.0 / (h as f64).sqrt();
        let moe_scale = 1.0 / (cfg.intermediate_size as f64).sqrt();
        let w_dt = if cfg.use_fp8 {
            Dtype::F8E4M3FN
        } else {
            Dtype::BF16
        };

        Self {
            embed_w: (Tensor::randn(&[cfg.vocab_size, h]) * 0.02).to_bf16(),
            lm_head_w: (Tensor::randn(&[h, cfg.vocab_size]) * 0.02).to_bf16(),
            final_norm_g: Tensor::ones(&[h]),
            attn_norm_g: Tensor::ones(&[l, h]),
            wqkv: (Tensor::randn(&[l, qd + 2 * kvd, h]) * scale).cast(w_dt),
            wo: (Tensor::randn(&[l, h, qd]) * scale).cast(w_dt),
            sconv_w: (Tensor::ones(&[l, cfg.sconv_kernel_size, h])
                * (1.0 / cfg.sconv_kernel_size as f64))
                .to_bf16(),
            mlp_norm_g: Tensor::ones(&[l, h]),
            router_w: Tensor::randn(&[l, h, cfg.n_routed_experts]) * 0.02,
            router_b: Tensor::zeros(&[l, cfg.n_routed_experts]),
            w_gate_up: (Tensor::randn(&[l, e_local, 2 * cfg.intermediate_size, h]) * scale)
                .cast(w_dt),
            w_down: (Tensor::randn(&[l, e_local, h, cfg.intermediate_size]) * moe_scale).cast(w_dt),
            loop_gate_down: (Tensor::randn(&[cfg.num_passes, h, cfg.gate_rank]) * 0.02).to_bf16(),
            loop_gate_up: (Tensor::randn(&[cfg.num_passes, cfg.gate_rank, h]) * 0.02).to_bf16(),
        }
    }

    fn run_layer(
        &self,
        cfg: &InklingConfig,
        ep_size: usize,
        rope: &RoPE,
        layer_idx: &Tensor,
        x: &Tensor,
    ) -> Tensor {
        let shape = x.shape();
        let (b, t, h) = (shape[0], shape[1], shape[2]);

        let an_g = self.attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqkv = self.wqkv.dynamic_slice(layer_idx, 1).squeeze(0);
        let wo = self.wo.dynamic_slice(layer_idx, 1).squeeze(0);
        let sc = self.sconv_w.dynamic_slice(layer_idx, 1).squeeze(0);

        let h_norm = rms_norm(x, &an_g, cfg.rms_norm_eps);
        let h_conv = causal_short_conv(&h_norm, &sc, cfg.sconv_kernel_size);
        let h_flat = h_conv.reshape(&[b * t, h]);
        let lin = |inp: &Tensor, w: &Tensor| -> Tensor { nn::quantized_linear(inp, w) };
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let qkv = lin(&h_flat, &wqkv);
        let q = qkv
            .slice_axis(1, 0, qd)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = qkv
            .slice_axis(1, qd, qd + kvd)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = qkv
            .slice_axis(1, qd + kvd, qd + 2 * kvd)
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

        let mn_g = self.mlp_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let rw = self.router_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let rb = self.router_b.dynamic_slice(layer_idx, 1).squeeze(0);
        let wgu = self.w_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);

        let m_in = rms_norm(&x, &mn_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let r_logits = m_in.matmul(&rw.to_bf16()).to_f32() + &rb;
        let (top_vals, top_idx) = r_logits.top_k(cfg.num_experts_per_tok);
        let r_weights = top_vals.softmax() * cfg.route_scale;

        let moe_cfg =
            MoeDispatchConfig::default().softcap(cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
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
        &x + &moe_out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_cached(
        &self,
        cfg: &InklingConfig,
        ep_size: usize,
        rope: &RoPE,
        layer_idx: &Tensor,
        cache_idx: &Tensor,
        x: &Tensor,
        pos: &Tensor,
        cache: nn::RolloutKvCache,
        use_sage: bool,
    ) -> (Tensor, nn::RolloutKvCache) {
        let shape = x.shape();
        let (b, t, h) = (shape[0], shape[1], shape[2]);

        let an_g = self.attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqkv = self.wqkv.dynamic_slice(layer_idx, 1).squeeze(0);
        let wo = self.wo.dynamic_slice(layer_idx, 1).squeeze(0);
        let sc = self.sconv_w.dynamic_slice(layer_idx, 1).squeeze(0);

        let h_norm = rms_norm(x, &an_g, cfg.rms_norm_eps);
        let h_conv = if t == 1 {
            &h_norm
                * sc.slice_axis(0, cfg.sconv_kernel_size - 1, cfg.sconv_kernel_size)
                    .unsqueeze(0)
        } else {
            causal_short_conv(&h_norm, &sc, cfg.sconv_kernel_size)
        };
        let h_flat = h_conv.reshape(&[b * t, h]);
        let lin = |inp: &Tensor, w: &Tensor| -> Tensor { nn::quantized_linear(inp, w) };
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let qkv = lin(&h_flat, &wqkv);
        let q = qkv
            .slice_axis(1, 0, qd)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = qkv
            .slice_axis(1, qd, qd + kvd)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = qkv
            .slice_axis(1, qd + kvd, qd + 2 * kvd)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);

        let q = rope.apply_dynamic(&l2_clip(&q, cfg.qk_l2_clip), pos);
        let k = rope.apply_dynamic(&l2_clip(&k, cfg.qk_l2_clip), pos);
        let v = rms_norm_no_gamma(&v, cfg.rms_norm_eps);

        let (next_cache, k_full, v_full) = cache.update_layer(cache_idx, &k, &v, pos);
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
        let attn = lin(&attn_ctx, &wo).reshape(&[b, t, h]);
        let x = x + &attn;

        let mn_g = self.mlp_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let rw = self.router_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let rb = self.router_b.dynamic_slice(layer_idx, 1).squeeze(0);
        let wgu = self.w_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);

        let m_in = rms_norm(&x, &mn_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let r_logits = m_in.matmul(&rw.to_bf16()).to_f32() + &rb;
        let (top_vals, top_idx) = r_logits.top_k(cfg.num_experts_per_tok);
        let r_weights = top_vals.softmax() * cfg.route_scale;

        let moe_cfg =
            MoeDispatchConfig::default().softcap(cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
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
        (&x + &moe_out, next_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step_cached(
        &self,
        cfg: &InklingConfig,
        ep_size: usize,
        rope: &RoPE,
        layer_table: &Tensor,
        pass_table: &Tensor,
        gate_table: &Tensor,
        token_ids: &Tensor,
        pos: &Tensor,
        cache: nn::RolloutKvCache,
        use_sage: bool,
    ) -> (Tensor, nn::RolloutKvCache) {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
        let h0 = self.embed_w.take(&token_ids.to_dtype(Dtype::I32));
        let total_visits = cfg.logical_layers();
        let (h_final, next_cache) = for_loop(total_visits, (h0, cache), |step_idx, (st, c)| {
            let s_idx = step_idx.to_i32().reshape(&[1]);
            let l_idx = layer_table.take(&s_idx).squeeze(0).to_f32();
            let p_idx = pass_table.take(&s_idx).squeeze(0).to_f32();
            let g_flag = gate_table.take(&s_idx).squeeze(0);
            let gd = self.loop_gate_down.dynamic_slice(&p_idx, 1).squeeze(0);
            let gu = self.loop_gate_up.dynamic_slice(&p_idx, 1).squeeze(0);
            let flat = st.reshape(&[b * t, cfg.hidden_size]);
            let gate =
                flat.matmul(&gd)
                    .silu()
                    .matmul(&gu)
                    .sigmoid()
                    .reshape(&[b, t, cfg.hidden_size]);
            let gated = &st * &(gate + 0.5);
            let layer_in = &st + &(&(&gated - &st) * &g_flag);
            self.run_layer_cached(
                cfg, ep_size, rope, &l_idx, &step_idx, &layer_in, pos, c, use_sage,
            )
        });
        let last_h = rms_norm(
            &h_final.slice_axis(1, t - 1, t).squeeze(1),
            &self.final_norm_g,
            cfg.rms_norm_eps,
        );
        let logits = last_h.matmul(&self.lm_head_w);
        (logits, next_cache)
    }

    fn forward_hidden(&self, cfg: &InklingConfig, ep_size: usize, token_ids: &Tensor) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);

        let mut h = self.embed_w.take(token_ids);

        let rope = RoPE::new(cfg.head_dim, t.max(64));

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

        let ckpt_visits = std::env::var("JACOBI_CKPT_LAYERS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(total_visits);
        h = for_loop_selective(total_visits, ckpt_visits, h, |step_idx, st| {
            let s_idx = step_idx.to_i32().reshape(&[1]);
            let l_idx = layer_table.take(&s_idx).squeeze(0).to_f32();
            let p_idx = pass_table.take(&s_idx).squeeze(0).to_f32();
            let g_flag = gate_table.take(&s_idx).squeeze(0);
            let gd = self.loop_gate_down.dynamic_slice(&p_idx, 1).squeeze(0);
            let gu = self.loop_gate_up.dynamic_slice(&p_idx, 1).squeeze(0);
            let flat = st.reshape(&[b * t, cfg.hidden_size]);
            let gate =
                flat.matmul(&gd)
                    .silu()
                    .matmul(&gu)
                    .sigmoid()
                    .reshape(&[b, t, cfg.hidden_size]);
            let gated = &st * &(gate + 0.5);
            let layer_in = &st + &(&(&gated - &st) * &g_flag);
            self.run_layer(cfg, ep_size, &rope, &l_idx, &layer_in)
        });

        rms_norm(&h, &self.final_norm_g, cfg.rms_norm_eps)
    }

    fn forward_loss(&self, cfg: &InklingConfig, ep_size: usize, token_ids: &Tensor) -> Tensor {
        let h_out = self.forward_hidden(cfg, ep_size, token_ids);
        let t = token_ids.shape()[1];
        let (h_pred, targets) = if t > 1 {
            (h_out.slice_axis(1, 0, t - 1), token_ids.slice_axis(1, 1, t))
        } else {
            (h_out, token_ids.clone())
        };
        let cap = (cfg.final_logit_softcapping > 0.0).then_some(cfg.final_logit_softcapping);
        let lm_chunk: usize = std::env::var("JACOBI_LM_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(2048);
        chunked_cross_entropy_with_softcap(&h_pred, &self.lm_head_w, &targets, lm_chunk, cap)
    }
}

fn sync_replicated_inkling_grads(mut g: InklingShard, ep_size: usize) -> InklingShard {
    if ep_size <= 1 {
        return g;
    }
    g.embed_w = psum_axis(&g.embed_w, "ep");
    g.lm_head_w = psum_axis(&g.lm_head_w, "ep");
    g.final_norm_g = psum_axis(&g.final_norm_g, "ep");
    g.attn_norm_g = psum_axis(&g.attn_norm_g, "ep");
    g.wqkv = psum_axis(&g.wqkv, "ep");
    g.wo = psum_axis(&g.wo, "ep");
    g.sconv_w = psum_axis(&g.sconv_w, "ep");
    g.mlp_norm_g = psum_axis(&g.mlp_norm_g, "ep");
    g.router_w = psum_axis(&g.router_w, "ep");
    g.router_b = psum_axis(&g.router_b, "ep");
    g.loop_gate_down = psum_axis(&g.loop_gate_down, "ep");
    g.loop_gate_up = psum_axis(&g.loop_gate_up, "ep");
    g
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let small = args.iter().any(|a| a == "--small");
    let use_fp8 = args.iter().any(|a| a == "--fp8");
    let do_rollout = args.iter().any(|a| a == "--rollout");
    let do_train = (small && !do_rollout) || args.iter().any(|a| a == "--train");
    let do_adamw = args.iter().any(|a| a == "--adamw");
    let do_efficient_train = args.iter().any(|a| a == "--efficient-train");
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
    let fp8_mode = match args
        .windows(2)
        .find(|w| w[0] == "--fp8-mode")
        .map(|w| w[1].as_str())
    {
        Some("master-f32") => Fp8UpdateMode::MasterF32,
        Some("master-bf16") => Fp8UpdateMode::MasterBf16,
        Some("sr") | Some("stochastic") => Fp8UpdateMode::StochasticRounding,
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
    let lr: f64 = args
        .windows(2)
        .find(|w| w[0] == "--lr")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(3e-4);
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

    let bname = backend_name()?;
    let cfg = if small {
        InklingConfig::small(use_fp8)
    } else {
        InklingConfig::mini_2_26b(use_fp8)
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

    let global_batch = batch * ep_size;
    let runs: usize = runs_arg.unwrap_or_else(|| {
        max_tokens
            .map(|mt| (mt / (global_batch * seq_len).max(1)).max(1))
            .unwrap_or(5)
    });
    let total_params = cfg.total_physical_params();
    let bpp = if cfg.use_fp8 { 1.0 } else { 2.0 };
    let per_gpu_gb = (total_params as f64 * bpp) / (ep_size as f64 * 1e9);
    if proc_id == 0 {
        println!(
            "Inkling-2-Mini ({}, {}) on {} x {} (EP={} token-sharded AllToAll, nodes={})",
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
            "  total params: {:.2}B (~{:.2} GB {}/GPU), batch={} (global={}), seq_len={}",
            total_params as f64 / 1e9,
            per_gpu_gb,
            if cfg.use_fp8 { "FP8" } else { "BF16" },
            batch,
            global_batch,
            seq_len
        );
    }

    manual_seed(42);
    let mesh = Mesh::new(&["ep"], &[ep_size])?;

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
            move |(shard, ids): (InklingShard, Tensor)| shard.forward_loss(&cfg_fwd, ep_size, &ids),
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

    let train_step = if do_train {
        let cfg_tr = cfg.clone();
        let f = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |(shard, ids): (InklingShard, Tensor)| {
                let (mut loss, grads) = value_and_grad(
                    |p: InklingShard| {
                        let l = p.forward_loss(&cfg_tr, ep_size, &ids);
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
                let grads = sync_replicated_inkling_grads(grads, ep_size);
                let next = jacobi::module_zip_map(&shard, &grads, |p, g| {
                    let u = p.to_f32() - g.to_f32() * 1e-4;
                    stochastic_round(&u, p.dtype())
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
                let (mut loss, grads) = value_and_grad(
                    |p: InklingShard| {
                        let l = p.forward_loss(&cfg_tr, ep_size, &ids);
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
                let grads = sync_replicated_inkling_grads(grads, ep_size);
                opt.step(&mut shard, &grads);
                (shard, opt, loss)
            },
        );
        let t_aot = Instant::now();
        let opt_spec = AdamW::spec_for_with_fp8_mode(&spec_shard, fp8_mode).betas(0.9, 0.95);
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
            move |(mut shard, mut opt, ids): (
                InklingShard,
                EfficientAdamW<InklingShard>,
                Tensor,
            )| {
                let loss_fn = |p: InklingShard| p.forward_loss(&cfg_tr, ep_size, &ids);
                let (loss, grads) = if ep_size > 1 {
                    opt.value_and_grad_hybrid(loss_fn, &shard, &["ep"], |name| {
                        if name.starts_with("w_") {
                            vec![]
                        } else {
                            vec!["ep"]
                        }
                    })
                } else {
                    opt.value_and_grad(loss_fn, &shard)
                };
                opt.step(&mut shard, &grads);
                (shard, opt, loss)
            },
        );
        let t_aot = Instant::now();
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
            t_aot.elapsed().as_secs_f64()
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
            .map(|i| ((i * 131 + 7) % cfg.vocab_size) as i32)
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
            .map(|i| ((i * 131 + 7) % cfg.vocab_size) as i32)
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
        let tok_per_s = (global_batch * seq_len) as f64 / median_s;
        println!(
            "  forward median ({} runs): {:.4}s ({:.1} tok/s across {} GPUs, {} logical layers)",
            runs,
            median_s,
            tok_per_s,
            ep_size,
            cfg.logical_layers()
        );
    }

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
            (global_batch * seq_len) as f64 / tr_med,
            last_loss
        );
    }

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
            move |shard: InklingShard| AdamW::with_fp8_mode(&shard, lr, fp8_mode).betas(0.9, 0.95),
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
            let inp: Vec<(InklingShard, AdamW<InklingShard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(step_ids)
                .map(|((s, o), ids)| (s, o, ids))
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let step_out = adamw_step.call_sharded(inp)?;
            last_loss = step_out[0].2.item_f32()?;
            aw_times.push(t0.elapsed().as_secs_f64());
            cur_shards = Vec::with_capacity(local_shards);
            cur_opts = Vec::with_capacity(local_shards);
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
            "  full AdamW train median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6} -> {:.6})",
            runs,
            aw_med,
            (global_batch * seq_len) as f64 / aw_med,
            loss0,
            last_loss
        );
    }

    if let Some(eff_step) = eff_train_step {
        let mut cur_shards = shards.take().unwrap();
        let opt_init = shard_map(
            mesh.clone(),
            vec![PartitionSpec::replicated()],
            vec![PartitionSpec::replicated()],
            move |shard: InklingShard| {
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
        let mom_ratio = cur_opts[0].moment_compression_ratio(&cur_shards[0]);
        let mom_pct = (1.0 - 1.0 / mom_ratio.max(1e-9)) * 100.0;
        println!(
            "  EfficientAdamW (rank={}, gap={}, fp8={:?}) state: {:.2} GB/GPU vs {:.2} GB/GPU full AdamW ({:.1}% total, {:.1}% moments saved)",
            eff_rank, update_gap, fp8_mode, eff_gb, full_gb, saved_pct, mom_pct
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

        let eff_runs = runs;
        let mut eff_times = Vec::with_capacity(eff_runs);
        let mut last_loss = loss0;
        for step in 0..eff_runs {
            if warmup > 0 {
                let cur_lr = jacobi::optim::warmup_cosine(lr, step + 1, warmup, eff_runs + 1);
                for (d, o) in cur_opts.iter_mut().enumerate() {
                    o.lr = Tensor::scalar(cur_lr).to_device(d)?;
                }
            }
            let step_ids = build_step_ids(step + 1)?;
            let inp: Vec<(InklingShard, EfficientAdamW<InklingShard>, Tensor)> = cur_shards
                .into_iter()
                .zip(cur_opts)
                .zip(step_ids)
                .map(|((s, o), ids)| (s, o, ids))
                .collect();
            barrier()?;
            let t0 = Instant::now();
            let step_out = eff_step.call_sharded(inp)?;
            last_loss = step_out[0].2.item_f32()?;
            eff_times.push(t0.elapsed().as_secs_f64());
            cur_shards = Vec::with_capacity(local_shards);
            cur_opts = Vec::with_capacity(local_shards);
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
            "  efficient train (rank={}, gap={}) median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6} -> {:.6})",
            eff_rank,
            update_gap,
            eff_runs,
            eff_med,
            (global_batch * seq_len) as f64 / eff_med,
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
            move |(shard, prompt_ids): (InklingShard, Tensor)| {
                let rope_r = RoPE::new(cfg_r.head_dim, (prompt_len + rollout_len + 16).max(64));
                let core_len = cfg_r.core_end - cfg_r.core_start;
                let tail_len = cfg_r.num_hidden_layers - cfg_r.core_end;
                let total_visits = cfg_r.logical_layers();
                let mut layer_sched = Vec::with_capacity(total_visits);
                let mut pass_sched = Vec::with_capacity(total_visits);
                let mut gate_mask_vals = Vec::with_capacity(total_visits);
                for l in 0..cfg_r.core_start {
                    layer_sched.push(l as i32);
                    pass_sched.push(0i32);
                    gate_mask_vals.push(0.0f32);
                }
                for pass in 0..cfg_r.num_passes {
                    for k in 0..core_len {
                        layer_sched.push((cfg_r.core_start + k) as i32);
                        pass_sched.push(pass as i32);
                        gate_mask_vals.push(if k == 0 { 1.0f32 } else { 0.0f32 });
                    }
                }
                for k in 0..tail_len {
                    layer_sched.push((cfg_r.core_end + k) as i32);
                    pass_sched.push(0i32);
                    gate_mask_vals.push(0.0f32);
                }
                let layer_table = Tensor::from_i32(&layer_sched, &[total_visits]);
                let pass_table = Tensor::from_i32(&pass_sched, &[total_visits]);
                let gate_table = Tensor::from_f32(&gate_mask_vals, &[total_visits]).to_bf16();
                let init_cache = nn::RolloutKvCache::new_sliding_window(
                    total_visits,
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
                    &layer_table,
                    &pass_table,
                    &gate_table,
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
                            &layer_table,
                            &pass_table,
                            &gate_table,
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
        let warm_in: Vec<(InklingShard, Tensor)> = sref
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
            let inp: Vec<(InklingShard, Tensor)> = sref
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
