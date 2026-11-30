use std::time::Instant;

use jacobi::nn::rl::{
    DEFAULT_ROLLOUT_GROUP_SIZE, RolloutConfig, RolloutKvCache, batched_rollout_loop,
    gather_token_log_probs, grpo_advantages, grpo_loss, kv_cache_attention,
};
use jacobi::nn::{flash_attention, rms_norm, swiglu};
use jacobi::prelude::*;

#[derive(Clone)]
struct GrpoConfig {
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    max_seq_len: usize,
    dtype: Dtype,
}

#[module]
#[derive(Clone)]
struct PolicyLm {
    embed_w: Tensor,
    norm_attn: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    norm_ffn: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    final_norm: Tensor,
    lm_head: Tensor,
}

impl PolicyLm {
    fn new(cfg: &GrpoConfig) -> Self {
        let dt = cfg.dtype;
        let l = cfg.num_layers;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let s = (1.0 / h as f64).sqrt();
        Self {
            embed_w: (randn(&[cfg.vocab_size, h]) * 0.02).to_dtype(dt),
            norm_attn: Tensor::ones(&[l, h]).to_dtype(dt),
            wq: (randn(&[l, h, q_dim]) * s).to_dtype(dt),
            wk: (randn(&[l, h, kv_dim]) * s).to_dtype(dt),
            wv: (randn(&[l, h, kv_dim]) * s).to_dtype(dt),
            wo: (randn(&[l, q_dim, h]) * s).to_dtype(dt),
            norm_ffn: Tensor::ones(&[l, h]).to_dtype(dt),
            w_gate_up: (randn(&[l, h, cfg.ffn_dim * 2]) * s).to_dtype(dt),
            w_down: (randn(&[l, cfg.ffn_dim, h]) * s).to_dtype(dt),
            final_norm: Tensor::ones(&[h]).to_dtype(dt),
            lm_head: (randn(&[h, cfg.vocab_size]) * s).to_dtype(dt),
        }
    }

    fn forward_with_cache(
        &self,
        cfg: &GrpoConfig,
        rope: &RoPE,
        token_ids: &Tensor,
        pos: &Tensor,
        cache: RolloutKvCache,
    ) -> (Tensor, RolloutKvCache) {
        let s = token_ids.shape();
        let (b, t) = (s[0], s[1]);
        let h0 = self.embed_w.take(&token_ids.to_dtype(Dtype::I32));
        let (h_final, next_cache) = for_loop(cfg.num_layers, (h0, cache), |layer_idx, (x, c)| {
            let na = self.norm_attn.dynamic_slice(&layer_idx, 1).squeeze(0);
            let xn = rms_norm(&x, &na, 1e-6);
            let wq = self.wq.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wk = self.wk.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wv = self.wv.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wo = self.wo.dynamic_slice(&layer_idx, 1).squeeze(0);

            let q = xn
                .matmul(&wq)
                .reshape(&[b, t, cfg.num_heads, cfg.head_dim])
                .permute(&[0, 2, 1, 3]);
            let k = xn
                .matmul(&wk)
                .reshape(&[b, t, cfg.num_kv_heads, cfg.head_dim])
                .permute(&[0, 2, 1, 3]);
            let v = xn
                .matmul(&wv)
                .reshape(&[b, t, cfg.num_kv_heads, cfg.head_dim])
                .permute(&[0, 2, 1, 3]);

            let q = rope.apply_dynamic(&q, pos);
            let k = rope.apply_dynamic(&k, pos);
            let (c_upd, k_full, v_full) = c.update_layer(&layer_idx, &k, &v, pos);
            let attn = kv_cache_attention(&q, &k_full, &v_full, pos)
                .permute(&[0, 2, 1, 3])
                .reshape(&[b, t, cfg.num_heads * cfg.head_dim])
                .matmul(&wo);
            let x = x + attn;

            let nf = self.norm_ffn.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wgu = self.w_gate_up.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wd = self.w_down.dynamic_slice(&layer_idx, 1).squeeze(0);
            let gu = rms_norm(&x, &nf, 1e-6).matmul(&wgu);
            let gate = gu.slice_axis(2, 0, cfg.ffn_dim);
            let up = gu.slice_axis(2, cfg.ffn_dim, cfg.ffn_dim * 2);
            let ffn = swiglu(&gate, &up).matmul(&wd);
            (x + ffn, c_upd)
        });
        let logits = rms_norm(&h_final, &self.final_norm, 1e-6).matmul(&self.lm_head);
        (logits, next_cache)
    }

    fn forward_logits(&self, cfg: &GrpoConfig, rope: &RoPE, token_ids: &Tensor) -> Tensor {
        let s = token_ids.shape();
        let (b, t) = (s[0], s[1]);
        let h0 = self.embed_w.take(&token_ids.to_dtype(Dtype::I32));
        let h_final = for_loop(cfg.num_layers, h0, |layer_idx, x| {
            let na = self.norm_attn.dynamic_slice(&layer_idx, 1).squeeze(0);
            let xn = rms_norm(&x, &na, 1e-6);
            let wq = self.wq.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wk = self.wk.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wv = self.wv.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wo = self.wo.dynamic_slice(&layer_idx, 1).squeeze(0);

            let q = xn
                .matmul(&wq)
                .reshape(&[b, t, cfg.num_heads, cfg.head_dim])
                .permute(&[0, 2, 1, 3]);
            let k = xn
                .matmul(&wk)
                .reshape(&[b, t, cfg.num_kv_heads, cfg.head_dim])
                .permute(&[0, 2, 1, 3]);
            let v = xn
                .matmul(&wv)
                .reshape(&[b, t, cfg.num_kv_heads, cfg.head_dim])
                .permute(&[0, 2, 1, 3]);

            let q = rope.apply(&q, 0);
            let k = rope.apply(&k, 0);
            let attn = flash_attention(&q, &k, &v, true, None)
                .permute(&[0, 2, 1, 3])
                .reshape(&[b, t, cfg.num_heads * cfg.head_dim])
                .matmul(&wo);
            let x = x + attn;

            let nf = self.norm_ffn.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wgu = self.w_gate_up.dynamic_slice(&layer_idx, 1).squeeze(0);
            let wd = self.w_down.dynamic_slice(&layer_idx, 1).squeeze(0);
            let gu = rms_norm(&x, &nf, 1e-6).matmul(&wgu);
            let gate = gu.slice_axis(2, 0, cfg.ffn_dim);
            let up = gu.slice_axis(2, cfg.ffn_dim, cfg.ffn_dim * 2);
            let ffn = swiglu(&gate, &up).matmul(&wd);
            x + ffn
        });
        rms_norm(&h_final, &self.final_norm, 1e-6).matmul(&self.lm_head)
    }
}

fn parse_arg(args: &[String], flag: &str, default: usize) -> usize {
    args.windows(2)
        .find(|w| w[0] == flag)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let use_bf16 = args.iter().any(|a| a == "--bf16");
    let skip_update = args.iter().any(|a| a == "--rollout-only");

    let num_prompts = parse_arg(&args, "--prompts", 4);
    let group_size = parse_arg(&args, "--group", DEFAULT_ROLLOUT_GROUP_SIZE);
    let prompt_len = parse_arg(&args, "--prompt-len", 16);
    let rollout_len = parse_arg(&args, "--rollout-len", 32);
    let steps = parse_arg(&args, "--steps", 4);
    let runs = parse_arg(&args, "--runs", 3);
    let rollout_cfg = RolloutConfig::default().group_size(group_size);

    let cfg = GrpoConfig {
        vocab_size: parse_arg(&args, "--vocab", 256),
        hidden_size: parse_arg(&args, "--hidden", 128),
        num_layers: parse_arg(&args, "--layers", 4),
        num_heads: parse_arg(&args, "--heads", 4),
        num_kv_heads: parse_arg(&args, "--kv-heads", 2),
        head_dim: parse_arg(&args, "--head-dim", 32),
        ffn_dim: parse_arg(&args, "--ffn", 256),
        max_seq_len: prompt_len + rollout_len + 1,
        dtype: if use_bf16 { Dtype::BF16 } else { Dtype::F32 },
    };
    let total_batch = num_prompts * group_size;

    manual_seed(11);
    let mut policy = PolicyLm::new(&cfg);
    let ref_policy = policy.clone();
    let mut opt = AdamW::new(&policy, 2e-3);
    let rope = RoPE::new(cfg.head_dim, cfg.max_seq_len);
    let prompts = randint(0, cfg.vocab_size as i64, &[num_prompts, prompt_len]);

    println!(
        "GRPO Batched Rollout ({:.2}M params, {} layers, {:?}, prompts={} x group={} -> batch={}, prompt={}, rollout={}) on {}",
        policy.num_params() as f64 / 1e6,
        cfg.num_layers,
        cfg.dtype,
        num_prompts,
        group_size,
        total_batch,
        prompt_len,
        rollout_len,
        backend_name()?
    );

    let cfg_r = cfg.clone();
    let rope_r = rope.clone();
    let rollout_fn = jit(move |(m, prompt_ids): (PolicyLm, Tensor)| {
        let init_cache = RolloutKvCache::from_config(
            cfg_r.num_layers,
            num_prompts,
            cfg_r.num_kv_heads,
            cfg_r.max_seq_len,
            cfg_r.head_dim,
            &rollout_cfg,
        );
        let zero = Tensor::scalar_i32(0);
        let (prefill_logits, prefill_cache) =
            m.forward_with_cache(&cfg_r, &rope_r, &prompt_ids, &zero, init_cache);
        let group_cache = prefill_cache.repeat_for_group(group_size);
        let last_logits = prefill_logits
            .slice_axis(1, prompt_len - 1, prompt_len)
            .unsqueeze(1)
            .broadcast_to(&[num_prompts, group_size, 1, cfg_r.vocab_size])
            .reshape(&[total_batch, cfg_r.vocab_size]);
        let first_tok = last_logits.sample_temperature(1.0).unsqueeze(1);
        let start_pos = Tensor::scalar_i32(prompt_len as i32);

        let (gen_toks, gen_lps, _final_cache) = batched_rollout_loop(
            rollout_len,
            first_tok,
            group_cache,
            start_pos,
            |tok, pos, c| {
                let (step_logits, next_c) = m.forward_with_cache(&cfg_r, &rope_r, tok, pos, c);
                let step_2d = step_logits.squeeze(1);
                let sampled = step_2d.sample_temperature(1.0);
                let lp = gather_token_log_probs(&step_2d, &sampled);
                (sampled.unsqueeze(1), lp.unsqueeze(1), next_c)
            },
        );
        (gen_toks, gen_lps)
    });

    let (mut gen_toks, mut old_lps) = rollout_fn.call((policy.clone(), prompts.clone()))?;
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let (toks, lps) = rollout_fn.call((policy.clone(), prompts.clone()))?;
        let _ = lps.mean().item()?;
        times.push(t0.elapsed().as_secs_f64());
        gen_toks = toks;
        old_lps = lps;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_s = times[times.len() / 2];
    let rollout_tps = (total_batch * rollout_len) as f64 / med_s.max(1e-9);
    println!(
        "  Rollout median ({runs} runs): {:.4}s ({:.1} tok/s across {} sequences x {} tokens)",
        med_s, rollout_tps, total_batch, rollout_len
    );

    if skip_update {
        if let Ok(st) = memory_stats() {
            println!(
                "  device 0 memory: in_use={:.2} GB, peak={:.2} GB",
                st.bytes_in_use as f64 / 1e9,
                st.peak_bytes_in_use.unwrap_or(0) as f64 / 1e9
            );
        }
        return Ok(());
    }

    let cfg_u = cfg.clone();
    let rope_u = rope.clone();
    let grpo_step = jit(
        move |(mut p, mut o, ref_p, toks, old_lp, adv): (
            PolicyLm,
            AdamW<PolicyLm>,
            PolicyLm,
            Tensor,
            Tensor,
            Tensor,
        )| {
            let ref_logits = ref_p.forward_logits(&cfg_u, &rope_u, &toks);
            let ref_lp = gather_token_log_probs(&ref_logits, &toks).detach();
            let (loss, grads) = value_and_grad(
                |m: PolicyLm| {
                    let logits = m.forward_logits(&cfg_u, &rope_u, &toks);
                    let pi_lp = gather_token_log_probs(&logits, &toks);
                    grpo_loss(&pi_lp, &old_lp, &ref_lp, &adv, None, 0.2, 0.04)
                },
                &p,
            );
            o.step(&mut p, &grads);
            (p, o, loss)
        },
    );

    let threshold = (cfg.vocab_size / 2) as f64;
    for step in 0..steps {
        if step > 0 {
            let (toks, lps) = rollout_fn.call((policy.clone(), prompts.clone()))?;
            gen_toks = toks;
            old_lps = lps;
        }
        let rewards = gen_toks.to_f32().lt_scalar(threshold).to_f32().mean_axis(1);
        let mean_r = rewards.mean().item()?;
        let adv = grpo_advantages(&rewards, group_size, 1e-6).unsqueeze(1);
        let (np, no, loss) = grpo_step.call((
            policy,
            opt,
            ref_policy.clone(),
            gen_toks.clone(),
            old_lps.clone(),
            adv,
        ))?;
        policy = np;
        opt = no;
        let loss_val = loss.item()?;
        println!(
            "  GRPO step {}: mean_reward={:.4}, loss={:.4}",
            step + 1,
            mean_r,
            loss_val
        );
        assert!(loss_val.is_finite());
    }
    Ok(())
}
