use std::time::Instant;

use jacobi::nn::rl::{
    RolloutConfig, RolloutKvCache, batched_rollout_loop, gather_token_log_probs, grpo_advantages,
    grpo_loss, kv_cache_attention,
};
use jacobi::nn::{rms_norm, swiglu};
use jacobi::prelude::*;

#[derive(Clone)]
struct PolicyConfig {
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
struct PolicyModel {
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

impl PolicyModel {
    fn new(cfg: &PolicyConfig) -> Self {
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
        cfg: &PolicyConfig,
        rope: &RoPE,
        token_ids: &Tensor,
        pos: &Tensor,
        cache: RolloutKvCache,
    ) -> (Tensor, RolloutKvCache) {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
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

    fn forward_logits(&self, cfg: &PolicyConfig, rope: &RoPE, token_ids: &Tensor) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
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
            let attn = nn::flash_attention(&q, &k, &v, true, None)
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

fn main() -> Result<()> {
    manual_seed(7);
    let rollout_cfg = RolloutConfig::default();
    let num_prompts = 4usize;
    let group_size = rollout_cfg.group_size;
    let prompt_len = 16usize;
    let rollout_len = 32usize;
    let total_batch = num_prompts * group_size;

    let cfg = PolicyConfig {
        vocab_size: 256,
        hidden_size: 128,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        ffn_dim: 256,
        max_seq_len: prompt_len + rollout_len + 1,
        dtype: Dtype::F32,
    };

    let mut policy = PolicyModel::new(&cfg);
    let ref_policy = policy.clone();
    let mut opt = AdamW::new(&policy, 1e-3);
    let rope = RoPE::new(cfg.head_dim, cfg.max_seq_len);

    let prompts = randint(0, cfg.vocab_size as i64, &[num_prompts, prompt_len]);
    let cfg_r = cfg.clone();
    let rope_r = rope.clone();
    let rollout_fn = jit(move |(m, prompt_ids): (PolicyModel, Tensor)| {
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

    let _ = rollout_fn.call((policy.clone(), prompts.clone()))?;
    let t0 = Instant::now();
    let (gen_toks, old_lps) = rollout_fn.call((policy.clone(), prompts.clone()))?;
    let rollout_sec = t0.elapsed().as_secs_f64();
    let rollout_toks = (total_batch * rollout_len) as f64;
    println!(
        "Rollout: {} sequences x {} tokens in {:.4}s ({:.1} tok/s on {})",
        total_batch,
        rollout_len,
        rollout_sec,
        rollout_toks / rollout_sec.max(1e-9),
        backend_name()?
    );

    let rewards = gen_toks.to_f32().mean_axis(1);
    let advantages = grpo_advantages(&rewards, group_size, 1e-6).unsqueeze(1);

    let cfg_u = cfg.clone();
    let rope_u = rope.clone();
    let grpo_step = jit(
        move |(mut p, mut o, ref_p, toks, old_lp, adv): (
            PolicyModel,
            AdamW<PolicyModel>,
            PolicyModel,
            Tensor,
            Tensor,
            Tensor,
        )| {
            let ref_logits = ref_p.forward_logits(&cfg_u, &rope_u, &toks);
            let ref_lp = gather_token_log_probs(&ref_logits, &toks).detach();
            let (loss, grads) = value_and_grad(
                |m: PolicyModel| {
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

    let (next_p, next_o, loss) =
        grpo_step.call((policy, opt, ref_policy, gen_toks, old_lps, advantages))?;
    policy = next_p;
    opt = next_o;
    let _ = (&policy, &opt);
    println!("GRPO update step loss = {:.4}", loss.item()?);
    Ok(())
}
