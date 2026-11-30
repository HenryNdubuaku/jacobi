use std::time::Instant;

use jacobi::nn::{self, RoPE};
use jacobi::optim::{AdamW, EfficientAdamW};
use jacobi::prelude::*;

#[derive(Debug, Clone)]
struct Gemma4Config {
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    ple_dim: usize,
    rms_norm_eps: f64,
    final_logit_softcapping: f64,
    use_fp8: bool,
}

impl Gemma4Config {
    fn e4b(use_fp8: bool) -> Self {
        Self {
            vocab_size: 262_144,
            hidden_size: 2560,
            num_hidden_layers: 42,
            intermediate_size: 10_240,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            ple_dim: 256,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            use_fp8,
        }
    }

    fn small(use_fp8: bool) -> Self {
        Self {
            vocab_size: 4096,
            hidden_size: 256,
            num_hidden_layers: 4,
            intermediate_size: 1024,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            ple_dim: 64,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            use_fp8,
        }
    }

    fn effective_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let l = self.num_hidden_layers as u64;
        let qd = (self.num_attention_heads * self.head_dim) as u64;
        let kvd = (self.num_key_value_heads * self.head_dim) as u64;
        let emb = self.vocab_size as u64 * h;
        let attn = l * (h * qd + h * kvd * 2 + qd * h);
        let mlp = l * 3 * h * self.intermediate_size as u64;
        let ple_gate = l * 2 * h * self.ple_dim as u64;
        let ple_model_proj = h * l * self.ple_dim as u64;
        emb + attn + mlp + ple_gate + ple_model_proj
    }

    fn total_params(&self) -> u64 {
        let ple_table =
            self.vocab_size as u64 * self.num_hidden_layers as u64 * self.ple_dim as u64;
        self.effective_params() + ple_table
    }
}

#[module]
#[derive(Clone)]
struct Gemma4Model {
    embed_w: Tensor,

    ple_embed_w: Tensor,
    ple_model_proj: Tensor,
    ple_proj_norm_g: Tensor,
    final_norm_g: Tensor,

    input_norm_g: Tensor,
    q_norm_g: Tensor,
    k_norm_g: Tensor,
    wqkv: Tensor,
    wo: Tensor,
    post_attn_norm_g: Tensor,
    pre_ff_norm_g: Tensor,
    w_gate_up: Tensor,
    w_down: Tensor,
    post_ff_norm_g: Tensor,
    ple_gate_w: Tensor,
    ple_proj_w: Tensor,
    ple_post_norm_g: Tensor,
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Tensor {
    nn::rms_norm(x, gamma, eps)
}

impl Gemma4Model {
    fn spec(cfg: &Gemma4Config) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let w_dt = if cfg.use_fp8 {
            Dtype::F8E4M3FN
        } else {
            Dtype::BF16
        };

        Self {
            embed_w: Tensor::spec(&[cfg.vocab_size, h], Dtype::BF16),
            ple_embed_w: Tensor::spec(&[cfg.vocab_size, l * cfg.ple_dim], w_dt),
            ple_model_proj: Tensor::spec(&[l * cfg.ple_dim, h], w_dt),
            ple_proj_norm_g: Tensor::spec(&[cfg.ple_dim], Dtype::F32),
            final_norm_g: Tensor::spec(&[h], Dtype::F32),
            input_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            q_norm_g: Tensor::spec(&[l, cfg.head_dim], Dtype::F32),
            k_norm_g: Tensor::spec(&[l, cfg.head_dim], Dtype::F32),
            wqkv: Tensor::spec(&[l, qd + 2 * kvd, h], w_dt),
            wo: Tensor::spec(&[l, h, qd], w_dt),
            post_attn_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            pre_ff_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            w_gate_up: Tensor::spec(&[l, 2 * cfg.intermediate_size, h], w_dt),
            w_down: Tensor::spec(&[l, h, cfg.intermediate_size], w_dt),
            post_ff_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            ple_gate_w: Tensor::spec(&[l, cfg.ple_dim, h], w_dt),
            ple_proj_w: Tensor::spec(&[l, h, cfg.ple_dim], w_dt),
            ple_post_norm_g: Tensor::spec(&[l, h], Dtype::F32),
        }
    }

    fn init(cfg: &Gemma4Config) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let scale = 1.0 / (h as f64).sqrt();
        let mlp_scale = 1.0 / (cfg.intermediate_size as f64).sqrt();
        let ple_scale = 1.0 / (cfg.ple_dim as f64).sqrt();
        let w_dt = if cfg.use_fp8 {
            Dtype::F8E4M3FN
        } else {
            Dtype::BF16
        };

        Self {
            embed_w: (Tensor::randn(&[cfg.vocab_size, h]) * 0.02).to_bf16(),
            ple_embed_w: (Tensor::randn(&[cfg.vocab_size, l * cfg.ple_dim]) * 0.02).cast(w_dt),
            ple_model_proj: (Tensor::randn(&[l * cfg.ple_dim, h]) * scale).cast(w_dt),
            ple_proj_norm_g: Tensor::ones(&[cfg.ple_dim]),
            final_norm_g: Tensor::ones(&[h]),
            input_norm_g: Tensor::ones(&[l, h]),
            q_norm_g: Tensor::ones(&[l, cfg.head_dim]),
            k_norm_g: Tensor::ones(&[l, cfg.head_dim]),
            wqkv: (Tensor::randn(&[l, qd + 2 * kvd, h]) * scale).cast(w_dt),
            wo: (Tensor::randn(&[l, h, qd]) * (1.0 / (qd as f64).sqrt())).cast(w_dt),
            post_attn_norm_g: Tensor::ones(&[l, h]),
            pre_ff_norm_g: Tensor::ones(&[l, h]),
            w_gate_up: (Tensor::randn(&[l, 2 * cfg.intermediate_size, h]) * scale).cast(w_dt),
            w_down: (Tensor::randn(&[l, h, cfg.intermediate_size]) * mlp_scale).cast(w_dt),
            post_ff_norm_g: Tensor::ones(&[l, h]),
            ple_gate_w: (Tensor::randn(&[l, cfg.ple_dim, h]) * scale).cast(w_dt),
            ple_proj_w: (Tensor::randn(&[l, h, cfg.ple_dim]) * ple_scale).cast(w_dt),
            ple_post_norm_g: Tensor::ones(&[l, h]),
        }
    }

    fn lin(&self, _cfg: &Gemma4Config, inp: &Tensor, w: &Tensor) -> Tensor {
        nn::quantized_linear(inp, w)
    }

    fn run_layer(
        &self,
        cfg: &Gemma4Config,
        rope: &RoPE,
        ple_all: &Tensor,
        layer_idx: &Tensor,
        x: &Tensor,
    ) -> Tensor {
        let shape = x.shape();
        let (b, t, h) = (shape[0], shape[1], shape[2]);

        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let in_g = self.input_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let qn_g = self.q_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let kn_g = self.k_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqkv = self.wqkv.dynamic_slice(layer_idx, 1).squeeze(0);
        let wo = self.wo.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_a_g = self.post_attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let h_in = rms_norm(x, &in_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let qkv = self.lin(cfg, &h_in, &wqkv);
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

        let q = rope.apply(&rms_norm(&q, &qn_g, cfg.rms_norm_eps), 0);
        let k = rope.apply(&rms_norm(&k, &kn_g, cfg.rms_norm_eps), 0);
        let scale = 1.0 / (cfg.head_dim as f64).sqrt();
        let ctx = nn::flash_attention(&q, &k, &v, true, Some(scale))
            .permute(&[0, 2, 1, 3])
            .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim]);
        let attn = self.lin(cfg, &ctx, &wo).reshape(&[b, t, h]);
        let x = x + &rms_norm(&attn, &post_a_g, cfg.rms_norm_eps);

        let pre_f_g = self.pre_ff_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let w_gu = self.w_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_f_g = self.post_ff_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let f_in = rms_norm(&x, &pre_f_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let gu = self.lin(cfg, &f_in, &w_gu);
        let mlp = nn::fused_geglu_linear(&gu, &wd).reshape(&[b, t, h]);
        let x = &x + &rms_norm(&mlp, &post_f_g, cfg.rms_norm_eps);

        let ple_g = self.ple_gate_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let ple_p = self.ple_proj_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let ple_n = self.ple_post_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let ple_l = ple_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let x_flat = x.reshape(&[b * t, h]);
        let ple_gate = self.lin(cfg, &x_flat, &ple_g).gelu();
        let ple_out = self
            .lin(cfg, &(ple_gate * ple_l), &ple_p)
            .reshape(&[b, t, h]);
        &x + &rms_norm(&ple_out, &ple_n, cfg.rms_norm_eps)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_cached(
        &self,
        cfg: &Gemma4Config,
        rope: &RoPE,
        ple_all: &Tensor,
        layer_idx: &Tensor,
        x: &Tensor,
        pos: &Tensor,
        cache: nn::RolloutKvCache,
        use_sage: bool,
    ) -> (Tensor, nn::RolloutKvCache) {
        let shape = x.shape();
        let (b, t, h) = (shape[0], shape[1], shape[2]);

        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let in_g = self.input_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let qn_g = self.q_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let kn_g = self.k_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wqkv = self.wqkv.dynamic_slice(layer_idx, 1).squeeze(0);
        let wo = self.wo.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_a_g = self.post_attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let h_in = rms_norm(x, &in_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let qkv = self.lin(cfg, &h_in, &wqkv);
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

        let q = rope.apply_dynamic(&rms_norm(&q, &qn_g, cfg.rms_norm_eps), pos);
        let k = rope.apply_dynamic(&rms_norm(&k, &kn_g, cfg.rms_norm_eps), pos);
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
        let ctx = attn_raw
            .permute(&[0, 2, 1, 3])
            .reshape(&[b * t, cfg.num_attention_heads * cfg.head_dim]);
        let attn = self.lin(cfg, &ctx, &wo).reshape(&[b, t, h]);
        let x = x + &rms_norm(&attn, &post_a_g, cfg.rms_norm_eps);

        let pre_f_g = self.pre_ff_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let w_gu = self.w_gate_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_f_g = self.post_ff_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let f_in = rms_norm(&x, &pre_f_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let gu = self.lin(cfg, &f_in, &w_gu);
        let mlp = nn::fused_geglu_linear(&gu, &wd).reshape(&[b, t, h]);
        let x = &x + &rms_norm(&mlp, &post_f_g, cfg.rms_norm_eps);

        let ple_g = self.ple_gate_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let ple_p = self.ple_proj_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let ple_n = self.ple_post_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let ple_l = ple_all.dynamic_slice(layer_idx, 1).squeeze(0);
        let x_flat = x.reshape(&[b * t, h]);
        let ple_gate = self.lin(cfg, &x_flat, &ple_g).gelu();
        let ple_out = self
            .lin(cfg, &(ple_gate * ple_l), &ple_p)
            .reshape(&[b, t, h]);
        (
            &x + &rms_norm(&ple_out, &ple_n, cfg.rms_norm_eps),
            next_cache,
        )
    }

    fn forward_step_cached(
        &self,
        cfg: &Gemma4Config,
        rope: &RoPE,
        token_ids: &Tensor,
        pos: &Tensor,
        cache: nn::RolloutKvCache,
        use_sage: bool,
    ) -> (Tensor, nn::RolloutKvCache) {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;

        let h0 = &self.embed_w.take(&token_ids.to_dtype(Dtype::I32)) * (h as f64).sqrt();
        let ple_tok = self
            .ple_embed_w
            .take(&token_ids.to_dtype(Dtype::I32))
            .to_bf16()
            .reshape(&[b * t, l, cfg.ple_dim])
            * (cfg.ple_dim as f64).sqrt();
        let ple_proj = self
            .lin(cfg, &h0.reshape(&[b * t, h]), &self.ple_model_proj)
            .reshape(&[b * t, l, cfg.ple_dim]);
        let ple_proj_norm = rms_norm(&ple_proj, &self.ple_proj_norm_g, cfg.rms_norm_eps);
        let ple_all = (&ple_tok + &ple_proj_norm).permute(&[1, 0, 2]) * (0.5f64).sqrt();

        let (h_final, next_cache) = for_loop(l, (h0, cache), |layer_idx, (st, c)| {
            self.run_layer_cached(cfg, rope, &ple_all, &layer_idx, &st, pos, c, use_sage)
        });
        let last_h = rms_norm(
            &h_final.slice_axis(1, t - 1, t).squeeze(1),
            &self.final_norm_g,
            cfg.rms_norm_eps,
        );
        let logits = nn::quantized_linear(&last_h, &self.embed_w);
        (logits, next_cache)
    }

    fn forward_hidden(&self, cfg: &Gemma4Config, token_ids: &Tensor) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;

        let h0 = &self.embed_w.take(token_ids) * (h as f64).sqrt();

        let ple_tok = self
            .ple_embed_w
            .take(token_ids)
            .to_bf16()
            .reshape(&[b * t, l, cfg.ple_dim])
            * (cfg.ple_dim as f64).sqrt();
        let ple_proj = self
            .lin(cfg, &h0.reshape(&[b * t, h]), &self.ple_model_proj)
            .reshape(&[b * t, l, cfg.ple_dim]);
        let ple_proj_norm = rms_norm(&ple_proj, &self.ple_proj_norm_g, cfg.rms_norm_eps);
        let ple_all = (&ple_tok + &ple_proj_norm).permute(&[1, 0, 2]) * (0.5f64).sqrt();

        let rope = RoPE::new(cfg.head_dim, t.max(64));

        let ckpt_layers = std::env::var("JACOBI_CKPT_LAYERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(l)
            .min(l);
        let h_final = for_loop_selective(l, ckpt_layers, h0, |layer_idx, st| {
            self.run_layer(cfg, &rope, &ple_all, &layer_idx, &st)
        });

        rms_norm(&h_final, &self.final_norm_g, cfg.rms_norm_eps)
    }

    fn forward_loss(&self, cfg: &Gemma4Config, token_ids: &Tensor) -> Tensor {
        let h_norm = self.forward_hidden(cfg, token_ids);
        let t = token_ids.shape()[1];
        let (h_pred, targets) = if t > 1 {
            (
                h_norm.slice_axis(1, 0, t - 1),
                token_ids.slice_axis(1, 1, t),
            )
        } else {
            (h_norm, token_ids.clone())
        };
        let cap = (cfg.final_logit_softcapping > 0.0).then_some(cfg.final_logit_softcapping);
        let lm_chunk: usize = std::env::var("JACOBI_LM_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(2048);
        chunked_cross_entropy_tn(&h_pred, &self.embed_w, &targets, lm_chunk, cap)
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let small = args.iter().any(|a| a == "--small");
    let use_fp8 = args.iter().any(|a| a == "--fp8");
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
    let fp8_mode = match args
        .windows(2)
        .find(|w| w[0] == "--fp8-mode")
        .map(|w| w[1].as_str())
    {
        Some("sr") => Fp8UpdateMode::StochasticRounding,
        Some("master-bf16") => Fp8UpdateMode::MasterBf16,
        _ => Fp8UpdateMode::MasterF32,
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
        .unwrap_or(if small { 16 } else { 512 });
    let batch: usize = args
        .windows(2)
        .find(|w| w[0] == "--batch")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 2 } else { 16 });
    let max_tokens: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--max-tokens")
        .and_then(|w| w[1].parse().ok());
    let runs: usize = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or_else(|| {
            max_tokens
                .map(|mt| (mt / (batch * seq_len).max(1)).max(1))
                .unwrap_or(5)
        });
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
        Gemma4Config::small(use_fp8)
    } else {
        Gemma4Config::e4b(use_fp8)
    };

    let eff_p = cfg.effective_params();
    let tot_p = cfg.total_params();
    println!(
        "Gemma-4-E4B ({}, {}) on 1 x {}",
        if small { "small" } else { "E4B" },
        if cfg.use_fp8 { "FP8" } else { "BF16" },
        bname
    );
    println!(
        "  layers: {}, hidden: {}, inter: {}, heads: {}/{} (dim={}), PLE dim: {}, vocab: {}",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.ple_dim,
        cfg.vocab_size
    );
    println!(
        "  params: {:.2}B total ({:.2}B effective), batch={}, seq_len={}",
        tot_p as f64 / 1e9,
        eff_p as f64 / 1e9,
        batch,
        seq_len
    );

    manual_seed(42);
    let spec_model = Gemma4Model::spec(&cfg);
    let spec_ids = Tensor::spec(&[batch, seq_len], Dtype::I32);

    let fwd_fn = if !skip_fwd {
        let cfg_f = cfg.clone();
        let f = jit(move |(m, ids): (Gemma4Model, Tensor)| m.forward_loss(&cfg_f, &ids));
        let t0 = Instant::now();
        let _ = f.compile_for(&(spec_model.clone(), spec_ids.clone()))?;
        println!(
            "  AOT compiled forward pass in {:.2}s (zero HBM used)",
            t0.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let train_fn = if do_train {
        let cfg_t = cfg.clone();
        let f = jit(move |(m, ids): (Gemma4Model, Tensor)| {
            let (loss, grads) = value_and_grad(|p: Gemma4Model| p.forward_loss(&cfg_t, &ids), &m);
            let next = jacobi::module_zip_map(&m, &grads, |p, g| {
                let u = p.to_f32() - g.to_f32() * 1e-4;
                stochastic_round(&u, p.dtype())
            })
            .expect("gemma4 sgd update");
            (next, loss)
        });
        let t0 = Instant::now();
        let _ = f.compile_for(&(spec_model.clone(), spec_ids.clone()))?;
        println!(
            "  AOT compiled SGD train step in {:.2}s (zero HBM used)",
            t0.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let adamw_fn = if do_adamw {
        let cfg_t = cfg.clone();
        let f = jit(
            move |(mut m, mut opt, ids): (Gemma4Model, AdamW<Gemma4Model>, Tensor)| {
                let (loss, grads) =
                    value_and_grad(|p: Gemma4Model| p.forward_loss(&cfg_t, &ids), &m);
                opt.step(&mut m, &grads);
                (m, opt, loss)
            },
        );
        let t0 = Instant::now();
        let opt_spec = AdamW::spec_for_with_fp8_mode(&spec_model, fp8_mode).betas(0.9, 0.95);
        let _ = f.compile_for(&(spec_model.clone(), opt_spec, spec_ids.clone()))?;
        println!(
            "  AOT compiled full AdamW ({:?}) train step in {:.2}s (zero HBM used)",
            fp8_mode,
            t0.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let eff_fn = if do_efficient_train {
        let cfg_t = cfg.clone();
        let f = jit(
            move |(mut m, mut opt, ids): (Gemma4Model, EfficientAdamW<Gemma4Model>, Tensor)| {
                let (loss, grads) =
                    opt.value_and_grad(|p: Gemma4Model| p.forward_loss(&cfg_t, &ids), &m);
                opt.step(&mut m, &grads);
                (m, opt, loss)
            },
        );
        let t0 = Instant::now();
        let opt_spec = EfficientAdamW::spec_for_with_fp8_mode(&spec_model, lr, eff_rank, fp8_mode)
            .update_proj_gap(update_gap)
            .power_iters(power_iters)
            .scale(eff_scale)
            .betas(0.9, 0.95);
        let _ = f.compile_for(&(spec_model.clone(), opt_spec, spec_ids.clone()))?;
        println!(
            "  AOT compiled efficient train step (rank={}, gap={}, {:?}) in {:.2}s (zero HBM used)",
            eff_rank,
            update_gap,
            fp8_mode,
            t0.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    let t_init = Instant::now();
    let cfg_i = cfg.clone();
    let init_fn = jit(move |(): ()| Gemma4Model::init(&cfg_i));
    let mut model = Some(init_fn.call(())?);
    println!(
        "  initialized {:.2}B weights in {:.2}s",
        tot_p as f64 / 1e9,
        t_init.elapsed().as_secs_f64()
    );

    let tokens_per_step = batch * seq_len;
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
        println!("  loaded {} real tokens from {}", v.len(), path);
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
        println!(
            "  streamed {} real tokens from Hugging Face dataset {}",
            v.len(),
            repo
        );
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
    let batch_at = |step: usize| -> Tensor {
        let start = (step * tokens_per_step) % token_stream.len();
        let mut buf = Vec::with_capacity(tokens_per_step);
        for i in 0..tokens_per_step {
            buf.push(token_stream[(start + i) % token_stream.len()]);
        }
        Tensor::from_i32(&buf, &[batch, seq_len])
    };
    let ids = batch_at(0);

    if let Some(ref fwd_fn) = fwd_fn {
        let mref = model.as_ref().unwrap();
        let t_warm = Instant::now();
        let w = fwd_fn.call((mref.clone(), ids.clone()))?;
        let wv = w.item_f32()?;
        assert!(wv.is_finite(), "non-finite output: {wv}");
        println!(
            "  forward warmup: {:.4}s (checksum={:.6})",
            t_warm.elapsed().as_secs_f64(),
            wv
        );

        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let out = fwd_fn.call((mref.clone(), ids.clone()))?;
            let _ = out.item_f32()?;
            times.push(t0.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        println!(
            "  forward median ({} runs): {:.4}s ({:.1} tok/s)",
            runs,
            med,
            (batch * seq_len) as f64 / med
        );
    }

    if let Some(train_fn) = train_fn {
        let mut cur_m = if adamw_fn.is_none() && eff_fn.is_none() {
            model.take().unwrap()
        } else {
            model.as_ref().unwrap().clone()
        };
        let t_warm = Instant::now();
        let (next_m, loss0_t) = train_fn.call((cur_m, ids.clone()))?;
        let loss0 = loss0_t.item_f32()?;
        assert!(loss0.is_finite(), "non-finite SGD loss: {loss0}");
        cur_m = next_m;
        println!(
            "  SGD train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let mut times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for _ in 0..runs {
            let t0 = Instant::now();
            let (nm, lt) = train_fn.call((cur_m, ids.clone()))?;
            last_loss = lt.item_f32()?;
            times.push(t0.elapsed().as_secs_f64());
            cur_m = nm;
        }
        drop(cur_m);
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        println!(
            "  SGD train median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6})",
            runs,
            med,
            (batch * seq_len) as f64 / med,
            last_loss
        );
    }

    if let Some(adamw_fn) = adamw_fn {
        let mut cur_m = if eff_fn.is_none() {
            model.take().unwrap()
        } else {
            model.as_ref().unwrap().clone()
        };
        let opt_init =
            jit(move |m: Gemma4Model| AdamW::with_fp8_mode(&m, lr, fp8_mode).betas(0.9, 0.95));
        let mut cur_opt = opt_init.call(cur_m.clone())?;
        let t_warm = Instant::now();
        let (nm, no, lt) = adamw_fn.call((cur_m, cur_opt, batch_at(0)))?;
        let loss0 = lt.item_f32()?;
        assert!(loss0.is_finite(), "non-finite AdamW loss: {loss0}");
        cur_m = nm;
        cur_opt = no;
        println!(
            "  full AdamW train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let mut times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for step in 0..runs {
            if warmup > 0 {
                let cur_lr = jacobi::optim::warmup_cosine(lr, step + 1, warmup, runs + 1);
                cur_opt.set_lr(cur_lr);
            }
            let b_ids = batch_at(step + 1);
            let t0 = Instant::now();
            let (nm, no, lt) = adamw_fn.call((cur_m, cur_opt, b_ids))?;
            last_loss = lt.item_f32()?;
            times.push(t0.elapsed().as_secs_f64());
            cur_m = nm;
            cur_opt = no;
        }
        drop(cur_m);
        drop(cur_opt);
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        println!(
            "  full AdamW train median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6} -> {:.6})",
            runs,
            med,
            (batch * seq_len) as f64 / med,
            loss0,
            last_loss
        );
    }

    if let Some(eff_fn) = eff_fn {
        let mut cur_m = model.take().unwrap();
        let opt_init = jit(move |m: Gemma4Model| {
            EfficientAdamW::with_fp8_mode(&m, lr, eff_rank, fp8_mode)
                .update_proj_gap(update_gap)
                .power_iters(power_iters)
                .scale(eff_scale)
                .betas(0.9, 0.95)
        });
        let mut cur_opt = opt_init.call(cur_m.clone())?;
        let eff_gb = cur_opt.state_bytes() as f64 / 1e9;
        let full_gb = EfficientAdamW::dense_adamw_bytes_for_mode(&cur_m, fp8_mode) as f64 / 1e9;
        let eff_mom_gb = cur_opt.moment_state_bytes() as f64 / 1e9;
        let full_mom_gb = EfficientAdamW::dense_adamw_bytes(&cur_m) as f64 / 1e9;
        let saved_pct = (1.0 - eff_gb / full_gb.max(1e-9)) * 100.0;
        let mom_saved_pct = (1.0 - eff_mom_gb / full_mom_gb.max(1e-9)) * 100.0;
        println!(
            "  EfficientAdamW (rank={}, gap={}, {:?}) total state: {:.2} GB vs {:.2} GB ({:.1}% saved); moments only: {:.2} GB vs {:.2} GB ({:.1}% saved)",
            eff_rank,
            update_gap,
            fp8_mode,
            eff_gb,
            full_gb,
            saved_pct,
            eff_mom_gb,
            full_mom_gb,
            mom_saved_pct
        );

        let t_warm = Instant::now();
        let (nm, no, lt) = eff_fn.call((cur_m, cur_opt, batch_at(0)))?;
        let loss0 = lt.item_f32()?;
        assert!(
            loss0.is_finite(),
            "non-finite efficient train loss: {loss0}"
        );
        cur_m = nm;
        cur_opt = no;
        println!(
            "  efficient train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let mut times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for step in 0..runs {
            if warmup > 0 {
                let cur_lr = jacobi::optim::warmup_cosine(lr, step + 1, warmup, runs + 1);
                cur_opt.set_lr(cur_lr);
            }
            let b_ids = batch_at(step + 1);
            let t0 = Instant::now();
            let (nm, no, lt) = eff_fn.call((cur_m, cur_opt, b_ids))?;
            last_loss = lt.item_f32()?;
            times.push(t0.elapsed().as_secs_f64());
            cur_m = nm;
            cur_opt = no;
        }
        drop(cur_m);
        drop(cur_opt);
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        println!(
            "  efficient train (rank={}, gap={}) median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6} -> {:.6})",
            eff_rank,
            update_gap,
            runs,
            med,
            (batch * seq_len) as f64 / med,
            loss0,
            last_loss
        );
    }

    if do_rollout {
        let mref = model.as_ref().unwrap();
        let kv_dt = if args.iter().any(|a| a == "--bf16-kv") {
            Dtype::BF16
        } else {
            nn::default_kv_cache_dtype()
        };
        let rope_r = RoPE::new(cfg.head_dim, (prompt_len + rollout_len + 16).max(64));
        let cfg_r = cfg.clone();
        let rollout_batch = batch * rollout_group;
        let rollout_fn = jit(move |(m, prompt_ids): (Gemma4Model, Tensor)| {
            let init_cache = nn::RolloutKvCache::new_sliding_window(
                cfg_r.num_hidden_layers,
                batch,
                cfg_r.num_key_value_heads,
                sliding_window,
                cfg_r.head_dim,
                kv_dt,
            );
            let zero = Tensor::scalar_i32(0);
            let (prefill_logits, prefill_cache) =
                m.forward_step_cached(&cfg_r, &rope_r, &prompt_ids, &zero, init_cache, use_sage);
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
                    let (step_logits, next_c) =
                        m.forward_step_cached(&cfg_r, &rope_r, tok, pos, c, use_sage);
                    let next_tok = step_logits.argmax_axis(1);
                    let lp = Tensor::zeros(&[rollout_batch, 1]);
                    (next_tok.unsqueeze(1), lp, next_c)
                },
            );
            gen_toks
        });
        let prompt_ids = Tensor::from_i32(
            &token_stream[..(batch * prompt_len).min(token_stream.len())]
                .iter()
                .cycle()
                .take(batch * prompt_len)
                .copied()
                .collect::<Vec<_>>(),
            &[batch, prompt_len],
        );
        let t_warm = Instant::now();
        let w_toks = rollout_fn.call((mref.clone(), prompt_ids.clone()))?;
        let _ = w_toks.to_f32().mean().item()?;
        println!(
            "  rollout warmup (prompt={}, decode={}, batch={}x{}={}, Sage={}, window={}, kv={:?}): {:.4}s",
            prompt_len,
            rollout_len,
            batch,
            rollout_group,
            rollout_batch,
            use_sage,
            sliding_window,
            kv_dt,
            t_warm.elapsed().as_secs_f64()
        );
        let mut r_times = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            let out = rollout_fn.call((mref.clone(), prompt_ids.clone()))?;
            let _ = out.to_f32().mean().item()?;
            r_times.push(t0.elapsed().as_secs_f64());
        }
        r_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = r_times[r_times.len() / 2];
        println!(
            "  rollout median ({} runs): {:.4}s ({:.1} tok/s across {} sequences x {} tokens, prompt={}, Sage={}, window={})",
            runs,
            med,
            (rollout_batch * rollout_len) as f64 / med,
            rollout_batch,
            rollout_len,
            prompt_len,
            use_sage,
            sliding_window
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
