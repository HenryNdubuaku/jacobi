//! Gemma-4-E4B (7.4B total / 4.6B effective) end-to-end training & inference benchmark in pure Rust.
//!
//! Architecture faithfully matches `google/gemma-4-E4B`:
//! - 42 stacked Transformer layers (`hidden_size = 2560`, `intermediate_size = 10240`, GeGLU)
//! - Grouped-Query Attention (`num_attention_heads = 8`, `num_key_value_heads = 2`, `head_dim = 256`)
//!   with QK-Norm, RoPE, and FlashAttention
//! - 4-norm Pre+Post RMSNorm per layer (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`)
//! - Per-Layer Embeddings (`ple_dim = 256`, `vocab_size = 262,144`) fused with model projection and
//!   per-layer GeLU gating into every decoder block
//! - Tied `262,144`-vocab embedding / LM head with final logit softcapping (`30.0`)
//! - Single-level `for_loop(42)` for O(1) graph size and automatic `vjp_checkpointed_while` backward
//! - Native FP8 (`F8E4M3FN`) Tensor Core training with Full `AdamW` or `EfficientAdamW`
//!
//! Run a compact CPU smoke test:
//! ```sh
//! cargo run --release --example gemma4_e4b -- --small --fp8 --adamw --efficient-train
//! ```
//!
//! Run full Gemma-4-E4B on a single B200 / H200 GPU:
//! ```sh
//! cargo run --release --example gemma4_e4b -- --fp8 --batch 32 --seq 512 --efficient-train --rank 32
//! ```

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
    native_fp8_dot: bool,
}

impl Gemma4Config {
    fn e4b(use_fp8: bool, native_fp8_dot: bool) -> Self {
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
            native_fp8_dot,
        }
    }

    fn small(use_fp8: bool, native_fp8_dot: bool) -> Self {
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
            native_fp8_dot,
        }
    }

    fn effective_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let l = self.num_hidden_layers as u64;
        let qd = (self.num_attention_heads * self.head_dim) as u64;
        let kvd = (self.num_key_value_heads * self.head_dim) as u64;
        let emb = self.vocab_size as u64 * h; // tied embed + lm_head
        let attn = l * (h * qd + h * kvd * 2 + qd * h);
        let mlp = l * 3 * h * self.intermediate_size as u64;
        let ple_gate = l * 2 * h * self.ple_dim as u64;
        let ple_model_proj = h * l * self.ple_dim as u64;
        emb + attn + mlp + ple_gate + ple_model_proj
    }

    fn total_params(&self) -> u64 {
        let ple_table = self.vocab_size as u64 * self.num_hidden_layers as u64 * self.ple_dim as u64;
        self.effective_params() + ple_table
    }
}

#[module]
#[derive(Clone)]
struct Gemma4Model {
    // Tied token embedding & LM head `[V, H]`
    embed_w: Tensor,
    // Gemma 4 Per-Layer Embedding table `[V, L * ple_dim]` and model projection `[H, L * ple_dim]`
    ple_embed_w: Tensor,
    ple_model_proj: Tensor,
    ple_proj_norm_g: Tensor,
    final_norm_g: Tensor,
    // Stacked per-layer weights `[L, ...]`
    input_norm_g: Tensor,
    q_norm_g: Tensor,
    k_norm_g: Tensor,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    post_attn_norm_g: Tensor,
    pre_ff_norm_g: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    post_ff_norm_g: Tensor,
    ple_gate_w: Tensor,
    ple_proj_w: Tensor,
    ple_post_norm_g: Tensor,
}

fn rms_norm(x: &Tensor, gamma: &Tensor, eps: f64) -> Tensor {
    let xf = x.to_f32();
    let last = xf.ndim() - 1;
    let var = (&xf * &xf).mean_axis(last).unsqueeze(last);
    let normed = &xf * (var + eps).rsqrt();
    (&normed * gamma).cast(x.dtype())
}

fn softcap(x: &Tensor, cap: f64) -> Tensor {
    let xf = x.to_f32();
    ((&xf / cap).tanh() * cap).cast(x.dtype())
}

impl Gemma4Model {
    fn spec(cfg: &Gemma4Config) -> Self {
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let w_dt = if cfg.use_fp8 { Dtype::F8E4M3FN } else { Dtype::BF16 };

        Self {
            embed_w: Tensor::spec(&[cfg.vocab_size, h], Dtype::BF16),
            ple_embed_w: Tensor::spec(&[cfg.vocab_size, l * cfg.ple_dim], w_dt),
            ple_model_proj: Tensor::spec(&[h, l * cfg.ple_dim], w_dt),
            ple_proj_norm_g: Tensor::spec(&[cfg.ple_dim], Dtype::F32),
            final_norm_g: Tensor::spec(&[h], Dtype::F32),
            input_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            q_norm_g: Tensor::spec(&[l, cfg.head_dim], Dtype::F32),
            k_norm_g: Tensor::spec(&[l, cfg.head_dim], Dtype::F32),
            wq: Tensor::spec(&[l, h, qd], w_dt),
            wk: Tensor::spec(&[l, h, kvd], w_dt),
            wv: Tensor::spec(&[l, h, kvd], w_dt),
            wo: Tensor::spec(&[l, qd, h], w_dt),
            post_attn_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            pre_ff_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            w_gate: Tensor::spec(&[l, h, cfg.intermediate_size], w_dt),
            w_up: Tensor::spec(&[l, h, cfg.intermediate_size], w_dt),
            w_down: Tensor::spec(&[l, cfg.intermediate_size, h], w_dt),
            post_ff_norm_g: Tensor::spec(&[l, h], Dtype::F32),
            ple_gate_w: Tensor::spec(&[l, h, cfg.ple_dim], w_dt),
            ple_proj_w: Tensor::spec(&[l, cfg.ple_dim, h], w_dt),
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
        let w_dt = if cfg.use_fp8 { Dtype::F8E4M3FN } else { Dtype::BF16 };

        Self {
            embed_w: (Tensor::randn(&[cfg.vocab_size, h]) * 0.02).to_bf16(),
            ple_embed_w: (Tensor::randn(&[cfg.vocab_size, l * cfg.ple_dim]) * 0.02).cast(w_dt),
            ple_model_proj: (Tensor::randn(&[h, l * cfg.ple_dim]) * scale).cast(w_dt),
            ple_proj_norm_g: Tensor::ones(&[cfg.ple_dim]),
            final_norm_g: Tensor::ones(&[h]),
            input_norm_g: Tensor::ones(&[l, h]),
            q_norm_g: Tensor::ones(&[l, cfg.head_dim]),
            k_norm_g: Tensor::ones(&[l, cfg.head_dim]),
            wq: (Tensor::randn(&[l, h, qd]) * scale).cast(w_dt),
            wk: (Tensor::randn(&[l, h, kvd]) * scale).cast(w_dt),
            wv: (Tensor::randn(&[l, h, kvd]) * scale).cast(w_dt),
            wo: (Tensor::randn(&[l, qd, h]) * (1.0 / (qd as f64).sqrt())).cast(w_dt),
            post_attn_norm_g: Tensor::ones(&[l, h]),
            pre_ff_norm_g: Tensor::ones(&[l, h]),
            w_gate: (Tensor::randn(&[l, h, cfg.intermediate_size]) * scale).cast(w_dt),
            w_up: (Tensor::randn(&[l, h, cfg.intermediate_size]) * scale).cast(w_dt),
            w_down: (Tensor::randn(&[l, cfg.intermediate_size, h]) * mlp_scale).cast(w_dt),
            post_ff_norm_g: Tensor::ones(&[l, h]),
            ple_gate_w: (Tensor::randn(&[l, h, cfg.ple_dim]) * scale).cast(w_dt),
            ple_proj_w: (Tensor::randn(&[l, cfg.ple_dim, h]) * ple_scale).cast(w_dt),
            ple_post_norm_g: Tensor::ones(&[l, h]),
        }
    }

    fn lin(&self, cfg: &Gemma4Config, inp: &Tensor, w: &Tensor) -> Tensor {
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

        let in_g = self.input_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let qn_g = self.q_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let kn_g = self.k_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wq = self.wq.dynamic_slice(layer_idx, 1).squeeze(0);
        let wk = self.wk.dynamic_slice(layer_idx, 1).squeeze(0);
        let wv = self.wv.dynamic_slice(layer_idx, 1).squeeze(0);
        let wo = self.wo.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_a_g = self.post_attn_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        // 1. Pre-norm -> GQA Attention with QK-Norm + RoPE + FlashAttention -> Post-norm
        let h_in = rms_norm(x, &in_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let q = self
            .lin(cfg, &h_in, &wq)
            .reshape(&[b, t, cfg.num_attention_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = self
            .lin(cfg, &h_in, &wk)
            .reshape(&[b, t, cfg.num_key_value_heads, cfg.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = self
            .lin(cfg, &h_in, &wv)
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

        // 2. Pre-FF norm -> GeGLU MLP -> Post-FF norm
        let pre_f_g = self.pre_ff_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        let wg = self.w_gate.dynamic_slice(layer_idx, 1).squeeze(0);
        let wu = self.w_up.dynamic_slice(layer_idx, 1).squeeze(0);
        let wd = self.w_down.dynamic_slice(layer_idx, 1).squeeze(0);
        let post_f_g = self.post_ff_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);

        let f_in = rms_norm(&x, &pre_f_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        let gate = self.lin(cfg, &f_in, &wg).gelu();
        let up = self.lin(cfg, &f_in, &wu);
        let mlp = self.lin(cfg, &(gate * up), &wd).reshape(&[b, t, h]);
        let x = &x + &rms_norm(&mlp, &post_f_g, cfg.rms_norm_eps);

        // 3. Gemma 4 Per-Layer Embedding (PLE) residual gating
        let ple_g = self.ple_gate_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let ple_p = self.ple_proj_w.dynamic_slice(layer_idx, 1).squeeze(0);
        let ple_n = self.ple_post_norm_g.dynamic_slice(layer_idx, 1).squeeze(0);
        // ple_all has shape `[L, B * T, ple_dim]`
        let ple_l = ple_all.dynamic_slice(layer_idx, 1).squeeze(0); // [B * T, ple_dim]
        let x_flat = x.reshape(&[b * t, h]);
        let ple_gate = self.lin(cfg, &x_flat, &ple_g).gelu();
        let ple_out = self.lin(cfg, &(ple_gate * ple_l), &ple_p).reshape(&[b, t, h]);
        &x + &rms_norm(&ple_out, &ple_n, cfg.rms_norm_eps)
    }

    fn forward(&self, cfg: &Gemma4Config, token_ids: &Tensor) -> Tensor {
        let shape = token_ids.shape();
        let (b, t) = (shape[0], shape[1]);
        let h = cfg.hidden_size;
        let l = cfg.num_hidden_layers;

        // Scaled token embedding (`sqrt(H)` Gemma convention)
        let h0 = &self.embed_w.take(token_ids) * (h as f64).sqrt();

        // Gemma 4 Per-Layer Embeddings: combine token PLE lookup with projected h0 -> `[L, B*T, ple_dim]`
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

        // Single-level O(1)-graph `for_loop(42)` -> automatic `vjp_checkpointed_while`
        let h_final = for_loop(l, h0, |layer_idx, st| {
            self.run_layer(cfg, &rope, &ple_all, &layer_idx, &st)
        });

        let h_norm = rms_norm(&h_final, &self.final_norm_g, cfg.rms_norm_eps).reshape(&[b * t, h]);
        // Tied LM head (`embed_w^T`) -> final logit softcap (30.0)
        let logits = h_norm
            .matmul(&self.embed_w.transpose())
            .reshape(&[b, t, cfg.vocab_size]);
        softcap(&logits, cfg.final_logit_softcapping)
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let small = args.iter().any(|a| a == "--small");
    let use_fp8 = args.iter().any(|a| a == "--fp8");
    let do_train = args.iter().any(|a| a == "--train");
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
        .unwrap_or(if small { 16 } else { 512 });
    let batch: usize = args
        .windows(2)
        .find(|w| w[0] == "--batch")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(if small { 2 } else { 16 });
    let runs: usize = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(5);

    let bname = backend_name()?;
    let native_fp8_dot = matches!(bname.as_str(), "cuda" | "tpu");
    let cfg = if small {
        Gemma4Config::small(use_fp8, native_fp8_dot)
    } else {
        Gemma4Config::e4b(use_fp8, native_fp8_dot)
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
        let f = jit(move |(m, ids): (Gemma4Model, Tensor)| {
            let logits = m.forward(&cfg_f, &ids);
            logits.to_f32().mean()
        });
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
            let (loss, grads) = value_and_grad(
                |p: Gemma4Model| {
                    let logits = p.forward(&cfg_t, &ids).to_f32();
                    (&logits * &logits).mean()
                },
                &m,
            );
            let next = jacobi::module_zip_map(&m, &grads, |p, g| {
                let p_dt = p.dtype();
                let u = p.to_f32() - g.to_f32() * 1e-4;
                if p_dt.is_fp8_or_fp4() {
                    let lim = p_dt.max_finite();
                    u.clamp(-lim, lim).cast(p_dt)
                } else {
                    u.cast(p_dt)
                }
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
        let f = jit(move |(mut m, mut opt, ids): (Gemma4Model, AdamW<Gemma4Model>, Tensor)| {
            let (loss, grads) = value_and_grad(
                |p: Gemma4Model| {
                    let logits = p.forward(&cfg_t, &ids).to_f32();
                    (&logits * &logits).mean()
                },
                &m,
            );
            opt.step(&mut m, &grads);
            (m, opt, loss)
        });
        let t0 = Instant::now();
        let opt_spec = AdamW::spec_for(&spec_model);
        let _ = f.compile_for(&(spec_model.clone(), opt_spec, spec_ids.clone()))?;
        println!(
            "  AOT compiled full AdamW train step in {:.2}s (zero HBM used)",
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
                let (loss, grads) = opt.value_and_grad(
                    |p: Gemma4Model| {
                        let logits = p.forward(&cfg_t, &ids).to_f32();
                        (&logits * &logits).mean()
                    },
                    &m,
                );
                opt.step(&mut m, &grads);
                (m, opt, loss)
            },
        );
        let t0 = Instant::now();
        let opt_spec = EfficientAdamW::spec_for(&spec_model, 1e-4, eff_rank);
        let _ = f.compile_for(&(spec_model.clone(), opt_spec, spec_ids.clone()))?;
        println!(
            "  AOT compiled efficient train step (rank={}) in {:.2}s (zero HBM used)",
            eff_rank,
            t0.elapsed().as_secs_f64()
        );
        Some(f)
    } else {
        None
    };

    // Initialize weights directly on device
    let t_init = Instant::now();
    let cfg_i = cfg.clone();
    let init_fn = jit(move |(): ()| Gemma4Model::init(&cfg_i));
    let mut model = Some(init_fn.call(())?);
    println!(
        "  initialized {:.2}B weights in {:.2}s",
        tot_p as f64 / 1e9,
        t_init.elapsed().as_secs_f64()
    );

    let tokens_host: Vec<i32> = (0..(batch * seq_len))
        .map(|i| ((i * 131 + 7) % cfg.vocab_size) as i32)
        .collect();
    let ids = Tensor::from_i32(&tokens_host, &[batch, seq_len]);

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
        let opt_init = jit(|m: Gemma4Model| AdamW::new(&m, 1e-4));
        let mut cur_opt = opt_init.call(cur_m.clone())?;
        let t_warm = Instant::now();
        let (nm, no, lt) = adamw_fn.call((cur_m, cur_opt, ids.clone()))?;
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
        for _ in 0..runs {
            let t0 = Instant::now();
            let (nm, no, lt) = adamw_fn.call((cur_m, cur_opt, ids.clone()))?;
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
            "  full AdamW train median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6})",
            runs,
            med,
            (batch * seq_len) as f64 / med,
            last_loss
        );
    }

    if let Some(eff_fn) = eff_fn {
        let mut cur_m = model.take().unwrap();
        let opt_init = jit(move |m: Gemma4Model| EfficientAdamW::new(&m, 1e-4, eff_rank));
        let mut cur_opt = opt_init.call(cur_m.clone())?;
        let eff_gb = cur_opt.state_bytes() as f64 / 1e9;
        let full_gb = EfficientAdamW::dense_adamw_bytes(&cur_m) as f64 / 1e9;
        let saved_pct = (1.0 - eff_gb / full_gb.max(1e-9)) * 100.0;
        println!(
            "  EfficientAdamW (rank={}) state: {:.2} GB vs {:.2} GB full AdamW ({:.1}% saved)",
            eff_rank, eff_gb, full_gb, saved_pct
        );

        let t_warm = Instant::now();
        let (nm, no, lt) = eff_fn.call((cur_m, cur_opt, ids.clone()))?;
        let loss0 = lt.item_f32()?;
        assert!(loss0.is_finite(), "non-finite efficient train loss: {loss0}");
        cur_m = nm;
        cur_opt = no;
        println!(
            "  efficient train warmup: {:.4}s, loss={:.6}",
            t_warm.elapsed().as_secs_f64(),
            loss0
        );

        let mut times = Vec::with_capacity(runs);
        let mut last_loss = loss0;
        for _ in 0..runs {
            let t0 = Instant::now();
            let (nm, no, lt) = eff_fn.call((cur_m, cur_opt, ids.clone()))?;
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
            "  efficient train (rank={}) median ({} runs): {:.4}s ({:.1} tok/s, loss={:.6})",
            eff_rank,
            runs,
            med,
            (batch * seq_len) as f64 / med,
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
