//! Experiment: `efficient_grad()` + `EfficientAdamW` (low-rank factorized gradients, mean, and
//! variance) vs full-rank `grad()` + `AdamW` across a deep MLP and a 4-layer Transformer LM.
//!
//! Run with:
//!   cargo run --release --example efficient_grad

use std::time::Instant;

use jacobi::nn::{Linear, RmsNorm};
use jacobi::optim::{AdamW, EfficientAdamW};
use jacobi::prelude::*;

#[module]
struct DeepMlp {
    l1: Linear,
    l2: Linear,
    l3: Linear,
    l4: Linear,
}

impl DeepMlp {
    fn new(hidden: usize) -> Self {
        Self {
            l1: Linear::new(1, hidden),
            l2: Linear::new(hidden, hidden),
            l3: Linear::new(hidden, hidden),
            l4: Linear::new(hidden, 1),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h1 = self.l1.forward(x).tanh();
        let h2 = self.l2.forward(&h1).tanh();
        let h3 = self.l3.forward(&h2).tanh();
        self.l4.forward(&h3)
    }
}

#[module]
struct TransformerBlock {
    norm1: RmsNorm,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    norm2: RmsNorm,
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl TransformerBlock {
    fn new(d: usize, d_ff: usize) -> Self {
        Self {
            norm1: RmsNorm::new(d),
            wq: Linear::new(d, d),
            wk: Linear::new(d, d),
            wv: Linear::new(d, d),
            wo: Linear::new(d, d),
            norm2: RmsNorm::new(d),
            w1: Linear::new(d, d_ff),
            w2: Linear::new(d_ff, d),
            w3: Linear::new(d, d_ff),
        }
    }

    fn forward(&self, x: &Tensor, mask: &Tensor, n_heads: usize) -> Tensor {
        let shape = x.shape();
        let (b, s, d) = (shape[0], shape[1], shape[2]);
        let hd = d / n_heads;
        let h = self.norm1.forward(x);
        let q = self
            .wq
            .forward(&h)
            .reshape(&[b, s, n_heads, hd])
            .permute(&[0, 2, 1, 3]);
        let k = self
            .wk
            .forward(&h)
            .reshape(&[b, s, n_heads, hd])
            .permute(&[0, 2, 1, 3]);
        let v = self
            .wv
            .forward(&h)
            .reshape(&[b, s, n_heads, hd])
            .permute(&[0, 2, 1, 3]);
        let scale = 1.0 / (hd as f64).sqrt();
        let scores = q.matmul(&k.permute(&[0, 1, 3, 2])) * scale + mask;
        let attn = scores.softmax().matmul(&v);
        let ctx = attn.permute(&[0, 2, 1, 3]).reshape(&[b, s, d]);
        let x = x + self.wo.forward(&ctx);

        let h2 = self.norm2.forward(&x);
        let ffn = self
            .w2
            .forward(&(self.w1.forward(&h2).silu() * self.w3.forward(&h2)));
        &x + &ffn
    }
}

#[module]
struct MiniTransformer {
    embed: Tensor,
    blocks: Vec<TransformerBlock>,
    norm_f: RmsNorm,
    lm_head: Linear,
}

impl MiniTransformer {
    fn new(vocab: usize, d: usize, d_ff: usize, n_layers: usize) -> Self {
        let blocks = (0..n_layers)
            .map(|_| TransformerBlock::new(d, d_ff))
            .collect();
        Self {
            embed: randn(&[vocab, d]) * 0.02,
            blocks,
            norm_f: RmsNorm::new(d),
            lm_head: Linear::new(d, vocab),
        }
    }

    fn forward(&self, tokens: &Tensor, mask: &Tensor, n_heads: usize) -> Tensor {
        let mut x = self.embed.take(tokens);
        for blk in &self.blocks {
            x = blk.forward(&x, mask, n_heads);
        }
        self.lm_head.forward(&self.norm_f.forward(&x))
    }
}

fn param_bytes<M: Module>(m: &M) -> usize {
    jacobi::leaves(m)
        .iter()
        .map(|t| t.numel() * t.dtype().byte_size())
        .sum()
}

fn run_mlp_experiment() -> Result<()> {
    let hidden = 1024;
    let steps = 150;
    let lr = 3e-3;
    let n = 1024;

    let x_vec: Vec<f32> = (0..n)
        .map(|i| -std::f32::consts::PI + 2.0 * std::f32::consts::PI * (i as f32) / (n as f32))
        .collect();
    let y_vec: Vec<f32> = x_vec
        .iter()
        .map(|&v| v.sin() + 0.5 * (3.0 * v).cos() + 0.25 * (5.0 * v).sin())
        .collect();
    let x = Tensor::from_f32(&x_vec, &[n, 1]);
    let y = Tensor::from_f32(&y_vec, &[n, 1]);

    manual_seed(42);
    let base_model = DeepMlp::new(hidden);
    let p_mb = param_bytes(&base_model) as f64 / (1024.0 * 1024.0);
    let loss_fn = |m: &DeepMlp| -> Tensor {
        let diff = m.forward(&x) - &y;
        (&diff * &diff).mean()
    };
    let loss0 = loss_fn(&base_model).item()?;

    println!(
        "=== Experiment 1: 4-Layer Deep MLP (1-{hidden}-{hidden}-{hidden}-1, {p_mb:.2} MB weights, {steps} steps) ==="
    );
    println!("Initial MSE loss: {loss0:.4}");
    println!(
        "{:<34} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Method", "Grad MB", "Opt MB", "RAM Saved", "Final Loss", "Time"
    );

    // 1. Baseline: full-rank grad + AdamW
    {
        manual_seed(42);
        let model = DeepMlp::new(hidden);
        let opt = AdamW::new(&model, lr).weight_decay(0.0);
        let train = jit(|(m, o): (DeepMlp, AdamW<DeepMlp>)| {
            for_loop(steps, (m, o), |_, (mut m, mut o)| {
                let (_, g) = value_and_grad(|p| loss_fn(&p), &m);
                o.step(&mut m, &g);
                (m, o)
            })
        });
        let t0 = Instant::now();
        let (m_out, _) = train.call((model, opt))?;
        let dt = t0.elapsed().as_secs_f64();
        let final_loss = loss_fn(&m_out).item()?;
        let g_mb = p_mb;
        let o_mb = 2.0 * p_mb;
        println!(
            "{:<34} {:>9.2}M {:>9.2}M {:>9.1}% {:>10.4} {:>9.2}s",
            "Full-rank grad + AdamW", g_mb, o_mb, 0.0, final_loss, dt
        );
    }

    // 2. Low-rank efficient_grad + EfficientAdamW across ranks & variance modes
    for &(rank, sub_var) in &[
        (128, false),
        (64, false),
        (64, true),
        (32, false),
        (32, true),
        (16, false),
    ] {
        manual_seed(42);
        let model = DeepMlp::new(hidden);
        let opt = if sub_var {
            EfficientAdamW::subspace_variance(&model, lr, rank).weight_decay(0.0)
        } else {
            EfficientAdamW::new(&model, lr, rank).weight_decay(0.0)
        };
        let (_, sample_g) = opt.value_and_grad(|p| loss_fn(&p), &model);
        let g_mb = sample_g.memory_bytes() as f64 / (1024.0 * 1024.0);
        let o_mb = opt.state_bytes() as f64 / (1024.0 * 1024.0);
        let full_non_weight = 3.0 * p_mb;
        let saved_pct = (1.0 - (g_mb + o_mb) / full_non_weight) * 100.0;

        let train = jit(move |(m, o): (DeepMlp, EfficientAdamW<DeepMlp>)| {
            for_loop(steps, (m, o), |_, (mut m, mut o)| {
                let (_, g) = o.value_and_grad(|p| loss_fn(&p), &m);
                o.step(&mut m, &g);
                (m, o)
            })
        });
        let t0 = Instant::now();
        let (m_out, _) = train.call((model, opt))?;
        let dt = t0.elapsed().as_secs_f64();
        let final_loss = loss_fn(&m_out).item()?;
        let label = if sub_var {
            format!("efficient_grad r={rank:<3} + SubVar")
        } else {
            format!("efficient_grad r={rank:<3} + EffAdamW")
        };
        println!(
            "{:<34} {:>9.2}M {:>9.2}M {:>9.1}% {:>10.4} {:>9.2}s",
            label, g_mb, o_mb, saved_pct, final_loss, dt
        );
    }
    Ok(())
}

fn run_transformer_experiment() -> Result<()> {
    let vocab = 256;
    let d = 512;
    let d_ff = 1536;
    let n_layers = 4;
    let n_heads = 8;
    let batch = 4;
    let seq = 64;
    let steps = 40;
    let lr = 2e-3;

    // Synthetic structured sequence pattern (copy + modular arithmetic) so the LM actually learns!
    let mut tok_in = vec![0i32; batch * seq];
    let mut tok_tgt = vec![0i32; batch * seq];
    for b in 0..batch {
        for s in 0..seq {
            let v = ((b * 13 + s * 7 + (s / 4) * 19) % vocab) as i32;
            let nxt = ((b * 13 + (s + 1) * 7 + ((s + 1) / 4) * 19) % vocab) as i32;
            tok_in[b * seq + s] = v;
            tok_tgt[b * seq + s] = nxt;
        }
    }
    let tokens = Tensor::from_i32(&tok_in, &[batch, seq]);
    let targets = Tensor::from_i32(&tok_tgt, &[batch * seq]);
    let mut mask_vec = vec![0.0f32; seq * seq];
    for i in 0..seq {
        for j in (i + 1)..seq {
            mask_vec[i * seq + j] = -1e9;
        }
    }
    let mask = Tensor::from_f32(&mask_vec, &[1, 1, seq, seq]);

    manual_seed(7);
    let base_model = MiniTransformer::new(vocab, d, d_ff, n_layers);
    let p_mb = param_bytes(&base_model) as f64 / (1024.0 * 1024.0);
    let loss_fn = |m: &MiniTransformer| -> Tensor {
        let logits = m
            .forward(&tokens, &mask, n_heads)
            .reshape(&[batch * seq, vocab]);
        jacobi::nn::cross_entropy(&logits, &targets)
    };
    let loss0 = loss_fn(&base_model).item()?;

    println!(
        "\n=== Experiment 2: {n_layers}-Layer Transformer LM (d={d}, ff={d_ff}, {p_mb:.2} MB weights, {steps} steps) ==="
    );
    println!("Initial Cross-Entropy loss: {loss0:.4}");
    println!(
        "{:<34} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Method", "Grad MB", "Opt MB", "RAM Saved", "Final Loss", "Time"
    );

    // 1. Baseline full-rank AdamW
    {
        manual_seed(7);
        let model = MiniTransformer::new(vocab, d, d_ff, n_layers);
        let opt = AdamW::new(&model, lr);
        let train = jit(|(m, o): (MiniTransformer, AdamW<MiniTransformer>)| {
            for_loop(steps, (m, o), |_, (mut m, mut o)| {
                let (_, g) = value_and_grad(|p| loss_fn(&p), &m);
                o.step(&mut m, &g);
                (m, o)
            })
        });
        let t0 = Instant::now();
        let (m_out, _) = train.call((model, opt))?;
        let dt = t0.elapsed().as_secs_f64();
        let final_loss = loss_fn(&m_out).item()?;
        println!(
            "{:<34} {:>9.2}M {:>9.2}M {:>9.1}% {:>10.4} {:>9.2}s",
            "Full-rank grad + AdamW",
            p_mb,
            2.0 * p_mb,
            0.0,
            final_loss,
            dt
        );
    }

    // 2. Low-rank efficient_grad + EfficientAdamW
    for &(rank, sub_var) in &[
        (128, false),
        (64, false),
        (64, true),
        (32, false),
        (32, true),
    ] {
        manual_seed(7);
        let model = MiniTransformer::new(vocab, d, d_ff, n_layers);
        let opt = if sub_var {
            EfficientAdamW::subspace_variance(&model, lr, rank)
        } else {
            EfficientAdamW::new(&model, lr, rank)
        };
        let (_, sample_g) = opt.value_and_grad(|p| loss_fn(&p), &model);
        let g_mb = sample_g.memory_bytes() as f64 / (1024.0 * 1024.0);
        let o_mb = opt.state_bytes() as f64 / (1024.0 * 1024.0);
        let saved_pct = (1.0 - (g_mb + o_mb) / (3.0 * p_mb)) * 100.0;

        let train = jit(
            move |(m, o): (MiniTransformer, EfficientAdamW<MiniTransformer>)| {
                for_loop(steps, (m, o), |_, (mut m, mut o)| {
                    let (_, g) = o.value_and_grad(|p| loss_fn(&p), &m);
                    o.step(&mut m, &g);
                    (m, o)
                })
            },
        );
        let t0 = Instant::now();
        let (m_out, _) = train.call((model, opt))?;
        let dt = t0.elapsed().as_secs_f64();
        let final_loss = loss_fn(&m_out).item()?;
        let label = if sub_var {
            format!("efficient_grad r={rank:<3} + SubVar")
        } else {
            format!("efficient_grad r={rank:<3} + EffAdamW")
        };
        println!(
            "{:<34} {:>9.2}M {:>9.2}M {:>9.1}% {:>10.4} {:>9.2}s",
            label, g_mb, o_mb, saved_pct, final_loss, dt
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    println!("Backend: {}", jacobi::backend_name()?);
    run_mlp_experiment()?;
    run_transformer_experiment()?;
    Ok(())
}
