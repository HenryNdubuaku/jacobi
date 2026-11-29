use std::time::Instant;

use jacobi::nn::diffusion::{
    ada_ln_zero, flow_matching_interpolate, flow_matching_loss, logit_normal_timesteps,
    patchify_2d, rope_2d, timestep_embedding, unpatchify_2d,
};
use jacobi::nn::{LayerNorm, Linear, flash_attention, silu, swiglu};
use jacobi::prelude::*;

#[derive(Clone)]
struct DitConfig {
    image_size: usize,
    patch_size: usize,
    in_channels: usize,
    hidden_size: usize,
    num_heads: usize,
    ffn_dim: usize,
    num_layers: usize,
}

impl DitConfig {
    fn grid_size(&self) -> usize {
        self.image_size / self.patch_size
    }

    fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * self.in_channels
    }
}

#[module]
#[derive(Clone)]
struct DitBlock {
    norm1: LayerNorm,
    wqkv: Linear,
    wo: Linear,
    norm2: LayerNorm,
    w_gate_up: Linear,
    w_down: Linear,
    ada_proj: Linear,
}

impl DitBlock {
    fn new(cfg: &DitConfig) -> Self {
        let d = cfg.hidden_size;
        Self {
            norm1: LayerNorm::new(d),
            wqkv: Linear::new(d, 3 * d),
            wo: Linear::new(d, d),
            norm2: LayerNorm::new(d),
            w_gate_up: Linear::new(d, 2 * cfg.ffn_dim),
            w_down: Linear::new(cfg.ffn_dim, d),
            ada_proj: Linear::new(d, 6 * d),
        }
    }

    fn forward(&self, x: &Tensor, cond: &Tensor, cfg: &DitConfig) -> Tensor {
        let s = x.shape();
        let (b, n, d) = (s[0], s[1], s[2]);
        let hd = d / cfg.num_heads;
        let g = cfg.grid_size();

        let ada = self.ada_proj.forward(&silu(cond));
        let shift1 = ada.slice_axis(1, 0, d);
        let scale1 = ada.slice_axis(1, d, 2 * d);
        let gate1 = ada.slice_axis(1, 2 * d, 3 * d);
        let shift2 = ada.slice_axis(1, 3 * d, 4 * d);
        let scale2 = ada.slice_axis(1, 4 * d, 5 * d);
        let gate2 = ada.slice_axis(1, 5 * d, 6 * d);

        let x = ada_ln_zero(x, &self.norm1.forward(x), &shift1, &scale1, &gate1, |h| {
            let qkv = self.wqkv.forward(h);
            let q = qkv
                .slice_axis(2, 0, d)
                .reshape(&[b, n, cfg.num_heads, hd])
                .permute(&[0, 2, 1, 3]);
            let k = qkv
                .slice_axis(2, d, 2 * d)
                .reshape(&[b, n, cfg.num_heads, hd])
                .permute(&[0, 2, 1, 3]);
            let v = qkv
                .slice_axis(2, 2 * d, 3 * d)
                .reshape(&[b, n, cfg.num_heads, hd])
                .permute(&[0, 2, 1, 3]);
            let q = rope_2d(&q, g, g, 10000.0);
            let k = rope_2d(&k, g, g, 10000.0);
            let ctx = flash_attention(&q, &k, &v, false, None)
                .permute(&[0, 2, 1, 3])
                .reshape(&[b, n, d]);
            self.wo.forward(&ctx)
        });

        ada_ln_zero(&x, &self.norm2.forward(&x), &shift2, &scale2, &gate2, |h| {
            let gu = self.w_gate_up.forward(h);
            let gate = gu.slice_axis(2, 0, cfg.ffn_dim);
            let up = gu.slice_axis(2, cfg.ffn_dim, 2 * cfg.ffn_dim);
            self.w_down.forward(&swiglu(&gate, &up))
        })
    }
}

#[module]
#[derive(Clone)]
struct MiniDiT {
    patch_in: Linear,
    time_mlp1: Linear,
    time_mlp2: Linear,
    blocks: Vec<DitBlock>,
    final_norm: LayerNorm,
    patch_out: Linear,
}

impl MiniDiT {
    fn new(cfg: &DitConfig) -> Self {
        let d = cfg.hidden_size;
        let blocks = (0..cfg.num_layers).map(|_| DitBlock::new(cfg)).collect();
        Self {
            patch_in: Linear::new(cfg.patch_dim(), d),
            time_mlp1: Linear::new(d, d),
            time_mlp2: Linear::new(d, d),
            blocks,
            final_norm: LayerNorm::new(d),
            patch_out: Linear::new(d, cfg.patch_dim()),
        }
    }

    fn forward_velocity(&self, x_t: &Tensor, timesteps: &Tensor, cfg: &DitConfig) -> Tensor {
        let tokens = patchify_2d(x_t, cfg.patch_size);
        let mut h = self.patch_in.forward(&tokens);
        let t_emb = timestep_embedding(timesteps, cfg.hidden_size, 10000.0);
        let cond = self
            .time_mlp2
            .forward(&silu(&self.time_mlp1.forward(&t_emb)));
        for blk in &self.blocks {
            h = blk.forward(&h, &cond, cfg);
        }
        let out_tokens = self.patch_out.forward(&self.final_norm.forward(&h));
        unpatchify_2d(
            &out_tokens,
            cfg.patch_size,
            cfg.image_size,
            cfg.image_size,
            cfg.in_channels,
        )
    }
}

fn synthetic_images(batch: usize, channels: usize, size: usize) -> Tensor {
    let mut data = Vec::with_capacity(batch * channels * size * size);
    for b in 0..batch {
        let phase = (b as f32) * 0.7;
        for c in 0..channels {
            let freq = 1.0 + (c as f32) * 0.5;
            for y in 0..size {
                for x in 0..size {
                    let ny = (y as f32) / (size as f32) * std::f32::consts::TAU;
                    let nx = (x as f32) / (size as f32) * std::f32::consts::TAU;
                    data.push((nx * freq + phase).sin() * (ny * freq).cos());
                }
            }
        }
    }
    Tensor::from_f32(&data, &[batch, channels, size, size])
}

fn main() -> Result<()> {
    manual_seed(42);
    let cfg = DitConfig {
        image_size: 16,
        patch_size: 4,
        in_channels: 3,
        hidden_size: 64,
        num_heads: 4,
        ffn_dim: 128,
        num_layers: 2,
    };
    let batch = 8;
    let steps = 40;
    let sample_steps = 8;

    let x1 = synthetic_images(batch, cfg.in_channels, cfg.image_size);
    let model = MiniDiT::new(&cfg);
    let opt = AdamW::new(&model, 3e-3);

    let cfg_t = cfg.clone();
    let train_step = jit(
        move |(mut m, mut o, data): (MiniDiT, AdamW<MiniDiT>, Tensor)| {
            let x0 = randn(&data.shape());
            let t = logit_normal_timesteps(batch, 0.0, 1.0);
            let x_t = flow_matching_interpolate(&x0, &data, &t);
            let (loss, grads) = value_and_grad(
                |p: MiniDiT| {
                    let v_pred = p.forward_velocity(&x_t, &t, &cfg_t);
                    flow_matching_loss(&v_pred, &x0, &data, None)
                },
                &m,
            );
            o.step(&mut m, &grads);
            (m, o, loss)
        },
    );

    println!(
        "DiT Rectified Flow Matching ({}x{}x{}, patch={}, {} layers, {} params) on {}",
        cfg.in_channels,
        cfg.image_size,
        cfg.image_size,
        cfg.patch_size,
        cfg.num_layers,
        model.num_params(),
        backend_name()?
    );

    let (mut m, mut o, loss0) = train_step.call((model, opt, x1.clone()))?;
    let init_loss = loss0.item()?;
    let t0 = Instant::now();
    let mut last_loss = init_loss;
    for _ in 1..steps {
        let (nm, no, l) = train_step.call((m, o, x1.clone()))?;
        m = nm;
        o = no;
        last_loss = l.item()?;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "  train ({steps} steps): loss {init_loss:.4} -> {last_loss:.4} ({:.1} steps/s)",
        (steps - 1) as f64 / dt.max(1e-9)
    );
    assert!(last_loss.is_finite());

    let cfg_s = cfg.clone();
    let euler_sample = jit(move |(model, z0): (MiniDiT, Tensor)| {
        let dt_step = 1.0 / sample_steps as f64;
        for_loop(sample_steps, z0, |step_idx, x| {
            let t_scalar = step_idx.to_f32() * dt_step;
            let t_vec = t_scalar.reshape(&[1]).broadcast_to(&[batch]);
            let v = model.forward_velocity(&x, &t_vec, &cfg_s);
            x + v * dt_step
        })
    });

    let noise = randn(&x1.shape());
    let generated = euler_sample.call((m, noise))?;
    let gen_std = generated.std().item()?;
    println!(
        "  Euler ODE sample ({sample_steps} steps): shape {:?}, std={gen_std:.4}",
        generated.shape()
    );
    assert!(gen_std.is_finite());
    Ok(())
}
