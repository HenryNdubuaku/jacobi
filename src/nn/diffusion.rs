use crate::error::Error;
use crate::rng::randn;
use crate::tensor::Tensor;

/// Sinusoidal Fourier timestep embedding `[B] -> [B, dim]` for diffusion and flow models.
pub fn timestep_embedding(timesteps: &Tensor, dim: usize, max_period: f64) -> Tensor {
    if dim == 0 {
        return Tensor::from_error(Error::msg("timestep_embedding dim must be > 0"));
    }
    let t = timesteps.to_f32().reshape(&[timesteps.numel(), 1]);
    let half = dim / 2;
    let idx = Tensor::arange(0.0, half as f64, 1.0).reshape(&[1, half]);
    let freqs = (&idx * (-(max_period.ln()) / half.max(1) as f64)).exp();
    let args = t.matmul(&freqs);
    let mut emb = Tensor::concat(&[&args.cos(), &args.sin()], 1);
    if dim % 2 == 1 {
        let pad = Tensor::zeros(&[timesteps.numel(), 1]);
        emb = Tensor::concat(&[&emb, &pad], 1);
    }
    emb
}

/// Adaptive LayerNorm modulation `x * (1 + scale) + shift` (DiT / Flux AdaLN).
///
/// Broadcasts `[B, D]` conditioning across `[B, T, D]` sequence tensors automatically.
pub fn modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Tensor {
    let (sh, sc) = if x.ndim() == 3 && shift.ndim() == 2 {
        (shift.unsqueeze(1), scale.unsqueeze(1))
    } else {
        (shift.clone(), scale.clone())
    };
    let dt = x.dtype();
    let sh = if sh.dtype() != dt {
        sh.to_dtype(dt)
    } else {
        sh
    };
    let sc = if sc.dtype() != dt {
        sc.to_dtype(dt)
    } else {
        sc
    };
    x * (&sc + 1.0) + sh
}

/// Apply an AdaLN-Zero residual block `x + gate * f(modulate(norm(x), shift, scale))`.
pub fn ada_ln_zero(
    x: &Tensor,
    normed_x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
    gate: &Tensor,
    block_fn: impl FnOnce(&Tensor) -> Tensor,
) -> Tensor {
    let h = modulate(normed_x, shift, scale);
    let out = block_fn(&h);
    let g = if x.ndim() == 3 && gate.ndim() == 2 {
        gate.unsqueeze(1)
    } else {
        gate.clone()
    };
    let g = if g.dtype() != out.dtype() {
        g.to_dtype(out.dtype())
    } else {
        g
    };
    x + out * g
}

/// Patchify NCHW images `[B, C, H, W]` into sequence tokens `[B, (H/P)*(W/P), P*P*C]`.
pub fn patchify_2d(x: &Tensor, patch_size: usize) -> Tensor {
    let s = x.shape();
    if s.len() != 4 {
        return Tensor::from_error(Error::msg(format!(
            "patchify_2d expects 4D [B, C, H, W], got {:?}",
            s
        )));
    }
    let (b, c, h, w) = (s[0], s[1], s[2], s[3]);
    if patch_size == 0 || h % patch_size != 0 || w % patch_size != 0 {
        return Tensor::from_error(Error::msg(format!(
            "patchify_2d: H={} W={} must be divisible by patch_size={}",
            h, w, patch_size
        )));
    }
    let (gh, gw) = (h / patch_size, w / patch_size);
    x.reshape(&[b, c, gh, patch_size, gw, patch_size])
        .permute(&[0, 2, 4, 3, 5, 1])
        .reshape(&[b, gh * gw, patch_size * patch_size * c])
}

/// Unpatchify sequence tokens `[B, (H/P)*(W/P), P*P*C]` back into NCHW images `[B, C, H, W]`.
pub fn unpatchify_2d(
    tokens: &Tensor,
    patch_size: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> Tensor {
    let s = tokens.shape();
    if s.len() != 3 {
        return Tensor::from_error(Error::msg(format!(
            "unpatchify_2d expects 3D [B, N, P*P*C], got {:?}",
            s
        )));
    }
    let (gh, gw) = (height / patch_size, width / patch_size);
    let b = s[0];
    tokens
        .reshape(&[b, gh, gw, patch_size, patch_size, channels])
        .permute(&[0, 5, 1, 3, 2, 4])
        .reshape(&[b, channels, height, width])
}

/// Apply 2D axial rotary position embeddings to `[B, H, grid_h * grid_w, D]` (requires `D % 4 == 0`).
pub fn rope_2d(x: &Tensor, grid_h: usize, grid_w: usize, base: f64) -> Tensor {
    let s = x.shape();
    if s.len() != 4 {
        return Tensor::from_error(Error::msg(format!(
            "rope_2d expects 4D [B, H, N, D], got {:?}",
            s
        )));
    }
    let (n, d) = (s[2], s[3]);
    if n != grid_h * grid_w || d % 4 != 0 {
        return Tensor::from_error(Error::msg(format!(
            "rope_2d expects N == grid_h*grid_w ({}*{}) and D % 4 == 0 (got N={}, D={})",
            grid_h, grid_w, n, d
        )));
    }
    let half_d = d / 2;
    let quarter = d / 4;
    let y_idx = Tensor::arange(0.0, grid_h as f64, 1.0)
        .reshape(&[grid_h, 1])
        .broadcast_to(&[grid_h, grid_w])
        .reshape(&[n, 1]);
    let x_idx = Tensor::arange(0.0, grid_w as f64, 1.0)
        .reshape(&[1, grid_w])
        .broadcast_to(&[grid_h, grid_w])
        .reshape(&[n, 1]);
    let freq_idx = Tensor::arange(0.0, quarter as f64, 1.0).reshape(&[1, quarter]);
    let inv_freq = (&freq_idx * (-2.0 * base.ln() / half_d as f64)).exp();

    let ay = y_idx.matmul(&inv_freq);
    let ax = x_idx.matmul(&inv_freq);
    let dt = x.dtype();
    let (cy, sy) = (ay.cos().to_dtype(dt), ay.sin().to_dtype(dt));
    let (cx, sx) = (ax.cos().to_dtype(dt), ax.sin().to_dtype(dt));

    let xy = x.slice_axis(3, 0, half_d);
    let xx = x.slice_axis(3, half_d, d);
    let (y1, y2) = (
        xy.slice_axis(3, 0, quarter),
        xy.slice_axis(3, quarter, half_d),
    );
    let (x1, x2) = (
        xx.slice_axis(3, 0, quarter),
        xx.slice_axis(3, quarter, half_d),
    );

    let ry1 = &y1 * &cy - &y2 * &sy;
    let ry2 = &y1 * &sy + &y2 * &cy;
    let rx1 = &x1 * &cx - &x2 * &sx;
    let rx2 = &x1 * &sx + &x2 * &cx;
    Tensor::concat(&[&ry1, &ry2, &rx1, &rx2], 3)
}

/// Sample SD3/Flux logit-normal timesteps `sigmoid(mean + std * N(0, 1))` in `(0, 1)` with shape `[batch]`.
pub fn logit_normal_timesteps(batch: usize, mean: f64, std: f64) -> Tensor {
    let z = randn(&[batch]) * std + mean;
    super::sigmoid(&z)
}

/// Linear rectified-flow interpolation `x_t = (1 - t) * x0 + t * x1` where `t` has shape `[B]`.
pub fn flow_matching_interpolate(x0: &Tensor, x1: &Tensor, t: &Tensor) -> Tensor {
    let mut t_shape = vec![1usize; x0.ndim()];
    t_shape[0] = t.numel();
    let tb = t.to_dtype(x0.dtype()).reshape(&t_shape);
    x0 * (1.0 - &tb) + x1 * tb
}

/// Conditional Flow Matching (rectified flow) velocity MSE loss `||v_pred - (x1 - x0)||^2`.
pub fn flow_matching_loss(
    v_pred: &Tensor,
    x0: &Tensor,
    x1: &Tensor,
    weights: Option<&Tensor>,
) -> Tensor {
    let target = x1.to_f32() - x0.to_f32();
    let diff = v_pred.to_f32() - target;
    let sq = &diff * &diff;
    match weights {
        Some(w) => {
            let mut w_shape = vec![1usize; sq.ndim()];
            w_shape[0] = w.numel();
            let wb = w.to_f32().reshape(&w_shape);
            (sq * wb).mean()
        }
        None => sq.mean(),
    }
}

/// Cosine or linear DDPM/DDIM noise schedule for diffusion training and sampling.
#[derive(Debug, Clone)]
pub struct NoiseSchedule {
    pub num_steps: usize,
    pub alpha_bars: Tensor,
}

impl NoiseSchedule {
    /// Linear beta schedule from `beta_start` to `beta_end` over `num_steps`.
    pub fn linear(num_steps: usize, beta_start: f64, beta_end: f64) -> Self {
        let mut ab = Vec::with_capacity(num_steps);
        let mut prod = 1.0f64;
        for i in 0..num_steps {
            let frac = if num_steps > 1 {
                i as f64 / (num_steps - 1) as f64
            } else {
                0.0
            };
            let beta = beta_start + frac * (beta_end - beta_start);
            prod *= 1.0 - beta;
            ab.push(prod as f32);
        }
        Self {
            num_steps,
            alpha_bars: Tensor::from_f32(&ab, &[num_steps]),
        }
    }

    /// Nichol & Dhariwal cosine `alpha_bar` schedule with offset `s` (typically `0.008`).
    pub fn cosine(num_steps: usize, s: f64) -> Self {
        let f = |t: f64| {
            (((t + s) / (1.0 + s)) * std::f64::consts::FRAC_PI_2)
                .cos()
                .powi(2)
        };
        let f0 = f(0.0);
        let mut ab = Vec::with_capacity(num_steps);
        for i in 0..num_steps {
            let t = (i + 1) as f64 / num_steps as f64;
            let val = (f(t) / f0).clamp(1e-5, 0.9999);
            ab.push(val as f32);
        }
        Self {
            num_steps,
            alpha_bars: Tensor::from_f32(&ab, &[num_steps]),
        }
    }

    /// Forward diffusion `q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise`.
    pub fn q_sample(&self, x0: &Tensor, timesteps: &Tensor, noise: &Tensor) -> Tensor {
        let ab = self
            .alpha_bars
            .take(&timesteps.to_dtype(crate::ir::graph::Dtype::I32));
        let mut shape = vec![1usize; x0.ndim()];
        shape[0] = timesteps.numel();
        let ab_b = ab.to_dtype(x0.dtype()).reshape(&shape);
        let c1 = ab_b.sqrt();
        let c2 = (1.0 - &ab_b).sqrt();
        x0 * c1 + noise * c2
    }

    /// Velocity prediction target `v = sqrt(alpha_bar_t) * noise - sqrt(1 - alpha_bar_t) * x_0`.
    pub fn v_target(&self, x0: &Tensor, timesteps: &Tensor, noise: &Tensor) -> Tensor {
        let ab = self
            .alpha_bars
            .take(&timesteps.to_dtype(crate::ir::graph::Dtype::I32));
        let mut shape = vec![1usize; x0.ndim()];
        shape[0] = timesteps.numel();
        let ab_b = ab.to_dtype(x0.dtype()).reshape(&shape);
        noise * ab_b.sqrt() - x0 * (1.0 - &ab_b).sqrt()
    }
}
