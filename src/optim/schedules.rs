//! Gradient clipping utilities and learning-rate schedules.

use crate::module::{Module, leaves, module_map};
use crate::tensor::Tensor;

/// Computes the global L2 norm across all tensor leaves in `m` (accumulated in `f32`).
pub fn global_norm<M: Module>(m: &M) -> Tensor {
    let ls = leaves(m);
    let mut iter = ls.iter();
    let Some(first) = iter.next() else {
        return Tensor::constant(0.0, crate::ir::graph::Dtype::F32);
    };
    let f0 = first.to_f32();
    let mut sum_sq = (&f0 * &f0).sum();
    for leaf in iter {
        let f = leaf.to_f32();
        sum_sq = sum_sq + (&f * &f).sum();
    }
    sum_sq.sqrt()
}

/// Scales `grads` in place so their global L2 norm does not exceed `max_norm`, returning the
/// pre-clipping norm.
pub fn clip_grad_norm_with_norm<M: Module>(grads: &mut M, max_norm: f64) -> Tensor {
    let norm = global_norm(grads);
    let scale = (max_norm / (&norm + 1e-6)).min_scalar(1.0);
    *grads = module_map(grads, |g| (&g.to_f32() * &scale).cast(g.dtype()));
    norm
}

/// Scales `grads` in place so their global L2 norm does not exceed `max_norm`.
pub fn clip_grad_norm<M: Module>(grads: &mut M, max_norm: f64) {
    let _ = clip_grad_norm_with_norm(grads, max_norm);
}

/// Clamps every element of every gradient leaf in `grads` to `[lo, hi]`.
pub fn clip_grad_value<M: Module>(grads: &mut M, lo: f64, hi: f64) {
    *grads = module_map(grads, |g| g.clamp(lo, hi));
}

/// Linearly ramps learning rate from `0` to `lr` over `warmup_steps`, then stays at `lr`.
pub fn linear_warmup(lr: f64, step: usize, warmup_steps: usize) -> f64 {
    if warmup_steps == 0 || step >= warmup_steps {
        lr
    } else {
        lr * ((step + 1) as f64 / warmup_steps as f64)
    }
}

/// Decays `lr` by a factor of `gamma` every `step_size` steps.
pub fn step_decay(lr: f64, step: usize, step_size: usize, gamma: f64) -> f64 {
    let k = step / step_size.max(1);
    lr * gamma.powi(k as i32)
}

/// One-cycle cosine schedule peaking at `max_lr` after `pct_start` of `total_steps`.
pub fn one_cycle(max_lr: f64, step: usize, total_steps: usize, pct_start: f64) -> f64 {
    let total = total_steps.max(1);
    let clamped = step.min(total);
    let pct = pct_start.clamp(0.01, 0.99);
    let up_steps = ((total as f64) * pct).round().max(1.0) as usize;
    let initial_lr = max_lr / 25.0;
    let final_lr = initial_lr / 1e4;
    if clamped < up_steps {
        let t = clamped as f64 / up_steps as f64;
        let cos = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
        initial_lr + (max_lr - initial_lr) * cos
    } else {
        let down_steps = total.saturating_sub(up_steps).max(1);
        let t = ((clamped - up_steps) as f64 / down_steps as f64).min(1.0);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
        final_lr + (max_lr - final_lr) * cos
    }
}

/// Half-period cosine annealing from `lr` down to `0` over `total_steps`.
pub fn cosine_decay(lr: f64, step: usize, total_steps: usize) -> f64 {
    let t = (step.min(total_steps) as f64) / (total_steps.max(1) as f64);
    lr * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())
}

/// Linear warmup over `warmup_steps` followed by cosine decay to `0` over the remaining steps.
pub fn warmup_cosine(lr: f64, step: usize, warmup_steps: usize, total_steps: usize) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        lr * ((step + 1) as f64 / warmup_steps as f64)
    } else {
        cosine_decay(
            lr,
            step.saturating_sub(warmup_steps),
            total_steps.saturating_sub(warmup_steps).max(1),
        )
    }
}

/// Warmup-Stable-Decay schedule with linear warmup, flat plateau at `lr`, and linear decay to
/// `min_lr` over the final `decay_steps`.
pub fn wsd_schedule(
    lr: f64,
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
    decay_steps: usize,
    min_lr: f64,
) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        return lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    let decay_start = total_steps.saturating_sub(decay_steps).max(warmup_steps);
    if step < decay_start || decay_steps == 0 {
        return lr;
    }
    let t = ((step - decay_start) as f64 / decay_steps as f64).min(1.0);
    lr + (min_lr - lr) * t
}

/// Warmup-Stable-Decay schedule with linear warmup, flat plateau at `lr`, and cosine decay to
/// `min_lr` over the final `decay_steps`.
pub fn wsd_cosine_schedule(
    lr: f64,
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
    decay_steps: usize,
    min_lr: f64,
) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        return lr * (step as f64 / warmup_steps as f64);
    }
    let decay_start = total_steps.saturating_sub(decay_steps).max(warmup_steps);
    if step < decay_start || decay_steps == 0 {
        return lr;
    }
    let t = ((step - decay_start) as f64 / decay_steps as f64).min(1.0);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
    min_lr + (lr - min_lr) * cos
}
