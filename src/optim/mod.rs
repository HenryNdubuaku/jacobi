//! Stateful optimizers, FP8/FP4 parameter update strategies, gradient clipping, EMA, and LR schedules.

mod efficient;
mod muon;
mod schedules;
mod standard;

use crate::ir::graph::Dtype;
use crate::tensor::Tensor;

pub use efficient::{EfficientAdamLeaf, EfficientAdamW};
pub use muon::Muon;
pub use schedules::{
    clip_grad_norm, clip_grad_norm_with_norm, clip_grad_value, cosine_decay, global_norm,
    linear_warmup, one_cycle, step_decay, warmup_cosine, wsd_cosine_schedule, wsd_schedule,
};
pub use standard::{Adam, AdamW, Ema, RMSprop, Sgd};

/// Strategy for updating FP8 (`F8E4M3FN`, `F8E5M2`) and FP4 (`F4E2M1FN`) parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fp8UpdateMode {
    /// Keep an FP32 master weight copy per low-precision leaf (`+4 bytes/param`).
    #[default]
    MasterF32,
    /// Keep a BF16 master weight copy per low-precision leaf (`+2 bytes/param`).
    MasterBf16,
    /// Apply unbiased stochastic rounding directly to FP8/FP4 (`0 extra bytes/param`).
    StochasticRounding,
}

impl Fp8UpdateMode {
    /// Master weight dtype for this mode, or `None` when using stochastic rounding.
    pub fn master_dtype(self) -> Option<Dtype> {
        match self {
            Fp8UpdateMode::MasterF32 => Some(Dtype::F32),
            Fp8UpdateMode::MasterBf16 => Some(Dtype::BF16),
            Fp8UpdateMode::StochasticRounding => None,
        }
    }

    /// Extra master-weight bytes per FP8/FP4 parameter for this mode.
    pub fn master_bytes_per_param(self) -> usize {
        self.master_dtype().map_or(0, Dtype::byte_size)
    }
}

impl crate::module::Module for Fp8UpdateMode {
    fn flatten(&self, _out: &mut Vec<Tensor>) {}

    fn unflatten(&self, _leaves: &mut std::slice::Iter<'_, Tensor>) -> crate::error::Result<Self> {
        Ok(*self)
    }
}

/// Unbiased stochastic rounding of an `f32` tensor into `target_dtype` (FP8 or FP4).
pub fn stochastic_round(x_f32: &Tensor, target_dtype: Dtype) -> Tensor {
    if !target_dtype.is_fp8_or_fp4() {
        return x_f32.cast(target_dtype);
    }
    let lim = target_dtype.max_finite();
    let clamped = x_f32.clamp(-lim, lim);
    let (mantissa_eps, min_normal, min_subnormal) = match target_dtype {
        Dtype::F8E4M3FN => (0.125f64, 1.0 / 64.0, 1.0 / 512.0),
        Dtype::F8E5M2 => (0.25f64, 1.0 / 16384.0, 1.0 / 65536.0),
        Dtype::F4E2M1FN => (0.5f64, 1.0, 0.5),
        _ => return clamped.cast(target_dtype),
    };
    let abs_x = clamped.abs();
    let inv_ln2 = 1.0 / std::f64::consts::LN_2;
    let binade = (abs_x.max_scalar(min_normal).log() * inv_ln2).floor();
    let ulp = ((binade * std::f64::consts::LN_2).exp() * mantissa_eps).max_scalar(min_subnormal);
    let noise = crate::rng::rand_uniform(&clamped.shape(), -0.5, 0.5) * ulp;
    (clamped + noise).clamp(-lim, lim).cast(target_dtype)
}

pub(crate) fn init_master_leaf(p: &Tensor, mode: Fp8UpdateMode) -> Option<Tensor> {
    if !p.dtype().is_fp8_or_fp4() {
        return None;
    }
    mode.master_dtype().map(|dt| p.to_f32().cast(dt))
}

pub(crate) fn spec_master_leaf(p: &Tensor, mode: Fp8UpdateMode) -> Option<Tensor> {
    if !p.dtype().is_fp8_or_fp4() {
        return None;
    }
    mode.master_dtype().map(|dt| Tensor::spec(&p.shape(), dt))
}

pub(crate) fn finalize_param_update(
    next_p32: Tensor,
    p_dt: Dtype,
    mode: Fp8UpdateMode,
    has_master: bool,
) -> (Tensor, Option<Tensor>) {
    if p_dt.is_fp8_or_fp4() {
        let lim = p_dt.max_finite();
        let clamped = next_p32.clamp(-lim, lim);
        match mode {
            Fp8UpdateMode::StochasticRounding => (stochastic_round(&clamped, p_dt), None),
            Fp8UpdateMode::MasterF32 | Fp8UpdateMode::MasterBf16 => {
                let next_m = if has_master {
                    mode.master_dtype().map(|dt| clamped.cast(dt))
                } else {
                    None
                };
                (clamped.cast(p_dt), next_m)
            }
        }
    } else {
        (next_p32.cast(p_dt), None)
    }
}
