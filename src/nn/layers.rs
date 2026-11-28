use jacobi_macros::module;

use super::layer_norm;
use crate::ir::graph::Dtype;
use crate::rng::{InitRng, with_default_rng};
use crate::tensor::Tensor;

/// Fully connected linear layer: `y = x @ w + b`.
#[module]
#[derive(Debug)]
pub struct Linear {
    pub w: Tensor,
    pub b: Tensor,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, in_features, out_features))
    }

    pub fn with_rng(rng: &mut InitRng, in_features: usize, out_features: usize) -> Self {
        Self {
            w: rng.glorot_uniform(in_features, out_features),
            b: Tensor::zeros(&[out_features]),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.w) + &self.b
    }
}

/// Low-Rank Adaptation (LoRA) wrapper around a frozen [`Linear`] layer for parameter-efficient
/// post-training (SFT, DPO, GRPO, RLHF).
///
/// Only the low-rank adapters `a` and `b` are exposed as trainable [`crate::Module`] leaves, so
/// `grad`, `AdamW`, and `Muon` neither allocate optimizer state for `base_w`/`base_b` nor apply
/// weight decay to frozen base weights. Call [`LoraLinear::merge`] after training to fold the
/// adapter back into a plain [`Linear`] for zero-overhead inference or direct export to Candle
/// and Hugging Face via [`crate::HfExporter`].
#[derive(Debug, Clone)]
pub struct LoraLinear {
    pub base_w: Tensor,
    pub base_b: Tensor,
    pub a: Tensor,
    pub b: Tensor,
    pub alpha: f64,
    pub rank: usize,
}

impl crate::module::Module for LoraLinear {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        out.push(self.a.clone());
        out.push(self.b.clone());
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        let ka = if prefix.is_empty() {
            "a".to_string()
        } else {
            format!("{}.a", prefix)
        };
        let kb = if prefix.is_empty() {
            "b".to_string()
        } else {
            format!("{}.b", prefix)
        };
        out.push((ka, self.a.clone()));
        out.push((kb, self.b.clone()));
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> crate::error::Result<Self> {
        let a = leaves
            .next()
            .ok_or_else(|| crate::error::Error::msg("missing LoraLinear.a leaf"))?
            .clone();
        let b = leaves
            .next()
            .ok_or_else(|| crate::error::Error::msg("missing LoraLinear.b leaf"))?
            .clone();
        Ok(Self {
            base_w: self.base_w.clone(),
            base_b: self.base_b.clone(),
            a,
            b,
            alpha: self.alpha,
            rank: self.rank,
        })
    }
}

impl LoraLinear {
    /// Wrap an existing [`Linear`] layer with a LoRA adapter of rank `rank` and scaling `alpha`.
    ///
    /// Initializes `a` with Kaiming uniform and `b` with zeros so the initial forward output is
    /// identical to `base`.
    pub fn from_linear(base: Linear, rank: usize, alpha: f64) -> Self {
        let shape = base.w.shape();
        let (in_f, out_f) = (shape[0], shape[1]);
        let dtype = base.w.dtype();
        let r = rank.max(1);
        let mut a = crate::rng::kaiming_uniform(&[in_f, r]);
        let mut b = Tensor::zeros(&[r, out_f]);
        if dtype != Dtype::F32 && dtype.is_float() {
            a = a.to_dtype(dtype);
            b = b.to_dtype(dtype);
        }
        Self {
            base_w: base.w,
            base_b: base.b,
            a,
            b,
            alpha,
            rank: r,
        }
    }

    pub fn scale(&self) -> f64 {
        self.alpha / self.rank.max(1) as f64
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let base_out = x.matmul(&self.base_w.detach()) + &self.base_b.detach();
        let delta = x.matmul(&self.a).matmul(&self.b) * self.scale();
        base_out + delta
    }

    /// Fold the trained LoRA adapter into the base weights, returning a plain [`Linear`].
    pub fn merge(&self) -> Linear {
        let delta_w = self.a.matmul(&self.b) * self.scale();
        let merged_w = if delta_w.dtype() != self.base_w.dtype() {
            &self.base_w + delta_w.to_dtype(self.base_w.dtype())
        } else {
            &self.base_w + delta_w
        };
        Linear {
            w: merged_w,
            b: self.base_b.clone(),
        }
    }
}

/// Layer normalization over the last axis.
#[module]
#[derive(Debug)]
pub struct LayerNorm {
    pub gain: Tensor,
    pub bias: Tensor,
    pub eps: f64,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            gain: Tensor::ones(&[dim]),
            bias: Tensor::zeros(&[dim]),
            eps: 1e-5,
        }
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        layer_norm(x, &self.gain, &self.bias, self.eps)
    }
}

/// RMS normalization over the last axis.
#[module]
#[derive(Debug)]
pub struct RmsNorm {
    pub gain: Tensor,
    pub eps: f64,
}

impl RmsNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            gain: Tensor::ones(&[dim]),
            eps: 1e-5,
        }
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let rank = x.ndim();
        if rank == 0 {
            return x * &self.gain;
        }
        let orig_dtype = x.dtype();
        let x32 = if orig_dtype.is_low_precision() {
            x.to_f32()
        } else {
            x.clone()
        };
        let g32 = if self.gain.dtype().is_low_precision() {
            self.gain.to_f32()
        } else {
            self.gain.clone()
        };
        let last = rank - 1;
        let ms = (&x32 * &x32).mean_axis(last).unsqueeze(last);
        let out = x32 * (ms + self.eps).rsqrt() * g32;
        if orig_dtype.is_low_precision() {
            out.to_dtype(orig_dtype)
        } else {
            out
        }
    }
}

/// Lookup table mapping integer token IDs to dense vectors.
#[module]
#[derive(Debug)]
pub struct Embedding {
    pub w: Tensor,
}

impl Embedding {
    pub fn new(num_embeddings: usize, embedding_dim: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, num_embeddings, embedding_dim))
    }

    pub fn with_rng(rng: &mut InitRng, num_embeddings: usize, embedding_dim: usize) -> Self {
        Self {
            w: rng.normal(&[num_embeddings, embedding_dim], 0.02),
        }
    }

    pub fn forward(&self, ids: &Tensor) -> Tensor {
        self.w.take(ids)
    }
}

/// Updated running mean and variance produced by [`BatchNorm2d::forward_train`].
#[module]
#[derive(Debug)]
pub struct BatchNormStats {
    pub running_mean: Tensor,
    pub running_var: Tensor,
}

/// 2D Batch Normalization (`NHWC` layout) with functional running-statistic updates.
///
/// Computes batch mean/variance over `[N, H, W]` in `f32` automatically when given low-precision
/// inputs. Running stats are always detached so optimizer updates never corrupt them.
#[module]
#[derive(Debug)]
pub struct BatchNorm2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub momentum: f64,
    pub eps: f64,
}

impl BatchNorm2d {
    pub fn new(num_features: usize) -> Self {
        Self {
            weight: Tensor::ones(&[num_features]),
            bias: Tensor::zeros(&[num_features]),
            running_mean: Tensor::zeros(&[num_features]),
            running_var: Tensor::ones(&[num_features]),
            momentum: 0.1,
            eps: 1e-5,
        }
    }

    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Functional training forward pass returning `(normalized_output, updated_running_stats)`.
    pub fn forward_train(&self, x: &Tensor) -> (Tensor, BatchNormStats) {
        let orig_dtype = x.dtype();
        let x32 = if orig_dtype.is_low_precision() {
            x.to_f32()
        } else {
            x.clone()
        };
        let w32 = if self.weight.dtype().is_low_precision() {
            self.weight.to_f32()
        } else {
            self.weight.clone()
        };
        let b32 = if self.bias.dtype().is_low_precision() {
            self.bias.to_f32()
        } else {
            self.bias.clone()
        };
        let rm32 = if self.running_mean.dtype().is_low_precision() {
            self.running_mean.to_f32()
        } else {
            self.running_mean.clone()
        };
        let rv32 = if self.running_var.dtype().is_low_precision() {
            self.running_var.to_f32()
        } else {
            self.running_var.clone()
        };

        let mean = x32.mean_axes(&[0, 1, 2]);
        let diff = &x32 - &mean;
        let var = (&diff * &diff).mean_axes(&[0, 1, 2]);
        let norm = diff * (&var + self.eps).rsqrt();
        let out = norm * w32 + b32;
        let out = if orig_dtype.is_low_precision() {
            out.to_dtype(orig_dtype)
        } else {
            out
        };

        let m = self.momentum;
        let next_rm = ((&rm32 * (1.0 - m)) + (&mean * m)).detach();
        let next_rv = ((&rv32 * (1.0 - m)) + (&var * m)).detach();
        let next_rm = if self.running_mean.dtype() != next_rm.dtype() {
            next_rm.to_dtype(self.running_mean.dtype())
        } else {
            next_rm
        };
        let next_rv = if self.running_var.dtype() != next_rv.dtype() {
            next_rv.to_dtype(self.running_var.dtype())
        } else {
            next_rv
        };
        (
            out,
            BatchNormStats {
                running_mean: next_rm,
                running_var: next_rv,
            },
        )
    }

    /// Inference forward pass using stored `running_mean` and `running_var`.
    pub fn forward_eval(&self, x: &Tensor) -> Tensor {
        let orig_dtype = x.dtype();
        let x32 = if orig_dtype.is_low_precision() {
            x.to_f32()
        } else {
            x.clone()
        };
        let w32 = if self.weight.dtype().is_low_precision() {
            self.weight.to_f32()
        } else {
            self.weight.clone()
        };
        let b32 = if self.bias.dtype().is_low_precision() {
            self.bias.to_f32()
        } else {
            self.bias.clone()
        };
        let rm32 = if self.running_mean.dtype().is_low_precision() {
            self.running_mean.to_f32()
        } else {
            self.running_mean.clone()
        };
        let rv32 = if self.running_var.dtype().is_low_precision() {
            self.running_var.to_f32()
        } else {
            self.running_var.clone()
        };
        let out = (x32 - rm32) * (rv32 + self.eps).rsqrt() * w32 + b32;
        if orig_dtype.is_low_precision() {
            out.to_dtype(orig_dtype)
        } else {
            out
        }
    }

    /// Apply updated running statistics produced by [`Self::forward_train`].
    pub fn apply_stats(&mut self, stats: BatchNormStats) {
        self.running_mean = stats.running_mean;
        self.running_var = stats.running_var;
    }

    /// Functional forward pass selecting batch stats (`training = true`) or running stats (`false`).
    pub fn forward(&self, x: &Tensor, training: bool) -> Tensor {
        if training {
            self.forward_train(x).0
        } else {
            self.forward_eval(x)
        }
    }

    /// Mutable convenience forward pass that updates `running_mean` and `running_var` in place
    /// when `training == true`.
    pub fn forward_mut(&mut self, x: &Tensor, training: bool) -> Tensor {
        if training {
            let (out, stats) = self.forward_train(x);
            self.apply_stats(stats);
            out
        } else {
            self.forward_eval(x)
        }
    }
}

/// Inverted dropout layer (stateless config, uses implicit RNG).
#[module]
#[derive(Debug)]
pub struct Dropout {
    pub p: f64,
}

impl Dropout {
    pub fn new(p: f64) -> Self {
        Self { p }
    }

    pub fn forward(&self, x: &Tensor, training: bool) -> Tensor {
        if training {
            super::dropout(x, self.p)
        } else {
            x.clone()
        }
    }
}

/// Group Normalization (channels-last `[B, ..., C]` layout).
///
/// Splits the channel axis `C` into `num_groups` groups and normalizes each group over spatial
/// dimensions and group channels in `f32` automatically when inputs are low-precision.
#[module]
#[derive(Debug)]
pub struct GroupNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub num_groups: usize,
    pub num_channels: usize,
    pub eps: f64,
}

impl GroupNorm {
    pub fn new(num_groups: usize, num_channels: usize) -> Self {
        assert!(
            num_groups > 0 && num_channels % num_groups == 0,
            "GroupNorm num_channels ({}) must be divisible by num_groups ({})",
            num_channels,
            num_groups
        );
        Self {
            weight: Tensor::ones(&[num_channels]),
            bias: Tensor::zeros(&[num_channels]),
            num_groups,
            num_channels,
            eps: 1e-5,
        }
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let shape = x.shape();
        if shape.len() < 2 || shape[shape.len() - 1] != self.num_channels {
            return Tensor::from_error(crate::error::Error::msg(format!(
                "GroupNorm expects [B, ..., {}], got {:?}",
                self.num_channels, shape
            )));
        }
        let orig_dtype = x.dtype();
        let x32 = if orig_dtype.is_low_precision() {
            x.to_f32()
        } else {
            x.clone()
        };
        let w32 = if self.weight.dtype().is_low_precision() {
            self.weight.to_f32()
        } else {
            self.weight.clone()
        };
        let b32 = if self.bias.dtype().is_low_precision() {
            self.bias.to_f32()
        } else {
            self.bias.clone()
        };
        let batch = shape[0];
        let spatial: usize = shape[1..shape.len() - 1].iter().product::<usize>().max(1);
        let g = self.num_groups;
        let cpg = self.num_channels / g;
        let grouped = x32.reshape(&[batch, spatial, g, cpg]);
        let mean = grouped.mean_axes(&[1, 3]).reshape(&[batch, 1, g, 1]);
        let diff = &grouped - &mean;
        let var = (&diff * &diff)
            .mean_axes(&[1, 3])
            .reshape(&[batch, 1, g, 1]);
        let norm = (diff * (var + self.eps).rsqrt()).reshape(&shape);
        let out = norm * w32 + b32;
        if orig_dtype.is_low_precision() {
            out.to_dtype(orig_dtype)
        } else {
            out
        }
    }
}
