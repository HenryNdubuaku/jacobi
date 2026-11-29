//! Core neural network building blocks: linear, LoRA, normalization, embeddings, and dropout.

use jacobi_macros::module;

use super::layer_norm;
use crate::ir::graph::Dtype;
use crate::rng::{InitRng, with_default_rng};
use crate::tensor::Tensor;

/// Dense affine projection `y = x @ w + b`.
#[module]
#[derive(Debug)]
pub struct Linear {
    /// Weight matrix of shape `[in_features, out_features]`.
    pub w: Tensor,
    /// Bias vector of shape `[out_features]`.
    pub b: Tensor,
}

impl Linear {
    /// Creates a `Linear` layer with Glorot-uniform weights and zero bias using the default RNG.
    pub fn new(in_features: usize, out_features: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, in_features, out_features))
    }

    /// Creates a `Linear` layer initialized from an explicit [`InitRng`].
    pub fn with_rng(rng: &mut InitRng, in_features: usize, out_features: usize) -> Self {
        Self {
            w: rng.glorot_uniform(in_features, out_features),
            b: Tensor::zeros(&[out_features]),
        }
    }

    /// Applies `x @ self.w + self.b` along the last axis of `x`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.w) + &self.b
    }
}

/// Low-Rank Adaptation (LoRA) wrapper over a frozen [`Linear`] base layer.
///
/// Only the low-rank factors `a` and `b` are exposed as trainable [`crate::Module`] leaves.
#[derive(Debug, Clone)]
pub struct LoraLinear {
    /// Frozen base weight matrix `[in_features, out_features]`.
    pub base_w: Tensor,
    /// Frozen base bias `[out_features]`.
    pub base_b: Tensor,
    /// Trainable down-projection matrix `[in_features, rank]`.
    pub a: Tensor,
    /// Trainable up-projection matrix `[rank, out_features]` (zero-initialized).
    pub b: Tensor,
    /// LoRA scaling numerator `alpha`.
    pub alpha: f64,
    /// Adapter bottleneck rank `r`.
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
    /// Wraps `base` with trainable rank-`rank` LoRA adapters scaled by `alpha / rank`.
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

    /// Returns the LoRA scaling factor `alpha / rank`.
    pub fn scale(&self) -> f64 {
        self.alpha / self.rank.max(1) as f64
    }

    /// Evaluates the frozen base projection plus the scaled low-rank delta `(x @ a @ b) * scale`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let base_out = x.matmul(&self.base_w.detach()) + &self.base_b.detach();
        let delta = x.matmul(&self.a).matmul(&self.b) * self.scale();
        base_out + delta
    }

    /// Folds the LoRA adapter into `base_w` and returns a standard [`Linear`] layer.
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

/// Layer normalization over the last axis with learnable `gain` and `bias`.
#[module]
#[derive(Debug)]
pub struct LayerNorm {
    /// Learnable scale parameter `[dim]`.
    pub gain: Tensor,
    /// Learnable shift parameter `[dim]`.
    pub bias: Tensor,
    /// Variance stabilization epsilon (default `1e-5`).
    pub eps: f64,
}

impl LayerNorm {
    /// Creates a `LayerNorm` with unit gain, zero bias, and `eps = 1e-5`.
    pub fn new(dim: usize) -> Self {
        Self {
            gain: Tensor::ones(&[dim]),
            bias: Tensor::zeros(&[dim]),
            eps: 1e-5,
        }
    }

    /// Sets the numerical stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Normalizes `x` along its last dimension.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        layer_norm(x, &self.gain, &self.bias, self.eps)
    }
}

/// Root-Mean-Square normalization over the last axis with learnable `gain`.
#[module]
#[derive(Debug)]
pub struct RmsNorm {
    /// Learnable scale parameter `[dim]`.
    pub gain: Tensor,
    /// Variance stabilization epsilon (default `1e-5`).
    pub eps: f64,
}

impl RmsNorm {
    /// Creates an `RmsNorm` with unit gain and `eps = 1e-5`.
    pub fn new(dim: usize) -> Self {
        Self {
            gain: Tensor::ones(&[dim]),
            eps: 1e-5,
        }
    }

    /// Sets the numerical stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Applies RMS normalization along the last dimension of `x`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        super::rms_norm(x, &self.gain, self.eps)
    }
}

/// Lookup table mapping integer token IDs to dense vectors of width `embedding_dim`.
#[module]
#[derive(Debug)]
pub struct Embedding {
    /// Embedding table of shape `[num_embeddings, embedding_dim]`.
    pub w: Tensor,
}

impl Embedding {
    /// Creates an `Embedding` table initialized from `N(0, 0.02^2)`.
    pub fn new(num_embeddings: usize, embedding_dim: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, num_embeddings, embedding_dim))
    }

    /// Creates an `Embedding` table using an explicit [`InitRng`].
    pub fn with_rng(rng: &mut InitRng, num_embeddings: usize, embedding_dim: usize) -> Self {
        Self {
            w: rng.normal(&[num_embeddings, embedding_dim], 0.02),
        }
    }

    /// Gathers embedding vectors for integer index tensor `ids`.
    pub fn forward(&self, ids: &Tensor) -> Tensor {
        self.w.take(ids)
    }
}

/// Updated running mean and variance statistics returned by [`BatchNorm2d::forward_train`].
#[module]
#[derive(Debug)]
pub struct BatchNormStats {
    /// Updated exponential moving average of channel means `[C]`.
    pub running_mean: Tensor,
    /// Updated exponential moving average of channel variances `[C]`.
    pub running_var: Tensor,
}

/// 2D batch normalization over NHWC inputs `[N, H, W, C]`.
#[module]
#[derive(Debug)]
pub struct BatchNorm2d {
    /// Learnable per-channel scale `[C]`.
    pub weight: Tensor,
    /// Learnable per-channel bias `[C]`.
    pub bias: Tensor,
    /// Running per-channel mean `[C]` used during evaluation.
    pub running_mean: Tensor,
    /// Running per-channel variance `[C]` used during evaluation.
    pub running_var: Tensor,
    /// Exponential moving average momentum for running statistics (default `0.1`).
    pub momentum: f64,
    /// Variance stabilization epsilon (default `1e-5`).
    pub eps: f64,
}

impl BatchNorm2d {
    /// Creates a `BatchNorm2d` layer for `num_features` channels.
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

    /// Sets the running-statistics EMA momentum.
    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    /// Sets the numerical stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Normalizes using batch statistics and returns `(output, updated_stats)` for pure functional training.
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

    /// Normalizes `x` using stored `running_mean` and `running_var` (inference mode).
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

    /// Replaces `running_mean` and `running_var` with `stats`.
    pub fn apply_stats(&mut self, stats: BatchNormStats) {
        self.running_mean = stats.running_mean;
        self.running_var = stats.running_var;
    }

    /// Runs training or eval batch normalization without mutating running statistics.
    pub fn forward(&self, x: &Tensor, training: bool) -> Tensor {
        if training {
            self.forward_train(x).0
        } else {
            self.forward_eval(x)
        }
    }

    /// Runs training or eval batch normalization, updating running statistics in place when `training` is `true`.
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

/// Inverted dropout layer that zeroes elements with probability `p` during training.
#[module]
#[derive(Debug)]
pub struct Dropout {
    /// Drop probability in `[0, 1)`.
    pub p: f64,
}

impl Dropout {
    /// Creates a `Dropout` layer with drop probability `p`.
    pub fn new(p: f64) -> Self {
        Self { p }
    }

    /// Applies dropout when `training` is `true`, otherwise returns `x` unchanged.
    pub fn forward(&self, x: &Tensor, training: bool) -> Tensor {
        if training {
            super::dropout(x, self.p)
        } else {
            x.clone()
        }
    }
}

/// Group normalization over channels-last tensors `[B, ..., C]`.
#[module]
#[derive(Debug)]
pub struct GroupNorm {
    /// Learnable per-channel scale `[num_channels]`.
    pub weight: Tensor,
    /// Learnable per-channel shift `[num_channels]`.
    pub bias: Tensor,
    /// Number of channel groups.
    pub num_groups: usize,
    /// Total number of channels (must be divisible by `num_groups`).
    pub num_channels: usize,
    /// Variance stabilization epsilon (default `1e-5`).
    pub eps: f64,
}

impl GroupNorm {
    /// Creates a `GroupNorm` layer splitting `num_channels` into `num_groups` groups.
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

    /// Sets the numerical stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Applies group normalization across spatial dimensions and channels within each group.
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
