mod attention;
mod conv;
mod layers;

pub use attention::{KvCache, MultiheadAttention, RoPE};
pub use conv::{Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d};
pub use layers::{
    BatchNorm2d, BatchNormStats, Dropout, Embedding, GroupNorm, LayerNorm, Linear, RmsNorm,
};

use crate::tensor::Tensor;
use crate::transform::vmap;

/// Inverted dropout: zeros elements with probability `p` and rescales kept elements by `1 / (1 - p)`.
pub fn dropout(x: &Tensor, p: f64) -> Tensor {
    crate::rng::dropout(x, p)
}

/// Sample a categorical index from a 1D logits vector via Gumbel-max.
pub fn sample(logits: &Tensor) -> Tensor {
    crate::rng::sample(logits)
}

/// Top-k categorical sampling from a 1D logits vector with temperature scaling.
pub fn sample_top_k(logits: &Tensor, k: usize, temperature: f64) -> Tensor {
    crate::rng::sample_top_k(logits, k, temperature)
}

/// Top-p (nucleus) categorical sampling from a 1D logits vector with temperature scaling.
pub fn sample_top_p(logits: &Tensor, p: f64, temperature: f64) -> Tensor {
    crate::rng::sample_top_p(logits, p, temperature)
}

pub fn relu(x: &Tensor) -> Tensor {
    x.relu()
}

pub fn gelu(x: &Tensor) -> Tensor {
    x.gelu()
}

pub fn gelu_exact(x: &Tensor) -> Tensor {
    x.gelu_exact()
}

pub fn silu(x: &Tensor) -> Tensor {
    x.silu()
}

pub fn sigmoid(x: &Tensor) -> Tensor {
    x.sigmoid()
}

pub fn log_sigmoid(x: &Tensor) -> Tensor {
    x.log_sigmoid()
}

pub fn leaky_relu(x: &Tensor, negative_slope: f64) -> Tensor {
    x.leaky_relu(negative_slope)
}

pub fn elu(x: &Tensor, alpha: f64) -> Tensor {
    x.elu(alpha)
}

pub fn softplus(x: &Tensor) -> Tensor {
    x.softplus()
}

pub fn mish(x: &Tensor) -> Tensor {
    x.mish()
}

/// SwiGLU gated activation: `silu(gate) * up`.
pub fn swiglu(gate: &Tensor, up: &Tensor) -> Tensor {
    gate.silu() * up
}

pub fn softmax(x: &Tensor) -> Tensor {
    x.softmax()
}

pub fn log_softmax(x: &Tensor) -> Tensor {
    x.log_softmax()
}

pub fn log_softmax_axis(x: &Tensor, axis: usize) -> Tensor {
    x.log_softmax_axis(axis)
}

/// Layer normalization over the last axis of any rank `>= 1` tensor.
/// Computes statistics in `f32` automatically when inputs are low-precision (`bf16`/`f16`).
pub fn layer_norm(x: &Tensor, gain: &Tensor, bias: &Tensor, eps: f64) -> Tensor {
    let orig_dtype = x.dtype();
    let x32 = if orig_dtype.is_low_precision() {
        x.to_f32()
    } else {
        x.clone()
    };
    let g32 = if gain.dtype().is_low_precision() {
        gain.to_f32()
    } else {
        gain.clone()
    };
    let b32 = if bias.dtype().is_low_precision() {
        bias.to_f32()
    } else {
        bias.clone()
    };
    let rank = x32.ndim();
    let out = if rank <= 1 {
        let mean = x32.mean();
        let d = &x32 - &mean;
        let var = (&d * &d).mean();
        d * (var + eps).rsqrt() * g32 + b32
    } else {
        let last = rank - 1;
        let mean = x32.mean_axis(last).unsqueeze(last);
        let d = &x32 - &mean;
        let var = (&d * &d).mean_axis(last).unsqueeze(last);
        d * (var + eps).rsqrt() * g32 + b32
    };
    if orig_dtype.is_low_precision() {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

/// Mean squared error loss.
pub fn mse(pred: &Tensor, target: &Tensor) -> Tensor {
    let d = pred - target;
    (&d * &d).mean()
}

/// Alias for [`mse`] (PyTorch-style `F.mse_loss`).
pub fn mse_loss(pred: &Tensor, target: &Tensor) -> Tensor {
    mse(pred, target)
}

/// Mean absolute error (L1) loss.
pub fn l1_loss(pred: &Tensor, target: &Tensor) -> Tensor {
    (pred - target).abs().mean()
}

/// Smooth L1 loss with quadratic transition threshold `beta`.
pub fn smooth_l1_loss(pred: &Tensor, target: &Tensor, beta: f64) -> Tensor {
    if beta <= 0.0 {
        return l1_loss(pred, target);
    }
    let d = pred - target;
    let abs_d = d.abs();
    let quad = (&d * &d) * (0.5 / beta);
    let lin = &abs_d - (0.5 * beta);
    Tensor::where_select(&abs_d.lt_scalar(beta), &quad, &lin).mean()
}

/// Huber loss with quadratic-to-linear threshold `delta`.
pub fn huber_loss(pred: &Tensor, target: &Tensor, delta: f64) -> Tensor {
    let d = pred - target;
    let abs_d = d.abs();
    let quad = (&d * &d) * 0.5;
    let lin = (&abs_d - (0.5 * delta)) * delta;
    Tensor::where_select(&abs_d.lt_scalar(delta), &quad, &lin).mean()
}

/// Binary cross-entropy loss from unnormalized logits and targets in `[0, 1]`.
/// Automatically upcasts low-precision inputs to `f32` for numerical stability.
pub fn bce_with_logits(logits: &Tensor, targets: &Tensor) -> Tensor {
    let l = if logits.dtype().is_low_precision() {
        logits.to_f32()
    } else {
        logits.clone()
    };
    let t = if targets.dtype() != l.dtype() {
        targets.to_dtype(l.dtype())
    } else {
        targets.clone()
    };
    (l.softplus() - &l * &t).mean()
}

/// Kullback-Leibler divergence `KL(target_probs || exp(log_probs))` summed over the last axis
/// and averaged over any leading batch dimensions.
pub fn kl_div(log_probs: &Tensor, target_probs: &Tensor) -> Tensor {
    let lp = if log_probs.dtype().is_low_precision() {
        log_probs.to_f32()
    } else {
        log_probs.clone()
    };
    let tp = if target_probs.dtype() != lp.dtype() {
        target_probs.to_dtype(lp.dtype())
    } else {
        target_probs.clone()
    };
    let safe_tp = tp.max_scalar(1e-12);
    let positive = tp.gt_scalar(0.0);
    let term = Tensor::where_select(&positive, &(&tp * &(safe_tp.log() - &lp)), &lp.zeros_like());
    let rank = term.ndim();
    if rank <= 1 {
        term.sum()
    } else {
        term.sum_axis(rank - 1).mean()
    }
}

/// Cosine similarity between `a` and `b` along `axis`, with numerical floor `eps`.
pub fn cosine_similarity(a: &Tensor, b: &Tensor, axis: usize, eps: f64) -> Tensor {
    let dot = (a * b).sum_axis(axis);
    let na = (a * a).sum_axis(axis).max_scalar(eps * eps).sqrt();
    let nb = (b * b).sum_axis(axis).max_scalar(eps * eps).sqrt();
    dot / (na * nb)
}

/// Cross-entropy loss from unnormalized logits and integer class target(s).
/// Automatically upcasts low-precision logits (`bf16`/`f16`) to `f32` for numerical stability.
pub fn cross_entropy(logits: &Tensor, target: &Tensor) -> Tensor {
    let logits_owned;
    let logits = if logits.dtype().is_low_precision() {
        logits_owned = logits.to_f32();
        &logits_owned
    } else {
        logits
    };
    if logits.ndim() == 1 {
        return logits.logsumexp() - logits.take(target);
    }
    if logits.ndim() == 2 && target.ndim() == 1 {
        return vmap(
            |(l, t): (Tensor, Tensor)| l.logsumexp() - l.take(&t),
            &(logits.clone(), target.clone()),
        )
        .mean();
    }
    let classes = *logits.shape().last().unwrap_or(&1);
    let flat_n: usize = logits.shape()[..logits.ndim().saturating_sub(1)]
        .iter()
        .product();
    let flat_logits = logits.reshape(&[flat_n, classes]);
    let flat_targets = target.reshape(&[flat_n]);
    vmap(
        |(l, t): (Tensor, Tensor)| l.logsumexp() - l.take(&t),
        &(flat_logits, flat_targets),
    )
    .mean()
}

/// Cross-entropy loss with optional `label_smoothing` in `[0, 1)` and `ignore_index` masking
/// (e.g. `Some(-100)` for padded sequence tokens).
pub fn cross_entropy_with_options(
    logits: &Tensor,
    target: &Tensor,
    label_smoothing: f64,
    ignore_index: Option<i64>,
) -> Tensor {
    let logits_owned;
    let logits = if logits.dtype().is_low_precision() {
        logits_owned = logits.to_f32();
        &logits_owned
    } else {
        logits
    };
    let rank = logits.ndim();
    if rank == 0 {
        return Tensor::from_error(crate::error::Error::msg(
            "cross_entropy_with_options requires logits rank >= 1",
        ));
    }
    let classes = logits.shape()[rank - 1];
    let (flat_logits, flat_targets) = if rank == 1 {
        (logits.reshape(&[1, classes]), target.reshape(&[1]))
    } else {
        let flat_n: usize = logits.shape()[..rank - 1].iter().product();
        (
            logits.reshape(&[flat_n, classes]),
            target.reshape(&[flat_n]),
        )
    };
    let log_probs = flat_logits.log_softmax_axis(1);
    let (safe_targets, valid_mask) = match ignore_index {
        Some(ign) => {
            let valid = flat_targets.ne_scalar(ign as f64);
            let safe = Tensor::where_select(&valid, &flat_targets, &flat_targets.zeros_like());
            (safe, Some(valid))
        }
        None => (flat_targets, None),
    };
    let nll = -log_probs.gather(1, &safe_targets.unsqueeze(1)).squeeze(1);
    let per_sample = if label_smoothing > 0.0 {
        let smooth = -log_probs.mean_axis(1);
        nll * (1.0 - label_smoothing) + smooth * label_smoothing
    } else {
        nll
    };
    match valid_mask {
        Some(valid) => {
            let valid_f = valid.where_scalars(1.0, 0.0).to_dtype(per_sample.dtype());
            let denom = valid_f.sum().max_scalar(1.0);
            (per_sample * valid_f).sum() / denom
        }
        None => per_sample.mean(),
    }
}

/// Scaled dot-product attention: `softmax((Q @ K^T) / sqrt(d) + mask) @ V`.
/// Computes softmax in `f32` automatically when inputs are low-precision (`bf16`/`f16`).
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> Tensor {
    let orig_dtype = q.dtype();
    let rank = k.ndim();
    let d = *k.shape().last().unwrap_or(&1) as f64;
    let mut perm: Vec<usize> = (0..rank).collect();
    if rank >= 2 {
        perm.swap(rank - 2, rank - 1);
    }
    let kt = k.permute(&perm);
    let mut scores = if orig_dtype.is_low_precision() {
        q.matmul_in(&kt, crate::ir::graph::Dtype::F32) * (1.0 / d.sqrt())
    } else {
        q.matmul(&kt) * (1.0 / d.sqrt())
    };
    if let Some(m) = mask {
        let m = if m.dtype() != scores.dtype() {
            m.to_dtype(scores.dtype())
        } else {
            m.clone()
        };
        scores = scores + m;
    }
    let probs = scores.softmax();
    if orig_dtype.is_low_precision() {
        probs.to_dtype(orig_dtype).matmul_in(v, orig_dtype)
    } else {
        probs.matmul(v)
    }
}

/// Additive causal attention mask `[seq, seq]` with `0.0` on/below diagonal and `-1e9` above.
pub fn causal_mask(seq_len: usize) -> Tensor {
    let rows = Tensor::arange(0.0, seq_len as f64, 1.0).reshape(&[seq_len, 1]);
    let cols = Tensor::arange(0.0, seq_len as f64, 1.0).reshape(&[1, seq_len]);
    rows.ge(&cols).where_scalars(0.0, -1e9)
}

/// Dynamic additive causal attention mask `[1, 1, step_len, max_seq_len]` for fixed-shape
/// [`KvCache`] prefill or 1-token decode starting at runtime scalar position `pos`.
///
/// Query position `q` (`0..step_len`) attends to cached key positions `k <= pos + q` (`0.0`)
/// and masks future/unfilled positions `k > pos + q` (`-1e9`).
pub fn kv_cache_mask(max_seq_len: usize, step_len: usize, pos: &Tensor) -> Tensor {
    let q_pos =
        Tensor::arange(0.0, step_len as f64, 1.0).reshape(&[1, 1, step_len, 1]) + &pos.to_f32();
    let k_pos = Tensor::arange(0.0, max_seq_len as f64, 1.0).reshape(&[1, 1, 1, max_seq_len]);
    k_pos.le(&q_pos).where_scalars(0.0, -1e9)
}

/// Per-tensor dynamically scaled FP8 (`f8E4M3FN`) matrix multiplication with `f32` accumulation.
///
/// Scales `x` and `w` into the full `f8E4M3FN` dynamic range (`±448`), executes a native
/// `stablehlo.dot_general` (`f8E4M3FN x f8E4M3FN -> f32`, targeting NVIDIA Hopper/Blackwell
/// FP8 Tensor Cores), and rescales the output back to `x.dtype()`.
/// Differentiable via Straight-Through Estimation for FP8 training with FP32/BF16 master weights.
pub fn fp8_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    scaled_quant_matmul(x, w, crate::ir::graph::Dtype::F8E4M3FN)
}

/// Per-tensor dynamically scaled FP4 (`f4E2M1FN`) matrix multiplication with `f32` accumulation.
///
/// Scales `x` and `w` into the full `f4E2M1FN` dynamic range (`±6`), quantizes to 4-bit
/// `f4E2M1FN`, executes `stablehlo.dot_general` with `f32` accumulation (native FP4 Tensor
/// Cores on CUDA/TPU; explicit `f4E2M1FN -> f32` dequantize before `dot_general` on CPU/Metal
/// to work around XLA CPU's sub-byte `operand_upcaster` bug), and rescales back to `x.dtype()`.
/// Differentiable via Straight-Through Estimation for FP4 training with FP32/BF16 master weights.
pub fn fp4_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let orig_dtype = x.dtype();
    let qdtype = crate::ir::graph::Dtype::F4E2M1FN;
    let max_val = qdtype.max_finite();
    let x32 = if orig_dtype != crate::ir::graph::Dtype::F32 {
        x.to_f32()
    } else {
        x.clone()
    };
    let w32 = if w.dtype() != crate::ir::graph::Dtype::F32 {
        w.to_f32()
    } else {
        w.clone()
    };
    let sx = (x32.abs().max() / max_val).max_scalar(1e-12).detach();
    let sw = (w32.abs().max() / max_val).max_scalar(1e-12).detach();
    let qx = (&x32 / &sx).clamp(-max_val, max_val).to_fp4();
    let qw = (&w32 / &sw).clamp(-max_val, max_val).to_fp4();
    let native_fp4_dot = x
        .engine()
        .or_else(|| crate::runtime::default_engine().ok())
        .map(|e| matches!(e.backend_name(), "cuda" | "tpu"))
        .unwrap_or(false);
    let dot = if native_fp4_dot {
        qx.matmul_in(&qw, crate::ir::graph::Dtype::F32)
    } else {
        qx.to_f32().matmul(&qw.to_f32())
    };
    let out = dot * (&sx * &sw);
    if orig_dtype != crate::ir::graph::Dtype::F32 {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

fn scaled_quant_matmul(x: &Tensor, w: &Tensor, qdtype: crate::ir::graph::Dtype) -> Tensor {
    let orig_dtype = x.dtype();
    let max_val = qdtype.max_finite();
    let x32 = if orig_dtype != crate::ir::graph::Dtype::F32 {
        x.to_f32()
    } else {
        x.clone()
    };
    let w32 = if w.dtype() != crate::ir::graph::Dtype::F32 {
        w.to_f32()
    } else {
        w.clone()
    };
    let sx = (x32.abs().max() / max_val).max_scalar(1e-12).detach();
    let sw = (w32.abs().max() / max_val).max_scalar(1e-12).detach();
    let qx = (&x32 / &sx).clamp(-max_val, max_val).to_dtype(qdtype);
    let qw = (&w32 / &sw).clamp(-max_val, max_val).to_dtype(qdtype);
    let out = qx.matmul_in(&qw, crate::ir::graph::Dtype::F32) * (&sx * &sw);
    if orig_dtype != crate::ir::graph::Dtype::F32 {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

/// FP8 linear projection (`y = fp8_matmul(x, linear.w) + linear.b`).
pub fn fp8_linear(linear: &Linear, x: &Tensor) -> Tensor {
    fp8_matmul(x, &linear.w) + &linear.b
}

/// FP4 linear projection (`y = fp4_matmul(x, linear.w) + linear.b`).
pub fn fp4_linear(linear: &Linear, x: &Tensor) -> Tensor {
    fp4_matmul(x, &linear.w) + &linear.b
}
