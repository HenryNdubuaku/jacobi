use jacobi_macros::module;

use crate::rng::{with_default_rng, InitRng};
use crate::tensor::Tensor;
use crate::transform::vmap;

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
        let x32 = if orig_dtype.is_low_precision() { x.to_f32() } else { x.clone() };
        let g32 = if self.gain.dtype().is_low_precision() { self.gain.to_f32() } else { self.gain.clone() };
        let last = rank - 1;
        let ms = (&x32 * &x32).mean_axis(last).unsqueeze(last);
        let out = x32 * (ms + self.eps).rsqrt() * g32;
        if orig_dtype.is_low_precision() { out.to_dtype(orig_dtype) } else { out }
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

/// 2D convolution layer (`NHWC` / `HWC` layout, kernel `[KH, KW, C_in, C_out]`).
///
/// Constructor follows PyTorch argument order: `Conv2d::new(in_channels, out_channels, kernel_size)`.
/// Defaults to `stride = 1` and symmetric same-padding `(kernel_size - 1) / 2`.
/// Customize with `.stride(s)`, `.stride_2d([sh, sw])`, `.padding(p)`, or `.padding_2d(...)`.
#[module]
#[derive(Debug)]
pub struct Conv2d {
    pub kernel: Tensor,
    pub bias: Tensor,
    pub stride: [usize; 2],
    pub pad: [(i64, i64); 2],
}

impl Conv2d {
    /// Create a square `kernel_size x kernel_size` Conv2d (`in_channels -> out_channels`).
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, in_channels, out_channels, [kernel_size, kernel_size]))
    }

    /// Create a non-square `[kh, kw]` Conv2d (`in_channels -> out_channels`).
    pub fn new_2d(in_channels: usize, out_channels: usize, kernel_size: [usize; 2]) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, in_channels, out_channels, kernel_size))
    }

    pub fn with_rng(
        rng: &mut InitRng,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
    ) -> Self {
        let ph = ((kernel_size[0].saturating_sub(1)) / 2) as i64;
        let pw = ((kernel_size[1].saturating_sub(1)) / 2) as i64;
        let fan_in = kernel_size[0] * kernel_size[1] * in_channels;
        let kernel = rng
            .glorot_uniform(fan_in, out_channels)
            .reshape(&[kernel_size[0], kernel_size[1], in_channels, out_channels]);
        Self {
            kernel,
            bias: Tensor::zeros(&[out_channels]),
            stride: [1, 1],
            pad: [(ph, ph), (pw, pw)],
        }
    }

    pub fn stride(mut self, s: usize) -> Self {
        self.stride = [s, s];
        self
    }

    pub fn stride_2d(mut self, stride: [usize; 2]) -> Self {
        self.stride = stride;
        self
    }

    pub fn padding(mut self, p: i64) -> Self {
        self.pad = [(p, p), (p, p)];
        self
    }

    pub fn padding_2d(mut self, pad: [(i64, i64); 2]) -> Self {
        self.pad = pad;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv2d(&self.kernel, self.stride, self.pad) + &self.bias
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
            dropout(x, self.p)
        } else {
            x.clone()
        }
    }
}

/// Inverted dropout: zeros elements with probability `p` and rescales kept elements by `1 / (1 - p)`.
pub fn dropout(x: &Tensor, p: f64) -> Tensor {
    crate::rng::dropout(x, p)
}

/// Sample a categorical index from a 1D logits vector via Gumbel-max.
pub fn sample(logits: &Tensor) -> Tensor {
    crate::rng::sample(logits)
}

pub fn relu(x: &Tensor) -> Tensor {
    x.relu()
}

pub fn gelu(x: &Tensor) -> Tensor {
    x.gelu()
}

pub fn silu(x: &Tensor) -> Tensor {
    x.silu()
}

pub fn sigmoid(x: &Tensor) -> Tensor {
    x.sigmoid()
}

pub fn softmax(x: &Tensor) -> Tensor {
    x.softmax()
}

/// Layer normalization over the last axis of any rank `>= 1` tensor.
/// Computes statistics in `f32` automatically when inputs are low-precision (`bf16`/`f16`).
pub fn layer_norm(x: &Tensor, gain: &Tensor, bias: &Tensor, eps: f64) -> Tensor {
    let orig_dtype = x.dtype();
    let x32 = if orig_dtype.is_low_precision() { x.to_f32() } else { x.clone() };
    let g32 = if gain.dtype().is_low_precision() { gain.to_f32() } else { gain.clone() };
    let b32 = if bias.dtype().is_low_precision() { bias.to_f32() } else { bias.clone() };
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
    if orig_dtype.is_low_precision() { out.to_dtype(orig_dtype) } else { out }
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
        q.matmul_in(&kt, crate::graph::Dtype::F32) * (1.0 / d.sqrt())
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

/// Per-tensor dynamically scaled FP8 (`f8E4M3FN`) matrix multiplication with `f32` accumulation.
///
/// Scales `x` and `w` into the full `f8E4M3FN` dynamic range (`±448`), executes a native
/// `stablehlo.dot_general` (`f8E4M3FN x f8E4M3FN -> f32`, targeting NVIDIA Hopper/Blackwell
/// FP8 Tensor Cores), and rescales the output back to `x.dtype()`.
/// Differentiable via Straight-Through Estimation for FP8 training with FP32/BF16 master weights.
pub fn fp8_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    scaled_quant_matmul(x, w, crate::graph::Dtype::F8E4M3FN)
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
    let qdtype = crate::graph::Dtype::F4E2M1FN;
    let max_val = qdtype.max_finite();
    let x32 = if orig_dtype != crate::graph::Dtype::F32 { x.to_f32() } else { x.clone() };
    let w32 = if w.dtype() != crate::graph::Dtype::F32 { w.to_f32() } else { w.clone() };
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
        qx.matmul_in(&qw, crate::graph::Dtype::F32)
    } else {
        qx.to_f32().matmul(&qw.to_f32())
    };
    let out = dot * (&sx * &sw);
    if orig_dtype != crate::graph::Dtype::F32 {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

fn scaled_quant_matmul(x: &Tensor, w: &Tensor, qdtype: crate::graph::Dtype) -> Tensor {
    let orig_dtype = x.dtype();
    let max_val = qdtype.max_finite();
    let x32 = if orig_dtype != crate::graph::Dtype::F32 { x.to_f32() } else { x.clone() };
    let w32 = if w.dtype() != crate::graph::Dtype::F32 { w.to_f32() } else { w.clone() };
    let sx = (x32.abs().max() / max_val).max_scalar(1e-12).detach();
    let sw = (w32.abs().max() / max_val).max_scalar(1e-12).detach();
    let qx = (&x32 / &sx).clamp(-max_val, max_val).to_dtype(qdtype);
    let qw = (&w32 / &sw).clamp(-max_val, max_val).to_dtype(qdtype);
    let out = qx.matmul_in(&qw, crate::graph::Dtype::F32) * (&sx * &sw);
    if orig_dtype != crate::graph::Dtype::F32 {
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
