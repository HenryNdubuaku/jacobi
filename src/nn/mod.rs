mod attention;
mod conv;
mod layers;
mod moe;
mod sequential;

pub use attention::{KvCache, MultiheadAttention, RoPE};
pub use conv::{Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d};
pub use layers::{
    BatchNorm2d, BatchNormStats, Dropout, Embedding, GroupNorm, LayerNorm, Linear, LoraLinear,
    RmsNorm,
};
pub use moe::{MoeDispatchConfig, moe_swiglu_dispatch, moe_swiglu_dispatch_local};
pub use sequential::{Layer, Sequential};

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
        q.matmul_in(&kt, orig_dtype).to_f32() * (1.0 / d.sqrt())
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

/// Emit an explicit NVIDIA cuDNN fused FlashAttention (`__cudnn$fmha`) `stablehlo.custom_call`.
///
/// Expects `q`, `k`, `v` in `[B, H, S, D]` layout (`F16` or `BF16` on CUDA GPUs with cuDNN 8.9+).
/// Returns the attention output tensor `[B, H, S_q, D]`.
pub fn cudnn_fmha_custom_call(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    scale: f64,
) -> Tensor {
    let q_shape = q.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || v_shape.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "cudnn_fmha_custom_call expects 4D [B, H, S, D] tensors, got q={:?}, v={:?}",
            q_shape, v_shape
        )));
    }
    let out_shape = [q_shape[0], q_shape[1], q_shape[2], v_shape[3]];
    let mask_type = if causal { "CAUSAL" } else { "NO_MASK" };
    let backend_config = format!(
        "{{\"fmha_scale\":{},\"mask_type\":\"{}\",\"dropout_rate\":0.0}}",
        scale, mask_type
    );
    let mut outs = crate::ffi::custom_call(
        "__cudnn$fmha",
        &[q, k, v],
        &[(&out_shape, q.dtype())],
        &backend_config,
        2,
        false,
    );
    outs.pop().unwrap_or_else(|| {
        Tensor::from_error(crate::error::Error::msg(
            "__cudnn$fmha custom_call returned no output",
        ))
    })
}

/// Fused FlashAttention over `[B, H_q, S_q, D]` queries and `[B, H_kv, S_kv, D]` keys/values
/// (supports standard MHA, GQA, and MQA, causal masking, and custom scaling).
///
/// When running on CUDA with `JACOBI_CUDNN_FMHA=1` and `F16`/`BF16` inputs, lowers directly to
/// NVIDIA cuDNN's `__cudnn$fmha` custom call with custom backward support. On CPU, Metal, TPU,
/// `F32`, or default CUDA (where XLA:GPU's cuDNN fMHA rewriter also fuses automatically), runs
/// exact GQA-aware scaled dot-product attention with `f32` softmax.
pub fn flash_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    scale: Option<f64>,
) -> Tensor {
    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention expects 4D [B, H, S, D] tensors, got q={:?}, k={:?}, v={:?}",
            q_shape, k_shape, v_shape
        )));
    }
    let (b, h_q, s_q, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (h_kv, s_kv, d_v) = (k_shape[1], k_shape[2], v_shape[3]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention query heads ({}) must be divisible by kv heads ({})",
            h_q, h_kv
        )));
    }
    let scale_val = scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());

    let use_cudnn = std::env::var("JACOBI_CUDNN_FMHA").ok().as_deref() == Some("1")
        && q.dtype().is_low_precision()
        && crate::runtime::backend_name().ok().as_deref() == Some("cuda");
    if use_cudnn {
        return cudnn_fmha_custom_call(q, k, v, causal, scale_val);
    }

    let orig_dtype = q.dtype();
    // Emit canonical 4D `[B, H_q, S, D]` SDPA (using zero-copy broadcast for GQA/MQA) so XLA:GPU's
    // cuDNN FlashAttention rewriter matches both MHA and GQA/MQA automatically with O(N) HBM.
    let (k4, v4) = if h_q == h_kv {
        (k.clone(), v.clone())
    } else {
        let group = h_q / h_kv;
        let k_exp = k
            .unsqueeze(2)
            .broadcast_to(&[b, h_kv, group, s_kv, d])
            .reshape(&[b, h_q, s_kv, d]);
        let v_exp = v
            .unsqueeze(2)
            .broadcast_to(&[b, h_kv, group, s_kv, d_v])
            .reshape(&[b, h_q, s_kv, d_v]);
        (k_exp, v_exp)
    };

    // For long causal sequences (`S >= 1024`), tile queries into `Q_TILE = 512` blocks and slice
    // keys/values to `[0 .. (tile + 1) * Q_TILE]` under `remat`. This skips the masked upper
    // triangle (~1.78x fewer attention FLOPs at 4K context) and cuts peak attention score HBM by
    // `S / 512` (8x at 4K context) across both forward and backward passes on every backend.
    const Q_TILE: usize = 512;
    if causal && s_q == s_kv && s_q >= 2 * Q_TILE && s_q % Q_TILE == 0 {
        let n_tiles = s_q / Q_TILE;
        let mut tiles = Vec::with_capacity(n_tiles);
        for t in 0..n_tiles {
            let q_start = t * Q_TILE;
            let k_end = (t + 1) * Q_TILE;
            let qt = q.slice_axis(2, q_start, k_end);
            let kt_chunk = k4.slice_axis(2, 0, k_end);
            let vt_chunk = v4.slice_axis(2, 0, k_end);
            let out_t = crate::transform::remat(
                |(qt, kt_c, vt_c): (Tensor, Tensor, Tensor)| {
                    let kt_t = kt_c.permute(&[0, 1, 3, 2]);
                    let mut sc = if orig_dtype.is_low_precision() {
                        qt.matmul_in(&kt_t, orig_dtype).to_f32() * scale_val
                    } else {
                        qt.matmul(&kt_t) * scale_val
                    };
                    let q_pos = Tensor::arange(q_start as f64, k_end as f64, 1.0)
                        .reshape(&[1, 1, Q_TILE, 1]);
                    let k_pos =
                        Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, k_end]);
                    let m = k_pos.le(&q_pos).where_scalars(0.0, -1e9);
                    sc = sc + m;
                    let probs = sc.softmax();
                    if orig_dtype.is_low_precision() {
                        probs.to_dtype(orig_dtype).matmul_in(&vt_c, orig_dtype)
                    } else {
                        probs.matmul(&vt_c)
                    }
                },
                &(qt, kt_chunk, vt_chunk),
            );
            tiles.push(out_t);
        }
        let tile_refs: Vec<&Tensor> = tiles.iter().collect();
        return Tensor::concat(&tile_refs, 2);
    }

    let mask = if causal {
        let q_pos = Tensor::arange(0.0, s_q as f64, 1.0).reshape(&[1, 1, s_q, 1]);
        let k_pos = Tensor::arange(0.0, s_kv as f64, 1.0).reshape(&[1, 1, 1, s_kv]);
        Some(k_pos.le(&q_pos).where_scalars(0.0, -1e9))
    } else {
        None
    };

    let kt = k4.permute(&[0, 1, 3, 2]);
    let mut scores = if orig_dtype.is_low_precision() {
        q.matmul_in(&kt, orig_dtype).to_f32() * scale_val
    } else {
        q.matmul(&kt) * scale_val
    };
    if let Some(m) = mask {
        scores = scores + m;
    }
    let probs = scores.softmax();
    if orig_dtype.is_low_precision() {
        probs.to_dtype(orig_dtype).matmul_in(&v4, orig_dtype)
    } else {
        probs.matmul(&v4)
    }
}

/// Memory-efficient chunked LM-head projection and loss (`[..., H] x [H, V] -> scalar`).
///
/// Streams `chunk_tokens` tokens at a time through `lm_head_w` inside a checkpointed `for_loop`,
/// avoiding materialization of `[B * T, V]` logits in HBM (16x to 150x less peak memory on large
/// vocabularies at 4K+ context) while preserving exact forward outputs and exact gradients.
pub fn chunked_lm_head_loss(
    hidden: &Tensor,
    lm_head_w: &Tensor,
    chunk_tokens: usize,
    chunk_loss_fn: impl Fn(Tensor) -> Tensor,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let h_flat = hidden.reshape(&[total_tokens, h]);
    if chunk_tokens == 0 || total_tokens <= chunk_tokens || total_tokens % chunk_tokens != 0 {
        return chunk_loss_fn(h_flat.matmul(lm_head_w)).to_f32();
    }
    let n_chunks = total_tokens / chunk_tokens;
    let h_chunks = h_flat.reshape(&[n_chunks, chunk_tokens, h]);
    let total_loss = crate::transform::for_loop(n_chunks, Tensor::scalar(0.0), |c, acc| {
        let hc = h_chunks.dynamic_slice(&c, 1).squeeze(0);
        let logits_c = hc.matmul(lm_head_w);
        acc + chunk_loss_fn(logits_c).to_f32()
    });
    total_loss * (1.0 / n_chunks as f64)
}

/// Memory-efficient chunked cross-entropy loss (`[..., H] x [H, V]`, integer `targets` -> scalar).
///
/// Equivalent to `cross_entropy(&hidden.matmul(lm_head_w), targets)` while keeping only
/// `[chunk_tokens, V]` logits live in HBM at a time.
pub fn chunked_cross_entropy(
    hidden: &Tensor,
    lm_head_w: &Tensor,
    targets: &Tensor,
    chunk_tokens: usize,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let h_flat = hidden.reshape(&[total_tokens, h]);
    let t_flat = targets.reshape(&[total_tokens]);
    if chunk_tokens == 0 || total_tokens <= chunk_tokens || total_tokens % chunk_tokens != 0 {
        return cross_entropy(&h_flat.matmul(lm_head_w).to_f32(), &t_flat);
    }
    let n_chunks = total_tokens / chunk_tokens;
    let h_chunks = h_flat.reshape(&[n_chunks, chunk_tokens, h]);
    let t_chunks = t_flat.reshape(&[n_chunks, chunk_tokens]);
    let total_loss = crate::transform::for_loop(n_chunks, Tensor::scalar(0.0), |c, acc| {
        let hc = h_chunks.dynamic_slice(&c, 1).squeeze(0);
        let tc = t_chunks.dynamic_slice(&c, 1).squeeze(0);
        let logits_c = hc.matmul(lm_head_w).to_f32();
        acc + cross_entropy(&logits_c, &tc)
    });
    total_loss * (1.0 / n_chunks as f64)
}

/// Variable-length FlashAttention over padded batches `[B, H, S, D]` with per-sequence valid
/// lengths `q_seq_lens: [B]` and `kv_seq_lens: [B]` (`I32` or `I64`).
///
/// Masks out padded key positions (`k_pos >= kv_seq_lens[b]`), optionally applies causal masking,
/// and zeros out padded query positions (`q_pos >= q_seq_lens[b]`).
pub fn flash_attention_varlen(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_seq_lens: &Tensor,
    kv_seq_lens: &Tensor,
    causal: bool,
    scale: Option<f64>,
) -> Tensor {
    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_varlen expects 4D [B, H, S, D] tensors, got q={:?}, k={:?}, v={:?}",
            q_shape, k_shape, v_shape
        )));
    }
    let (b, h_q, s_q, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (h_kv, s_kv, d_v) = (k_shape[1], k_shape[2], v_shape[3]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_varlen query heads ({}) must be divisible by kv heads ({})",
            h_q, h_kv
        )));
    }
    let scale_val = scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    let orig_dtype = q.dtype();

    let q_pos = Tensor::arange(0.0, s_q as f64, 1.0).reshape(&[1, 1, s_q, 1]);
    let k_pos = Tensor::arange(0.0, s_kv as f64, 1.0).reshape(&[1, 1, 1, s_kv]);
    let q_lim = q_seq_lens.to_f32().reshape(&[b, 1, 1, 1]);
    let kv_lim = kv_seq_lens.to_f32().reshape(&[b, 1, 1, 1]);

    let valid_q = q_pos.lt(&q_lim); // [B, 1, S_q, 1]
    let valid_k = k_pos.lt(&kv_lim); // [B, 1, 1, S_kv]
    let valid_pair = if causal {
        valid_k.logical_and(&k_pos.le(&q_pos))
    } else {
        valid_k
    };
    let mask = valid_pair.where_scalars(0.0, -1e9);

    let out = if h_q == h_kv {
        let kt = k.permute(&[0, 1, 3, 2]);
        let scores = if orig_dtype.is_low_precision() {
            q.matmul_in(&kt, orig_dtype).to_f32() * scale_val + mask
        } else {
            q.matmul(&kt) * scale_val + mask
        };
        let probs = scores.softmax();
        if orig_dtype.is_low_precision() {
            probs.to_dtype(orig_dtype).matmul_in(v, orig_dtype)
        } else {
            probs.matmul(v)
        }
    } else {
        let group = h_q / h_kv;
        let q5 = q.reshape(&[b, h_kv, group, s_q, d]);
        let scores = if orig_dtype.is_low_precision() {
            Tensor::einsum_in("bhgqd,bhkd->bhgqk", &[&q5, k], orig_dtype).to_f32() * scale_val
        } else {
            Tensor::einsum("bhgqd,bhkd->bhgqk", &[&q5, k]) * scale_val
        } + mask.reshape(&[b, 1, 1, s_q, s_kv]);
        let probs = scores.softmax();
        let out5 = if orig_dtype.is_low_precision() {
            let p_lo = probs.to_dtype(orig_dtype);
            Tensor::einsum_in("bhgqk,bhkd->bhgqd", &[&p_lo, v], orig_dtype)
        } else {
            Tensor::einsum("bhgqk,bhkd->bhgqd", &[&probs, v])
        };
        out5.reshape(&[b, h_q, s_q, d_v])
    };
    // Zero padded query positions so gradients and downstream layers ignore them cleanly.
    let q_keep = valid_q.where_scalars(1.0, 0.0).to_dtype(orig_dtype);
    out * q_keep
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
