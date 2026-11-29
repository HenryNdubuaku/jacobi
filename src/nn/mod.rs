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
pub use moe::{
    MoeDispatchConfig, moe_swiglu_dispatch, moe_swiglu_dispatch_all_to_all,
    moe_swiglu_dispatch_local,
};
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

/// Root mean square layer normalization (`RMSNorm`) over the last axis of any tensor.
/// Computes statistics in `f32` automatically when inputs are low-precision (`bf16`/`f16`).
pub fn rms_norm(x: &Tensor, gain: &Tensor, eps: f64) -> Tensor {
    let rank = x.ndim();
    if rank == 0 {
        return x * gain;
    }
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
    let last = rank - 1;
    let ms = (&x32 * &x32).mean_axis(last).unsqueeze(last);
    let out = x32 * (ms + eps).rsqrt() * g32;
    if orig_dtype.is_low_precision() {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

/// Symmetric tanh softcap (`cap * tanh(x / cap)`), computed in `f32` and cast back to `x.dtype()`.
pub fn softcap(x: &Tensor, cap: f64) -> Tensor {
    let orig_dtype = x.dtype();
    let xf = if orig_dtype.is_low_precision() {
        x.to_f32()
    } else {
        x.clone()
    };
    let out = (&xf / cap).tanh() * cap;
    if orig_dtype.is_low_precision() {
        out.cast(orig_dtype)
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

/// Emit an explicit NVIDIA cuDNN fused FlashAttention-2/3 (`__cudnn$fmhaSoftmax` forward +
/// `__cudnn$fmhaSoftmaxBackward` via `custom_vjp`) `stablehlo.custom_call`.
///
/// Expects `q` (`[B, H_q, S_q, D]`), `k` (`[B, H_kv, S_kv, D]`), and `v` (`[B, H_kv, S_kv, D]`)
/// in `BF16` or `F16` on CUDA GPUs with cuDNN 9+ (`D <= 256`, multiple of 8). Supports MHA, GQA,
/// and MQA natively in both forward and backward passes with O(N) HBM.
pub fn cudnn_fmha_custom_call(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    scale: f64,
) -> Tensor {
    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "cudnn_fmha_custom_call expects 4D [B, H, S, D] tensors, got q={:?}, k={:?}, v={:?}",
            q_shape, k_shape, v_shape
        )));
    }
    let (b, h_q, s_q, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (h_kv, s_kv) = (k_shape[1], k_shape[2]);
    let dt = q.dtype();
    let elem = match dt {
        crate::ir::graph::Dtype::BF16 => "BF16",
        crate::ir::graph::Dtype::F16 => "F16",
        _ => "BF16",
    };
    let mask_type = if causal { "CAUSAL" } else { "NO_MASK" };
    let shared_cfg = format!(
        "\"algorithm\": {{\"algo_id\": \"0\", \"math_type\": \"TENSOR_OP_MATH\", \"tuning_knobs\": {{\"17\": \"1\", \"24\": \"0\"}}, \"is_cudnn_frontend\": true, \"workspace_size\": \"0\"}}, \"fmha_scale\": {scale:?}, \"intermediate_tensor_shape\": {{\"element_type\": \"{elem}\", \"dimensions\": [\"{b}\", \"{h_q}\", \"{s_q}\", \"{s_kv}\"], \"tuple_shapes\": [], \"layout\": {{\"dim_level_types\": [], \"dim_unique\": [], \"dim_ordered\": [], \"minor_to_major\": [\"3\", \"2\", \"1\", \"0\"], \"tiles\": [], \"element_size_in_bits\": \"0\", \"memory_space\": \"0\", \"index_primitive_type\": \"PRIMITIVE_TYPE_INVALID\", \"pointer_primitive_type\": \"PRIMITIVE_TYPE_INVALID\", \"dynamic_shape_metadata_prefix_bytes\": \"0\"}}, \"is_dynamic_dimension\": [false, false, false, false]}}, \"is_flash_attention\": true, \"mask_type\": \"{mask_type}\""
    );
    let fwd_cfg = format!(
        "{{\"operation_queue_id\": \"0\", \"cudnn_fmha_backend_config\": {{{shared_cfg}, \"bmm1_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"3\"], \"lhs_batch_dimensions\": [\"0\", \"2\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm2_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"dropout_rate\": 0.0, \"seed\": 42, \"sliding_window_length\": 0, \"max_seg_per_batch\": 1, \"is_paged_attention\": false}}}}"
    );
    let bwd_cfg = format!(
        "{{\"operation_queue_id\": \"0\", \"cudnn_fmha_backend_config\": {{{shared_cfg}, \"bmm1_grad_gemm1_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"2\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm1_grad_gemm2_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm2_grad_gemm1_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"2\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm2_grad_gemm2_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"3\"], \"lhs_batch_dimensions\": [\"0\", \"2\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"dropout_rate\": 0.0, \"seed\": 42, \"sliding_window_length\": 0, \"max_seg_per_batch\": 1, \"is_paged_attention\": false}}}}"
    );

    let use_cudnn_bwd =
        d <= 128 || std::env::var("JACOBI_CUDNN_FMHA_BWD_256").ok().as_deref() == Some("1");

    crate::transform::custom_vjp(
        &(q.clone(), k.clone(), v.clone()),
        move |(q_in, k_in, v_in)| {
            let q_bshd = q_in.permute(&[0, 2, 1, 3]);
            let k_bshd = k_in.permute(&[0, 2, 1, 3]);
            let v_bshd = v_in.permute(&[0, 2, 1, 3]);
            let out_shape = [b, h_q, s_q, d];
            let stats_shape = [b, h_q, s_q];
            let scratch_shape = [0usize];
            let outs = crate::ffi::custom_call_with_layouts(
                "__cudnn$fmhaSoftmax",
                &[&q_bshd, &k_bshd, &v_bshd],
                &[
                    (&out_shape, dt),
                    (&stats_shape, crate::ir::graph::Dtype::F32),
                    (&scratch_shape, crate::ir::graph::Dtype::U8),
                ],
                &fwd_cfg,
                2,
                false,
                Some(vec![vec![3, 2, 1, 0], vec![3, 2, 1, 0], vec![3, 2, 1, 0]]),
                Some(vec![vec![3, 1, 2, 0], vec![2, 1, 0], vec![0]]),
            );
            let out = outs[0].clone();
            let stats = outs[1].clone();
            if use_cudnn_bwd {
                (out.clone(), (q_bshd, k_bshd, v_bshd, stats, out))
            } else {
                (out.clone(), (q_in, k_in, v_in, stats, out))
            }
        },
        move |(q_saved, k_saved, v_saved, stats, out), dout| {
            let dout_dt = dout.cast(dt);
            if use_cudnn_bwd {
                let dout_bshd = dout_dt.permute(&[0, 2, 1, 3]);
                let out_bshd = out.permute(&[0, 2, 1, 3]);
                let dq_shape = [b, h_q, s_q, d];
                let dk_shape = [b, h_kv, s_kv, d];
                let dv_shape = [b, h_kv, s_kv, d];
                let scratch_shape = [0usize];
                let bwd_outs = crate::ffi::custom_call_with_layouts(
                    "__cudnn$fmhaSoftmaxBackward",
                    &[&q_saved, &k_saved, &v_saved, &stats, &dout_bshd, &out_bshd],
                    &[
                        (&dq_shape, dt),
                        (&dk_shape, dt),
                        (&dv_shape, dt),
                        (&scratch_shape, crate::ir::graph::Dtype::U8),
                    ],
                    &bwd_cfg,
                    2,
                    false,
                    Some(vec![
                        vec![3, 2, 1, 0],
                        vec![3, 2, 1, 0],
                        vec![3, 2, 1, 0],
                        vec![2, 1, 0],
                        vec![3, 2, 1, 0],
                        vec![3, 2, 1, 0],
                    ]),
                    Some(vec![
                        vec![3, 1, 2, 0],
                        vec![3, 1, 2, 0],
                        vec![3, 1, 2, 0],
                        vec![0],
                    ]),
                );
                return (
                    bwd_outs[0].clone(),
                    bwd_outs[1].clone(),
                    bwd_outs[2].clone(),
                );
            }
            // Exact analytical lower-triangular tiled FlashAttention-2 backward for head dims
            // `128 < D <= 256` (e.g. Blackwell cuDNN 9 restricts `__cudnn$fmhaSoftmaxBackward`
            // to `D <= 128` while `__cudnn$fmhaSoftmax` forward accelerates all `D <= 256`).
            tiled_flash_attention_bwd(&q_saved, &k_saved, &v_saved, &out, &dout_dt, causal, scale)
        },
    )
}

/// Exact analytical FlashAttention-2 backward over `[B, H_q, S_q, D]` / `[B, H_kv, S_kv, D]`.
///
/// For long causal sequences (`S >= 1024`, multiple of `512`), tiles queries in `Q_TILE = 512`
/// blocks and slices keys/values to the causal lower triangle `[0 .. (t + 1) * Q_TILE]`,
/// avoiding `[B, H_q, S, S]` HBM materialization and skipping ~44% of masked upper-triangle FLOPs.
pub(crate) fn tiled_flash_attention_bwd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    dout: &Tensor,
    causal: bool,
    scale: f64,
) -> (Tensor, Tensor, Tensor) {
    let q_shape = q.shape();
    let k_shape = k.shape();
    let (b, h_q, s_q, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (h_kv, s_kv) = (k_shape[1], k_shape[2]);
    let dt = q.dtype();

    let (k4, v4) = if h_q == h_kv {
        (k.clone(), v.clone())
    } else {
        let group = h_q / h_kv;
        (
            k.unsqueeze(2)
                .broadcast_to(&[b, h_kv, group, s_kv, d])
                .reshape(&[b, h_q, s_kv, d]),
            v.unsqueeze(2)
                .broadcast_to(&[b, h_kv, group, s_kv, d])
                .reshape(&[b, h_q, s_kv, d]),
        )
    };

    // D_i = sum_d (dO * O) in F32: [B, H_q, S_q, 1]
    let d_row = (dout.to_f32() * out.to_f32()).sum_axis(3).unsqueeze(3);

    const Q_TILE: usize = 512;
    let (dq, dk4, dv4) = if causal && s_q == s_kv && s_q >= 2 * Q_TILE && s_q % Q_TILE == 0 {
        let n_tiles = s_q / Q_TILE;
        let mut dq_blocks: Vec<Tensor> = Vec::with_capacity(n_tiles);
        let mut dk_blocks: Vec<Option<Tensor>> = vec![None; n_tiles];
        let mut dv_blocks: Vec<Option<Tensor>> = vec![None; n_tiles];
        for t in 0..n_tiles {
            let q_start = t * Q_TILE;
            let k_end = (t + 1) * Q_TILE;
            let qt = q.slice_axis(2, q_start, k_end);
            let dot = dout.slice_axis(2, q_start, k_end);
            let dt_row = d_row.slice_axis(2, q_start, k_end);
            let kt = k4.slice_axis(2, 0, k_end);
            let vt = v4.slice_axis(2, 0, k_end);

            let kt_t = kt.permute(&[0, 1, 3, 2]);
            let mut sc = if dt.is_low_precision() {
                qt.matmul_in(&kt_t, dt).to_f32() * scale
            } else {
                qt.matmul(&kt_t) * scale
            };
            let q_pos =
                Tensor::arange(q_start as f64, k_end as f64, 1.0).reshape(&[1, 1, Q_TILE, 1]);
            let k_pos = Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, k_end]);
            sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
            let p = sc.softmax();

            let p_lo = if dt.is_low_precision() {
                p.to_dtype(dt)
            } else {
                p.clone()
            };
            let dv_t = if dt.is_low_precision() {
                p_lo.permute(&[0, 1, 3, 2]).matmul_in(&dot, dt)
            } else {
                p_lo.permute(&[0, 1, 3, 2]).matmul(&dot)
            };

            let vt_t = vt.permute(&[0, 1, 3, 2]);
            let dp = if dt.is_low_precision() {
                dot.matmul_in(&vt_t, dt).to_f32()
            } else {
                dot.matmul(&vt_t)
            };
            let ds_f32 = &p * &(dp - &dt_row) * scale;
            let ds = if dt.is_low_precision() {
                ds_f32.to_dtype(dt)
            } else {
                ds_f32
            };
            let dq_t = if dt.is_low_precision() {
                ds.matmul_in(&kt, dt)
            } else {
                ds.matmul(&kt)
            };
            let dk_t = if dt.is_low_precision() {
                ds.permute(&[0, 1, 3, 2]).matmul_in(&qt, dt)
            } else {
                ds.permute(&[0, 1, 3, 2]).matmul(&qt)
            };

            dq_blocks.push(dq_t);
            for j in 0..=t {
                let s = j * Q_TILE;
                let e = (j + 1) * Q_TILE;
                let dk_j = dk_t.slice_axis(2, s, e);
                let dv_j = dv_t.slice_axis(2, s, e);
                dk_blocks[j] = Some(match dk_blocks[j].take() {
                    Some(prev) => prev + dk_j,
                    None => dk_j,
                });
                dv_blocks[j] = Some(match dv_blocks[j].take() {
                    Some(prev) => prev + dv_j,
                    None => dv_j,
                });
            }
        }
        let dq_refs: Vec<&Tensor> = dq_blocks.iter().collect();
        let dk_v: Vec<Tensor> = dk_blocks.into_iter().map(|o| o.unwrap()).collect();
        let dv_v: Vec<Tensor> = dv_blocks.into_iter().map(|o| o.unwrap()).collect();
        let dk_refs: Vec<&Tensor> = dk_v.iter().collect();
        let dv_refs: Vec<&Tensor> = dv_v.iter().collect();
        (
            Tensor::concat(&dq_refs, 2),
            Tensor::concat(&dk_refs, 2),
            Tensor::concat(&dv_refs, 2),
        )
    } else {
        let kt_t = k4.permute(&[0, 1, 3, 2]);
        let mut sc = if dt.is_low_precision() {
            q.matmul_in(&kt_t, dt).to_f32() * scale
        } else {
            q.matmul(&kt_t) * scale
        };
        if causal {
            let q_pos = Tensor::arange(0.0, s_q as f64, 1.0).reshape(&[1, 1, s_q, 1]);
            let k_pos = Tensor::arange(0.0, s_kv as f64, 1.0).reshape(&[1, 1, 1, s_kv]);
            sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
        }
        let p = sc.softmax();
        let p_lo = if dt.is_low_precision() {
            p.to_dtype(dt)
        } else {
            p.clone()
        };
        let dv4 = if dt.is_low_precision() {
            p_lo.permute(&[0, 1, 3, 2]).matmul_in(dout, dt)
        } else {
            p_lo.permute(&[0, 1, 3, 2]).matmul(dout)
        };
        let vt_t = v4.permute(&[0, 1, 3, 2]);
        let dp = if dt.is_low_precision() {
            dout.matmul_in(&vt_t, dt).to_f32()
        } else {
            dout.matmul(&vt_t)
        };
        let ds_f32 = &p * &(dp - &d_row) * scale;
        let ds = if dt.is_low_precision() {
            ds_f32.to_dtype(dt)
        } else {
            ds_f32
        };
        let dq = if dt.is_low_precision() {
            ds.matmul_in(&k4, dt)
        } else {
            ds.matmul(&k4)
        };
        let dk4 = if dt.is_low_precision() {
            ds.permute(&[0, 1, 3, 2]).matmul_in(q, dt)
        } else {
            ds.permute(&[0, 1, 3, 2]).matmul(q)
        };
        (dq, dk4, dv4)
    };

    if h_q == h_kv {
        (dq, dk4, dv4)
    } else {
        let group = h_q / h_kv;
        let dk = dk4
            .reshape(&[b, h_kv, group, s_kv, d])
            .to_f32()
            .sum_axis(2)
            .cast(dt);
        let dv = dv4
            .reshape(&[b, h_kv, group, s_kv, d])
            .to_f32()
            .sum_axis(2)
            .cast(dt);
        (dq, dk, dv)
    }
}

/// Fused FlashAttention over `[B, H_q, S_q, D]` queries and `[B, H_kv, S_kv, D]` keys/values
/// (supports standard MHA, GQA, and MQA, causal masking, and custom scaling).
///
/// On CUDA GPUs (`BF16`/`F16`, `16 <= D <= 256` multiple of 8, `S >= 64`), automatically dispatches
/// to NVIDIA cuDNN FlashAttention-2/3 (`__cudnn$fmhaSoftmax` + `__cudnn$fmhaSoftmaxBackward` via
/// `custom_vjp`) for O(N) HBM and peak Tensor Core throughput in both forward and backward passes
/// (set `JACOBI_CUDNN_FMHA=0` to disable). On larger head dims (e.g. `D = 512`), CPU, Metal, TPU,
/// or `F32`, runs causal block-tiled FlashAttention (`Q_TILE = 512` with `remat`) for `S >= 1024`
/// and exact 4D SDPA for short sequences.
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

    let cudnn_disabled = std::env::var("JACOBI_CUDNN_FMHA").ok().as_deref() == Some("0");
    let dt = q.dtype();
    let use_cudnn = !cudnn_disabled
        && matches!(
            dt,
            crate::ir::graph::Dtype::BF16 | crate::ir::graph::Dtype::F16
        )
        && k.dtype() == dt
        && v.dtype() == dt
        && d == d_v
        && (16..=256).contains(&d)
        && d % 8 == 0
        && s_q >= 64
        && s_kv >= 64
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
                    let k_pos = Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, k_end]);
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
/// Streams `chunk_tokens` tokens at a time through `lm_head_w` inside a checkpointed `for_loop`
/// (handling any non-divisible remainder with exact token-count weighting), avoiding
/// materialization of `[B * T, V]` logits in HBM (16x to 150x less peak memory on large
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
    if chunk_tokens == 0 || total_tokens <= chunk_tokens {
        return chunk_loss_fn(h_flat.matmul(lm_head_w)).to_f32();
    }
    let n_chunks = total_tokens / chunk_tokens;
    let rem = total_tokens % chunk_tokens;
    let main_tokens = n_chunks * chunk_tokens;
    let h_main = if rem == 0 {
        h_flat.clone()
    } else {
        h_flat.slice_axis(0, 0, main_tokens)
    };
    let h_chunks = h_main.reshape(&[n_chunks, chunk_tokens, h]);
    let main_sum = crate::transform::for_loop(n_chunks, Tensor::scalar(0.0), |c, acc| {
        let hc = h_chunks.dynamic_slice(&c, 1).squeeze(0);
        let logits_c = hc.matmul(lm_head_w);
        acc + chunk_loss_fn(logits_c).to_f32()
    });
    if rem == 0 {
        main_sum * (1.0 / n_chunks as f64)
    } else {
        let h_rem = h_flat.slice_axis(0, main_tokens, total_tokens);
        let rem_loss = chunk_loss_fn(h_rem.matmul(lm_head_w)).to_f32();
        (main_sum * (chunk_tokens as f64) + rem_loss * (rem as f64)) * (1.0 / total_tokens as f64)
    }
}

/// Memory-efficient chunked cross-entropy loss (`[..., H] x [H, V]`, integer `targets` -> scalar).
///
/// Equivalent to `cross_entropy(&hidden.matmul(lm_head_w), targets)` while keeping only
/// `[chunk_tokens, V]` logits live in HBM at a time (including non-divisible sequence lengths).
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
    if chunk_tokens == 0 || total_tokens <= chunk_tokens {
        return cross_entropy(&h_flat.matmul(lm_head_w).to_f32(), &t_flat);
    }
    let n_chunks = total_tokens / chunk_tokens;
    let rem = total_tokens % chunk_tokens;
    let main_tokens = n_chunks * chunk_tokens;
    let (h_main, t_main) = if rem == 0 {
        (h_flat.clone(), t_flat.clone())
    } else {
        (
            h_flat.slice_axis(0, 0, main_tokens),
            t_flat.slice_axis(0, 0, main_tokens),
        )
    };
    let h_chunks = h_main.reshape(&[n_chunks, chunk_tokens, h]);
    let t_chunks = t_main.reshape(&[n_chunks, chunk_tokens]);
    let main_sum = crate::transform::for_loop(n_chunks, Tensor::scalar(0.0), |c, acc| {
        let hc = h_chunks.dynamic_slice(&c, 1).squeeze(0);
        let tc = t_chunks.dynamic_slice(&c, 1).squeeze(0);
        let logits_c = hc.matmul(lm_head_w).to_f32();
        acc + cross_entropy(&logits_c, &tc)
    });
    if rem == 0 {
        main_sum * (1.0 / n_chunks as f64)
    } else {
        let h_rem = h_flat.slice_axis(0, main_tokens, total_tokens);
        let t_rem = t_flat.slice_axis(0, main_tokens, total_tokens);
        let rem_loss = cross_entropy(&h_rem.matmul(lm_head_w).to_f32(), &t_rem);
        (main_sum * (chunk_tokens as f64) + rem_loss * (rem as f64)) * (1.0 / total_tokens as f64)
    }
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

/// Matrix multiplication against a weight tensor stored natively in `FP8` (`F8E4M3FN`/`F8E5M2`),
/// `FP4` (`F4E2M1FN`), or floating-point (`BF16`/`F16`/`F32`).
///
/// When `w` is stored in `FP8`/`FP4`, automatically uses native Tensor Core `matmul_in` on CUDA
/// and TPU (clamping activations to `w.dtype().max_finite()` and accumulating into `BF16`) and
/// upcasts `w` to `BF16` on CPU and Metal. When `w` is already `BF16`/`F16`/`F32`, runs standard
/// `x.matmul(w)`.
pub fn quantized_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let w_dt = w.dtype();
    if !w_dt.is_fp8_or_fp4() {
        return x.matmul(w);
    }
    let native_dot = matches!(
        crate::runtime::backend_name().ok().as_deref(),
        Some("cuda" | "tpu")
    );
    if native_dot {
        let lim = w_dt.max_finite();
        x.clamp(-lim, lim)
            .cast(w_dt)
            .matmul_in(w, crate::ir::graph::Dtype::BF16)
    } else {
        x.matmul(&w.to_bf16())
    }
}

#[cfg(test)]
mod fmha_tests {
    use super::*;
    use crate::transform::value_and_grad;

    #[test]
    fn test_tiled_flash_attention_bwd_exact_gqa_causal_1024() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(77);
        let (b, h_q, h_kv, s, d) = (1, 4, 2, 1024, 16);
        let q = crate::rng::randn(&[b, h_q, s, d]) * 0.1;
        let k = crate::rng::randn(&[b, h_kv, s, d]) * 0.1;
        let v = crate::rng::randn(&[b, h_kv, s, d]) * 0.1;
        let scale = 1.0 / (d as f64).sqrt();

        let ref_fn = |(q, k, v): (Tensor, Tensor, Tensor)| {
            let y = flash_attention(&q, &k, &v, true, Some(scale));
            (&y * &y).mean()
        };
        let custom_fn = |(q, k, v): (Tensor, Tensor, Tensor)| {
            let y = crate::transform::custom_vjp(
                &(q, k, v),
                move |(qi, ki, vi)| {
                    let out = flash_attention(&qi, &ki, &vi, true, Some(scale));
                    (out.clone(), (qi, ki, vi, out))
                },
                move |(qs, ks, vs, out), dout| {
                    tiled_flash_attention_bwd(&qs, &ks, &vs, &out, &dout, true, scale)
                },
            );
            (&y * &y).mean()
        };

        let inp = (q, k, v);
        let (lr, (gqr, gkr, gvr)) = value_and_grad(ref_fn, &inp);
        let (lc, (gqc, gkc, gvc)) = value_and_grad(custom_fn, &inp);
        assert!(
            (lr.to_vec_f32().unwrap()[0] - lc.to_vec_f32().unwrap()[0]).abs() < 1e-5,
            "forward loss mismatch"
        );
        for (name, a, b) in [("dq", gqr, gqc), ("dk", gkr, gkc), ("dv", gvr, gvc)] {
            let err = a
                .to_vec_f32()
                .unwrap()
                .iter()
                .zip(b.to_vec_f32().unwrap())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "{name} analytical tiled bwd mismatch: {err}");
        }
    }
}
