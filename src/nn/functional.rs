use crate::tensor::Tensor;
use crate::transform::vmap;

pub fn dropout(x: &Tensor, p: f64) -> Tensor {
    crate::rng::dropout(x, p)
}

pub fn sample(logits: &Tensor) -> Tensor {
    crate::rng::sample(logits)
}

pub fn sample_top_k(logits: &Tensor, k: usize, temperature: f64) -> Tensor {
    crate::rng::sample_top_k(logits, k, temperature)
}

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

pub fn swiglu(gate: &Tensor, up: &Tensor) -> Tensor {
    gate.silu() * up
}

/// `x` times several matrices that share its input, as one matmul: the `[K, N_i]` matrices are
/// concatenated along their output axis, multiplied once and the product split back, so a block's
/// projections (query, key, value, gates...) run as one large GEMM instead of several small ones.
/// Each product equals `x.matmul(w_i)`, and gradients reach every matrix.
pub(crate) fn fused_matmul(x: &Tensor, weights: &[&Tensor]) -> Vec<Tensor> {
    if weights.is_empty() {
        return Vec::new();
    }
    let sizes: Vec<usize> = weights.iter().map(|w| w.shape()[1]).collect();
    let w = if weights.len() == 1 {
        weights[0].clone()
    } else {
        Tensor::concat(weights, 1)
    };
    let out = x.matmul(&w);
    if weights.len() == 1 {
        return vec![out];
    }
    out.split(&sizes, out.ndim() - 1)
}

pub fn fused_geglu_linear(gu: &Tensor, w_down_tn: &Tensor) -> Tensor {
    let shape = gu.shape();
    let last = shape.len() - 1;
    let two_inter = shape[last];
    let inter = two_inter / 2;
    let orig_dt = gu.dtype();
    let w_dt = w_down_tn.dtype();
    let native_dot = w_dt.is_fp8_or_fp4()
        && matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
    let out_lim = if native_dot { w_dt.max_finite() } else { 0.0 };
    let k = (2.0_f64 / std::f64::consts::PI).sqrt();
    let act = crate::transform::custom_vjp(
        gu,
        move |gu_in| {
            let gf = gu_in.slice_axis(last, 0, inter).to_f32();
            let uf = gu_in.slice_axis(last, inter, two_inter).to_f32();
            let g2 = &gf * &gf;
            let t = (&gf * (g2 * 0.044715 + 1.0) * k).tanh();
            let y_f = &gf * (t + 1.0) * 0.5 * &uf;
            let out = if native_dot {
                y_f.clamp(-out_lim, out_lim).cast(w_dt)
            } else {
                y_f.cast(orig_dt)
            };
            (out, gu_in)
        },
        move |gu_saved, dout| {
            let df = dout.to_f32();
            let gf = gu_saved.slice_axis(last, 0, inter).to_f32();
            let uf = gu_saved.slice_axis(last, inter, two_inter).to_f32();
            let g2 = &gf * &gf;
            let t = (&gf * (&g2 * 0.044715 + 1.0) * k).tanh();
            let half_1pt = (&t + 1.0) * 0.5;
            let gelu_g = &gf * &half_1pt;
            let sech2 = 1.0 - &t * &t;
            let dt = (g2 * (3.0 * 0.044715) + 1.0) * k;
            let dgelu = half_1pt + &gf * sech2 * dt * 0.5;
            let dg = (&df * &uf * dgelu).cast(orig_dt);
            let du = (&df * gelu_g).cast(orig_dt);
            Tensor::concat(&[&dg, &du], last)
        },
    );
    if native_dot {
        crate::tensor::einsum_in(
            "mk,nk->mn",
            &[&act, w_down_tn],
            crate::ir::graph::Dtype::BF16,
        )
    } else if w_dt.is_fp8_or_fp4() {
        crate::tensor::einsum("mk,nk->mn", &[&act, &w_down_tn.to_bf16()])
    } else {
        crate::tensor::einsum("mk,nk->mn", &[&act, w_down_tn])
    }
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

pub fn rms_norm(x: &Tensor, gain: &Tensor, eps: f64) -> Tensor {
    let rank = x.ndim();
    if rank == 0 {
        return x * gain;
    }
    let orig_dtype = x.dtype();
    let gain_dtype = gain.dtype();
    let last = rank - 1;
    if orig_dtype.is_low_precision()
        && rank >= 2
        && gain.ndim() == 1
        && gain.shape()[0] == x.shape()[last]
    {
        return crate::transform::custom_vjp(
            &(x.clone(), gain.clone()),
            move |(xi, gi)| {
                let x32 = xi.to_f32();
                let g32 = if gain_dtype.is_low_precision() {
                    gi.to_f32()
                } else {
                    gi.clone()
                };
                let rstd = ((&x32 * &x32).mean_axis(last).unsqueeze(last) + eps).rsqrt();
                let out = (&x32 * &rstd * &g32).to_dtype(orig_dtype);
                (out, (xi, gi, rstd))
            },
            move |(xi, gi, rstd), dy| {
                let dy32 = dy.to_f32();
                let x32 = xi.to_f32();
                let g32 = if gain_dtype.is_low_precision() {
                    gi.to_f32()
                } else {
                    gi
                };
                let x_hat = &x32 * &rstd;
                let prod = &dy32 * &x_hat;
                let n_batch: usize = x32.shape()[..last].iter().product();
                let h = x32.shape()[last];
                let dg32 = prod.reshape(&[n_batch, h]).sum_axis(0);
                let dg = if gain_dtype.is_low_precision() {
                    dg32.to_dtype(gain_dtype)
                } else {
                    dg32
                };
                let dy_g = &dy32 * &g32;
                let dot = (&dy_g * &x_hat).mean_axis(last).unsqueeze(last);
                let dx = ((&dy_g - &x_hat * &dot) * &rstd).to_dtype(orig_dtype);
                (dx, dg)
            },
        );
    }
    let x32 = if orig_dtype.is_low_precision() {
        x.to_f32()
    } else {
        x.clone()
    };
    let g32 = if gain_dtype.is_low_precision() {
        gain.to_f32()
    } else {
        gain.clone()
    };
    let ms = (&x32 * &x32).mean_axis(last).unsqueeze(last);
    let out = x32 * (ms + eps).rsqrt() * g32;
    if orig_dtype.is_low_precision() {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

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

pub fn mse(pred: &Tensor, target: &Tensor) -> Tensor {
    let d = pred - target;
    (&d * &d).mean()
}

pub fn mse_loss(pred: &Tensor, target: &Tensor) -> Tensor {
    mse(pred, target)
}

pub fn l1_loss(pred: &Tensor, target: &Tensor) -> Tensor {
    (pred - target).abs().mean()
}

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

pub fn huber_loss(pred: &Tensor, target: &Tensor, delta: f64) -> Tensor {
    let d = pred - target;
    let abs_d = d.abs();
    let quad = (&d * &d) * 0.5;
    let lin = (&abs_d - (0.5 * delta)) * delta;
    Tensor::where_select(&abs_d.lt_scalar(delta), &quad, &lin).mean()
}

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

pub fn cosine_similarity(a: &Tensor, b: &Tensor, axis: usize, eps: f64) -> Tensor {
    let dot = (a * b).sum_axis(axis);
    let na = (a * a).sum_axis(axis).max_scalar(eps * eps).sqrt();
    let nb = (b * b).sum_axis(axis).max_scalar(eps * eps).sqrt();
    dot / (na * nb)
}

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

fn align_lm_head_inputs(hc: &Tensor, w: &Tensor) -> (Tensor, Tensor) {
    let h_dt = hc.dtype();
    let w_dt = w.dtype();
    if h_dt == w_dt {
        (hc.clone(), w.clone())
    } else if w_dt.is_low_precision() {
        (hc.to_dtype(w_dt), w.clone())
    } else if h_dt.is_low_precision() {
        (hc.clone(), w.to_dtype(h_dt))
    } else {
        (hc.to_f32(), w.to_f32())
    }
}

pub fn chunked_lm_head_loss_tn(
    hidden: &Tensor,
    lm_head_w_tn: &Tensor,
    chunk_tokens: usize,
    chunk_loss_fn: impl Fn(Tensor) -> Tensor,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let h_flat = hidden.reshape(&[total_tokens, h]);
    let proj = |hc: &Tensor| {
        let (a, b) = align_lm_head_inputs(hc, lm_head_w_tn);
        crate::tensor::einsum_in("mk,nk->mn", &[&a, &b], crate::ir::graph::Dtype::F32)
    };
    if chunk_tokens == 0 || total_tokens <= chunk_tokens {
        return chunk_loss_fn(proj(&h_flat)).to_f32();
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
        let logits_c = proj(&hc);
        acc + chunk_loss_fn(logits_c).to_f32()
    });
    if rem == 0 {
        main_sum * (1.0 / n_chunks as f64)
    } else {
        let h_rem = h_flat.slice_axis(0, main_tokens, total_tokens);
        let rem_loss = chunk_loss_fn(proj(&h_rem)).to_f32();
        (main_sum * (chunk_tokens as f64) + rem_loss * (rem as f64)) * (1.0 / total_tokens as f64)
    }
}

/// Memory-efficient chunked next-token cross-entropy with `[H, V]` LM head and optional logit softcapping.
pub fn chunked_cross_entropy_with_softcap(
    hidden: &Tensor,
    lm_head_w: &Tensor,
    targets: &Tensor,
    chunk_tokens: usize,
    logit_softcap: Option<f64>,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let h_flat = hidden.reshape(&[total_tokens, h]);
    let t_flat = targets.reshape(&[total_tokens]);
    let loss_chunk = |hc: &Tensor, tc: &Tensor| {
        let (a, b) = align_lm_head_inputs(hc, lm_head_w);
        let mut logits = a.matmul_in(&b, crate::ir::graph::Dtype::F32);
        if let Some(cap) = logit_softcap {
            if cap > 0.0 {
                logits = softcap(&logits, cap);
            }
        }
        cross_entropy(&logits, tc)
    };
    if chunk_tokens == 0 || total_tokens <= chunk_tokens {
        return loss_chunk(&h_flat, &t_flat);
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
        acc + loss_chunk(&hc, &tc)
    });
    if rem == 0 {
        main_sum * (1.0 / n_chunks as f64)
    } else {
        let h_rem = h_flat.slice_axis(0, main_tokens, total_tokens);
        let t_rem = t_flat.slice_axis(0, main_tokens, total_tokens);
        let rem_loss = loss_chunk(&h_rem, &t_rem);
        (main_sum * (chunk_tokens as f64) + rem_loss * (rem as f64)) * (1.0 / total_tokens as f64)
    }
}

/// Memory-efficient chunked next-token cross-entropy with tied `[V, H]` embedding/LM head weight and optional softcapping.
///
/// Aligns mixed `hidden`/`lm_head_w_tn` dtypes cleanly and accumulates logits directly in `F32`.
pub fn chunked_cross_entropy_tn(
    hidden: &Tensor,
    lm_head_w_tn: &Tensor,
    targets: &Tensor,
    chunk_tokens: usize,
    logit_softcap: Option<f64>,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let h_flat = hidden.reshape(&[total_tokens, h]);
    let t_flat = targets.reshape(&[total_tokens]);
    let loss_chunk = |hc: &Tensor, tc: &Tensor| {
        let (a, b) = align_lm_head_inputs(hc, lm_head_w_tn);
        let mut logits =
            crate::tensor::einsum_in("mk,nk->mn", &[&a, &b], crate::ir::graph::Dtype::F32);
        if let Some(cap) = logit_softcap {
            if cap > 0.0 {
                logits = softcap(&logits, cap);
            }
        }
        cross_entropy(&logits, tc)
    };
    if chunk_tokens == 0 || total_tokens <= chunk_tokens {
        return loss_chunk(&h_flat, &t_flat);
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
        acc + loss_chunk(&hc, &tc)
    });
    if rem == 0 {
        main_sum * (1.0 / n_chunks as f64)
    } else {
        let h_rem = h_flat.slice_axis(0, main_tokens, total_tokens);
        let t_rem = t_flat.slice_axis(0, main_tokens, total_tokens);
        let rem_loss = loss_chunk(&h_rem, &t_rem);
        (main_sum * (chunk_tokens as f64) + rem_loss * (rem as f64)) * (1.0 / total_tokens as f64)
    }
}

/// Sparse / masked chunked cross-entropy with `[V, H]` head: gathers ONLY the supervised
/// `flat_indices` (`[N_sup]` into flattened `[..., H]`) before projecting into vocabulary space.
///
/// Ideal for MLM, masked signal/token reconstruction, and assistant-only SFT where only a fraction
/// of sequence tokens carry targets — avoiding `V`-way projections on unsupervised positions.
pub fn chunked_cross_entropy_indexed_tn(
    hidden: &Tensor,
    lm_head_w_tn: &Tensor,
    flat_indices: &Tensor,
    targets: &Tensor,
    chunk_tokens: usize,
    logit_softcap: Option<f64>,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let idx = if flat_indices.dtype() == crate::ir::graph::Dtype::I32 {
        flat_indices.clone()
    } else {
        flat_indices.to_dtype(crate::ir::graph::Dtype::I32)
    };
    let selected = hidden.reshape(&[total_tokens, h]).take(&idx);
    chunked_cross_entropy_tn(
        &selected,
        lm_head_w_tn,
        targets,
        chunk_tokens,
        logit_softcap,
    )
}

/// Sparse / masked chunked cross-entropy with `[H, V]` head over `flat_indices`.
pub fn chunked_cross_entropy_indexed(
    hidden: &Tensor,
    lm_head_w: &Tensor,
    flat_indices: &Tensor,
    targets: &Tensor,
    chunk_tokens: usize,
    logit_softcap: Option<f64>,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let total_tokens: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let idx = if flat_indices.dtype() == crate::ir::graph::Dtype::I32 {
        flat_indices.clone()
    } else {
        flat_indices.to_dtype(crate::ir::graph::Dtype::I32)
    };
    let selected = hidden.reshape(&[total_tokens, h]).take(&idx);
    chunked_cross_entropy_with_softcap(&selected, lm_head_w, targets, chunk_tokens, logit_softcap)
}

/// Concatenates multiple streams `[B_i, ...]` along batch axis 0, evaluates shared encoder `f` once
/// (yielding larger GEMMs, larger MoE expert buckets, and `1/K` kernel launches), and slices every
/// output leaf whose leading dimension equals `sum(B_i)` back into per-stream outputs.
///
/// Output leaves whose leading dimension does not equal `sum(B_i)` (such as scalar losses or
/// per-layer statistics) are preserved intact in each returned element.
pub fn batch_fused_apply<O: crate::module::Module>(
    inputs: &[&Tensor],
    f: impl FnOnce(&Tensor) -> O,
) -> Vec<O> {
    assert!(
        !inputs.is_empty(),
        "batch_fused_apply requires at least one input"
    );
    assert!(
        inputs.iter().all(|t| !t.shape().is_empty()),
        "batch_fused_apply requires rank >= 1 inputs"
    );
    if inputs.len() == 1 {
        return vec![f(inputs[0])];
    }
    let sizes: Vec<usize> = inputs.iter().map(|t| t.shape()[0]).collect();
    let total_b: usize = sizes.iter().sum();
    let merged = Tensor::concat(inputs, 0);
    let out = f(&merged);
    let out_leaves = crate::module::leaves(&out);
    let mut results = Vec::with_capacity(inputs.len());
    let mut offset = 0usize;
    for sz in sizes {
        let sliced: Vec<Tensor> = out_leaves
            .iter()
            .map(|t| {
                if t.shape().first().copied() == Some(total_b) {
                    t.slice_axis(0, offset, offset + sz)
                } else {
                    t.clone()
                }
            })
            .collect();
        results.push(
            crate::module::unflatten(&out, &sliced).expect("batch_fused_apply output unflatten"),
        );
        offset += sz;
    }
    results
}

pub fn chunked_cross_entropy(
    hidden: &Tensor,
    lm_head_w: &Tensor,
    targets: &Tensor,
    chunk_tokens: usize,
) -> Tensor {
    chunked_cross_entropy_with_softcap(hidden, lm_head_w, targets, chunk_tokens, None)
}

#[cfg(test)]
mod wave_b_tests {
    use super::*;
    use crate::ir::graph::Dtype;
    use crate::nn::quantized_linear;
    use crate::transform::value_and_grad;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> (f32, f32) {
        let (av, bv) = (a.to_vec_f32().unwrap(), b.to_vec_f32().unwrap());
        let err = av
            .iter()
            .zip(&bv)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        (err, bv.iter().map(|q| q.abs()).fold(0.0f32, f32::max))
    }

    #[test]
    fn fused_matmul_matches_separate_matmuls() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(14);
        let x = crate::rng::randn(&[2, 5, 8]);
        let ws = (
            crate::rng::randn(&[8, 3]),
            crate::rng::randn(&[8, 4]),
            crate::rng::randn(&[8, 2]),
        );
        let fused = |(x, (a, b, c)): (Tensor, (Tensor, Tensor, Tensor))| {
            let o = fused_matmul(&x, &[&a, &b, &c]);
            assert_eq!(o.len(), 3);
            (&o[0] * &o[0]).sum() + o[1].sum() * 2.0 + (&o[2] * 3.0).sum()
        };
        let plain = |(x, (a, b, c)): (Tensor, (Tensor, Tensor, Tensor))| {
            let (p, q, r) = (x.matmul(&a), x.matmul(&b), x.matmul(&c));
            (&p * &p).sum() + q.sum() * 2.0 + (&r * 3.0).sum()
        };
        let inp = (x, ws);
        let (l1, (gx1, (ga1, gb1, gc1))) = value_and_grad(fused, &inp);
        let (l2, (gx2, (ga2, gb2, gc2))) = value_and_grad(plain, &inp);
        for (a, b) in [(l1, l2), (gx1, gx2), (ga1, ga2), (gb1, gb2), (gc1, gc2)] {
            let (e, sc) = max_abs_diff(&a, &b);
            assert!(e <= 1e-4 * sc.max(1.0), "fused_matmul mismatch {e}");
        }
    }

    #[test]
    fn chunked_cross_entropy_indexed_tn_matches_exact_subset_ce_and_mixed_dtypes() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(7);
        let h = crate::rng::randn(&[2, 6, 8]); // F32 hidden
        let w = crate::rng::randn(&[16, 8]).to_bf16(); // BF16 [V, H] head
        let flat_idx = Tensor::from_i32(&[1, 4, 7, 11], &[4]);
        let targets = Tensor::from_i32(&[3, 9, 0, 14], &[4]);

        let (loss_idx, grad_idx) = value_and_grad(
            |hi: Tensor| chunked_cross_entropy_indexed_tn(&hi, &w, &flat_idx, &targets, 2, None),
            &h,
        );
        let (loss_ref, grad_ref) = value_and_grad(
            |hi: Tensor| {
                let sel = hi.reshape(&[12, 8]).take(&flat_idx).to_bf16();
                let logits = crate::tensor::einsum_in("mk,nk->mn", &[&sel, &w], Dtype::F32);
                cross_entropy(&logits, &targets)
            },
            &h,
        );
        let l1 = loss_idx.to_vec_f32().unwrap()[0];
        let l2 = loss_ref.to_vec_f32().unwrap()[0];
        assert!((l1 - l2).abs() < 1e-4, "indexed CE mismatch: {l1} vs {l2}");
        let g1 = grad_idx.to_vec_f32().unwrap();
        let g2 = grad_ref.to_vec_f32().unwrap();
        let max_gdiff = g1
            .iter()
            .zip(&g2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gdiff < 1e-4, "indexed CE grad mismatch: {max_gdiff}");
    }

    #[test]
    fn batch_fused_apply_and_mixed_dtype_quantized_linear_match_separate_calls() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(11);
        let a = crate::rng::randn(&[2, 4, 8]); // F32
        let b = crate::rng::randn(&[3, 4, 8]);
        let w = (crate::rng::randn(&[6, 8]) * 0.25).cast(Dtype::F8E4M3FN);

        let fused = batch_fused_apply(&[&a, &b], |x| {
            let y = quantized_linear(x, &w);
            (y.clone(), y.to_f32().mean_axis(1))
        });
        assert_eq!(fused.len(), 2);
        let sep_a = quantized_linear(&a, &w)
            .to_f32()
            .mean_axis(1)
            .to_vec_f32()
            .unwrap();
        let sep_b = quantized_linear(&b, &w)
            .to_f32()
            .mean_axis(1)
            .to_vec_f32()
            .unwrap();
        let fus_a = fused[0].1.to_vec_f32().unwrap();
        let fus_b = fused[1].1.to_vec_f32().unwrap();
        for (x, y) in sep_a.iter().zip(&fus_a).chain(sep_b.iter().zip(&fus_b)) {
            assert!((x - y).abs() < 1e-3, "fused mismatch: {x} vs {y}");
        }
    }
}
