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

/// tanh-approximate GELU and its derivative, in f32.
fn gelu_and_slope(z: &Tensor) -> (Tensor, Tensor) {
    let k = (2.0_f64 / std::f64::consts::PI).sqrt();
    let z2 = z * z;
    let t = (z * (&z2 * 0.044715 + 1.0) * k).tanh();
    let gelu = z * (&t + 1.0) * 0.5;
    let slope = (&t + 1.0) * 0.5 + z * (1.0 - &t * &t) * ((z2 * (3.0 * 0.044715) + 1.0) * k) * 0.5;
    (gelu, slope)
}

/// GELU-gated linear unit over a fused `[..., 2H]` gate|up tensor (gate first):
/// `gelu(gate + bias) * up` with the tanh-approximate GELU, computed in f32 and returned in the
/// input's dtype. `bias` is `[H]` (or `None`).
///
/// The backward pass keeps only the input and recomputes the activation and its slope from it,
/// fenced with [`Tensor::optimization_barrier_after`] on the incoming gradient so XLA neither
/// merges the recomputation back into the forward pass (which would keep f32 intermediates alive
/// between the passes) nor schedules it before the gradient exists, and it writes the gate|up
/// gradient as one tensor in the input's dtype. Values and gradients are those of the plain
/// expression; on a 1B model at 16 x 4,096 tokens a step this cut peak memory by 13 GB.
pub fn geglu(gate_up: &Tensor, bias: Option<&Tensor>) -> Tensor {
    let shape = gate_up.shape();
    let last = shape.len() - 1;
    let h = shape[last] / 2;
    let dt = gate_up.dtype();
    let has_bias = bias.is_some();
    let bias = bias.cloned().unwrap_or_else(|| Tensor::zeros(&[h]));
    let bias_dt = bias.dtype();
    let split = move |gu: &Tensor, b: &Tensor| {
        let z = gu.slice_axis(last, 0, h).to_f32();
        let z = if has_bias { z + b.to_f32() } else { z };
        (z, gu.slice_axis(last, h, 2 * h).to_f32())
    };
    crate::transform::custom_vjp(
        &(gate_up.clone(), bias),
        move |(gu, b)| {
            let (z, up) = split(&gu, &b);
            let (gelu, _) = gelu_and_slope(&z);
            ((gelu * up).to_dtype(dt), (gu, b))
        },
        move |(gu, b), g| {
            let gu = gu.optimization_barrier_after(&g);
            let (z, up) = split(&gu, &b);
            let (gelu, slope) = gelu_and_slope(&z);
            let gf = g.to_f32();
            let dz = &gf * &up * slope;
            let dup = gf * gelu;
            let rows: usize = dz.shape()[..last].iter().product();
            let dbias = dz.reshape(&[rows, h]).sum_axis(0).to_dtype(bias_dt);
            let dgu = Tensor::concat(&[&dz.to_dtype(dt), &dup.to_dtype(dt)], last);
            (dgu, dbias)
        },
    )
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
            let gu_saved = gu_saved.optimization_barrier_after(&dout);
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
                // Recompute from the saved input only once the gradient exists, so XLA does not
                // merge this with the forward pass and keep f32 intermediates alive between them.
                let xi = xi.optimization_barrier_after(&dy);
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
///
/// Under a first-order gradient (inside `value_and_grad`, no softcap, `chunk_tokens` dividing the
/// token count) the gradients are formed while each chunk's logits are live: three matmuls per
/// chunk instead of four and one pass over the logits fewer, with the same values and gradients.
/// An FP8 (E4M3) head then also runs those matmuls in FP8 on CUDA and TPU. Evaluation and
/// higher-order derivatives take the plain path.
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
    let no_cap = logit_softcap.is_none_or(|cap| cap <= 0.0);
    let chunk = if chunk_tokens == 0 || chunk_tokens >= total_tokens {
        total_tokens
    } else {
        chunk_tokens
    };
    if no_cap && grad_depth() == 1 && total_tokens % chunk == 0 {
        let ones = Tensor::ones(&[total_tokens]);
        return ce_with_forward_grads_tn(hidden, lm_head_w_tn, targets, &ones, chunk)
            * (1.0 / total_tokens as f64);
    }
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

/// Depth of gradient tracing around the current op: 0 outside `value_and_grad`, 1 inside one,
/// 2 or more for higher-order derivatives.
fn grad_depth() -> usize {
    crate::ir::trace::with_active_trace(|tr| tr.grad_depth).unwrap_or(0)
}

/// Weighted next-token cross-entropy against a `[V, H]` head, summed over tokens:
/// `sum_i w_i * (logsumexp(logits_i) - logits_i[target_i])`.
///
/// `hidden` is `[..., H]`, `targets` the matching integer ids and `weights` the matching per-token
/// weights (zero drops a token, as for prompt tokens in supervised fine-tuning); divide by your
/// normaliser (for example `weights.sum()`) for a mean. Logits are computed `chunk_tokens` rows
/// at a time in f32, so the `[N, V]` logits never exist at once. Gradients are formed as in
/// [`chunked_cross_entropy_tn`].
pub fn chunked_cross_entropy_weighted_tn(
    hidden: &Tensor,
    lm_head_w_tn: &Tensor,
    targets: &Tensor,
    weights: &Tensor,
    chunk_tokens: usize,
) -> Tensor {
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let n: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let chunk = if chunk_tokens == 0 || chunk_tokens >= n {
        n
    } else {
        chunk_tokens
    };
    if grad_depth() == 1 && n % chunk == 0 {
        return ce_with_forward_grads_tn(hidden, lm_head_w_tn, targets, weights, chunk);
    }
    let h_flat = hidden.reshape(&[n, h]);
    let t_flat = targets.reshape(&[n]).to_dtype(crate::ir::graph::Dtype::I32);
    let w_flat = weights.reshape(&[n]).to_f32();
    let chunk_sum = |hc: &Tensor, tc: &Tensor, wc: &Tensor| {
        let (a, b) = align_lm_head_inputs(hc, lm_head_w_tn);
        let logits = crate::tensor::einsum_in("mk,nk->mn", &[&a, &b], crate::ir::graph::Dtype::F32);
        let m = tc.shape()[0];
        let lse = logits.logsumexp_axis(1);
        let picked = logits.gather(1, &tc.reshape(&[m, 1])).squeeze(1);
        ((lse - picked) * wc).sum()
    };
    let c = n / chunk;
    let main = c * chunk;
    let hs = h_flat.slice_axis(0, 0, main).reshape(&[c, chunk, h]);
    let ts = t_flat.slice_axis(0, 0, main).reshape(&[c, chunk]);
    let ws = w_flat.slice_axis(0, 0, main).reshape(&[c, chunk]);
    let total = crate::transform::for_loop(c, Tensor::scalar(0.0), |i, acc| {
        acc + chunk_sum(
            &hs.dynamic_slice(&i, 1).squeeze(0),
            &ts.dynamic_slice(&i, 1).squeeze(0),
            &ws.dynamic_slice(&i, 1).squeeze(0),
        )
    });
    if main == n {
        total
    } else {
        total
            + chunk_sum(
                &h_flat.slice_axis(0, main, n),
                &t_flat.slice_axis(0, main, n),
                &w_flat.slice_axis(0, main, n),
            )
    }
}

/// [`chunked_cross_entropy_weighted_tn`] with the gradients formed in the forward pass, used under
/// a first-order gradient (`chunk` divides the token count).
///
/// While each chunk's f32 logits are live, the chunk's softmax gradient is formed and multiplied
/// straight into `dhidden` and an f32 `dhead` accumulator, so the backward pass only scales them
/// by the incoming cotangent: three matmuls per chunk where autodiff needs four (its backward
/// recomputes the logits), and one pass over the logits fewer. Hidden states and head go into the
/// matmuls in the dtype the plain path aligns them to. An FP8 (E4M3) head on CUDA or TPU runs the
/// three matmuls in FP8 as the FP8 linear layers do: the hidden states are clamp-cast to E4M3 for
/// the logits (accumulated and kept in f32), and the softmax gradient goes into the two gradient
/// matmuls as E5M2. Its scale needs no reduction pass: every entry is `w_i * (p - [target])` with
/// `p` in `[0, 1]`, so `max_i |w_i|` bounds it. An FP8 head's gradient is returned in f32.
fn ce_with_forward_grads_tn(
    hidden: &Tensor,
    lm_head_w_tn: &Tensor,
    targets: &Tensor,
    weights: &Tensor,
    chunk_tokens: usize,
) -> Tensor {
    use crate::ir::graph::Dtype;
    let shape = hidden.shape();
    let h = *shape.last().unwrap_or(&1);
    let n: usize = shape[..shape.len().saturating_sub(1)].iter().product();
    let v = lm_head_w_tn.shape()[0];
    let chunk = if chunk_tokens == 0 || chunk_tokens >= n {
        n
    } else {
        chunk_tokens
    };
    if n % chunk != 0 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "cross-entropy chunk {chunk} must divide {n} tokens"
        )));
    }
    let c = n / chunk;
    let hidden_dt = hidden.dtype();
    let head_dt = lm_head_w_tn.dtype();
    let tg = targets.reshape(&[c, chunk]).to_dtype(Dtype::I32);
    let wt = weights.reshape(&[c, chunk]).to_f32();
    let fp8 = head_dt == Dtype::F8E4M3FN
        && matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
    if fp8 {
        return chunked_cross_entropy_fused_fp8(hidden, lm_head_w_tn, &tg, &wt, n, h, v, c, chunk);
    }
    crate::transform::custom_vjp(
        &(hidden.reshape(&[n, h]), lm_head_w_tn.clone()),
        move |(hid, head)| {
            let (hb, wb) = align_lm_head_inputs(&hid, &head);
            let (hb, wb) = if wb.dtype().is_fp8_or_fp4() {
                (hid.to_bf16(), head.to_bf16())
            } else {
                (hb, wb)
            };
            let cd = wb.dtype();
            let hb = hb.reshape(&[c, chunk, h]);
            let ids = Tensor::arange(0.0, v as f64, 1.0).to_i32().reshape(&[1, v]);
            let init = (
                Tensor::scalar(0.0),
                Tensor::zeros(&[v, h]),
                Tensor::zeros(&[c, chunk, h]).to_dtype(cd),
            );
            let (loss, dw, dh) = crate::transform::for_loop(c, init, |i, (loss, dw, dh)| {
                let hc = hb.dynamic_slice(&i, 1).squeeze(0);
                let tc = tg.dynamic_slice(&i, 1).squeeze(0);
                let wc = wt.dynamic_slice(&i, 1).squeeze(0);
                let logits = crate::tensor::einsum_in("mk,nk->mn", &[&hc, &wb], Dtype::F32);
                let lse = logits.logsumexp_axis(1);
                let picked = logits.gather(1, &tc.reshape(&[chunk, 1])).squeeze(1);
                let loss = loss + ((&lse - &picked) * &wc).sum();
                let p = (&logits - &lse.reshape(&[chunk, 1])).exp();
                let hit = ids.eq_tensor(&tc.reshape(&[chunk, 1]));
                let p = Tensor::where_select(&hit, &(&p - 1.0), &p);
                let dlog = (p * wc.reshape(&[chunk, 1])).to_dtype(cd);
                let dhc = crate::tensor::einsum_in("mn,nk->mk", &[&dlog, &wb], cd);
                let dw = dw + crate::tensor::einsum_in("mn,mk->nk", &[&dlog, &hc], Dtype::F32);
                let dh = dh.dynamic_update_slice_axis(&dhc.reshape(&[1, chunk, h]), 0, &i);
                (loss, dw, dh)
            });
            (loss, (dh.reshape(&[n, h]), dw))
        },
        move |(dh, dw), g| {
            let g = g.to_f32();
            let dw = dw * &g;
            (
                (dh.to_f32() * &g).to_dtype(hidden_dt),
                if head_dt.is_fp8_or_fp4() {
                    dw
                } else {
                    dw.to_dtype(head_dt)
                },
            )
        },
    )
}

/// The FP8 path of [`ce_with_forward_grads_tn`]: `hidden` `[N, H]`, an E4M3 head `[V, H]`,
/// targets and weights already shaped `[c, chunk]`. `hidden` is cast to E4M3 after division by
/// the power of two that brings its absolute maximum to 448, and the logits and head gradient are
/// scaled back.
#[allow(clippy::too_many_arguments)]
fn chunked_cross_entropy_fused_fp8(
    hidden: &Tensor,
    head: &Tensor,
    tg: &Tensor,
    wt: &Tensor,
    n: usize,
    h: usize,
    v: usize,
    c: usize,
    chunk: usize,
) -> Tensor {
    use crate::ir::graph::Dtype;
    let hidden_dt = hidden.dtype();
    let x_lim = Dtype::F8E4M3FN.max_finite();
    let g_max = Dtype::F8E5M2.max_finite();
    let tg = tg.clone();
    let wt = wt.clone();
    crate::transform::custom_vjp(
        &(hidden.reshape(&[n, h]), head.clone()),
        move |(hid, head)| {
            let sx = super::quant::pow2_scale(&hid, Dtype::F8E4M3FN);
            let hq = (hid.to_f32() / &sx)
                .clamp(-x_lim, x_lim)
                .cast(Dtype::F8E4M3FN)
                .reshape(&[c, chunk, h]);
            let ids = Tensor::arange(0.0, v as f64, 1.0).to_i32().reshape(&[1, v]);
            let init = (
                Tensor::scalar(0.0),
                Tensor::zeros(&[v, h]),
                Tensor::zeros(&[c, chunk, h]).to_bf16(),
            );
            let (loss, dw, dh) = crate::transform::for_loop(c, init, |i, (loss, dw, dh)| {
                let hc = hq.dynamic_slice(&i, 1).squeeze(0);
                let tc = tg.dynamic_slice(&i, 1).squeeze(0);
                let wc = wt.dynamic_slice(&i, 1).squeeze(0);
                let logits = crate::tensor::einsum_in("mk,nk->mn", &[&hc, &head], Dtype::F32) * &sx;
                let lse = logits.logsumexp_axis(1);
                let picked = logits.gather(1, &tc.reshape(&[chunk, 1])).squeeze(1);
                let loss = loss + ((&lse - &picked) * &wc).sum();
                let p = (&logits - &lse.reshape(&[chunk, 1])).exp();
                let hit = ids.eq_tensor(&tc.reshape(&[chunk, 1]));
                let p = Tensor::where_select(&hit, &(&p - 1.0), &p);
                let bound = wc.abs().max().max_scalar(1e-12);
                let scale = Tensor::scalar(g_max) / &bound;
                let dlog = (p * (&wc * &scale).reshape(&[chunk, 1]))
                    .clamp(-g_max, g_max)
                    .cast(Dtype::F8E5M2);
                let inv = bound * (1.0 / g_max);
                let dhc = crate::tensor::einsum_in("mn,nk->mk", &[&dlog, &head], Dtype::BF16)
                    * inv.to_bf16();
                let dw = dw
                    + crate::tensor::einsum_in("mn,mk->nk", &[&dlog, &hc], Dtype::F32)
                        * (&inv * &sx);
                let dh = dh.dynamic_update_slice_axis(&dhc.reshape(&[1, chunk, h]), 0, &i);
                (loss, dw, dh)
            });
            (loss, (dh.reshape(&[n, h]), dw))
        },
        move |(dh, dw), g| {
            let g = g.to_f32();
            ((dh.to_f32() * &g).to_dtype(hidden_dt), dw * &g)
        },
    )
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

    fn assert_close_rel(a: &Tensor, b: &Tensor, tol: f32, what: &str) {
        let (av, bv) = (a.to_vec_f32().unwrap(), b.to_vec_f32().unwrap());
        let err = av
            .iter()
            .zip(&bv)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        let scale = bv.iter().map(|q| q.abs()).fold(0.0f32, f32::max);
        assert!(
            err <= tol * scale.max(1e-3),
            "{what}: {err} (scale {scale})"
        );
    }

    #[test]
    fn chunked_cross_entropy_gradients_formed_in_forward_match_autodiff() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(11);
        let (n, h, v) = (8, 4, 16);
        let targets = Tensor::from_i32(&[3, 9, 0, 14, 15, 1, 7, 7], &[n]);
        let weights = Tensor::from_f32(&[1.0, 0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0], &[n]);
        let plain = |x: &Tensor, w: &Tensor, wt: &Tensor| {
            let (a, b) = align_lm_head_inputs(x, w);
            let logits = crate::tensor::einsum_in("mk,nk->mn", &[&a, &b], Dtype::F32);
            let lse = logits.logsumexp_axis(1);
            let picked = logits.gather(1, &targets.reshape(&[n, 1])).squeeze(1);
            ((lse - picked) * wt).sum()
        };
        let ones = Tensor::ones(&[n]);
        // bf16 hidden states with an f32 head (matmuls in bf16), and everything in f32.
        for (hdt, tol) in [(Dtype::BF16, 2e-2f32), (Dtype::F32, 1e-5)] {
            let inp = (
                crate::rng::randn(&[n, h]).to_dtype(hdt),
                crate::rng::randn(&[v, h]),
            );
            // Weighted sum: forward-formed gradients under value_and_grad, plain path in eval.
            let (l1, (gh1, gw1)) = value_and_grad(
                |(x, w): (Tensor, Tensor)| {
                    chunked_cross_entropy_weighted_tn(&x, &w, &targets, &weights, 4) * 0.25
                },
                &inp,
            );
            let (l2, (gh2, gw2)) = value_and_grad(
                |(x, w): (Tensor, Tensor)| plain(&x, &w, &weights) * 0.25,
                &inp,
            );
            assert_close_rel(&l1, &l2, 1e-4, "weighted CE loss");
            assert_eq!(gh1.dtype(), hdt);
            assert_close_rel(&gh1.to_f32(), &gh2.to_f32(), tol, "weighted CE dhidden");
            assert_close_rel(&gw1, &gw2, tol, "weighted CE dhead");
            let eval = chunked_cross_entropy_weighted_tn(&inp.0, &inp.1, &targets, &weights, 4);
            assert_close_rel(&(eval * 0.25), &l2, 1e-4, "weighted CE eval");
            // Mean cross-entropy: same split between training and evaluation.
            let (l3, (gh3, gw3)) = value_and_grad(
                |(x, w): (Tensor, Tensor)| chunked_cross_entropy_tn(&x, &w, &targets, 4, None),
                &inp,
            );
            let (l4, (gh4, gw4)) = value_and_grad(
                |(x, w): (Tensor, Tensor)| plain(&x, &w, &ones) * (1.0 / n as f64),
                &inp,
            );
            assert_close_rel(&l3, &l4, 1e-4, "mean CE loss");
            assert_close_rel(&gh3.to_f32(), &gh4.to_f32(), tol, "mean CE dhidden");
            assert_close_rel(&gw3, &gw4, tol, "mean CE dhead");
            let eval = chunked_cross_entropy_tn(&inp.0, &inp.1, &targets, 4, None);
            assert_close_rel(&eval, &l4, 1e-4, "mean CE eval");
        }
    }

    #[test]
    fn chunked_cross_entropy_higher_order_gradients_use_the_plain_path() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(15);
        let (n, h, v) = (4, 3, 6);
        let targets = Tensor::from_i32(&[1, 5, 0, 2], &[n]);
        let head = crate::rng::randn(&[v, h]);
        let x = crate::rng::randn(&[n, h]);
        let dir = crate::rng::randn(&[n, h]);
        // d/dt of the directional derivative along `dir` (a Hessian-vector product).
        let hv = |loss: &dyn Fn(&Tensor) -> Tensor| {
            crate::transform::grad(
                |x: Tensor| {
                    let g = crate::transform::grad(|y: Tensor| loss(&y), &x);
                    (g * &dir).sum()
                },
                &x,
            )
        };
        let ce = |y: &Tensor| chunked_cross_entropy_tn(y, &head, &targets, 2, None);
        let reference = |y: &Tensor| {
            let logits = crate::tensor::einsum_in("mk,nk->mn", &[y, &head], Dtype::F32);
            cross_entropy(&logits, &targets)
        };
        assert_close_rel(&hv(&ce), &hv(&reference), 1e-4, "CE Hessian-vector product");
    }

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
    fn geglu_rms_norm_and_gelu_backwards_match_autodiff() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(13);
        let (n, h) = (6, 8);
        for (dt, tol) in [(Dtype::F32, 1e-5f32), (Dtype::BF16, 2e-2)] {
            let gu = crate::rng::randn(&[2, n, 2 * h]).to_dtype(dt);
            let bias = crate::rng::randn(&[h]) * 0.5;
            let up = crate::rng::randn(&[2, n, h]);
            let fused = |(gu, b): (Tensor, Tensor)| (geglu(&gu, Some(&b)).to_f32() * &up).sum();
            let plain = |(gu, b): (Tensor, Tensor)| {
                let g = gu.slice_axis(2, 0, h).to_f32() + &b;
                let u = gu.slice_axis(2, h, 2 * h).to_f32();
                ((g.gelu() * u).to_dtype(dt).to_f32() * &up).sum()
            };
            let inp = (gu.clone(), bias.clone());
            let (l1, (g1, b1)) = value_and_grad(fused, &inp);
            let (l2, (g2, b2)) = value_and_grad(plain, &inp);
            let (e, sc) = max_abs_diff(&l1, &l2);
            assert!(e <= tol * sc.max(1.0), "{dt:?} geglu loss {e}");
            assert_eq!(g1.dtype(), dt);
            for (a, b) in [(g1, g2), (b1, b2)] {
                let (e, sc) = max_abs_diff(&a.to_f32(), &b.to_f32());
                assert!(e <= tol * sc.max(1.0), "{dt:?} geglu grad {e} (scale {sc})");
            }
            let no_bias = geglu(&gu, None).to_f32();
            let plain_nb = (gu.slice_axis(2, 0, h).to_f32().gelu()
                * gu.slice_axis(2, h, 2 * h).to_f32())
            .to_dtype(dt)
            .to_f32();
            let (e, sc) = max_abs_diff(&no_bias, &plain_nb);
            assert!(e <= tol * sc.max(1.0), "{dt:?} geglu without bias {e}");

            let x = (crate::rng::randn(&[2, n, h]) * 3.0).to_dtype(dt);
            let gain = crate::rng::randn(&[h]) * 0.2 + 1.0;
            let w = crate::rng::randn(&[2, n, h]);
            // rms_norm and gelu recompute behind a barrier in their backward passes; compare
            // with the same expressions written out for autodiff.
            let standard =
                |(x, g): (Tensor, Tensor)| (gelu(&rms_norm(&x, &g, 1e-6)).to_f32() * &w).sum();
            let written_out = |(x, g): (Tensor, Tensor)| {
                let x32 = x.to_f32();
                let y = (&x32 * ((&x32 * &x32).mean_axis(2).unsqueeze(2) + 1e-6).rsqrt() * &g)
                    .to_dtype(dt)
                    .to_f32();
                let k = (2.0_f64 / std::f64::consts::PI).sqrt();
                let t = (&y * (&y * &y * 0.044715 + 1.0) * k).tanh();
                ((&y * (t + 1.0) * 0.5).to_dtype(dt).to_f32() * &w).sum()
            };
            let inp = (x, gain);
            let (l1, (x1, s1)) = value_and_grad(standard, &inp);
            let (l2, (x2, s2)) = value_and_grad(written_out, &inp);
            let (e, sc) = max_abs_diff(&l1, &l2);
            assert!(e <= tol * sc.max(1.0), "{dt:?} rms_norm + gelu loss {e}");
            for (a, b) in [(x1, x2), (s1, s2)] {
                let (e, sc) = max_abs_diff(&a.to_f32(), &b.to_f32());
                assert!(
                    e <= tol * sc.max(1.0),
                    "{dt:?} rms_norm + gelu grad {e} (scale {sc})"
                );
            }
        }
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
    fn chunked_cross_entropy_fused_fp8_matches_bf16_on_rounded_inputs() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        crate::rng::manual_seed(12);
        let (n, h, v) = (8, 16, 32);
        let hid = crate::rng::randn(&[n, h]).to_bf16();
        let head = (crate::rng::randn(&[v, h]) * 0.5).cast(Dtype::F8E4M3FN);
        let targets = Tensor::from_i32(&[3, 9, 0, 14, 15, 1, 7, 31], &[n]);
        let weights = Tensor::from_f32(&[1.0, 0.0, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0], &[n]);
        let (tg, wt) = (targets.reshape(&[2, 4]), weights.reshape(&[2, 4]));
        let inp = (hid.clone(), head.clone());
        let (l1, (gh1, gw1)) = value_and_grad(
            |(x, w): (Tensor, Tensor)| {
                chunked_cross_entropy_fused_fp8(&x, &w, &tg, &wt, n, h, v, 2, 4) * 0.25
            },
            &inp,
        );
        // The bf16 path on the same FP8-rounded operands (hidden rounded at its power-of-two
        // scale): only the E5M2 gradient rounding differs.
        let sx = crate::nn::quant::pow2_scale(&hid, Dtype::F8E4M3FN);
        let hid_r = ((hid.to_f32() / &sx).cast(Dtype::F8E4M3FN).to_f32() * &sx).to_bf16();
        let inp_r = (hid_r, head.to_f32());
        let (l2, (gh2, gw2)) = value_and_grad(
            |(x, w): (Tensor, Tensor)| {
                chunked_cross_entropy_weighted_tn(&x, &w, &targets, &weights, 4) * 0.25
            },
            &inp_r,
        );
        let a = l1.to_vec_f32().unwrap()[0];
        let b = l2.to_vec_f32().unwrap()[0];
        assert!(
            (a - b).abs() < 1e-3 * b.abs().max(1.0),
            "FP8 CE loss {a} vs {b}"
        );
        assert_eq!(gw1.dtype(), Dtype::F32);
        assert_eq!(gh1.dtype(), Dtype::BF16);
        for (x, y) in [(gh1, gh2), (gw1, gw2)] {
            let (xv, yv) = (x.to_vec_f32().unwrap(), y.to_vec_f32().unwrap());
            let err = xv
                .iter()
                .zip(&yv)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            let scale = yv.iter().map(|q| q.abs()).fold(0.0f32, f32::max);
            assert!(
                err <= 0.15 * scale.max(1e-3),
                "FP8 CE grad mismatch {err} (scale {scale})"
            );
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
        // Under `value_and_grad` the gradient is formed in the forward pass, with its bf16
        // matmuls in another order than autodiff's, so it matches to bf16 precision.
        let g_scale = g2.iter().map(|g| g.abs()).fold(0.0f32, f32::max);
        assert!(
            max_gdiff < 1e-2 * g_scale.max(1e-3),
            "indexed CE grad mismatch: {max_gdiff} (scale {g_scale})"
        );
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
