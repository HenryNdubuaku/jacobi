//! Scaled dot-product attention, causal/KV-cache masks, cuDNN fused FMHA, and FlashAttention.

use std::sync::OnceLock;

use crate::ir::graph::Dtype;
use crate::tensor::Tensor;

pub(crate) fn sage_attention_default_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("JACOBI_SAGE_ATTN").ok().as_deref() != Some("0"))
}

/// Computes standard scaled dot-product attention `softmax((q @ k^T) / sqrt(d) + mask) @ v`.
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

/// Builds a lower-triangular additive causal mask `[seq_len, seq_len]` (`0.0` allowed, `-1e9` masked).
pub fn causal_mask(seq_len: usize) -> Tensor {
    let rows = Tensor::arange(0.0, seq_len as f64, 1.0).reshape(&[seq_len, 1]);
    let cols = Tensor::arange(0.0, seq_len as f64, 1.0).reshape(&[1, seq_len]);
    rows.ge(&cols).where_scalars(0.0, -1e9)
}

/// Builds an additive causal mask `[1, 1, step_len, max_seq_len]` for decoding `step_len` tokens
/// starting at dynamic scalar position `pos`.
pub fn kv_cache_mask(max_seq_len: usize, step_len: usize, pos: &Tensor) -> Tensor {
    let q_pos =
        Tensor::arange(0.0, step_len as f64, 1.0).reshape(&[1, 1, step_len, 1]) + &pos.to_f32();
    let k_pos = Tensor::arange(0.0, max_seq_len as f64, 1.0).reshape(&[1, 1, 1, max_seq_len]);
    k_pos.le(&q_pos).where_scalars(0.0, -1e9)
}

/// Builds an additive sliding-window KV-cache mask (`0.0` valid, `-1e9` masked) restricting each
/// query at `q_pos` to attend only to `[q_pos - window + 1, q_pos]`.
///
/// When `max_seq_len <= window` (ring-buffer mode), valid slots before the first wrap are
/// `slot <= q_pos`; once `q_pos >= window - 1`, all `max_seq_len` ring-buffer slots are active.
pub fn kv_cache_sliding_window_mask(
    max_seq_len: usize,
    step_len: usize,
    pos: &Tensor,
    window: usize,
) -> Tensor {
    let q_pos =
        Tensor::arange(0.0, step_len as f64, 1.0).reshape(&[1, 1, step_len, 1]) + &pos.to_f32();
    let k_pos = Tensor::arange(0.0, max_seq_len as f64, 1.0).reshape(&[1, 1, 1, max_seq_len]);
    if max_seq_len <= window {
        return k_pos.le(&q_pos).where_scalars(0.0, -1e9);
    }
    let min_k = &q_pos - (window.saturating_sub(1) as f64);
    let valid = k_pos.le(&q_pos).logical_and(&k_pos.ge(&min_k));
    valid.where_scalars(0.0, -1e9)
}

/// SageAttention with per-head K-smoothing, GQA/MQA head collapse, and native FP8 `Q @ K^T` on CUDA/TPU.
///
/// Supports MHA, GQA, MQA, asymmetric head widths (`D_qk != D_v`, e.g. MLA), and pre-quantized
/// `F8E4M3FN` KV caches (`k.dtype() == Dtype::F8E4M3FN`) for 2x lower KV memory bandwidth during
/// batched rollouts and decoding.
pub fn sage_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: Option<f64>,
) -> Tensor {
    let qs = q.shape();
    let ks = k.shape();
    let vs = v.shape();
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "sage_attention expects 4D [B, H, S, D], got q={:?} k={:?} v={:?}",
            qs, ks, vs
        )));
    }
    let (b, h_q, t_q, d_qk) = (qs[0], qs[1], qs[2], qs[3]);
    let (h_kv, _s_kv, d_v) = (ks[1], ks[2], vs[3]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "sage_attention: h_q={} must be divisible by h_kv={}",
            h_q, h_kv
        )));
    }
    let n_rep = h_q / h_kv;
    let sc = scale.unwrap_or_else(|| 1.0 / (d_qk as f64).sqrt());
    let out_dt = if q.dtype().is_fp8_or_fp4() {
        Dtype::BF16
    } else {
        q.dtype()
    };
    let use_fp8_dot = q
        .engine()
        .or_else(|| crate::runtime::default_engine().ok())
        .map(|e| matches!(e.backend_name(), "cuda" | "tpu"))
        .unwrap_or(false);

    let v_comp = if v.dtype() != out_dt {
        v.to_dtype(out_dt)
    } else {
        v.clone()
    };

    if t_q == 1 {
        let q_g = q.reshape(&[b, h_kv, n_rep, d_qk]);
        let mut scores = if use_fp8_dot {
            let q32 = q_g.to_f32();
            let q_max = q32.abs().max_axis(3).unsqueeze(3).max_scalar(1e-6);
            let s_q = &q_max * (1.0 / 448.0);
            let q_fp8 = (&q32 / &s_q).clamp(-448.0, 448.0).cast(Dtype::F8E4M3FN);

            let (k_fp8, s_k) = if k.dtype() == Dtype::F8E4M3FN {
                (k.clone(), Tensor::scalar(1.0))
            } else {
                let k32 = k.to_f32();
                let k_smooth = &k32 - k32.mean_axis(2).unsqueeze(2);
                let k_max = k_smooth
                    .abs()
                    .max_axis(3)
                    .max_axis(2)
                    .reshape(&[b, h_kv, 1, 1])
                    .max_scalar(1e-6);
                let sk = &k_max * (1.0 / 448.0);
                let kq = (&k_smooth / &sk).clamp(-448.0, 448.0).cast(Dtype::F8E4M3FN);
                (kq, sk)
            };
            let raw = crate::tensor::einsum_in("bhgd,bhsd->bhgs", &[&q_fp8, &k_fp8], Dtype::F32);
            raw * (s_q * s_k * sc)
        } else {
            let k_comp = if k.dtype() != out_dt {
                k.to_dtype(out_dt)
            } else {
                k.clone()
            };
            let k_smooth = &k_comp - k_comp.mean_axis(2).unsqueeze(2);
            crate::tensor::einsum_in(
                "bhgd,bhsd->bhgs",
                &[&q_g.to_dtype(out_dt), &k_smooth],
                Dtype::F32,
            ) * sc
        };

        if let Some(m) = mask {
            let m_adj = if m.ndim() == 4 {
                let ms = m.shape();
                m.reshape(&[ms[0], ms[1], 1, ms[3]])
            } else {
                m.clone()
            };
            scores = scores + m_adj.to_f32();
        }
        let probs = scores.softmax().to_dtype(out_dt);
        let out = crate::tensor::einsum_in("bhgs,bhsd->bhgd", &[&probs, &v_comp], out_dt);
        return out.reshape(&[b, h_q, 1, d_v]);
    }

    let q5 = q.reshape(&[b, h_kv, n_rep, t_q, d_qk]);
    let mut scores = if use_fp8_dot {
        let q32 = q5.to_f32();
        let q_max = q32.abs().max_axis(4).unsqueeze(4).max_scalar(1e-6);
        let s_q = &q_max * (1.0 / 448.0);
        let q_fp8 = (&q32 / &s_q).clamp(-448.0, 448.0).cast(Dtype::F8E4M3FN);

        let (k_fp8, s_k) = if k.dtype() == Dtype::F8E4M3FN {
            (k.clone(), Tensor::scalar(1.0))
        } else {
            let k32 = k.to_f32();
            let k_smooth = &k32 - k32.mean_axis(2).unsqueeze(2);
            let k_max = k_smooth
                .abs()
                .max_axis(3)
                .max_axis(2)
                .reshape(&[b, h_kv, 1, 1, 1])
                .max_scalar(1e-6);
            let sk = &k_max * (1.0 / 448.0);
            let kq = (&k_smooth / &sk.reshape(&[b, h_kv, 1, 1]))
                .clamp(-448.0, 448.0)
                .cast(Dtype::F8E4M3FN);
            (kq, sk)
        };
        let raw = crate::tensor::einsum_in("bhgqd,bhsd->bhgqs", &[&q_fp8, &k_fp8], Dtype::F32);
        raw * (s_q * s_k * sc)
    } else {
        let k_comp = if k.dtype() != out_dt {
            k.to_dtype(out_dt)
        } else {
            k.clone()
        };
        let k_smooth = &k_comp - k_comp.mean_axis(2).unsqueeze(2);
        crate::tensor::einsum_in(
            "bhgqd,bhsd->bhgqs",
            &[&q5.to_dtype(out_dt), &k_smooth],
            Dtype::F32,
        ) * sc
    };

    if let Some(m) = mask {
        let m_adj = if m.ndim() == 4 {
            let ms = m.shape();
            if ms[1] == h_q {
                m.reshape(&[ms[0], h_kv, n_rep, ms[2], ms[3]])
            } else {
                m.unsqueeze(2)
            }
        } else {
            m.clone()
        };
        scores = scores + m_adj.to_f32();
    }
    let probs = scores.softmax().to_dtype(out_dt);
    let out5 = crate::tensor::einsum_in("bhgqs,bhsd->bhgqd", &[&probs, &v_comp], out_dt);
    out5.reshape(&[b, h_q, t_q, d_v])
}

/// Invokes XLA's cuDNN fused FlashAttention custom call (`__cudnn$fmhaSoftmax`) with custom VJP
/// over 4D `[B, H, S, D]` tensors.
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
    let bwd_ws_bytes: usize = std::env::var("JACOBI_CUDNN_FMHA_BWD_WS_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(0);
    let bwd_shared_cfg = if bwd_ws_bytes > 0 {
        format!(
            "\"algorithm\": {{\"algo_id\": \"0\", \"math_type\": \"TENSOR_OP_MATH\", \"tuning_knobs\": {{\"17\": \"1\", \"24\": \"0\"}}, \"is_cudnn_frontend\": true, \"workspace_size\": \"{bwd_ws_bytes}\"}}, \"fmha_scale\": {scale:?}, \"intermediate_tensor_shape\": {{\"element_type\": \"{elem}\", \"dimensions\": [\"{b}\", \"{h_q}\", \"{s_q}\", \"{s_kv}\"], \"tuple_shapes\": [], \"layout\": {{\"dim_level_types\": [], \"dim_unique\": [], \"dim_ordered\": [], \"minor_to_major\": [\"3\", \"2\", \"1\", \"0\"], \"tiles\": [], \"element_size_in_bits\": \"0\", \"memory_space\": \"0\", \"index_primitive_type\": \"PRIMITIVE_TYPE_INVALID\", \"pointer_primitive_type\": \"PRIMITIVE_TYPE_INVALID\", \"dynamic_shape_metadata_prefix_bytes\": \"0\"}}, \"is_dynamic_dimension\": [false, false, false, false]}}, \"is_flash_attention\": true, \"mask_type\": \"{mask_type}\""
        )
    } else {
        shared_cfg.clone()
    };
    let bwd_cfg = format!(
        "{{\"operation_queue_id\": \"0\", \"cudnn_fmha_backend_config\": {{{bwd_shared_cfg}, \"bmm1_grad_gemm1_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"2\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm1_grad_gemm2_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm2_grad_gemm1_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"2\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"bmm2_grad_gemm2_dot_dimension_numbers\": {{\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"3\"], \"lhs_batch_dimensions\": [\"0\", \"2\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}}, \"dropout_rate\": 0.0, \"seed\": 42, \"sliding_window_length\": 0, \"max_seg_per_batch\": 1, \"is_paged_attention\": false}}}}"
    );

    let use_cudnn_bwd =
        d <= 128 || std::env::var("JACOBI_CUDNN_FMHA_BWD_256").ok().as_deref() == Some("1");
    let use_cudnn_stats_bwd = std::env::var("JACOBI_CUDNN_STATS_BWD").ok().as_deref() != Some("0");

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
                let scratch_shape = [bwd_ws_bytes];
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

            tiled_flash_attention_bwd(
                &q_saved,
                &k_saved,
                &v_saved,
                &out,
                &dout_dt,
                use_cudnn_stats_bwd.then_some(&stats),
                causal,
                scale,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tiled_flash_attention_bwd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    out: &Tensor,
    dout: &Tensor,
    lse: Option<&Tensor>,
    causal: bool,
    scale: f64,
) -> (Tensor, Tensor, Tensor) {
    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();
    let (b, h_q, s_q, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (h_kv, s_kv, d_v) = (k_shape[1], k_shape[2], v_shape[3]);
    let dt = q.dtype();
    let group = h_q / h_kv;

    let d_row = (dout.to_f32() * out.to_f32())
        .sum_axis(3)
        .reshape(&[b, h_kv, group, s_q, 1]);
    let lse_g = lse.map(|t| t.to_f32().reshape(&[b, h_kv, group, s_q, 1]));

    let q_tile: usize = std::env::var("JACOBI_FMHA_Q_TILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 64)
        .unwrap_or(512);
    let use_fp8_bwd = dt == crate::ir::graph::Dtype::BF16
        && std::env::var("JACOBI_FMHA_BWD_FP8").ok().as_deref() == Some("1")
        && matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
    if causal && s_q == s_kv && s_q >= 2 * q_tile && s_q % q_tile == 0 {
        let q_g = q.reshape(&[b, h_kv, group, s_q, d]);
        let dout_g = dout.reshape(&[b, h_kv, group, s_q, d_v]);
        let n_tiles = s_q / q_tile;
        let mut dq_blocks: Vec<Tensor> = Vec::with_capacity(n_tiles);
        let mut dk_blocks: Vec<Option<Tensor>> = vec![None; n_tiles];
        let mut dv_blocks: Vec<Option<Tensor>> = vec![None; n_tiles];
        let gq = group * q_tile;

        let quant_e4m3 = |t: &Tensor| -> (Tensor, Tensor) {
            let f = t.to_f32();
            let amax = f.abs().max().max_scalar(1e-12);
            let qmax = crate::ir::graph::Dtype::F8E4M3FN.max_finite();
            let sc = &Tensor::scalar(qmax) / &amax;
            let inv = &amax / qmax;
            let qv = (&f * &sc)
                .clamp(-qmax, qmax)
                .cast(crate::ir::graph::Dtype::F8E4M3FN);
            (qv, inv)
        };
        let quant_e5m2 = |t: &Tensor| -> (Tensor, Tensor) {
            let amax = t.abs().max().max_scalar(1e-12);
            let qmax = crate::ir::graph::Dtype::F8E5M2.max_finite();
            let sc = &Tensor::scalar(qmax) / &amax;
            let inv = &amax / qmax;
            let qv = (t * &sc)
                .clamp(-qmax, qmax)
                .cast(crate::ir::graph::Dtype::F8E5M2);
            (qv, inv)
        };

        let fp8_cached = if use_fp8_bwd {
            let (qq, iq) = quant_e4m3(&q_g);
            let (kq, ik) = quant_e4m3(k);
            let (vq, iv) = quant_e4m3(v);
            let (doq, ido) = quant_e4m3(&dout_g);
            let kq_t = kq.permute(&[0, 1, 3, 2]);
            Some((qq, iq, kq, kq_t, ik, vq, iv, doq, ido))
        } else {
            None
        };

        for t in 0..n_tiles {
            let q_start = t * q_tile;
            let k_end = (t + 1) * q_tile;
            let dt_row = d_row.slice_axis(3, q_start, k_end);

            let (dq_t, dk_t, dv_t) = if let Some((
                ref qq_all,
                ref iq,
                ref kq_all,
                ref kq_t_all,
                ref ik,
                ref vq_all,
                ref iv,
                ref doq_all,
                ref ido,
            )) = fp8_cached
            {
                let qt_q = qq_all
                    .slice_axis(3, q_start, k_end)
                    .reshape(&[b, h_kv, gq, d]);
                let dot_q = doq_all
                    .slice_axis(3, q_start, k_end)
                    .reshape(&[b, h_kv, gq, d_v]);
                let kt_q = kq_all.slice_axis(2, 0, k_end);
                let kt_q_t = kq_t_all.slice_axis(3, 0, k_end);
                let vt_q = vq_all.slice_axis(2, 0, k_end);

                let sc_raw = crate::tensor::einsum_in(
                    "bhgd,bhkd->bhgk",
                    &[&qt_q, &kt_q],
                    crate::ir::graph::Dtype::BF16,
                )
                .to_f32()
                    * (&(iq * ik) * scale);
                let mut sc = sc_raw.reshape(&[b, h_kv, group, q_tile, k_end]);
                let q_pos = Tensor::arange(q_start as f64, k_end as f64, 1.0)
                    .reshape(&[1, 1, 1, q_tile, 1]);
                let k_pos = Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, 1, k_end]);
                sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
                let p = if let Some(ref lg) = lse_g {
                    let lse_t = lg.slice_axis(3, q_start, k_end);
                    (sc - &lse_t).exp()
                } else {
                    sc.softmax()
                };

                let p_qmax = crate::ir::graph::Dtype::F8E4M3FN.max_finite();
                let p_q_t = (&p * p_qmax)
                    .clamp(0.0, p_qmax)
                    .cast(crate::ir::graph::Dtype::F8E4M3FN)
                    .reshape(&[b, h_kv, gq, k_end])
                    .permute(&[0, 1, 3, 2]);
                let dot_q_t = dot_q.permute(&[0, 1, 3, 2]);
                let dv_raw = crate::tensor::einsum_in(
                    "bhkg,bhdg->bhkd",
                    &[&p_q_t, &dot_q_t],
                    crate::ir::graph::Dtype::BF16,
                );
                let dv_t = dv_raw * (ido / p_qmax).cast(dt);

                let dp = crate::tensor::einsum_in(
                    "bhgd,bhkd->bhgk",
                    &[&dot_q, &vt_q],
                    crate::ir::graph::Dtype::BF16,
                )
                .to_f32()
                    * (ido * iv);
                let dp = dp.reshape(&[b, h_kv, group, q_tile, k_end]);
                let ds_f32 = &p * &(dp - &dt_row) * scale;
                let (ds_q_5, ids) = quant_e5m2(&ds_f32);
                let ds_q = ds_q_5.reshape(&[b, h_kv, gq, k_end]);

                let dq_raw = crate::tensor::einsum_in(
                    "bhgk,bhdk->bhgd",
                    &[&ds_q, &kt_q_t],
                    crate::ir::graph::Dtype::BF16,
                );
                let dq_t = (dq_raw * (&ids * ik).cast(dt)).reshape(&[b, h_kv, group, q_tile, d]);

                let ds_q_t = ds_q.permute(&[0, 1, 3, 2]);
                let qt_q_t = qt_q.permute(&[0, 1, 3, 2]);
                let dk_raw = crate::tensor::einsum_in(
                    "bhkg,bhdg->bhkd",
                    &[&ds_q_t, &qt_q_t],
                    crate::ir::graph::Dtype::BF16,
                );
                let dk_t = dk_raw * (&ids * iq).cast(dt);
                (dq_t, dk_t, dv_t)
            } else {
                let qt = q_g.slice_axis(3, q_start, k_end).reshape(&[b, h_kv, gq, d]);
                let dot = dout_g
                    .slice_axis(3, q_start, k_end)
                    .reshape(&[b, h_kv, gq, d_v]);
                let kt = k.slice_axis(2, 0, k_end);
                let vt = v.slice_axis(2, 0, k_end);
                let sc_raw = if dt.is_low_precision() {
                    crate::tensor::einsum_in("bhgd,bhkd->bhgk", &[&qt, &kt], dt).to_f32() * scale
                } else {
                    crate::tensor::einsum("bhgd,bhkd->bhgk", &[&qt, &kt]) * scale
                };
                let mut sc = sc_raw.reshape(&[b, h_kv, group, q_tile, k_end]);
                let q_pos = Tensor::arange(q_start as f64, k_end as f64, 1.0)
                    .reshape(&[1, 1, 1, q_tile, 1]);
                let k_pos = Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, 1, k_end]);
                sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
                let p = if let Some(ref lg) = lse_g {
                    let lse_t = lg.slice_axis(3, q_start, k_end);
                    (sc - &lse_t).exp()
                } else {
                    sc.softmax()
                };

                let p_flat = if dt.is_low_precision() {
                    p.to_dtype(dt).reshape(&[b, h_kv, gq, k_end])
                } else {
                    p.reshape(&[b, h_kv, gq, k_end])
                };
                let dv_t = if dt.is_low_precision() {
                    crate::tensor::einsum_in("bhgk,bhgd->bhkd", &[&p_flat, &dot], dt)
                } else {
                    crate::tensor::einsum("bhgk,bhgd->bhkd", &[&p_flat, &dot])
                };

                let dp = if dt.is_low_precision() {
                    crate::tensor::einsum_in("bhgd,bhkd->bhgk", &[&dot, &vt], dt).to_f32()
                } else {
                    crate::tensor::einsum("bhgd,bhkd->bhgk", &[&dot, &vt])
                }
                .reshape(&[b, h_kv, group, q_tile, k_end]);
                let ds_f32 = &p * &(dp - &dt_row) * scale;
                let ds_flat = if dt.is_low_precision() {
                    ds_f32.to_dtype(dt).reshape(&[b, h_kv, gq, k_end])
                } else {
                    ds_f32.reshape(&[b, h_kv, gq, k_end])
                };
                let dq_t = if dt.is_low_precision() {
                    ds_flat.matmul_in(&kt, dt)
                } else {
                    ds_flat.matmul(&kt)
                }
                .reshape(&[b, h_kv, group, q_tile, d]);
                let dk_t = if dt.is_low_precision() {
                    crate::tensor::einsum_in("bhgk,bhgd->bhkd", &[&ds_flat, &qt], dt)
                } else {
                    crate::tensor::einsum("bhgk,bhgd->bhkd", &[&ds_flat, &qt])
                };
                (dq_t, dk_t, dv_t)
            };

            dq_blocks.push(dq_t);
            for j in 0..=t {
                let s = j * q_tile;
                let e = (j + 1) * q_tile;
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
        return (
            Tensor::concat(&dq_refs, 3).reshape(&[b, h_q, s_q, d]),
            Tensor::concat(&dk_refs, 2),
            Tensor::concat(&dv_refs, 2),
        );
    }

    let q_flat = q.reshape(&[b, h_kv, group * s_q, d]);
    let dout_flat = dout.reshape(&[b, h_kv, group * s_q, d_v]);
    let kt_t = k.permute(&[0, 1, 3, 2]);
    let sc_raw = if dt.is_low_precision() {
        q_flat.matmul_in(&kt_t, dt).to_f32() * scale
    } else {
        q_flat.matmul(&kt_t) * scale
    };
    let mut sc = sc_raw.reshape(&[b, h_kv, group, s_q, s_kv]);
    if causal {
        let q_pos = Tensor::arange(0.0, s_q as f64, 1.0).reshape(&[1, 1, 1, s_q, 1]);
        let k_pos = Tensor::arange(0.0, s_kv as f64, 1.0).reshape(&[1, 1, 1, 1, s_kv]);
        sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
    }
    let p = sc.softmax();
    let p_flat = if dt.is_low_precision() {
        p.to_dtype(dt).reshape(&[b, h_kv, group * s_q, s_kv])
    } else {
        p.reshape(&[b, h_kv, group * s_q, s_kv])
    };
    let dv = if dt.is_low_precision() {
        p_flat.permute(&[0, 1, 3, 2]).matmul_in(&dout_flat, dt)
    } else {
        p_flat.permute(&[0, 1, 3, 2]).matmul(&dout_flat)
    };
    let vt_t = v.permute(&[0, 1, 3, 2]);
    let dp = if dt.is_low_precision() {
        dout_flat.matmul_in(&vt_t, dt).to_f32()
    } else {
        dout_flat.matmul(&vt_t)
    }
    .reshape(&[b, h_kv, group, s_q, s_kv]);
    let ds_f32 = &p * &(dp - &d_row) * scale;
    let ds_flat = if dt.is_low_precision() {
        ds_f32.to_dtype(dt).reshape(&[b, h_kv, group * s_q, s_kv])
    } else {
        ds_f32.reshape(&[b, h_kv, group * s_q, s_kv])
    };
    let dq = if dt.is_low_precision() {
        ds_flat.matmul_in(k, dt)
    } else {
        ds_flat.matmul(k)
    }
    .reshape(&[b, h_q, s_q, d]);
    let dk = if dt.is_low_precision() {
        ds_flat.permute(&[0, 1, 3, 2]).matmul_in(&q_flat, dt)
    } else {
        ds_flat.permute(&[0, 1, 3, 2]).matmul(&q_flat)
    };
    (dq, dk, dv)
}

/// Computes memory-efficient FlashAttention over 4D `[B, H, S, D]` query, key, and value tensors.
///
/// Supports grouped-query attention (`H_q % H_kv == 0`), optional causal masking, and an optional
/// custom attention scale (defaults to `1 / sqrt(D)`). Dispatches to cuDNN fused FMHA on CUDA
/// when eligible and falls back to tiled or standard attention otherwise.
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

    let cudnn_disabled = std::env::var("JACOBI_CUDNN_FMHA").ok().as_deref() == Some("0")
        || crate::runtime::deterministic();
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
    let group = h_q / h_kv;

    let q_tile: usize = std::env::var("JACOBI_FMHA_Q_TILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 64)
        .unwrap_or(512);
    let use_fp8_fwd = orig_dtype == crate::ir::graph::Dtype::BF16
        && std::env::var("JACOBI_FMHA_FWD_FP8").ok().as_deref() == Some("1")
        && matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
    if causal && s_q == s_kv && s_q >= 2 * q_tile && s_q % q_tile == 0 {
        return crate::transform::custom_vjp(
            &(q.clone(), k.clone(), v.clone()),
            move |(q_in, k_in, v_in)| {
                let q_g = q_in.reshape(&[b, h_kv, group, s_q, d]);
                let n_tiles = s_q / q_tile;
                let gq = group * q_tile;
                let mut tiles = Vec::with_capacity(n_tiles);
                let mut lse_tiles = Vec::with_capacity(n_tiles);
                let fp8_fwd_cached = if use_fp8_fwd {
                    let quant = |t: &Tensor| -> (Tensor, Tensor) {
                        let f = t.to_f32();
                        let amax = f.abs().max().max_scalar(1e-12);
                        let qmax = crate::ir::graph::Dtype::F8E4M3FN.max_finite();
                        let sc = &Tensor::scalar(qmax) / &amax;
                        let inv = &amax / qmax;
                        let qv = (&f * &sc)
                            .clamp(-qmax, qmax)
                            .cast(crate::ir::graph::Dtype::F8E4M3FN);
                        (qv, inv)
                    };
                    let (qq, iq) = quant(&q_g);
                    let (kq, ik) = quant(&k_in);
                    let (vq, iv) = quant(&v_in);
                    let vq_t = vq.permute(&[0, 1, 3, 2]);
                    Some((qq, iq, kq, ik, vq_t, iv))
                } else {
                    None
                };
                for t in 0..n_tiles {
                    let q_start = t * q_tile;
                    let k_end = (t + 1) * q_tile;
                    let (out_t, lse_t) = if let Some((
                        ref qq_all,
                        ref iq,
                        ref kq_all,
                        ref ik,
                        ref vq_t_all,
                        ref iv,
                    )) = fp8_fwd_cached
                    {
                        let qt_q = qq_all
                            .slice_axis(3, q_start, k_end)
                            .reshape(&[b, h_kv, gq, d]);
                        let kt_q = kq_all.slice_axis(2, 0, k_end);
                        let vt_q_t = vq_t_all.slice_axis(3, 0, k_end);
                        let sc_raw = crate::tensor::einsum_in(
                            "bhgd,bhkd->bhgk",
                            &[&qt_q, &kt_q],
                            crate::ir::graph::Dtype::BF16,
                        )
                        .to_f32()
                            * (&(iq * ik) * scale_val);
                        let mut sc = sc_raw.reshape(&[b, h_kv, group, q_tile, k_end]);
                        let q_pos = Tensor::arange(q_start as f64, k_end as f64, 1.0)
                            .reshape(&[1, 1, 1, q_tile, 1]);
                        let k_pos =
                            Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, 1, k_end]);
                        sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
                        let sc_max = sc.max_axis(4).unsqueeze(4);
                        let ex = (&sc - &sc_max).exp();
                        let ex_sum = ex.sum_axis(4).unsqueeze(4);
                        let lse_t = &sc_max + &ex_sum.log();
                        let probs = &ex / &ex_sum;
                        let p_qmax = crate::ir::graph::Dtype::F8E4M3FN.max_finite();
                        let p_q = (&probs * p_qmax)
                            .clamp(0.0, p_qmax)
                            .cast(crate::ir::graph::Dtype::F8E4M3FN)
                            .reshape(&[b, h_kv, gq, k_end]);
                        let out_raw = crate::tensor::einsum_in(
                            "bhgk,bhdk->bhgd",
                            &[&p_q, &vt_q_t],
                            crate::ir::graph::Dtype::BF16,
                        );
                        let out_t = (out_raw * (iv / p_qmax).cast(orig_dtype))
                            .reshape(&[b, h_kv, group, q_tile, d_v]);
                        (out_t, lse_t)
                    } else {
                        let qt = q_g.slice_axis(3, q_start, k_end).reshape(&[b, h_kv, gq, d]);
                        let kt_chunk = k_in.slice_axis(2, 0, k_end);
                        let vt_chunk = v_in.slice_axis(2, 0, k_end);
                        let sc_raw = if orig_dtype.is_low_precision() {
                            crate::tensor::einsum_in(
                                "bhgd,bhkd->bhgk",
                                &[&qt, &kt_chunk],
                                orig_dtype,
                            )
                            .to_f32()
                                * scale_val
                        } else {
                            crate::tensor::einsum("bhgd,bhkd->bhgk", &[&qt, &kt_chunk]) * scale_val
                        };
                        let mut sc = sc_raw.reshape(&[b, h_kv, group, q_tile, k_end]);
                        let q_pos = Tensor::arange(q_start as f64, k_end as f64, 1.0)
                            .reshape(&[1, 1, 1, q_tile, 1]);
                        let k_pos =
                            Tensor::arange(0.0, k_end as f64, 1.0).reshape(&[1, 1, 1, 1, k_end]);
                        sc = sc + k_pos.le(&q_pos).where_scalars(0.0, -1e9);
                        let sc_max = sc.max_axis(4).unsqueeze(4);
                        let ex = (&sc - &sc_max).exp();
                        let ex_sum = ex.sum_axis(4).unsqueeze(4);
                        let lse_t = &sc_max + &ex_sum.log();
                        let probs = &ex / &ex_sum;
                        let p_flat = if orig_dtype.is_low_precision() {
                            probs.to_dtype(orig_dtype).reshape(&[b, h_kv, gq, k_end])
                        } else {
                            probs.reshape(&[b, h_kv, gq, k_end])
                        };
                        let out_t = if orig_dtype.is_low_precision() {
                            p_flat.matmul_in(&vt_chunk, orig_dtype)
                        } else {
                            p_flat.matmul(&vt_chunk)
                        }
                        .reshape(&[b, h_kv, group, q_tile, d_v]);
                        (out_t, lse_t)
                    };
                    tiles.push(out_t);
                    lse_tiles.push(lse_t.squeeze(4));
                }
                let tile_refs: Vec<&Tensor> = tiles.iter().collect();
                let lse_refs: Vec<&Tensor> = lse_tiles.iter().collect();
                let out = Tensor::concat(&tile_refs, 3).reshape(&[b, h_q, s_q, d_v]);
                let lse = Tensor::concat(&lse_refs, 3).reshape(&[b, h_q, s_q]);
                (out.clone(), (q_in, k_in, v_in, out, lse))
            },
            move |(q_s, k_s, v_s, out_s, lse_s), dout| {
                let dout_dt = dout.cast(orig_dtype);
                tiled_flash_attention_bwd(
                    &q_s,
                    &k_s,
                    &v_s,
                    &out_s,
                    &dout_dt,
                    Some(&lse_s),
                    true,
                    scale_val,
                )
            },
        );
    }

    let (k4, v4) = if h_q == h_kv {
        (k.clone(), v.clone())
    } else {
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

/// Computes variable-length attention over padded 4D `[B, H, S, D]` tensors using per-batch
/// `q_seq_lens` and `kv_seq_lens` length vectors (`[B]`), with optional causal masking and scale.
///
/// Supports grouped-query attention (`H_q % H_kv == 0`) and zeroes out outputs past each sequence's
/// active query length.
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

    let valid_q = q_pos.lt(&q_lim);
    let valid_k = k_pos.lt(&kv_lim);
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

    let q_keep = valid_q.where_scalars(1.0, 0.0).to_dtype(orig_dtype);
    out * q_keep
}

/// Computes attention over 4D `[B, H, S, D]` tensors with an optional additive or boolean `mask`
/// and optional per-batch `q_seq_lens` / `kv_seq_lens` padding lengths.
///
/// Supports grouped-query attention (`H_q % H_kv == 0`) and delegates to [`flash_attention`] or
/// [`flash_attention_varlen`] when no custom mask is supplied.
pub fn flash_attention_masked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    q_seq_lens: Option<&Tensor>,
    kv_seq_lens: Option<&Tensor>,
    scale: Option<f64>,
) -> Tensor {
    let q_shape = q.shape();
    let k_shape = k.shape();
    let v_shape = v.shape();
    if q_shape.len() != 4 || k_shape.len() != 4 || v_shape.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_masked expects 4D [B, H, S, D] tensors, got q={:?}, k={:?}, v={:?}",
            q_shape, k_shape, v_shape
        )));
    }
    let (b, h_q, s_q, d) = (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
    let (h_kv, s_kv, d_v) = (k_shape[1], k_shape[2], v_shape[3]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_masked query heads ({}) must be divisible by kv heads ({})",
            h_q, h_kv
        )));
    }
    if mask.is_none() && q_seq_lens.is_none() && kv_seq_lens.is_none() {
        return flash_attention(q, k, v, false, scale);
    }
    if mask.is_none() {
        if let (Some(ql), Some(kvl)) = (q_seq_lens, kv_seq_lens) {
            return flash_attention_varlen(q, k, v, ql, kvl, false, scale);
        }
    }
    let scale_val = scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    let orig_dtype = q.dtype();

    let mut bias: Option<Tensor> = mask.map(|m| {
        if m.dtype() == crate::ir::graph::Dtype::I1 {
            m.where_scalars(0.0, -1e9)
        } else {
            m.to_f32()
        }
    });
    if let Some(kvl) = kv_seq_lens {
        let k_pos = Tensor::arange(0.0, s_kv as f64, 1.0).reshape(&[1, 1, 1, s_kv]);
        let kv_lim = kvl.to_f32().reshape(&[b, 1, 1, 1]);
        let kv_bias = k_pos.lt(&kv_lim).where_scalars(0.0, -1e9);
        bias = Some(match bias {
            Some(prev) => prev + kv_bias,
            None => kv_bias,
        });
    }

    let out = if h_q == h_kv {
        let kt = k.permute(&[0, 1, 3, 2]);
        let mut scores = if orig_dtype.is_low_precision() {
            q.matmul_in(&kt, orig_dtype).to_f32() * scale_val
        } else {
            q.matmul(&kt) * scale_val
        };
        if let Some(b_t) = bias {
            scores = scores + b_t;
        }
        let probs = scores.softmax();
        if orig_dtype.is_low_precision() {
            probs.to_dtype(orig_dtype).matmul_in(v, orig_dtype)
        } else {
            probs.matmul(v)
        }
    } else {
        let group = h_q / h_kv;
        let q5 = q.reshape(&[b, h_kv, group, s_q, d]);
        let mut scores = if orig_dtype.is_low_precision() {
            Tensor::einsum_in("bhgqd,bhkd->bhgqk", &[&q5, k], orig_dtype).to_f32() * scale_val
        } else {
            Tensor::einsum("bhgqd,bhkd->bhgqk", &[&q5, k]) * scale_val
        };
        if let Some(b_t) = bias {
            let b_shape = b_t.shape();
            let b5 = if b_shape.len() == 4 && b_shape[1] == h_q {
                b_t.reshape(&[b_shape[0], h_kv, group, b_shape[2], b_shape[3]])
            } else if b_shape.len() == 4 && b_shape[1] == 1 {
                b_t.reshape(&[b_shape[0], 1, 1, b_shape[2], b_shape[3]])
            } else {
                b_t
            };
            scores = scores + b5;
        }
        let probs = scores.softmax();
        let out5 = if orig_dtype.is_low_precision() {
            let p_lo = probs.to_dtype(orig_dtype);
            Tensor::einsum_in("bhgqk,bhkd->bhgqd", &[&p_lo, v], orig_dtype)
        } else {
            Tensor::einsum("bhgqk,bhkd->bhgqd", &[&probs, v])
        };
        out5.reshape(&[b, h_q, s_q, d_v])
    };

    if let Some(ql) = q_seq_lens {
        let q_pos = Tensor::arange(0.0, s_q as f64, 1.0).reshape(&[1, 1, s_q, 1]);
        let q_lim = ql.to_f32().reshape(&[b, 1, 1, 1]);
        let q_keep = q_pos
            .lt(&q_lim)
            .where_scalars(1.0, 0.0)
            .to_dtype(orig_dtype);
        out * q_keep
    } else {
        out
    }
}

#[cfg(test)]
mod fmha_tests {
    use super::*;
    use crate::transform::value_and_grad;

    #[test]
    fn test_flash_attention_packed_matches_dense_document_mask() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(5);
        let (b, t, h_q, h_kv, d) = (2, 32, 4, 2, 8);
        // Row 0: segments [0,10) and [10,25); row 1: [0,32).
        let rows = [vec![(0, 10, 10), (10, 15, 15)], vec![(0, 32, 32)]];
        let flat = [(0, 10, 10), (10, 15, 15), (t, 32, 32)];
        let segs = PackedSegments::from_segments(&flat, b * t, b, 3);
        let q = crate::rng::randn(&[b, t, h_q, d]);
        let k = crate::rng::randn(&[b, t, h_kv, d]);
        let v = crate::rng::randn(&[b, t, h_kv, d]);
        let mut seg = vec![-1i32; b * t];
        for (r, row) in rows.iter().enumerate() {
            for (i, &(s0, l, _)) in row.iter().enumerate() {
                for p in s0..s0 + l {
                    seg[r * t + p] = i as i32;
                }
            }
        }
        let seg_t = Tensor::from_i32(&seg, &[b, t]);
        for causal in [false, true] {
            let dense = |(q, k, v): (Tensor, Tensor, Tensor)| {
                let mut allowed = seg_t
                    .reshape(&[b, 1, t, 1])
                    .eq_tensor(&seg_t.reshape(&[b, 1, 1, t]))
                    .logical_and(&seg_t.ge_scalar(0.0).reshape(&[b, 1, t, 1]));
                if causal {
                    let qp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, t, 1]);
                    let kp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, 1, t]);
                    allowed = allowed.logical_and(&kp.le(&qp));
                }
                let o = flash_attention_masked(
                    &q.permute(&[0, 2, 1, 3]),
                    &k.permute(&[0, 2, 1, 3]),
                    &v.permute(&[0, 2, 1, 3]),
                    Some(&allowed),
                    None,
                    None,
                    None,
                )
                .permute(&[0, 2, 1, 3]);
                let keep = seg_t.ge_scalar(0.0).reshape(&[b, t, 1, 1]);
                let o = Tensor::where_select(&keep, &o, &Tensor::zeros_like(&o));
                (&o * &o).sum()
            };
            let packed = |(q, k, v): (Tensor, Tensor, Tensor)| {
                let o = flash_attention_packed(&q, &k, &v, &segs, causal, None);
                (&o * &o).sum()
            };
            let inp = (q.clone(), k.clone(), v.clone());
            let (l1, (g1q, g1k, g1v)) = value_and_grad(dense, &inp);
            let (l2, (g2q, g2k, g2v)) = value_and_grad(packed, &inp);
            let a = l1.to_vec_f32().unwrap()[0];
            let c = l2.to_vec_f32().unwrap()[0];
            assert!((a - c).abs() < 1e-3 * a.abs().max(1.0), "loss {a} vs {c}");
            for (x, y) in [(g1q, g2q), (g1k, g2k), (g1v, g2v)] {
                let err = x
                    .to_vec_f32()
                    .unwrap()
                    .iter()
                    .zip(y.to_vec_f32().unwrap())
                    .map(|(p, q)| (p - q).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-3, "packed grad mismatch {err}");
            }
        }
    }

    #[test]
    fn test_flash_attention_packed_buckets_match_row_layout() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(6);
        let (b, t, h_q, h_kv, d) = (2, 32, 4, 2, 8);
        let rows = [vec![(0, 6, 6), (6, 15, 15), (21, 3, 3)], vec![(0, 30, 30)]];
        let flat: Vec<(usize, usize, usize)> = rows
            .iter()
            .enumerate()
            .flat_map(|(r, segs)| segs.iter().map(move |&(s0, q, k)| (r * t + s0, q, k)))
            .collect();
        // Short segments in 8-token virtual rows, the rest in 32-token rows.
        let buckets = PackedSegments::bucketed(&flat, b * t, &[(8, 2), (32, 2)]);
        assert_eq!(buckets.len(), 2);
        assert_eq!((buckets[0].rows(), buckets[0].max_segments()), (8, 2));
        assert_eq!((buckets[1].rows(), buckets[1].max_segments()), (2, 2));
        assert_eq!(PackedSegments::bucket_shape(64, 16, 9), (4, 3));
        // 8,192 chunks of 8 tokens in 65,536: 2,048 rows of 32 tokens, two calls of 4,096.
        assert_eq!(
            PackedSegments::bucket_calls(65_536, 8, 8_192),
            vec![(2_048, 2, 4_096); 2]
        );
        assert_eq!(
            PackedSegments::bucket_calls(65_536, 8, 9_000),
            vec![(2_048, 2, 3_000); 3]
        );
        assert_eq!(PackedSegments::bucket_calls(64, 16, 9), vec![(4, 3, 9)]);
        let by_row = PackedSegments::from_segments(&flat, b * t, b, 3);
        let q = crate::rng::randn(&[b, t, h_q, d]);
        let k = crate::rng::randn(&[b, t, h_kv, d]);
        let v = crate::rng::randn(&[b, t, h_kv, d]);
        for causal in [false, true] {
            let one = |(q, k, v): (Tensor, Tensor, Tensor)| {
                let o = flash_attention_packed(&q, &k, &v, &by_row, causal, None);
                (&o * &o).sum()
            };
            let split = |(q, k, v): (Tensor, Tensor, Tensor)| {
                let o = flash_attention_packed_buckets(&q, &k, &v, &buckets, causal, None);
                (&o * &o).sum()
            };
            let inp = (q.clone(), k.clone(), v.clone());
            let (l1, (g1q, g1k, g1v)) = value_and_grad(one, &inp);
            let (l2, (g2q, g2k, g2v)) = value_and_grad(split, &inp);
            let a = l1.to_vec_f32().unwrap()[0];
            let c = l2.to_vec_f32().unwrap()[0];
            assert!((a - c).abs() < 1e-3 * a.abs().max(1.0), "loss {a} vs {c}");
            for (x, y) in [(g1q, g2q), (g1k, g2k), (g1v, g2v)] {
                let err = x
                    .to_vec_f32()
                    .unwrap()
                    .iter()
                    .zip(y.to_vec_f32().unwrap())
                    .map(|(p, q)| (p - q).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-3, "bucketed grad mismatch {err}");
            }
        }
    }

    #[test]
    fn test_flash_attention_documents_matches_dense_prefix_lm_mask() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(7);
        let (b, t, h_q, h_kv, d) = (2, 32, 4, 2, 8);
        // (flat start, prefix length, document length): prefix-LM documents, a causal one and a
        // bidirectional one.
        let docs = [(0, 4, 10), (10, 6, 15), (25, 0, 5), (32, 9, 20), (52, 8, 8)];
        let segs = Documents::bucketed(b, t, &docs, &[(16, 4)], &[(8, 2), (32, 4)]);
        let one = Documents::new(b, t, &docs, 6);
        let (mut doc, mut pre) = (vec![-1i32; b * t], vec![0i32; b * t]);
        for (i, &(s0, p, l)) in docs.iter().enumerate() {
            for (j, pos) in (s0..s0 + l).enumerate() {
                doc[pos] = i as i32;
                pre[pos] = (j < p) as i32;
            }
        }
        let doc_t = Tensor::from_i32(&doc, &[b, t]);
        let pre_t = Tensor::from_i32(&pre, &[b, t]).gt_scalar(0.0);
        let dense = |(q, k, v): (Tensor, Tensor, Tensor)| {
            let qp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, t, 1]);
            let kp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, 1, t]);
            let both_prefix = pre_t
                .reshape(&[b, 1, t, 1])
                .logical_and(&pre_t.reshape(&[b, 1, 1, t]));
            let allowed = doc_t
                .reshape(&[b, 1, t, 1])
                .eq_tensor(&doc_t.reshape(&[b, 1, 1, t]))
                .logical_and(&doc_t.ge_scalar(0.0).reshape(&[b, 1, t, 1]))
                .logical_and(&kp.le(&qp).logical_or(&both_prefix));
            let o = flash_attention_masked(
                &q.permute(&[0, 2, 1, 3]),
                &k.permute(&[0, 2, 1, 3]),
                &v.permute(&[0, 2, 1, 3]),
                Some(&allowed),
                None,
                None,
                None,
            )
            .permute(&[0, 2, 1, 3]);
            let keep = doc_t.ge_scalar(0.0).reshape(&[b, t, 1, 1]);
            let o = Tensor::where_select(&keep, &o, &Tensor::zeros_like(&o));
            (&o * &o).sum()
        };
        let packed = |(q, k, v): (Tensor, Tensor, Tensor)| {
            let o = flash_attention_documents(&q, &k, &v, &segs, None)
                + flash_attention_documents(&q, &k, &v, &one, None);
            (&o * &o).sum() * 0.25
        };
        let inp = (
            crate::rng::randn(&[b, t, h_q, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
        );
        let (l1, (g1q, g1k, g1v)) = value_and_grad(dense, &inp);
        let (l2, (g2q, g2k, g2v)) = value_and_grad(packed, &inp);
        let a = l1.to_vec_f32().unwrap()[0];
        let c = l2.to_vec_f32().unwrap()[0];
        assert!((a - c).abs() < 1e-3 * a.abs().max(1.0), "loss {a} vs {c}");
        for (x, y) in [(g1q, g2q), (g1k, g2k), (g1v, g2v)] {
            let err = x
                .to_vec_f32()
                .unwrap()
                .iter()
                .zip(y.to_vec_f32().unwrap())
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-3, "prefix-LM grad mismatch {err}");
        }
    }

    /// `(start, prefix, len)` documents and each one's prefix chunk lengths.
    type ChunkedCase = (Vec<(usize, usize, usize)>, Vec<Vec<usize>>);

    /// Two rows of 64 tokens: prefixes split into chunks that do not divide them, a split
    /// bidirectional document, chunks of one token, a causal document, a whole prefix and
    /// padding.
    fn chunked_case() -> ChunkedCase {
        let docs = vec![
            (0, 20, 30),
            (30, 10, 10),
            (40, 0, 10),
            (50, 9, 12),
            (64, 33, 50),
            (114, 6, 14),
        ];
        let chunks = vec![
            vec![8, 8, 4],
            vec![3, 3, 3, 1],
            vec![],
            vec![9],
            vec![16, 16, 1],
            vec![1; 6],
        ];
        (docs, chunks)
    }

    /// Documents of random lengths, prefixes and chunk sizes filling `b` rows of `t` tokens.
    fn random_chunked_case(b: usize, t: usize, seed: u64) -> ChunkedCase {
        let mut state = seed;
        let mut next = |n: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % n
        };
        let (mut docs, mut chunks) = (Vec::new(), Vec::new());
        for row in 0..b {
            let mut at = 0;
            while at + 4 < t {
                let len = (4 + next(t / 2)).min(t - at);
                let p = match next(4) {
                    0 => 0,
                    1 => len,
                    _ => 1 + next(len - 1),
                };
                let size = [1, 3, 8, 16, 37, 0][next(6)];
                let lens = if size == 0 || p == 0 {
                    vec![]
                } else {
                    let mut v = vec![size; p / size];
                    if p % size > 0 {
                        v.push(p % size);
                    }
                    v
                };
                docs.push((row * t + at, p, len));
                chunks.push(lens);
                at += len;
            }
        }
        (docs, chunks)
    }

    /// `[B, 1, T, T]` mask of chunked prefix-LM attention, built token by token.
    fn chunked_mask(
        b: usize,
        t: usize,
        docs: &[(usize, usize, usize)],
        chunks: &[Vec<usize>],
    ) -> (Tensor, Tensor) {
        let (mut doc, mut pre, mut chunk) =
            (vec![-1i32; b * t], vec![false; b * t], vec![0; b * t]);
        for (i, (&(s0, p, l), lens)) in docs.iter().zip(chunks).enumerate() {
            doc[s0..s0 + l].fill(i as i32);
            pre[s0..s0 + p].fill(true);
            let mut at = s0;
            for (c, &n) in lens.iter().enumerate() {
                chunk[at..at + n].fill(c);
                at += n;
            }
        }
        let mut allowed = vec![false; b * t * t];
        for row in 0..b {
            for i in 0..t {
                for j in 0..t {
                    let (qi, kj) = (row * t + i, row * t + j);
                    let same = doc[qi] >= 0 && doc[qi] == doc[kj];
                    let seen = if pre[qi] {
                        pre[kj] && chunk[kj] <= chunk[qi]
                    } else {
                        j <= i
                    };
                    allowed[(row * t + i) * t + j] = same && seen;
                }
            }
        }
        let keep: Vec<bool> = doc.iter().map(|&d| d >= 0).collect();
        (
            Tensor::from_bool(&allowed, &[b, 1, t, t]),
            Tensor::from_bool(&keep, &[b, t, 1, 1]),
        )
    }

    /// Loss, output and gradients of `(o * o * w).sum()` for dense-mask attention (f32) and for
    /// `layout`'s attention with the inputs cast to `dtype`, as flat f32 vectors.
    #[allow(clippy::type_complexity)]
    fn chunked_pair(
        (b, t, h_q, h_kv, d): (usize, usize, usize, usize, usize),
        mask: &(Tensor, Tensor),
        layout: &Documents,
        dtype: Dtype,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let w = crate::rng::randn(&[b, t, h_q, d]);
        let inp = (
            crate::rng::randn(&[b, t, h_q, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
        );
        let (allowed, keep) = (mask.0.clone(), mask.1.clone());
        let dense = |(q, k, v): (Tensor, Tensor, Tensor)| {
            let o = flash_attention_masked(
                &q.permute(&[0, 2, 1, 3]),
                &k.permute(&[0, 2, 1, 3]),
                &v.permute(&[0, 2, 1, 3]),
                Some(&allowed),
                None,
                None,
                None,
            )
            .permute(&[0, 2, 1, 3]);
            Tensor::where_select(&keep, &o, &Tensor::zeros_like(&o))
        };
        let chunked = |(q, k, v): (Tensor, Tensor, Tensor)| {
            flash_attention_documents(&q.cast(dtype), &k.cast(dtype), &v.cast(dtype), layout, None)
                .to_f32()
        };
        let run = |f: &dyn Fn((Tensor, Tensor, Tensor)) -> Tensor| {
            let o = f(inp.clone()).to_vec_f32().unwrap();
            let (_, (gq, gk, gv)) = value_and_grad(
                |x: (Tensor, Tensor, Tensor)| {
                    let o = f(x);
                    (&o * &o * &w).sum()
                },
                &inp,
            );
            vec![
                o,
                gq.to_vec_f32().unwrap(),
                gk.to_vec_f32().unwrap(),
                gv.to_vec_f32().unwrap(),
            ]
        };
        (run(&dense), run(&chunked))
    }

    /// Largest difference relative to the largest reference magnitude, per output and gradient.
    fn relative_errors(reference: &[Vec<f32>], other: &[Vec<f32>]) -> Vec<f32> {
        reference
            .iter()
            .zip(other)
            .map(|(a, c)| {
                let top = a.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-6);
                let err = a
                    .iter()
                    .zip(c)
                    .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
                assert!(err.is_finite(), "non-finite result");
                err / top
            })
            .collect()
    }

    #[test]
    fn test_flash_attention_documents_chunked_matches_dense_mask() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(11);
        let (b, t) = (2, 64);
        let (docs, chunks) = chunked_case();
        let mask = chunked_mask(b, t, &docs, &chunks);
        for band in [0, 8] {
            let layout = Documents::chunked(
                b,
                t,
                &docs,
                &chunks,
                band,
                &[(16, 6), (64, 4)],
                &[(16, 6), (64, 4)],
                &[(8, 16), (32, 4)],
            );
            let (dense, chunked) = chunked_pair((b, t, 4, 2, 16), &mask, &layout, Dtype::F32);
            for (name, err) in ["out", "dq", "dk", "dv"]
                .iter()
                .zip(relative_errors(&dense, &chunked))
            {
                assert!(err < 1e-4, "band {band}: chunked {name} mismatch {err}");
            }
        }
    }

    /// Dense reference of the band: each token's attention to the tokens after it in its chunk,
    /// `(o [B * T, H, D], lse [B * T, H])`.
    fn band_reference(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        t: usize,
        chunks: &[(usize, usize)],
    ) -> (Tensor, Tensor) {
        let (qs, g) = (q.shape(), k.shape()[2]);
        let (b, h, d) = (qs[0], qs[2], qs[3]);
        let r = h / g;
        let mut allowed = vec![false; b * t * t];
        for &(at, len) in chunks {
            let row = at / t;
            for i in at..at + len {
                for j in i + 1..at + len {
                    allowed[row * t * t + (i - row * t) * t + (j - row * t)] = true;
                }
            }
        }
        let mask = Tensor::from_bool(&allowed, &[b, 1, 1, t, t]);
        let qg = q.permute(&[0, 2, 1, 3]).reshape(&[b, g, r * t, d]);
        let s = qg
            .matmul(&k.permute(&[0, 2, 3, 1]))
            .reshape(&[b, g, r, t, t])
            / (d as f64).sqrt();
        let s = Tensor::where_select(
            &mask.broadcast_to(&[b, g, r, t, t]),
            &s,
            &Tensor::full(&[b, g, r, t, t], f64::NEG_INFINITY, Dtype::F32),
        );
        let top = s.max_axis(4);
        let any = top.is_finite();
        let top = Tensor::where_select(&any, &top, &Tensor::zeros_like(&top));
        let e = (s - top.unsqueeze(4)).exp();
        let sum = e.sum_axis(4);
        let lse = Tensor::where_select(
            &any,
            &(&top + &sum.log()),
            &Tensor::full(&sum.shape(), f64::NEG_INFINITY, Dtype::F32),
        );
        let p = e / Tensor::where_select(&any, &sum, &Tensor::ones_like(&sum)).unsqueeze(4);
        let o = p
            .reshape(&[b, g, r * t, t])
            .matmul(&v.permute(&[0, 2, 1, 3]))
            .reshape(&[b, g, r, t, d])
            .permute(&[0, 3, 1, 2, 4])
            .reshape(&[b * t, h, d]);
        let lse = lse.permute(&[0, 3, 1, 2]).reshape(&[b * t, h]);
        (o, lse)
    }

    #[test]
    fn test_band_chunks_match_dense_reference() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(17);
        // Rows of 40 tokens (not a multiple of the 8-token blocks); chunks of 2 to 8 tokens,
        // some across block boundaries, none across rows.
        let (b, t, h_q, h_kv, d) = (2, 40, 4, 2, 8);
        let chunks = [(0, 8), (8, 5), (13, 2), (30, 7), (40, 8), (51, 3), (70, 6)];
        let band = BandChunks::new(b * t, 8, &chunks);
        let scale = 1.0 / (d as f64).sqrt();
        let (q, k, v) = (
            crate::rng::randn(&[b, t, h_q, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
        );
        let (o, lse) = band.forward(&q, &k, &v, scale);
        let (o_ref, lse_ref) = band_reference(&q, &k, &v, t, &chunks);
        let finite = |x: &Tensor| {
            x.to_vec_f32()
                .unwrap()
                .iter()
                .map(|v| if v.is_finite() { *v } else { -1e4 })
                .collect::<Vec<f32>>()
        };
        let errors = relative_errors(
            &[o_ref.to_vec_f32().unwrap(), finite(&lse_ref)],
            &[o.to_vec_f32().unwrap(), finite(&lse)],
        );
        // f32 matmuls may run in TF32 on GPUs.
        assert!(errors.iter().all(|e| *e < 2e-3), "band forward {errors:?}");

        // Alone, the band's output and statistics are the attention's own, so its backward is
        // the gradient of its forward.
        let w = crate::rng::randn(&[b * t, h_q, d]);
        let (_, (gq, gk, gv)) = value_and_grad(
            |(q, k, v): (Tensor, Tensor, Tensor)| (band.forward(&q, &k, &v, scale).0 * &w).sum(),
            &(q.clone(), k.clone(), v.clone()),
        );
        let o4 = o.reshape(&[b, t, h_q, d]);
        let (dq, dk, dv) = band.backward(&q, &k, &v, &o4, &lse, &w.reshape(&[b, t, h_q, d]), scale);
        let errors = relative_errors(
            &[gq, gk, gv].map(|g| g.to_vec_f32().unwrap()),
            &[dq, dk, dv].map(|g| g.to_vec_f32().unwrap()),
        );
        assert!(errors.iter().all(|e| *e < 2e-3), "band backward {errors:?}");
    }

    #[test]
    fn test_band_chunks_in_room_match_every_block() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(23);
        // Rows of 40 tokens in blocks of 8: chunks in blocks 0, 1 (from 8 and across into 2),
        // 3 and 4 (across), 6, 8; blocks 5, 7 and 9 hold none.
        let (b, t, h_q, h_kv, d) = (2, 40, 4, 2, 8);
        let chunks = [(1, 6), (8, 5), (13, 6), (30, 7), (48, 8), (66, 3)];
        assert_eq!(band_blocks(8, &chunks), vec![0, 1, 2, 3, 4, 6, 8]);
        let docs = [(0, 20, 30), (30, 10, 10), (48, 22, 32)];
        let lens: [&[usize]; 3] = [&[1, 6, 1, 5, 6, 1], &[7, 1, 1, 1], &[8, 10, 3, 1]];
        // the chunks above, as `Documents::chunked` finds them (chunks of one token and past the
        // band are not the band's)
        assert_eq!(Documents::band_blocks(&docs, &lens, 8), 7);
        let every = BandChunks::new(b * t, 8, &chunks);
        let room = BandChunks::in_room(b * t, 8, &chunks, 9);
        let scale = 1.0 / (d as f64).sqrt();
        let (q, k, v) = (
            crate::rng::randn(&[b, t, h_q, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
            crate::rng::randn(&[b, t, h_kv, d]),
        );
        let w = crate::rng::randn(&[b, t, h_q, d]);
        let run = |band: &BandChunks| {
            let (o, lse) = band.forward(&q, &k, &v, scale);
            let o4 = o.reshape(&[b, t, h_q, d]);
            let (dq, dk, dv) = band.backward(&q, &k, &v, &o4, &lse, &w, scale);
            let lse: Vec<f32> = lse
                .to_vec_f32()
                .unwrap()
                .iter()
                .map(|v| if v.is_finite() { *v } else { -1e4 })
                .collect();
            [o, dq, dk, dv]
                .map(|x| x.to_vec_f32().unwrap())
                .into_iter()
                .chain([lse])
                .collect::<Vec<_>>()
        };
        let errors = relative_errors(&run(&every), &run(&room));
        assert!(errors.iter().all(|e| *e < 1e-5), "band in room {errors:?}");
    }

    #[test]
    #[should_panic(expected = "past its room")]
    fn test_band_chunks_past_their_room_panic() {
        BandChunks::in_room(80, 8, &[(1, 6), (8, 5), (30, 7)], 3);
    }

    #[test]
    fn test_flash_attention_documents_chunked_bf16_random_layouts() {
        // On CUDA this runs cuDNN's ragged calls merged by their statistics; elsewhere the
        // dense mask in bf16. Either way it must match the f32 dense mask to bf16 accuracy.
        let _ = crate::runtime::default_engine();
        for (seed, t) in [(3u64, 128usize), (5, 256)] {
            crate::rng::manual_seed(seed);
            let b = 2;
            let (docs, chunks) = random_chunked_case(b, t, seed);
            let n = docs.len();
            let mask = chunked_mask(b, t, &docs, &chunks);
            // the band over every block, and over the room its chunks need (and one more)
            let needed = Documents::band_blocks(&docs, &chunks, 16);
            for (band, room) in [(0, 0), (16, 0), (16, needed + 1)] {
                let layout = Documents::chunked_in_room(
                    b,
                    t,
                    &docs,
                    &chunks,
                    band,
                    room,
                    &[(16, n), (t, n)],
                    &[(16, n), (t, n)],
                    &[(8, b * t / 2), (64, b * t / 8)],
                );
                let (dense, chunked) = chunked_pair((b, t, 4, 2, 64), &mask, &layout, Dtype::BF16);
                let errors = relative_errors(&dense, &chunked);
                eprintln!(
                    "chunked bf16 on {:?}, seed {seed}, band {band}, room {room}: relative errors (out, dq, dk, dv) {errors:?}",
                    crate::runtime::backend_name()
                );
                for (name, err) in ["out", "dq", "dk", "dv"].iter().zip(errors) {
                    assert!(
                        err < 3e-2,
                        "seed {seed}, band {band}, room {room}: chunked bf16 {name} mismatch {err}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_flash_attention_documents_chunked_without_splits_matches_bucketed() {
        let _ = crate::runtime::default_engine();
        crate::rng::manual_seed(13);
        let (b, t) = (2, 64);
        let (docs, _) = chunked_case();
        let whole: Vec<Vec<usize>> = vec![vec![]; docs.len()];
        let buckets = [(16, 6), (64, 4)];
        let chunked = Documents::chunked(b, t, &docs, &whole, 8, &buckets, &buckets, &[(8, 4)]);
        let plain = Documents::bucketed(b, t, &docs, &buckets, &buckets);
        let (q, k, v) = (
            crate::rng::randn(&[b, t, 4, 16]),
            crate::rng::randn(&[b, t, 2, 16]),
            crate::rng::randn(&[b, t, 2, 16]),
        );
        let a = flash_attention_documents(&q, &k, &v, &plain, None)
            .to_vec_f32()
            .unwrap();
        let c = flash_attention_documents(&q, &k, &v, &chunked, None)
            .to_vec_f32()
            .unwrap();
        let err = relative_errors(&[a], &[c])[0];
        assert!(
            err < 1e-5,
            "unsplit chunked layout differs from bucketed {err}"
        );
    }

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
                    tiled_flash_attention_bwd(&qs, &ks, &vs, &out, &dout, None, true, scale)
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

/// One ragged segment: the queries at flat tokens `q_start..q_start + q_len` attend to the keys
/// and values at `kv_start..kv_start + kv_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) q_start: usize,
    pub(crate) q_len: usize,
    pub(crate) kv_start: usize,
    pub(crate) kv_len: usize,
}

impl Span {
    fn same_start(start: usize, q_len: usize, kv_len: usize) -> Self {
        Self {
            q_start: start,
            q_len,
            kv_start: start,
            kv_len,
        }
    }
}

/// The most ragged sequences (virtual rows x slots) cuDNN runs in one call; more fail with
/// `b > REMAP_MAX_BATCH`.
const MAX_SEQUENCES: usize = 4096;

/// The spans of one cuDNN call of a length bucket and the virtual rows and slots that hold them.
#[derive(Debug, Clone)]
struct SpanBucket {
    spans: Vec<Span>,
    rows: usize,
    slots: usize,
}

impl SpanBucket {
    fn layout(&self, total_tokens: usize) -> PackedSegments {
        PackedSegments::from_spans(&self.spans, total_tokens, self.rows, self.slots)
    }

    /// Tokens of one virtual row.
    fn row_len(&self, total_tokens: usize) -> usize {
        total_tokens / self.rows
    }
}

/// Ragged ("packed") segment layout for [`flash_attention_packed`]: several independent
/// sequences (documents) packed back to back inside each `[B, T]` row.
///
/// Stored in cuDNN's global form, in token units: `q_seqlen`/`kv_seqlen` are `[B, M]` `i32`
/// segment lengths and `q_offsets`/`kv_offsets` are `[B, M + 1]` `i32` global token offsets
/// (`row * T + start`), all with every real segment shifted to the front of the flattened array
/// (lengths padded with `0`, offsets padded with `B * T`). `M` is the maximum number of segments
/// per row. Build it on the host with [`PackedSegments::bucketed`].
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub(crate) struct PackedSegments {
    pub(crate) q_seqlen: Tensor,
    pub(crate) kv_seqlen: Tensor,
    pub(crate) q_offsets: Tensor,
    pub(crate) kv_offsets: Tensor,
}

impl PackedSegments {
    /// [`PackedSegments::from_spans`] for `(start, q_len, kv_len)` segments whose queries and
    /// keys start together.
    #[cfg(test)]
    pub fn from_segments(
        segments: &[(usize, usize, usize)],
        total_tokens: usize,
        rows: usize,
        max_segments: usize,
    ) -> Self {
        let spans: Vec<Span> = segments
            .iter()
            .map(|&(start, q_len, kv_len)| Span::same_start(start, q_len, kv_len))
            .collect();
        Self::from_spans(&spans, total_tokens, rows, max_segments)
    }

    /// Builds a layout that ignores row boundaries: every [`Span`] places its queries and keys
    /// by flat token index into the `total_tokens` tokens of the batch, and cuDNN sees the batch
    /// as `rows` virtual rows of `total_tokens / rows` tokens with `max_segments` slots each.
    ///
    /// Every span must be at most `total_tokens / rows` long and there may be at most
    /// `rows * max_segments` of them; where a span sits does not matter. cuDNN's backward
    /// accumulates `dQ` in an f32 buffer of `rows * max_segments * (total_tokens / rows)` tokens,
    /// so many short virtual rows with one or two slots each cost far less than full-length rows
    /// with room for every document. See [`PackedSegments::bucketed`].
    fn from_spans(spans: &[Span], total_tokens: usize, rows: usize, max_segments: usize) -> Self {
        let m = max_segments.max(2);
        let (q_len, kv_len, q_off, kv_off) = Self::span_host_arrays(spans, total_tokens, rows, m);
        Self::from_host(&q_len, &kv_len, &q_off, &kv_off, rows, m)
    }

    /// Splits `segments` (flat `(start, q_len, kv_len)`: queries and keys of `start..start + len`)
    /// into length buckets. `buckets` lists `(virtual_row_len, capacity)` in increasing length;
    /// each segment goes to the first bucket whose virtual rows are long enough. A bucket with
    /// capacity `c` and virtual rows of `l` tokens gets `total_tokens / l` rows of
    /// `max(2, ceil(c * l / total_tokens))` slots (XLA only passes segment offsets to cuDNN with
    /// at least two slots per row, so layouts never use one). Buckets with zero capacity are
    /// skipped. cuDNN runs at most 4,096 segment slots in one call, so a bucket that needs more
    /// gets at most 2,048 longer virtual rows and is split over several layouts, one call each.
    /// Panics if a segment fits no bucket or a bucket overflows its capacity.
    pub fn bucketed(
        segments: &[(usize, usize, usize)],
        total_tokens: usize,
        buckets: &[(usize, usize)],
    ) -> Vec<Self> {
        let spans: Vec<Span> = segments
            .iter()
            .map(|&(start, q_len, kv_len)| Span::same_start(start, q_len, kv_len))
            .collect();
        Self::bucket_spans(&spans, total_tokens, buckets)
            .iter()
            .map(|b| b.layout(total_tokens))
            .collect()
    }

    /// The buckets of [`PackedSegments::bucketed`] for [`Span`]s: every bucket with a nonzero
    /// capacity, in order, with the spans it holds.
    fn bucket_spans(
        spans: &[Span],
        total_tokens: usize,
        buckets: &[(usize, usize)],
    ) -> Vec<SpanBucket> {
        let mut parts: Vec<Vec<Span>> = vec![Vec::new(); buckets.len()];
        for &span in spans {
            let len = span.q_len.max(span.kv_len);
            let k = buckets
                .iter()
                .position(|&(l, _)| len <= l)
                .unwrap_or_else(|| panic!("segment of {len} tokens fits no bucket"));
            parts[k].push(span);
        }
        let mut out = Vec::new();
        for (&(l, cap), spans) in buckets.iter().zip(parts) {
            if cap == 0 {
                continue;
            }
            assert!(
                spans.len() <= cap,
                "{} segments for the {l}-token bucket of capacity {cap}",
                spans.len()
            );
            let calls = Self::bucket_calls(total_tokens, l, cap);
            let mut rest = spans.as_slice();
            for &(rows, slots, held) in &calls {
                let take = held.min(rest.len());
                out.push(SpanBucket {
                    spans: rest[..take].to_vec(),
                    rows,
                    slots,
                });
                rest = &rest[take..];
            }
        }
        out
    }

    /// The cuDNN calls of a bucket with virtual rows of `len` tokens and room for `cap`
    /// segments, each `(rows, slots per row, segments held)`: one call of
    /// [`PackedSegments::bucket_shape`] when it has at most [`MAX_SEQUENCES`] slots in all;
    /// otherwise at most `MAX_SEQUENCES / 2` longer virtual rows and as many calls as the
    /// segments need.
    fn bucket_calls(total_tokens: usize, len: usize, cap: usize) -> Vec<(usize, usize, usize)> {
        let (rows, slots) = Self::bucket_shape(total_tokens, len, cap);
        if rows * slots <= MAX_SEQUENCES {
            return vec![(rows, slots, cap)];
        }
        let rows = (1..=rows.min(MAX_SEQUENCES / 2))
            .rev()
            .find(|r| total_tokens % r == 0)
            .unwrap_or(1);
        let mut calls = cap.div_ceil(MAX_SEQUENCES);
        loop {
            let held = cap.div_ceil(calls);
            let slots = held.div_ceil(rows).max(2);
            if rows * slots <= MAX_SEQUENCES {
                return vec![(rows, slots, held); calls];
            }
            calls += 1;
        }
    }

    /// `(rows, slots per row)` of a bucket with virtual rows of `len` tokens and room for `cap`
    /// segments.
    pub fn bucket_shape(total_tokens: usize, len: usize, cap: usize) -> (usize, usize) {
        assert!(
            len > 0 && total_tokens % len == 0,
            "bucket length {len} must divide {total_tokens} tokens"
        );
        let rows = total_tokens / len;
        (rows, cap.div_ceil(rows).max(2))
    }

    fn from_host(
        q_len: &[i32],
        kv_len: &[i32],
        q_off: &[i32],
        kv_off: &[i32],
        b: usize,
        m: usize,
    ) -> Self {
        Self {
            q_seqlen: Tensor::from_i32(q_len, &[b, m]),
            kv_seqlen: Tensor::from_i32(kv_len, &[b, m]),
            q_offsets: Tensor::from_i32(q_off, &[b, m + 1]),
            kv_offsets: Tensor::from_i32(kv_off, &[b, m + 1]),
        }
    }

    /// Host-side arrays of [`PackedSegments::from_spans`].
    fn span_host_arrays(
        spans: &[Span],
        total_tokens: usize,
        rows: usize,
        max_segments: usize,
    ) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        assert!(
            rows > 0 && total_tokens % rows == 0,
            "{rows} virtual rows must divide {total_tokens} tokens"
        );
        let row_len = total_tokens / rows;
        assert!(
            spans.len() <= rows * max_segments,
            "{} segments do not fit {rows} x {max_segments} slots",
            spans.len()
        );
        let slots = rows * max_segments;
        let mut q_len = vec![0i32; slots];
        let mut kv_len = vec![0i32; slots];
        let mut q_off = vec![total_tokens as i32; rows * (max_segments + 1)];
        let mut kv_off = vec![total_tokens as i32; rows * (max_segments + 1)];
        for (n, span) in spans.iter().enumerate() {
            let (ql, kl) = (span.q_len, span.kv_len);
            assert!(
                ql.max(kl) <= row_len,
                "segment of {} tokens is longer than the {row_len}-token virtual rows",
                ql.max(kl)
            );
            assert!(
                span.q_start + ql <= total_tokens && span.kv_start + kl <= total_tokens,
                "segment overruns the batch"
            );
            q_len[n] = ql as i32;
            kv_len[n] = kl as i32;
            q_off[n] = span.q_start as i32;
            kv_off[n] = span.kv_start as i32;
        }
        (q_len, kv_len, q_off, kv_off)
    }

    /// Maximum segments per row (`M`).
    pub fn max_segments(&self) -> usize {
        self.q_seqlen.shape()[1]
    }

    /// Rows cuDNN sees (`B`, or the virtual row count of [`PackedSegments::from_spans`]).
    pub fn rows(&self) -> usize {
        self.q_seqlen.shape()[0]
    }

    /// `[B, T]` boolean mask of positions covered by some segment (`q = true` for query
    /// segments, `false` for key/value segments).
    fn covered(&self, b: usize, t: usize, query: bool) -> Tensor {
        let (lens, offs) = if query {
            (&self.q_seqlen, &self.q_offsets)
        } else {
            (&self.kv_seqlen, &self.kv_offsets)
        };
        let slots = self.rows() * self.max_segments();
        let starts = offs
            .reshape(&[self.rows() * (self.max_segments() + 1)])
            .slice_axis(0, 0, slots)
            .reshape(&[1, slots]);
        let ends = &starts + &lens.reshape(&[1, slots]);
        let pos = Tensor::arange(0.0, (b * t) as f64, 1.0)
            .to_i32()
            .reshape(&[b * t, 1]);
        pos.ge(&starts)
            .logical_and(&pos.lt(&ends))
            .to_i32()
            .max_axis(1)
            .gt_scalar(0.0)
            .reshape(&[b, t])
    }

    /// `[B, T]` segment index of every position (`-1` where uncovered).
    fn segment_ids(&self, b: usize, t: usize, query: bool) -> Tensor {
        let (lens, offs) = if query {
            (&self.q_seqlen, &self.q_offsets)
        } else {
            (&self.kv_seqlen, &self.kv_offsets)
        };
        let slots = self.rows() * self.max_segments();
        let starts = offs
            .reshape(&[self.rows() * (self.max_segments() + 1)])
            .slice_axis(0, 0, slots)
            .reshape(&[1, slots]);
        let ends = &starts + &lens.reshape(&[1, slots]);
        let pos = Tensor::arange(0.0, (b * t) as f64, 1.0)
            .to_i32()
            .reshape(&[b * t, 1]);
        let hit = pos.ge(&starts).logical_and(&pos.lt(&ends));
        let idx = Tensor::arange(0.0, slots as f64, 1.0)
            .to_i32()
            .reshape(&[1, slots]);
        Tensor::where_select(&hit, &idx, &Tensor::full(&[b * t, slots], -1.0, Dtype::I32))
            .max_axis(1)
            .reshape(&[b, t])
    }
}

/// [`flash_attention_packed`] over several disjoint layouts (for example the length buckets of
/// [`PackedSegments::bucketed`]), summed: every call is zero outside its own segments.
pub(crate) fn flash_attention_packed_buckets(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    buckets: &[PackedSegments],
    causal: bool,
    scale: Option<f64>,
) -> Tensor {
    let mut parts = buckets
        .iter()
        .map(|segs| flash_attention_packed(q, k, v, segs, causal, scale));
    let first = match parts.next() {
        Some(p) => p,
        None => {
            return Tensor::from_error(crate::error::Error::msg(
                "flash_attention_packed_buckets needs at least one layout",
            ));
        }
    };
    parts.fold(first, |acc, p| acc + p)
}

/// Documents packed back to back in a `[B, T]` batch, each with an optional bidirectional prefix,
/// for [`flash_attention_documents`] and [`crate::nn::MultiheadAttention::forward_documents`].
///
/// A document is `(start, prefix_len, len)`: tokens `start..start + len`, `start` a flat index
/// into the `B * T` tokens. Its first `prefix_len` tokens are a prefix that attends to the whole
/// prefix; the rest attend causally to the prefix and to earlier tokens; nothing attends across
/// documents. `prefix_len = 0` gives a causal document (packed language-model pretraining),
/// `prefix_len = len` a bidirectional one (an encoder), anything between a prefix-LM (an input of
/// any kind followed by generated text). Tokens outside every document attend to nothing and
/// get zeros. The layout also carries every token's position within its document, for RoPE.
///
/// [`Documents::chunked`] can split prefixes into chunks that are read in order (a prefix that
/// streams in): a prefix token then attends to its own chunk and the chunks before it.
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub struct Documents {
    pub(crate) prefix: Vec<PackedSegments>,
    pub(crate) causal: Vec<PackedSegments>,
    pub(crate) is_prefix: Tensor,
    pub(crate) positions: Tensor,
    pub(crate) chunks: Option<PrefixChunks>,
}

impl Documents {
    /// The layout for `documents` in a `[batch, seq_len]` batch, with room for `max_documents`
    /// documents. Keep `max_documents` the same from batch to batch so compiled steps are reused.
    pub fn new(
        batch: usize,
        seq_len: usize,
        documents: &[(usize, usize, usize)],
        max_documents: usize,
    ) -> Self {
        let cap = [(seq_len, max_documents)];
        Self::bucketed(batch, seq_len, documents, &cap, &cap)
    }

    /// [`Documents::new`] with the prefixes and documents split into length buckets, each
    /// `(virtual_row_len, capacity)` in increasing length (lengths dividing `batch * seq_len`).
    /// On CUDA the backward pass of the packed attention costs in proportion to rows x slots x
    /// row length, so short documents in short virtual rows cost less; every bucket must hold its
    /// documents and stay the same from batch to batch.
    pub fn bucketed(
        batch: usize,
        seq_len: usize,
        documents: &[(usize, usize, usize)],
        prefix_buckets: &[(usize, usize)],
        document_buckets: &[(usize, usize)],
    ) -> Self {
        let total = batch * seq_len;
        let mut mask = vec![0i32; total];
        let mut positions = vec![0i32; total];
        let mut prefixes = Vec::new();
        let mut causal = Vec::with_capacity(documents.len());
        for &(start, p, len) in documents {
            assert!(
                p <= len,
                "prefix of {p} tokens is longer than its {len}-token document"
            );
            assert!(start + len <= total, "document overruns the batch");
            for (i, pos) in positions[start..start + len].iter_mut().enumerate() {
                *pos = i as i32;
            }
            if p > 0 {
                prefixes.push((start, p, p));
                mask[start..start + p].iter_mut().for_each(|m| *m = 1);
            }
            if p < len {
                causal.push((start, len, len));
            }
        }
        let layouts = |segs: &[(usize, usize, usize)], buckets: &[(usize, usize)]| {
            if segs.is_empty() {
                Vec::new()
            } else {
                PackedSegments::bucketed(segs, total, buckets)
            }
        };
        Self {
            prefix: layouts(&prefixes, prefix_buckets),
            causal: layouts(&causal, document_buckets),
            is_prefix: Tensor::from_bool(&prefix_flags(&mask), &[batch, seq_len]),
            positions: Tensor::from_i32(&positions, &[batch, seq_len]),
            chunks: None,
        }
    }

    /// [`Documents::bucketed`] with prefixes split into chunks that are read in order, as when a
    /// prefix is encoded while it streams in (an image band by band, speech as it is heard).
    ///
    /// `chunks[i]` lists the lengths of document `i`'s prefix chunks, in order, summing to its
    /// prefix length; an empty list (or one chunk) leaves the prefix whole. A prefix token in
    /// chunk `c` attends to the prefix tokens of chunks `0..=c` (in both directions within its
    /// own chunk); tokens after the prefix attend to the whole prefix and causally to each other,
    /// as before.
    ///
    /// On CUDA a split prefix costs the causal call over its document plus the attention of
    /// each token to the tokens after it in its chunk (see [`flash_attention_documents`]). Chunks
    /// of at most `band` tokens do that part as dense blocks of `band.next_power_of_two()`
    /// tokens over the whole batch, a small fixed cost however many chunks there are; longer
    /// chunks go to `chunk_buckets`, `(virtual_row_len, capacity)` buckets like the others (a
    /// chunk of up to `virtual_row_len` tokens goes to the first bucket that fits, and
    /// `capacity` bounds the chunks of two or more tokens in it), one cuDNN sequence each.
    /// `band = 0` puts every chunk in the buckets.
    ///
    /// Every bucket of every kind, and the band when `band > 0`, is laid out even when empty, so
    /// the layout's structure stays the same from batch to batch whichever prefixes are split.
    /// [`Documents::chunked_in_room`] computes the band over the blocks that hold its chunks
    /// only.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked<C: AsRef<[usize]>>(
        batch: usize,
        seq_len: usize,
        documents: &[(usize, usize, usize)],
        chunks: &[C],
        band: usize,
        prefix_buckets: &[(usize, usize)],
        document_buckets: &[(usize, usize)],
        chunk_buckets: &[(usize, usize)],
    ) -> Self {
        Self::chunked_in_room(
            batch,
            seq_len,
            documents,
            chunks,
            band,
            0,
            prefix_buckets,
            document_buckets,
            chunk_buckets,
        )
    }

    /// [`Documents::chunked`] with the band computed over `band_room` blocks of
    /// `band.next_power_of_two()` tokens, the blocks that hold its chunks gathered into them,
    /// rather than over every block of the batch: the same attention, at the cost of the room
    /// instead of the batch when chunks of at most `band` tokens are a small part of it.
    /// `band_room = 0` is [`Documents::chunked`]. The room is part of the layout's structure, so
    /// it stays the same from batch to batch; panics if a batch's chunks need more blocks than
    /// that ([`Documents::band_blocks`] counts them).
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_in_room<C: AsRef<[usize]>>(
        batch: usize,
        seq_len: usize,
        documents: &[(usize, usize, usize)],
        chunks: &[C],
        band: usize,
        band_room: usize,
        prefix_buckets: &[(usize, usize)],
        document_buckets: &[(usize, usize)],
        chunk_buckets: &[(usize, usize)],
    ) -> Self {
        assert_eq!(
            chunks.len(),
            documents.len(),
            "one list of chunk lengths per document"
        );
        let total = batch * seq_len;
        let mut mask = vec![0i32; total];
        let mut positions = vec![0i32; total];
        let mut document = vec![-1i32; total];
        let mut chunk = vec![0i32; total];
        let mut streamed = vec![false; total];
        let mut whole = vec![false; total];
        let mut reversed: Vec<usize> = (0..total).collect();
        let (mut prefixes, mut causal, mut later) = (Vec::new(), Vec::new(), Vec::new());
        let mut banded = Vec::new();
        for (i, (&(start, p, len), lens)) in documents.iter().zip(chunks).enumerate() {
            let lens = lens.as_ref();
            assert!(
                p <= len,
                "prefix of {p} tokens is longer than its {len}-token document"
            );
            assert!(start + len <= total, "document overruns the batch");
            for (j, pos) in positions[start..start + len].iter_mut().enumerate() {
                *pos = j as i32;
            }
            document[start..start + len].fill(i as i32);
            mask[start..start + p].fill(1);
            let split = lens.len() > 1;
            if split {
                assert!(
                    lens.iter().all(|&l| l > 0) && lens.iter().sum::<usize>() == p,
                    "chunks {lens:?} of document {i} must be nonempty and sum to its {p}-token prefix"
                );
                let mut at = start;
                for (c, &l) in lens.iter().enumerate() {
                    chunk[at..at + l].fill(c as i32);
                    streamed[at..at + l].fill(true);
                    for (j, r) in reversed[at..at + l].iter_mut().enumerate() {
                        *r = at + l - 1 - j;
                    }
                    if l > 1 && l <= band {
                        banded.push((at, l));
                    } else if l > 1 {
                        // In the chunk's reversed order, query j + 1 sees keys 0..=j causally:
                        // each token sees the tokens after it in the chunk.
                        later.push(Span {
                            q_start: at + 1,
                            q_len: l - 1,
                            kv_start: at,
                            kv_len: l - 1,
                        });
                    }
                    at += l;
                }
            } else {
                assert!(
                    lens.is_empty() || lens[0] == p,
                    "a single chunk of document {i} must be its {p}-token prefix"
                );
                if p > 0 {
                    prefixes.push(Span::same_start(start, p, p));
                    whole[start..start + p].fill(true);
                }
            }
            if p < len || split {
                causal.push(Span::same_start(start, len, len));
            }
        }
        let bucket = |spans: &[Span], buckets: &[(usize, usize)]| {
            PackedSegments::bucket_spans(spans, total, buckets)
        };
        let (prefix_b, causal_b, later_b) = (
            bucket(&prefixes, prefix_buckets),
            bucket(&causal, document_buckets),
            bucket(&later, chunk_buckets),
        );
        let maps = |buckets: &[SpanBucket], order: Option<&[usize]>| {
            buckets
                .iter()
                .map(|b| RaggedMaps::new(b, batch, seq_len, order))
                .collect::<Vec<_>>()
        };
        let layouts =
            |buckets: &[SpanBucket]| buckets.iter().map(|b| b.layout(total)).collect::<Vec<_>>();
        let rev_i32: Vec<i32> = reversed.iter().map(|&r| r as i32).collect();
        let bools = |v: &[bool]| Tensor::from_bool(v, &[batch, seq_len]);
        Self {
            prefix: layouts(&prefix_b),
            causal: layouts(&causal_b),
            is_prefix: bools(&prefix_flags(&mask)),
            positions: Tensor::from_i32(&positions, &[batch, seq_len]),
            chunks: Some(PrefixChunks {
                streamed: bools(&streamed),
                whole: bools(&whole),
                reversed: Tensor::from_i32(&rev_i32, &[total]),
                document: Tensor::from_i32(&document, &[batch, seq_len]),
                chunk: Tensor::from_i32(&chunk, &[batch, seq_len]),
                later: layouts(&later_b),
                band: (band > 0).then(|| {
                    BandChunks::in_room(total, band.next_power_of_two(), &banded, band_room)
                }),
                prefix_maps: maps(&prefix_b, None),
                causal_maps: maps(&causal_b, None),
                later_maps: maps(&later_b, Some(reversed.as_slice())),
            }),
        }
    }

    /// The blocks of `band.next_power_of_two()` tokens that the band of
    /// [`Documents::chunked_in_room`] computes for these documents and chunks: the room a batch
    /// needs (`0` when `band` is `0`).
    pub fn band_blocks<C: AsRef<[usize]>>(
        documents: &[(usize, usize, usize)],
        chunks: &[C],
        band: usize,
    ) -> usize {
        if band == 0 {
            return 0;
        }
        let mut banded = Vec::new();
        for (&(start, _, _), lens) in documents.iter().zip(chunks) {
            let lens = lens.as_ref();
            if lens.len() > 1 {
                let mut at = start;
                for &l in lens {
                    if l > 1 && l <= band {
                        banded.push((at, l));
                    }
                    at += l;
                }
            }
        }
        band_blocks(band.next_power_of_two(), &banded).len()
    }

    /// `[B, T]` `i32` position of every token within its document (0 outside documents).
    pub fn positions(&self) -> &Tensor {
        &self.positions
    }
}

/// The split prefixes of [`Documents::chunked`].
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub(crate) struct PrefixChunks {
    /// `[B, T]`: tokens of split prefixes.
    pub(crate) streamed: Tensor,
    /// `[B, T]`: tokens of prefixes left whole.
    pub(crate) whole: Tensor,
    /// `[B * T]` `i32`: the flat token order with every chunk of a split prefix reversed (its
    /// own inverse).
    pub(crate) reversed: Tensor,
    /// `[B, T]` `i32`: each token's document (`-1` outside documents) and, in split prefixes,
    /// its chunk (`0` elsewhere), for the dense mask.
    pub(crate) document: Tensor,
    pub(crate) chunk: Tensor,
    /// Causal layouts over the `reversed` order in which every chunk's tokens attend to the
    /// tokens after them in the chunk (the part of a chunk the causal call does not cover),
    /// for chunks longer than the band.
    pub(crate) later: Vec<PackedSegments>,
    /// The same part for chunks of at most `band` tokens.
    pub(crate) band: Option<BandChunks>,
    /// [`RaggedMaps`] of `Documents::prefix`, `Documents::causal` and `later`, layout by layout.
    pub(crate) prefix_maps: Vec<RaggedMaps>,
    pub(crate) causal_maps: Vec<RaggedMaps>,
    pub(crate) later_maps: Vec<RaggedMaps>,
}

/// Where a layout's queries and keys sit, for merging several cuDNN calls by their softmax
/// statistics. The statistics of a layout with `R` virtual rows of `L` tokens and `M` slots are
/// read as `[R * M * L, H]` (slot-major, then position in the slot's segment).
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub(crate) struct RaggedMaps {
    /// `[B * T]` `i32`: each token's statistics row (`R * M * L` where the layout has no query
    /// for it), tokens in the batch's own order.
    pub(crate) stat_of_token: Tensor,
    /// `[R * M * L]` `i32`: the token (batch order) of each statistics row, `B * T` where none.
    pub(crate) token_of_stat: Tensor,
    /// `[B, T]`: query and key positions the layout covers, in the order the call runs in.
    pub(crate) queries: Tensor,
    pub(crate) keys: Tensor,
}

impl RaggedMaps {
    /// The maps of `bucket` in a `[batch, seq_len]` batch whose call runs over the tokens in
    /// `order` (call position `p` holds token `order[p]`; `None` for the batch's own order).
    fn new(bucket: &SpanBucket, batch: usize, seq_len: usize, order: Option<&[usize]>) -> Self {
        let total = batch * seq_len;
        let row_len = bucket.row_len(total);
        let n_stats = bucket.rows * bucket.slots * row_len;
        let mut stat_of_token = vec![n_stats as i32; total];
        let mut token_of_stat = vec![total as i32; n_stats];
        let mut queries = vec![false; total];
        let mut keys = vec![false; total];
        for (n, span) in bucket.spans.iter().enumerate() {
            for a in 0..span.q_len {
                let at = span.q_start + a;
                let token = order.map_or(at, |o| o[at]);
                queries[at] = true;
                stat_of_token[token] = (n * row_len + a) as i32;
                token_of_stat[n * row_len + a] = token as i32;
            }
            keys[span.kv_start..span.kv_start + span.kv_len].fill(true);
        }
        Self {
            stat_of_token: Tensor::from_i32(&stat_of_token, &[total]),
            token_of_stat: Tensor::from_i32(&token_of_stat, &[n_stats]),
            queries: Tensor::from_bool(&queries, &[batch, seq_len]),
            keys: Tensor::from_bool(&keys, &[batch, seq_len]),
        }
    }
}

/// The short chunks of [`Documents::chunked`]: every token's attention to the tokens after it
/// in its chunk, computed over the flat batch in blocks of `block` tokens, each block of queries
/// against its own block of keys and the next (a chunk of at most `block` tokens never reaches
/// further). With `slots`, only the blocks holding chunks are computed, gathered into a fixed
/// number of slots ([`Documents::chunked_in_room`]).
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub(crate) struct BandChunks {
    /// `[n, block, 2 * block]` (`[m, block, 2 * block]` over the slots): the keys of blocks `i`
    /// and `i + 1` that each query of block `i` attends to.
    pub(crate) allowed: Tensor,
    /// The blocks the slots hold, when the band is computed over slots.
    pub(crate) slots: Option<BandSlots>,
}

/// Where the `m` slots of a [`BandChunks`] and the `n` blocks of the batch meet.
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub(crate) struct BandSlots {
    /// `[m]` `i32`: the block in each slot (`n`: empty).
    pub(crate) block: Tensor,
    /// `[n]` `i32`: the slot of each block (`m`: none).
    pub(crate) slot: Tensor,
    /// `[n]` `i32`: the slot of each block's previous block (`m`: none).
    pub(crate) previous: Tensor,
}

/// The query blocks of `block` tokens holding a token of `chunks` (`(start, len)`, flat token
/// indices, `len <= block`), in order.
fn band_blocks(block: usize, chunks: &[(usize, usize)]) -> Vec<usize> {
    let mut blocks: Vec<usize> = chunks
        .iter()
        .flat_map(|&(at, len)| {
            assert!(
                len <= block,
                "a {len}-token chunk is longer than the {block}-token band"
            );
            (at / block)..=((at + len).max(1) - 1) / block
        })
        .collect();
    blocks.sort_unstable();
    blocks.dedup();
    blocks
}

impl BandChunks {
    /// The band of `chunks` (`(start, len)`, flat token indices, `len <= block`) in a batch of
    /// `total` tokens, over every block.
    #[cfg(test)]
    fn new(total: usize, block: usize, chunks: &[(usize, usize)]) -> Self {
        Self::in_room(total, block, chunks, 0)
    }

    /// The band of `chunks` over `room` slots of a block each (`0`: over every block of the
    /// batch). Panics if the chunks' blocks do not fit.
    fn in_room(total: usize, block: usize, chunks: &[(usize, usize)], room: usize) -> Self {
        let n = total.div_ceil(block);
        let used = band_blocks(block, chunks);
        let (m, slot) = if room == 0 {
            (n, (0..n as i32).collect::<Vec<i32>>())
        } else {
            assert!(
                used.len() <= room,
                "the band's chunks take {} blocks of {block} tokens, past its room for {room}",
                used.len()
            );
            let mut slot = vec![room as i32; n];
            for (s, &b) in used.iter().enumerate() {
                slot[b] = s as i32;
            }
            (room, slot)
        };
        let mut allowed = vec![false; m * block * 2 * block];
        for &(at, len) in chunks {
            for i in at..at + len {
                let (blk, row) = (i / block, i % block);
                let s = slot[blk] as usize;
                for j in i + 1..at + len {
                    allowed[(s * block + row) * 2 * block + j - blk * block] = true;
                }
            }
        }
        let slots = (room > 0).then(|| {
            let mut block_of = vec![n as i32; m];
            for (s, &b) in used.iter().enumerate() {
                block_of[s] = b as i32;
            }
            let previous: Vec<i32> = (0..n)
                .map(|b| if b == 0 { m as i32 } else { slot[b - 1] })
                .collect();
            BandSlots {
                block: Tensor::from_i32(&block_of, &[m]),
                slot: Tensor::from_i32(&slot, &[n]),
                previous: Tensor::from_i32(&previous, &[n]),
            }
        });
        Self {
            allowed: Tensor::from_bool(&allowed, &[m, block, 2 * block]),
            slots,
        }
    }

    /// `(blocks computed, block)`: the batch's blocks, or the slots.
    fn shape(&self) -> (usize, usize) {
        let s = self.allowed.shape();
        (s[0], s[1])
    }

    /// The batch's blocks of `total` tokens.
    fn blocks(&self, total: usize) -> usize {
        total.div_ceil(self.shape().1)
    }

    /// `x` `[total, ...]` as the computed blocks `[m, block, ...]`: zero past the batch and in
    /// empty slots.
    fn gather_blocks(&self, x: &Tensor, total: usize) -> Tensor {
        let block = self.shape().1;
        let n = self.blocks(total);
        let s = x.shape();
        let extra = match self.slots {
            Some(_) => 1,
            None => 0,
        };
        let mut pad = vec![(0i64, 0i64); s.len()];
        pad[0] = (0, ((n + extra) * block - total) as i64);
        let mut blocks = vec![n + extra, block];
        blocks.extend(&s[1..]);
        let x = x.pad(&pad, 0.0).reshape(&blocks);
        match &self.slots {
            Some(sl) => x.take(&sl.block),
            None => x,
        }
    }

    /// The inverse of [`BandChunks::gather_blocks`]: `[m, block, ...]` back to `[total, ...]`,
    /// `fill` in blocks no slot holds (with `previous`, the blocks after the slots' blocks).
    fn scatter_blocks(&self, x: &Tensor, total: usize, fill: f64, previous: bool) -> Tensor {
        let s = x.shape();
        let block = s[1];
        let n = self.blocks(total);
        let x = match &self.slots {
            Some(sl) => {
                let mut one = s.clone();
                one[0] = 1;
                let filler = Tensor::full(&one, fill, x.dtype());
                let map = if previous { &sl.previous } else { &sl.slot };
                Tensor::concat(&[x, &filler], 0).take(map)
            }
            None => x.clone(),
        };
        let mut flat = vec![n * block];
        flat.extend(&s[2..]);
        x.reshape(&flat).slice_axis(0, 0, total)
    }

    /// `x` `[B, T, G * R, D]` as f32 query blocks `[m, G, block * R, D]` (zero past the batch).
    fn rows(&self, x: &Tensor, g: usize) -> Tensor {
        let (m, block) = self.shape();
        let s = x.shape();
        let (total, h, d) = (s[0] * s[1], s[2], s[3]);
        self.gather_blocks(&x.reshape(&[total, h, d]), total)
            .to_f32()
            .reshape(&[m, block, g, h / g, d])
            .permute(&[0, 2, 1, 3, 4])
            .reshape(&[m, g, block * (h / g), d])
    }

    /// The inverse of [`BandChunks::rows`]: `[m, G, block * R, D]` back to `shape`.
    fn unrows(&self, x: &Tensor, shape: &[usize]) -> Tensor {
        let (m, block) = self.shape();
        let s = x.shape();
        let (g, d) = (s[1], s[3]);
        let r = s[2] / block;
        let x = x
            .reshape(&[m, g, block, r, d])
            .permute(&[0, 2, 1, 3, 4])
            .reshape(&[m, block, g * r, d]);
        self.scatter_blocks(&x, shape[0] * shape[1], 0.0, false)
            .reshape(shape)
    }

    /// Per-query statistics `[B * T, G * R]` as `[m, G, block * R]`, and back (`-inf` where no
    /// slot holds the query).
    fn stat_rows(&self, x: &Tensor, g: usize) -> Tensor {
        let (m, block) = self.shape();
        let s = x.shape();
        let (total, h) = (s[0], s[1]);
        self.gather_blocks(x, total)
            .reshape(&[m, block, g, h / g])
            .permute(&[0, 2, 1, 3])
            .reshape(&[m, g, block * (h / g)])
    }

    fn unstat_rows(&self, x: &Tensor, total: usize) -> Tensor {
        let (m, block) = self.shape();
        let s = x.shape();
        let (g, r) = (s[1], s[2] / block);
        let x = x
            .reshape(&[m, g, block, r])
            .permute(&[0, 2, 1, 3])
            .reshape(&[m, block, g * r]);
        self.scatter_blocks(&x, total, f64::NEG_INFINITY, false)
    }

    /// `x` `[B, T, G, D]` as f32 key blocks `[m, G, 2 * block, D]`: block `i`'s keys, then
    /// block `i + 1`'s.
    fn keys(&self, x: &Tensor) -> Tensor {
        let (m, block) = self.shape();
        let s = x.shape();
        let (total, g, d) = (s[0] * s[1], s[2], s[3]);
        let n = self.blocks(total);
        // every block and the one after it (zero past the batch and after an empty slot)
        let all = x
            .reshape(&[total, g, d])
            .to_f32()
            .pad(
                &[(0, ((n + 2) * block - total) as i64), (0, 0), (0, 0)],
                0.0,
            )
            .reshape(&[n + 2, block, g, d]);
        let (own, next) = match &self.slots {
            Some(sl) => (
                all.take(&sl.block),
                all.take(&(&sl.block + &Tensor::scalar_i32(1))),
            ),
            None => (all.slice_axis(0, 0, m), all.slice_axis(0, 1, m + 1)),
        };
        Tensor::concat(&[&own, &next], 1).permute(&[0, 2, 1, 3])
    }

    /// The gradient of [`BandChunks::keys`]: `[m, G, 2 * block, D]` back to `shape`, each block
    /// summing its own part and the previous block's next part.
    fn unkeys(&self, x: &Tensor, shape: &[usize]) -> Tensor {
        let (m, block) = self.shape();
        let s = x.shape();
        let (g, d) = (s[1], s[3]);
        let total = shape[0] * shape[1];
        let x = x.permute(&[0, 2, 1, 3]);
        let own = x.slice_axis(1, 0, block);
        let next = x.slice_axis(1, block, 2 * block);
        let all = match &self.slots {
            Some(_) => {
                self.scatter_blocks(&own, total, 0.0, false)
                    + self.scatter_blocks(&next, total, 0.0, true)
            }
            None => {
                let all = if m > 1 {
                    own + Tensor::concat(
                        &[
                            &Tensor::zeros(&[1, block, g, d]),
                            &next.slice_axis(0, 0, m - 1),
                        ],
                        0,
                    )
                } else {
                    own
                };
                all.reshape(&[m * block, g, d]).slice_axis(0, 0, total)
            }
        };
        all.reshape(shape)
    }

    /// `[n, G, block * R, 2 * block]` mask of [`BandChunks::allowed`].
    fn mask(&self, g: usize, r: usize) -> Tensor {
        let (n, block) = self.shape();
        self.allowed
            .reshape(&[n, 1, block, 1, 2 * block])
            .broadcast_to(&[n, g, block, r, 2 * block])
            .reshape(&[n, g, block * r, 2 * block])
    }

    /// Scores `[n, G, block * R, 2 * block]` of the query and key blocks.
    fn scores(&self, qb: &Tensor, kb: &Tensor, scale: f64) -> Tensor {
        qb.matmul(&kb.permute(&[0, 1, 3, 2])) * scale
    }

    /// Each token's attention to the tokens after it in its chunk: the output `[B * T, H, D]`
    /// (f32, zero where there are none) and log-sum-exp `[B * T, H]` (`-inf` where none).
    fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> (Tensor, Tensor) {
        let (qs, g) = (q.shape(), k.shape()[2]);
        let (total, h, d) = (qs[0] * qs[1], qs[2], v.shape()[3]);
        let qb = self.rows(q, g);
        let mask = self.mask(g, h / g);
        let s = self.scores(&qb, &self.keys(k), scale);
        let s = Tensor::where_select(
            &mask,
            &s,
            &Tensor::full(&s.shape(), f64::NEG_INFINITY, Dtype::F32),
        );
        let top = s.max_axis(3);
        let any = top.is_finite();
        let top = Tensor::where_select(&any, &top, &Tensor::zeros_like(&top));
        let e = (s - top.unsqueeze(3)).exp();
        let sum = e.sum_axis(3);
        let lse = Tensor::where_select(
            &any,
            &(&top + &sum.log()),
            &Tensor::full(&sum.shape(), f64::NEG_INFINITY, Dtype::F32),
        );
        let p = e / Tensor::where_select(&any, &sum, &Tensor::ones_like(&sum)).unsqueeze(3);
        let o = p.matmul(&self.keys(v));
        (
            self.unrows(&o, &[qs[0], qs[1], h, d])
                .reshape(&[total, h, d]),
            self.unstat_rows(&lse, total),
        )
    }

    /// `(dq, dk, dv)` (f32) of the band given the attention's output `o` and log-sum-exp `lse`
    /// (`[B * T, H]`) over all its keys.
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        o: &Tensor,
        lse: &Tensor,
        dout: &Tensor,
        scale: f64,
    ) -> (Tensor, Tensor, Tensor) {
        let (qs, g) = (q.shape(), k.shape()[2]);
        let h = qs[2];
        let (qb, kb, vb) = (self.rows(q, g), self.keys(k), self.keys(v));
        let mask = self.mask(g, h / g);
        let lse = self.stat_rows(lse, g);
        let lse = Tensor::where_select(&lse.is_finite(), &lse, &Tensor::zeros_like(&lse));
        let s = self.scores(&qb, &kb, scale);
        let p = Tensor::where_select(
            &mask,
            &(s - lse.unsqueeze(3)).exp(),
            &Tensor::zeros(&mask.shape()),
        );
        let (dob, ob) = (self.rows(dout, g), self.rows(o, g));
        let row = (&dob * &ob).sum_axis(3);
        let dp = dob.matmul(&vb.permute(&[0, 1, 3, 2]));
        let ds = &p * &(dp - row.unsqueeze(3));
        let dq = ds.matmul(&kb) * scale;
        let dk = ds.permute(&[0, 1, 3, 2]).matmul(&qb) * scale;
        let dv = p.permute(&[0, 1, 3, 2]).matmul(&dob);
        (
            self.unrows(&dq, &qs),
            self.unkeys(&dk, &k.shape()),
            self.unkeys(&dv, &v.shape()),
        )
    }
}

/// Attention within packed documents (see [`Documents`]), with `q`/`k`/`v` in `BTNH` layout
/// (`[B, T, H_q, D]`, `[B, T, H_kv, D]`, `[B, T, H_kv, D_v]`; output `[B, T, H_q, D_v]`).
///
/// On CUDA with bf16/f16 inputs this runs cuDNN's ragged flash attention over the documents, so
/// its cost follows the documents' lengths rather than `T^2`: one call over the prefixes without
/// a causal mask and one over the documents with one, each query's row taken from the first at
/// prefix positions and from the second elsewhere. Both calls are exact, so values and gradients
/// equal attention under the dense document mask, which is what runs elsewhere (CPU, Metal, f32)
/// and in deterministic mode ([`crate::runtime::set_deterministic`]). `D < D_v` is zero-padded.
///
/// With [`Documents::chunked`] a split prefix's tokens take the causal call's row (keys up to
/// themselves) merged by their softmax statistics with the keys after them in their chunk: dense
/// blocks for chunks of at most the layout's band, else a call over each chunk in reverse order.
/// The backward runs every part's backward with the merged output and statistics, so values and
/// gradients are again those of the dense mask.
pub fn flash_attention_documents(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    documents: &Documents,
    scale: Option<f64>,
) -> Tensor {
    if let Some(chunks) = &documents.chunks {
        return chunked_documents_attention(q, k, v, documents, chunks, scale);
    }
    let causal = flash_attention_packed_buckets(q, k, v, &documents.causal, true, scale);
    if documents.prefix.is_empty() {
        return causal;
    }
    let prefix = flash_attention_packed_buckets(q, k, v, &documents.prefix, false, scale);
    if documents.causal.is_empty() {
        return prefix;
    }
    let s = q.shape();
    let at_prefix = documents.is_prefix.reshape(&[s[0], s[1], 1, 1]);
    Tensor::where_select(&at_prefix, &prefix, &causal)
}

/// `[B * T]` prefix flags from the per-token prefix mask built on the host (`> 0`: prefix), so a
/// layout's tensors are all uploaded as built, with no device op to run before a step can read them.
fn prefix_flags(mask: &[i32]) -> Vec<bool> {
    mask.iter().map(|&m| m > 0).collect()
}

/// Whether cuDNN's ragged flash attention runs for these operands (see
/// [`flash_attention_documents`]).
fn cudnn_ragged_applies(q: &Tensor, k: &Tensor, v: &Tensor, d: usize, d_v: usize) -> bool {
    let dt = q.dtype();
    std::env::var("JACOBI_CUDNN_FMHA").ok().as_deref() != Some("0")
        && !crate::runtime::deterministic()
        && matches!(dt, Dtype::BF16 | Dtype::F16)
        && k.dtype() == dt
        && v.dtype() == dt
        && d == d_v
        && (16..=256).contains(&d)
        && d % 8 == 0
        && crate::runtime::backend_name().ok().as_deref() == Some("cuda")
}

/// Which attention a cuDNN call of the chunked path computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// Causal over whole documents: output tokens, and split prefixes up to each token.
    Causal,
    /// Bidirectional over the prefixes left whole.
    Whole,
    /// Each chunk of a split prefix in reverse order: the keys after each token in its chunk.
    Later,
}

/// One cuDNN call of the chunked path with its maps.
#[derive(Clone)]
struct ChunkedCall {
    call: CudnnRagged,
    maps: RaggedMaps,
    part: Part,
    rows: usize,
    slots: usize,
    row_len: usize,
}

impl ChunkedCall {
    fn new(
        segments: &PackedSegments,
        maps: &RaggedMaps,
        part: Part,
        shape: [usize; 6],
        dt: Dtype,
        scale: f64,
    ) -> Self {
        let [b, t, h_q, h_kv, d, d_v] = shape;
        let rows = segments.rows();
        let row_len = b * t / rows;
        Self {
            call: CudnnRagged::new(
                segments,
                [rows, row_len, h_q, h_kv, d, d_v],
                dt,
                part != Part::Whole,
                scale,
            ),
            maps: maps.clone(),
            part,
            rows,
            slots: segments.max_segments(),
            row_len,
        }
    }

    fn view(&self, x: &Tensor) -> Tensor {
        let s = x.shape();
        x.reshape(&[self.rows, self.row_len, s[2], s[3]])
    }

    /// The call's output `[B, T, H_q, D]` in its own token order, zero at positions it has no
    /// query for, and each token's (batch order) log-sum-exp `[B * T, H_q]`, `-inf` where none.
    fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> (Tensor, Tensor) {
        let s = q.shape();
        let (o, stats) = self
            .call
            .forward(&self.view(q), &self.view(k), &self.view(v));
        let o = o.reshape(&s);
        let keep = self.maps.queries.reshape(&[s[0], s[1], 1, 1]);
        let o = Tensor::where_select(&keep, &o, &Tensor::zeros_like(&o));
        let h = s[2];
        let n = self.rows * self.slots * self.row_len;
        let rows = stats.permute(&[0, 2, 1]).reshape(&[n, h]);
        let rows = Tensor::concat(
            &[&rows, &Tensor::full(&[1, h], f64::NEG_INFINITY, Dtype::F32)],
            0,
        );
        (o, rows.take(&self.maps.stat_of_token))
    }

    /// `(dq, dk, dv)` in f32 and in the call's own token order, zero where it has no query
    /// (`dq`) or key (`dk`, `dv`), given the attention's output `o` (call order) and
    /// log-sum-exp `lse` (`[B * T, H_q]`, batch order).
    fn backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        o: &Tensor,
        lse: &Tensor,
        dout: &Tensor,
    ) -> (Tensor, Tensor, Tensor) {
        let s = q.shape();
        let (b, t, h) = (s[0], s[1], s[2]);
        let padded = Tensor::concat(&[lse, &Tensor::zeros(&[1, h])], 0);
        let stats = padded
            .take(&self.maps.token_of_stat)
            .reshape(&[self.rows * self.slots, self.row_len, h])
            .permute(&[0, 2, 1]);
        let at_q = self.maps.queries.reshape(&[b, t, 1, 1]);
        let dout = Tensor::where_select(&at_q, dout, &Tensor::zeros_like(dout));
        let (dq, dk, dv) = self.call.backward(
            &self.view(q),
            &self.view(k),
            &self.view(v),
            &stats,
            &self.view(&dout),
            &self.view(o),
        );
        let at_kv = self.maps.keys.reshape(&[b, t, 1, 1]);
        let keep = |g: Tensor, at: &Tensor, like: &Tensor| {
            let g = g.reshape(&like.shape()).to_f32();
            Tensor::where_select(at, &g, &Tensor::zeros_like(&g))
        };
        (keep(dq, &at_q, q), keep(dk, &at_kv, k), keep(dv, &at_kv, v))
    }
}

/// [`flash_attention_documents`] over [`Documents::chunked`].
fn chunked_documents_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    documents: &Documents,
    chunks: &PrefixChunks,
    scale: Option<f64>,
) -> Tensor {
    let (qs, ks, vs) = (q.shape(), k.shape(), v.shape());
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_documents expects 4D BTNH tensors, got q={qs:?}, k={ks:?}, v={vs:?}"
        )));
    }
    let (b, t, h_q, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (h_kv, d_v) = (ks[2], vs[3]);
    if h_kv == 0 || h_q % h_kv != 0 || ks[3] != d || vs[2] != h_kv || ks[1] != t || vs[1] != t {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_documents shape mismatch: q={qs:?}, k={ks:?}, v={vs:?}"
        )));
    }
    let scale_val = scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    if d < d_v {
        let pad = (d_v - d) as i64;
        let qp = q.pad(&[(0, 0), (0, 0), (0, 0), (0, pad)], 0.0);
        let kp = k.pad(&[(0, 0), (0, 0), (0, 0), (0, pad)], 0.0);
        return chunked_documents_attention(&qp, &kp, v, documents, chunks, Some(scale_val));
    }
    if !cudnn_ragged_applies(q, k, v, d, d_v) {
        return chunked_dense_attention(q, k, v, documents, chunks, scale_val);
    }
    let dt = q.dtype();
    let shape = [b, t, h_q, h_kv, d, d_v];
    let mut calls = Vec::new();
    for (layouts, maps, part) in [
        (&documents.causal, &chunks.causal_maps, Part::Causal),
        (&documents.prefix, &chunks.prefix_maps, Part::Whole),
        (&chunks.later, &chunks.later_maps, Part::Later),
    ] {
        for (segs, m) in layouts.iter().zip(maps) {
            calls.push(ChunkedCall::new(segs, m, part, shape, dt, scale_val));
        }
    }
    let total = b * t;
    let reversed = chunks.reversed.clone();
    let reverse = move |x: &Tensor| {
        let s = x.shape();
        x.reshape(&[total, s[2], s[3]]).take(&reversed).reshape(&s)
    };
    let reverse_b = reverse.clone();
    let streamed = chunks.streamed.reshape(&[total, 1]);
    let whole = chunks.whole.reshape(&[total, 1]);
    let whole4 = chunks.whole.reshape(&[b, t, 1, 1]);
    let calls_b = calls.clone();
    let band = chunks.band.clone();
    let band_b = band.clone();

    crate::transform::custom_vjp(
        &(q.clone(), k.clone(), v.clone()),
        move |(qi, ki, vi)| {
            let (qr, kr, vr) = (reverse(&qi), reverse(&ki), reverse(&vi));
            let neg_inf = Tensor::full(&[total, h_q], f64::NEG_INFINITY, Dtype::F32);
            let mut outs = [None, None, None];
            let mut lses = [neg_inf.clone(), neg_inf.clone(), neg_inf];
            for c in &calls {
                let (o, lse) = if c.part == Part::Later {
                    c.forward(&qr, &kr, &vr)
                } else {
                    c.forward(&qi, &ki, &vi)
                };
                let i = c.part as usize;
                outs[i] = Some(match outs[i].take() {
                    Some(acc) => acc + o,
                    None => o,
                });
                lses[i] = lses[i].maximum(&lse);
            }
            let flat = |o: Option<Tensor>, later: bool| match o {
                Some(o) => {
                    let o = if later { reverse(&o) } else { o };
                    o.reshape(&[total, h_q, d_v]).to_f32()
                }
                None => Tensor::zeros(&[total, h_q, d_v]),
            };
            let [o_c, o_w, o_l] = outs;
            let (o_c, o_w, mut o_l) = (flat(o_c, false), flat(o_w, false), flat(o_l, true));
            let [lse_c, lse_w, mut lse_l] = lses;
            // Short chunks: the band (a token is in the band or in a later call, never both).
            if let Some(band) = &band {
                let (o_b, lse_b) = band.forward(&qi, &ki, &vi, scale_val);
                o_l = o_l + o_b;
                lse_l = lse_l.maximum(&lse_b);
            }
            // Split prefixes: the causal row (finite: it holds the query's own key) merged with
            // the later keys of the chunk.
            let top = Tensor::where_select(
                &streamed,
                &lse_c.maximum(&lse_l),
                &Tensor::zeros(&[total, h_q]),
            );
            let w_c = (&lse_c - &top).exp();
            let w_l = (&lse_l - &top).exp();
            let sum = &w_c + &w_l;
            let lse_s = &top + &sum.log();
            let o_s = (&o_c * &w_c.unsqueeze(2) + &o_l * &w_l.unsqueeze(2)) / sum.unsqueeze(2);
            let o = Tensor::where_select(
                &streamed.unsqueeze(2),
                &o_s,
                &Tensor::where_select(&whole.unsqueeze(2), &o_w, &o_c),
            );
            let lse = Tensor::where_select(
                &streamed,
                &lse_s,
                &Tensor::where_select(&whole, &lse_w, &lse_c),
            );
            let o = o.reshape(&[b, t, h_q, d_v]).cast(dt);
            (o.clone(), (qi, ki, vi, o, lse))
        },
        move |(qi, ki, vi, o, lse), dout| {
            let dout = dout.cast(dt);
            let zero = Tensor::zeros_like(&dout);
            let d_causal = Tensor::where_select(&whole4, &zero, &dout);
            let d_whole = Tensor::where_select(&whole4, &dout, &zero);
            let rev = |x: &Tensor| reverse_b(x);
            let (qr, kr, vr, or, dr) = (rev(&qi), rev(&ki), rev(&vi), rev(&o), rev(&dout));
            let mut grads = [None, None];
            for c in &calls_b {
                let g = match c.part {
                    Part::Causal => c.backward(&qi, &ki, &vi, &o, &lse, &d_causal),
                    Part::Whole => c.backward(&qi, &ki, &vi, &o, &lse, &d_whole),
                    Part::Later => c.backward(&qr, &kr, &vr, &or, &lse, &dr),
                };
                let i = (c.part == Part::Later) as usize;
                grads[i] = Some(match grads[i].take() {
                    Some((gq, gk, gv)) => (gq + g.0, gk + g.1, gv + g.2),
                    None => g,
                });
            }
            let [own, later] = grads;
            let (mut dq, mut dk, mut dv) = own.unwrap_or_else(|| {
                (
                    Tensor::zeros(&qi.shape()),
                    Tensor::zeros(&ki.shape()),
                    Tensor::zeros(&vi.shape()),
                )
            });
            if let Some((gq, gk, gv)) = later {
                dq = dq + rev(&gq);
                dk = dk + rev(&gk);
                dv = dv + rev(&gv);
            }
            if let Some(band) = &band_b {
                let lse = lse.reshape(&[total, h_q]);
                let (gq, gk, gv) = band.backward(&qi, &ki, &vi, &o, &lse, &dout, scale_val);
                dq = dq + gq;
                dk = dk + gk;
                dv = dv + gv;
            }
            (dq.cast(dt), dk.cast(dt), dv.cast(dt))
        },
    )
}

/// The dense-mask reference of [`chunked_documents_attention`] (CPU, Metal, f32, deterministic
/// mode).
fn chunked_dense_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    documents: &Documents,
    chunks: &PrefixChunks,
    scale: f64,
) -> Tensor {
    let s = q.shape();
    let (b, t) = (s[0], s[1]);
    let at_q = |x: &Tensor| x.reshape(&[b, 1, t, 1]);
    let at_k = |x: &Tensor| x.reshape(&[b, 1, 1, t]);
    let doc = &chunks.document;
    let pre = &documents.is_prefix;
    let qp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, t, 1]);
    let kp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, 1, t]);
    let same = at_q(doc)
        .eq_tensor(&at_k(doc))
        .logical_and(&at_q(&doc.ge_scalar(0.0)));
    let in_prefix = at_q(pre)
        .logical_and(&at_k(pre))
        .logical_and(&at_k(&chunks.chunk).le(&at_q(&chunks.chunk)));
    let after_prefix = at_q(&pre.logical_not()).logical_and(&kp.le(&qp));
    let allowed = same.logical_and(&in_prefix.logical_or(&after_prefix));
    let out = flash_attention_masked(
        &q.permute(&[0, 2, 1, 3]),
        &k.permute(&[0, 2, 1, 3]),
        &v.permute(&[0, 2, 1, 3]),
        Some(&allowed),
        None,
        None,
        Some(scale),
    )
    .permute(&[0, 2, 1, 3]);
    let keep = doc.ge_scalar(0.0).reshape(&[b, t, 1, 1]);
    Tensor::where_select(&keep, &out, &Tensor::zeros_like(&out))
}

#[allow(clippy::too_many_arguments)]
fn packed_backend_config(
    b: usize,
    n: usize,
    t: usize,
    s: usize,
    scale: f64,
    causal: bool,
    max_seg: usize,
    bwd: bool,
) -> String {
    let mask = if causal { "PADDING_CAUSAL" } else { "PADDING" };
    let dims = if bwd {
        "\"bmm1_grad_gemm1_dot_dimension_numbers\": {\"lhs_contracting_dimensions\": [\"2\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}, \"bmm1_grad_gemm2_dot_dimension_numbers\": {\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}, \"bmm2_grad_gemm1_dot_dimension_numbers\": {\"lhs_contracting_dimensions\": [\"2\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}, \"bmm2_grad_gemm2_dot_dimension_numbers\": {\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"3\"], \"lhs_batch_dimensions\": [\"0\", \"2\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}"
    } else {
        "\"bmm1_dot_dimension_numbers\": {\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"3\"], \"lhs_batch_dimensions\": [\"0\", \"2\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}, \"bmm2_dot_dimension_numbers\": {\"lhs_contracting_dimensions\": [\"3\"], \"rhs_contracting_dimensions\": [\"1\"], \"lhs_batch_dimensions\": [\"0\", \"1\"], \"rhs_batch_dimensions\": [\"0\", \"2\"]}"
    };
    format!(
        "{{\"operation_queue_id\": \"0\", \"cudnn_fmha_backend_config\": {{\"algorithm\": {{\"algo_id\": \"0\", \"math_type\": \"TENSOR_OP_MATH\", \"tuning_knobs\": {{\"17\": \"1\", \"24\": \"0\"}}, \"is_cudnn_frontend\": true, \"workspace_size\": \"0\"}}, \"fmha_scale\": {scale:?}, \"intermediate_tensor_shape\": {{\"element_type\": \"BF16\", \"dimensions\": [\"{b}\", \"{n}\", \"{t}\", \"{s}\"], \"tuple_shapes\": [], \"layout\": {{\"dim_level_types\": [], \"dim_unique\": [], \"dim_ordered\": [], \"minor_to_major\": [\"3\", \"2\", \"1\", \"0\"], \"tiles\": [], \"element_size_in_bits\": \"0\", \"memory_space\": \"0\", \"index_primitive_type\": \"PRIMITIVE_TYPE_INVALID\", \"pointer_primitive_type\": \"PRIMITIVE_TYPE_INVALID\", \"dynamic_shape_metadata_prefix_bytes\": \"0\"}}, \"is_dynamic_dimension\": [false, false, false, false]}}, \"is_flash_attention\": true, \"mask_type\": \"{mask}\", {dims}, \"dropout_rate\": 0.0, \"seed\": 42, \"sliding_window_length\": 0, \"max_seg_per_batch\": {max_seg}, \"is_paged_attention\": false}}}}"
    )
}

/// Attention over documents packed back to back in `[B, T]` rows (no attention across segments),
/// with `q`/`k`/`v` in `BTNH` layout (`[B, T, H_q, D]`, `[B, S, H_kv, D]`, `[B, S, H_kv, D_v]`)
/// and output `[B, T, H_q, D_v]`.
///
/// Within every segment, queries attend to all keys of the same segment (`causal = false`) or to
/// keys at or before their own segment position (`causal = true`). Positions outside every query
/// segment produce zeros. On CUDA this runs cuDNN's ragged flash attention (forward and backward
/// skip work outside the segments, so cost follows the sum of squared segment lengths rather than
/// `T^2`); elsewhere it falls back to masked attention. `D < D_v` is zero-padded to `D_v`.
pub(crate) fn flash_attention_packed(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    segments: &PackedSegments,
    causal: bool,
    scale: Option<f64>,
) -> Tensor {
    let qs = q.shape();
    let ks = k.shape();
    let vs = v.shape();
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_packed expects 4D BTNH tensors, got q={qs:?}, k={ks:?}, v={vs:?}"
        )));
    }
    let (b, t, h_q, d) = (qs[0], qs[1], qs[2], qs[3]);
    let (s, h_kv, d_v) = (ks[1], ks[2], vs[3]);
    if h_kv == 0 || h_q % h_kv != 0 || ks[3] != d || vs[2] != h_kv || s != t {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "flash_attention_packed shape mismatch: q={qs:?}, k={ks:?}, v={vs:?}"
        )));
    }
    let scale_val = scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    if d < d_v {
        let pad = (d_v - d) as i64;
        let qp = q.pad(&[(0, 0), (0, 0), (0, 0), (0, pad)], 0.0);
        let kp = k.pad(&[(0, 0), (0, 0), (0, 0), (0, pad)], 0.0);
        return flash_attention_packed(&qp, &kp, v, segments, causal, Some(scale_val));
    }
    let q_cov = segments.covered(b, t, true);
    let dt = q.dtype();
    if !cudnn_ragged_applies(q, k, v, d, d_v) {
        let qseg = segments.segment_ids(b, t, true);
        let kseg = segments.segment_ids(b, s, false);
        let mut allowed = qseg
            .reshape(&[b, 1, t, 1])
            .eq_tensor(&kseg.reshape(&[b, 1, 1, s]))
            .logical_and(&qseg.ge_scalar(0.0).reshape(&[b, 1, t, 1]));
        if causal {
            // Segment-relative causality: global positions are monotone inside a segment.
            let qp = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, 1, t, 1]);
            let kp = Tensor::arange(0.0, s as f64, 1.0).reshape(&[1, 1, 1, s]);
            allowed = allowed.logical_and(&kp.le(&qp));
        }
        let out = flash_attention_masked(
            &q.permute(&[0, 2, 1, 3]),
            &k.permute(&[0, 2, 1, 3]),
            &v.permute(&[0, 2, 1, 3]),
            Some(&allowed),
            None,
            None,
            Some(scale_val),
        )
        .permute(&[0, 2, 1, 3]);
        let keep = q_cov.reshape(&[b, t, 1, 1]);
        return Tensor::where_select(&keep, &out, &Tensor::zeros_like(&out));
    }

    let rows = segments.rows();
    if rows != b {
        // Virtual rows: segments are placed by flat offset, so only the row length changes.
        if (b * t) % rows != 0 {
            return Tensor::from_error(crate::error::Error::msg(format!(
                "flash_attention_packed: {rows} virtual rows do not divide {b}x{t} tokens"
            )));
        }
        let tv = b * t / rows;
        let out = flash_attention_packed(
            &q.reshape(&[rows, tv, h_q, d]),
            &k.reshape(&[rows, tv, h_kv, d]),
            &v.reshape(&[rows, tv, h_kv, d_v]),
            segments,
            causal,
            Some(scale_val),
        );
        return out.reshape(&[b, t, h_q, d_v]);
    }
    let kv_cov = segments.covered(b, s, false);
    let call = CudnnRagged::new(segments, [b, t, h_q, h_kv, d, d_v], dt, causal, scale_val);
    let call_b = call.clone();
    let (q_cov_b, kv_cov_b) = (q_cov.clone(), kv_cov.clone());

    crate::transform::custom_vjp(
        &(q.clone(), k.clone(), v.clone()),
        move |(qi, ki, vi)| {
            let (o, stats) = call.forward(&qi, &ki, &vi);
            let o =
                Tensor::where_select(&q_cov.reshape(&[b, t, 1, 1]), &o, &Tensor::zeros_like(&o));
            (o.clone(), (qi, ki, vi, stats, o))
        },
        move |(qi, ki, vi, stats, o), dout| {
            let dout = Tensor::where_select(
                &q_cov_b.reshape(&[b, t, 1, 1]),
                &dout.cast(dt),
                &Tensor::zeros(&[b, t, h_q, d_v]).cast(dt),
            );
            let (dq, dk, dv) = call_b.backward(&qi, &ki, &vi, &stats, &dout, &o);
            let keep_q = q_cov_b.reshape(&[b, t, 1, 1]);
            let keep_kv = kv_cov_b.reshape(&[b, s, 1, 1]);
            (
                Tensor::where_select(&keep_q, &dq, &Tensor::zeros_like(&dq)),
                Tensor::where_select(&keep_kv, &dk, &Tensor::zeros_like(&dk)),
                Tensor::where_select(&keep_kv, &dv, &Tensor::zeros_like(&dv)),
            )
        },
    )
}

/// One of cuDNN's ragged flash attention calls (`__cudnn$fmhaSoftmax` and its backward) over a
/// [`PackedSegments`] layout whose rows are the tensors' rows: `q`/`k`/`v`, the output and the
/// gradients in `BTNH` layout, and the softmax statistics `[rows * slots, H_q, T]` f32, the
/// natural-log sum of exponentials of each query's scaled scores, at the query's position within
/// its segment. Outputs are unmasked: positions outside every segment hold whatever cuDNN leaves
/// there.
#[derive(Clone)]
struct CudnnRagged {
    shape: [usize; 6],
    dt: Dtype,
    slots: usize,
    q_off: Tensor,
    kv_off: Tensor,
    q_len: Tensor,
    kv_len: Tensor,
    fwd_cfg: String,
    bwd_cfg: String,
}

impl CudnnRagged {
    /// `shape` is `[B, T, H_q, H_kv, D, D_v]` with `B` the layout's rows (`D == D_v`).
    fn new(
        segments: &PackedSegments,
        shape: [usize; 6],
        dt: Dtype,
        causal: bool,
        scale: f64,
    ) -> Self {
        let [b, t, h_q, h_kv, d, _] = shape;
        let m = segments.max_segments();
        let elem = |x: &Tensor, stride: usize| x * &Tensor::scalar_i32(stride as i32);
        Self {
            shape,
            dt,
            slots: m,
            q_off: elem(&segments.q_offsets, h_q * d),
            kv_off: elem(&segments.kv_offsets, h_kv * d),
            q_len: segments.q_seqlen.clone(),
            kv_len: segments.kv_seqlen.clone(),
            fwd_cfg: packed_backend_config(b, h_q, t, t, scale, causal, m, false),
            bwd_cfg: packed_backend_config(b, h_q, t, t, scale, causal, m, true),
        }
    }

    /// The output `[B, T, H_q, D_v]` and the softmax statistics.
    fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> (Tensor, Tensor) {
        let [b, t, h_q, _, _, d_v] = self.shape;
        let row = vec![3i64, 2, 1, 0];
        let mut layouts = vec![row.clone(), row.clone(), row];
        layouts.extend(vec![vec![1i64, 0], vec![1, 0], vec![1, 0], vec![1, 0]]);
        let outs = crate::ffi::custom_call_with_layouts(
            "__cudnn$fmhaSoftmax",
            &[
                q,
                k,
                v,
                &self.q_len,
                &self.kv_len,
                &self.q_off,
                &self.kv_off,
            ],
            &[
                (&[b, h_q, t, d_v], self.dt),
                (&[b * self.slots, h_q, t], Dtype::F32),
                (&[0usize], Dtype::U8),
            ],
            &self.fwd_cfg,
            2,
            false,
            Some(layouts),
            Some(vec![vec![3, 1, 2, 0], vec![2, 1, 0], vec![0]]),
        );
        (outs[0].permute(&[0, 2, 1, 3]), outs[1].clone())
    }

    /// `(dq, dk, dv)` from the statistics `stats` and output `o` of the attention being
    /// differentiated and the output gradient `dout` (all in the forward's layouts).
    fn backward(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        stats: &Tensor,
        dout: &Tensor,
        o: &Tensor,
    ) -> (Tensor, Tensor, Tensor) {
        let [b, t, h_q, h_kv, d, d_v] = self.shape;
        let mut layouts = vec![
            vec![3i64, 2, 1, 0],
            vec![3, 2, 1, 0],
            vec![3, 2, 1, 0],
            vec![2, 1, 0],
            vec![3, 2, 1, 0],
            vec![3, 2, 1, 0],
        ];
        layouts.extend(vec![vec![1i64, 0], vec![1, 0], vec![1, 0], vec![1, 0]]);
        let g = crate::ffi::custom_call_with_layouts(
            "__cudnn$fmhaSoftmaxBackward",
            &[
                q,
                k,
                v,
                stats,
                dout,
                o,
                &self.q_len,
                &self.kv_len,
                &self.q_off,
                &self.kv_off,
            ],
            &[
                (&[b, h_q, t, d], self.dt),
                (&[b, h_kv, t, d], self.dt),
                (&[b, h_kv, t, d_v], self.dt),
                (&[0usize], Dtype::U8),
            ],
            &self.bwd_cfg,
            2,
            false,
            Some(layouts),
            Some(vec![
                vec![3, 1, 2, 0],
                vec![3, 1, 2, 0],
                vec![3, 1, 2, 0],
                vec![0],
            ]),
        );
        (
            g[0].permute(&[0, 2, 1, 3]),
            g[1].permute(&[0, 2, 1, 3]),
            g[2].permute(&[0, 2, 1, 3]),
        )
    }
}
