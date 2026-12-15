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

/// Ragged ("packed") segment layout for [`flash_attention_packed`]: several independent
/// sequences (documents) packed back to back inside each `[B, T]` row.
///
/// Stored in cuDNN's global form, in token units: `q_seqlen`/`kv_seqlen` are `[B, M]` `i32`
/// segment lengths and `q_offsets`/`kv_offsets` are `[B, M + 1]` `i32` global token offsets
/// (`row * T + start`), all with every real segment shifted to the front of the flattened array
/// (lengths padded with `0`, offsets padded with `B * T`). `M` is the maximum number of segments
/// per row. Build it on the host with [`PackedSegments::from_segments`] or
/// [`PackedSegments::bucketed`].
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub(crate) struct PackedSegments {
    pub(crate) q_seqlen: Tensor,
    pub(crate) kv_seqlen: Tensor,
    pub(crate) q_offsets: Tensor,
    pub(crate) kv_offsets: Tensor,
}

impl PackedSegments {
    /// Builds a layout that ignores row boundaries: `segments` are `(start, q_len, kv_len)` with
    /// `start` a flat token index into the `total_tokens` tokens of the batch, and cuDNN sees the
    /// batch as `rows` virtual rows of `total_tokens / rows` tokens with `max_segments` slots each.
    ///
    /// Every segment must be at most `total_tokens / rows` long and there may be at most
    /// `rows * max_segments` of them; where a segment sits does not matter. cuDNN's backward
    /// accumulates `dQ` in an f32 buffer of `rows * max_segments * (total_tokens / rows)` tokens,
    /// so many short virtual rows with one or two slots each cost far less than full-length rows
    /// with room for every document. See [`PackedSegments::bucketed`].
    pub fn from_segments(
        segments: &[(usize, usize, usize)],
        total_tokens: usize,
        rows: usize,
        max_segments: usize,
    ) -> Self {
        let m = max_segments.max(2);
        let (q_len, kv_len, q_off, kv_off) =
            Self::flat_host_arrays(segments, total_tokens, rows, m);
        Self::from_host(&q_len, &kv_len, &q_off, &kv_off, rows, m)
    }

    /// Splits `segments` (flat `(start, q_len, kv_len)`, as in [`PackedSegments::from_segments`])
    /// into length buckets. `buckets` lists `(virtual_row_len, capacity)` in increasing length;
    /// each segment goes to the first bucket whose virtual rows are long enough. A bucket with
    /// capacity `c` and virtual rows of `l` tokens gets `total_tokens / l` rows of
    /// `max(2, ceil(c * l / total_tokens))` slots (XLA only passes segment offsets to cuDNN with
    /// at least two slots per row, so layouts never use one). Buckets with zero capacity are
    /// skipped. Panics if a segment fits no bucket or a bucket overflows its capacity.
    pub fn bucketed(
        segments: &[(usize, usize, usize)],
        total_tokens: usize,
        buckets: &[(usize, usize)],
    ) -> Vec<Self> {
        let mut parts: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); buckets.len()];
        for &seg in segments {
            let len = seg.1.max(seg.2);
            let k = buckets
                .iter()
                .position(|&(l, _)| len <= l)
                .unwrap_or_else(|| panic!("segment of {len} tokens fits no bucket"));
            parts[k].push(seg);
        }
        buckets
            .iter()
            .zip(parts)
            .filter(|((_, cap), _)| *cap > 0)
            .map(|(&(l, cap), segs)| {
                assert!(
                    segs.len() <= cap,
                    "{} segments for the {l}-token bucket of capacity {cap}",
                    segs.len()
                );
                let (rows, slots) = Self::bucket_shape(total_tokens, l, cap);
                Self::from_segments(&segs, total_tokens, rows, slots)
            })
            .collect()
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

    /// Host-side arrays of [`PackedSegments::from_segments`].
    pub fn flat_host_arrays(
        segments: &[(usize, usize, usize)],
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
            segments.len() <= rows * max_segments,
            "{} segments do not fit {rows} x {max_segments} slots",
            segments.len()
        );
        let slots = rows * max_segments;
        let mut q_len = vec![0i32; slots];
        let mut kv_len = vec![0i32; slots];
        let mut q_off = vec![total_tokens as i32; rows * (max_segments + 1)];
        let mut kv_off = vec![total_tokens as i32; rows * (max_segments + 1)];
        for (n, &(start, ql, kl)) in segments.iter().enumerate() {
            assert!(
                ql.max(kl) <= row_len,
                "segment of {} tokens is longer than the {row_len}-token virtual rows",
                ql.max(kl)
            );
            assert!(
                start + ql.max(kl) <= total_tokens,
                "segment overruns the batch"
            );
            q_len[n] = ql as i32;
            kv_len[n] = kl as i32;
            q_off[n] = start as i32;
            kv_off[n] = start as i32;
        }
        (q_len, kv_len, q_off, kv_off)
    }

    /// Maximum segments per row (`M`).
    pub fn max_segments(&self) -> usize {
        self.q_seqlen.shape()[1]
    }

    /// Rows cuDNN sees (`B`, or the virtual row count of [`PackedSegments::from_segments`]).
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
#[jacobi_macros::module]
#[derive(Debug, Clone)]
pub struct Documents {
    pub(crate) prefix: Vec<PackedSegments>,
    pub(crate) causal: Vec<PackedSegments>,
    pub(crate) is_prefix: Tensor,
    pub(crate) positions: Tensor,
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
            is_prefix: Tensor::from_i32(&mask, &[batch, seq_len]).gt_scalar(0.0),
            positions: Tensor::from_i32(&positions, &[batch, seq_len]),
        }
    }

    /// `[B, T]` `i32` position of every token within its document (0 outside documents).
    pub fn positions(&self) -> &Tensor {
        &self.positions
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
pub fn flash_attention_documents(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    documents: &Documents,
    scale: Option<f64>,
) -> Tensor {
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
    let m = segments.max_segments();
    let q_cov = segments.covered(b, t, true);
    let dt = q.dtype();
    let use_cudnn = std::env::var("JACOBI_CUDNN_FMHA").ok().as_deref() != Some("0")
        && !crate::runtime::deterministic()
        && matches!(dt, Dtype::BF16 | Dtype::F16)
        && k.dtype() == dt
        && v.dtype() == dt
        && d == d_v
        && (16..=256).contains(&d)
        && d % 8 == 0
        && crate::runtime::backend_name().ok().as_deref() == Some("cuda");
    if !use_cudnn {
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
    let elem = |x: &Tensor, stride: usize| x * &Tensor::scalar_i32(stride as i32);
    let q_off = elem(&segments.q_offsets, h_q * d);
    let kv_off = elem(&segments.kv_offsets, h_kv * d);
    let q_len = segments.q_seqlen.clone();
    let kv_len = segments.kv_seqlen.clone();
    let fwd_cfg = packed_backend_config(b, h_q, t, s, scale_val, causal, m, false);
    let bwd_cfg = packed_backend_config(b, h_q, t, s, scale_val, causal, m, true);
    let row = vec![3i64, 2, 1, 0];
    let seg_layouts = vec![vec![1i64, 0], vec![1, 0], vec![1, 0], vec![1, 0]];
    let (q_off_b, kv_off_b, q_len_b, kv_len_b) =
        (q_off.clone(), kv_off.clone(), q_len.clone(), kv_len.clone());
    let (q_cov_b, kv_cov_b) = (q_cov.clone(), kv_cov.clone());

    crate::transform::custom_vjp(
        &(q.clone(), k.clone(), v.clone()),
        move |(qi, ki, vi)| {
            let mut layouts = vec![row.clone(), row.clone(), row.clone()];
            layouts.extend(seg_layouts.clone());
            let outs = crate::ffi::custom_call_with_layouts(
                "__cudnn$fmhaSoftmax",
                &[&qi, &ki, &vi, &q_len, &kv_len, &q_off, &kv_off],
                &[
                    (&[b, h_q, t, d_v], dt),
                    (&[b * m, h_q, t], Dtype::F32),
                    (&[0usize], Dtype::U8),
                ],
                &fwd_cfg,
                2,
                false,
                Some(layouts),
                Some(vec![vec![3, 1, 2, 0], vec![2, 1, 0], vec![0]]),
            );
            let o = outs[0].permute(&[0, 2, 1, 3]);
            let o =
                Tensor::where_select(&q_cov.reshape(&[b, t, 1, 1]), &o, &Tensor::zeros_like(&o));
            let stats = outs[1].clone();
            (o.clone(), (qi, ki, vi, stats, o))
        },
        move |(qi, ki, vi, stats, o), dout| {
            let dout = Tensor::where_select(
                &q_cov_b.reshape(&[b, t, 1, 1]),
                &dout.cast(dt),
                &Tensor::zeros(&[b, t, h_q, d_v]).cast(dt),
            );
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
                    &qi, &ki, &vi, &stats, &dout, &o, &q_len_b, &kv_len_b, &q_off_b, &kv_off_b,
                ],
                &[
                    (&[b, h_q, t, d], dt),
                    (&[b, h_kv, s, d], dt),
                    (&[b, h_kv, s, d_v], dt),
                    (&[0usize], Dtype::U8),
                ],
                &bwd_cfg,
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
            let keep_q = q_cov_b.reshape(&[b, t, 1, 1]);
            let keep_kv = kv_cov_b.reshape(&[b, s, 1, 1]);
            let dq = g[0].permute(&[0, 2, 1, 3]);
            let dk = g[1].permute(&[0, 2, 1, 3]);
            let dv = g[2].permute(&[0, 2, 1, 3]);
            (
                Tensor::where_select(&keep_q, &dq, &Tensor::zeros_like(&dq)),
                Tensor::where_select(&keep_kv, &dk, &Tensor::zeros_like(&dk)),
                Tensor::where_select(&keep_kv, &dv, &Tensor::zeros_like(&dv)),
            )
        },
    )
}
