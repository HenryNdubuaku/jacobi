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
