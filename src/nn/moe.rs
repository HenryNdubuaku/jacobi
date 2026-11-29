use crate::ir::graph::Dtype;
use crate::tensor::{Tensor, einsum, einsum_in};
use crate::transform::{all_to_all_axis, axis_index, custom_vjp, pmax_axis, psum_axis};

#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchConfig {
    pub capacity_factor: f64,

    pub gate_softcap: Option<f64>,

    pub up_softcap: Option<f64>,

    pub swiglu_clamp: Option<f64>,

    pub native_fp8_dot: bool,
}

impl Default for MoeDispatchConfig {
    fn default() -> Self {
        let native_fp8_dot = matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
        Self {
            capacity_factor: 1.25,
            gate_softcap: None,
            up_softcap: None,
            swiglu_clamp: None,
            native_fp8_dot,
        }
    }
}

impl MoeDispatchConfig {
    pub fn capacity_factor(mut self, cf: f64) -> Self {
        self.capacity_factor = cf.max(1.0);
        self
    }

    pub fn softcap(mut self, gate: f64, up: f64) -> Self {
        self.gate_softcap = Some(gate);
        self.up_softcap = Some(up);
        self
    }

    pub fn swiglu_clamp(mut self, limit: f64) -> Self {
        self.swiglu_clamp = Some(limit);
        self
    }

    pub fn native_fp8_dot(mut self, enabled: bool) -> Self {
        self.native_fp8_dot = enabled;
        self
    }
}

fn moe_dot(spec: &str, a: &Tensor, w: &Tensor, native_fp8_dot: bool) -> Tensor {
    if w.dtype().is_fp8_or_fp4() {
        if native_fp8_dot {
            if a.dtype() == w.dtype() {
                einsum_in(spec, &[a, w], Dtype::BF16)
            } else {
                let lim = w.dtype().max_finite();
                let aq = a.clamp(-lim, lim).cast(w.dtype());
                einsum_in(spec, &[&aq, w], Dtype::BF16)
            }
        } else {
            einsum(spec, &[a, &w.to_bf16()])
        }
    } else {
        einsum(spec, &[a, w])
    }
}

fn shape_gate_up(gate: Tensor, up: Tensor, cfg: MoeDispatchConfig) -> (Tensor, Tensor) {
    let g = if let Some(cap) = cfg.gate_softcap {
        super::softcap(&gate, cap)
    } else if let Some(lim) = cfg.swiglu_clamp {
        gate.clamp(-lim, lim)
    } else {
        gate
    };
    let u = if let Some(cap) = cfg.up_softcap {
        super::softcap(&up, cap)
    } else if let Some(lim) = cfg.swiglu_clamp {
        up.clamp(-lim, lim)
    } else {
        up
    };
    (g, u)
}

struct FlatMoeInputs {
    x: Tensor,
    top_idx: Tensor,
    top_weights: Tensor,
    orig_shape: Vec<usize>,
    s_tok: usize,
    h: usize,
    k: usize,
    e_local: usize,
    inter: usize,
}

fn flatten_moe_inputs(
    fn_name: &str,
    x: &Tensor,
    top_idx: &Tensor,
    top_weights: &Tensor,
    w_gate: &Tensor,
) -> std::result::Result<FlatMoeInputs, Tensor> {
    let x_shape = x.shape();
    let idx_shape = top_idx.shape();
    let w_shape = w_gate.shape();
    if x_shape.len() < 2 || idx_shape.len() < 2 || w_shape.len() != 3 {
        return Err(Tensor::from_error(crate::error::Error::msg(format!(
            "{fn_name} expects x [..., H], top_idx [..., K], w_gate [E_local, H, I]; got x={x_shape:?}, top_idx={idx_shape:?}, w_gate={w_shape:?}"
        ))));
    }
    let h = *x_shape.last().unwrap();
    let k = *idx_shape.last().unwrap();
    let s_tok: usize = x_shape[..x_shape.len() - 1].iter().product();
    let idx_tokens: usize = idx_shape[..idx_shape.len() - 1].iter().product();
    if s_tok != idx_tokens {
        return Err(Tensor::from_error(crate::error::Error::msg(format!(
            "{fn_name} token count mismatch between x ({s_tok}) and top_idx ({idx_tokens})"
        ))));
    }
    let (e_local, w_h, inter) = (w_shape[0], w_shape[1], w_shape[2]);
    if w_h != h {
        return Err(Tensor::from_error(crate::error::Error::msg(format!(
            "{fn_name} hidden_dim mismatch: x has {h}, w_gate has {w_h}"
        ))));
    }
    let x_flat = if x_shape.len() == 2 {
        x.clone()
    } else {
        x.reshape(&[s_tok, h])
    };
    let idx_flat = if idx_shape.len() == 2 {
        top_idx.clone()
    } else {
        top_idx.reshape(&[s_tok, k])
    };
    let wt_flat = if top_weights.ndim() == 2 {
        top_weights.clone()
    } else {
        top_weights.reshape(&[s_tok, k])
    };
    Ok(FlatMoeInputs {
        x: x_flat,
        top_idx: idx_flat,
        top_weights: wt_flat,
        orig_shape: x_shape,
        s_tok,
        h,
        k,
        e_local,
        inter,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_dispatch_local(
    x: &Tensor,
    top_idx: &Tensor,
    top_weights: &Tensor,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    n_experts_total: usize,
    ep_size: usize,
    ep_axis: Option<&str>,
    cfg: MoeDispatchConfig,
) -> Tensor {
    let FlatMoeInputs {
        x,
        top_idx,
        top_weights,
        orig_shape,
        s_tok,
        h,
        k,
        e_local,
        inter,
    } = match flatten_moe_inputs("moe_swiglu_dispatch_local", x, top_idx, top_weights, w_gate) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let x = &x;
    let top_idx = &top_idx;
    let top_weights = &top_weights;

    let out_2d = if ep_size <= 1 && s_tok <= 4 {
        let flat_idx = top_idx.reshape(&[s_tok * k]);
        let wg_sel = w_gate.take(&flat_idx).reshape(&[s_tok, k, h, inter]);
        let wu_sel = w_up.take(&flat_idx).reshape(&[s_tok, k, h, inter]);
        let wd_sel = w_down.take(&flat_idx).reshape(&[s_tok, k, inter, h]);
        let gate = moe_dot("sh,skhi->ski", x, &wg_sel, cfg.native_fp8_dot);
        let up = moe_dot("sh,skhi->ski", x, &wu_sel, cfg.native_fp8_dot);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = &(gate.silu() * up) * &top_weights.cast(gate.dtype()).unsqueeze(2);
        moe_dot("ski,skih->sh", &act, &wd_sel, cfg.native_fp8_dot)
    } else {
        let oh = top_idx.one_hot(n_experts_total);
        let routing_all = (&oh * &top_weights.to_f32().unsqueeze(2)).sum_axis(1);
        let local_routing = if ep_size <= 1 {
            routing_all
        } else {
            let ax = ep_axis.unwrap_or("ep");
            let start_e = axis_index(ax).to_f32() * (e_local as f64);
            routing_all
                .transpose()
                .dynamic_slice(&start_e, e_local)
                .transpose()
        };

        let raw_cap = ((s_tok * k) as f64 / n_experts_total.max(1) as f64 * cfg.capacity_factor)
            .ceil() as usize;
        let cap = raw_cap.max(8).div_ceil(8) * 8;

        if cap < s_tok {
            let local_routing_t = local_routing.transpose();
            let (slot_w, slot_tok_idx) = local_routing_t.top_k(cap);
            let flat_tok_idx = slot_tok_idx.reshape(&[e_local * cap]);
            let x_exp = x.take(&flat_tok_idx).reshape(&[e_local, cap, h]);

            let gate = moe_dot("ech,ehi->eci", &x_exp, w_gate, cfg.native_fp8_dot);
            let up = moe_dot("ech,ehi->eci", &x_exp, w_up, cfg.native_fp8_dot);
            let (gate, up) = shape_gate_up(gate, up, cfg);

            let act = &(gate.silu() * up) * &slot_w.cast(gate.dtype()).unsqueeze(2);
            let y_exp = moe_dot("eci,eih->ech", &act, w_down, cfg.native_fp8_dot);
            y_exp
                .reshape(&[e_local * cap, h])
                .segment_sum(&flat_tok_idx, s_tok)
        } else {
            let gate = moe_dot("sh,ehi->sei", x, w_gate, cfg.native_fp8_dot);
            let up = moe_dot("sh,ehi->sei", x, w_up, cfg.native_fp8_dot);
            let (gate, up) = shape_gate_up(gate, up, cfg);
            let act = &(gate.silu() * up) * &local_routing.cast(gate.dtype()).unsqueeze(2);
            moe_dot("sei,eih->sh", &act, w_down, cfg.native_fp8_dot)
        }
    };
    if orig_shape.len() == 2 {
        out_2d
    } else {
        out_2d.reshape(&orig_shape)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_dispatch(
    x: &Tensor,
    top_idx: &Tensor,
    top_weights: &Tensor,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    n_experts_total: usize,
    ep_size: usize,
    ep_axis: Option<&str>,
    cfg: MoeDispatchConfig,
) -> Tensor {
    let local_out = moe_swiglu_dispatch_local(
        x,
        top_idx,
        top_weights,
        w_gate,
        w_up,
        w_down,
        n_experts_total,
        ep_size,
        ep_axis,
        cfg,
    );
    if ep_size <= 1 {
        local_out
    } else {
        psum_axis(&local_out, ep_axis.unwrap_or("ep"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_dispatch_all_to_all(
    x: &Tensor,
    top_idx: &Tensor,
    top_weights: &Tensor,
    w_gate: &Tensor,
    w_up: &Tensor,
    w_down: &Tensor,
    n_experts_total: usize,
    ep_size: usize,
    ep_axis: Option<&str>,
    cfg: MoeDispatchConfig,
) -> Tensor {
    let FlatMoeInputs {
        x,
        top_idx,
        top_weights,
        orig_shape,
        s_tok: s_local,
        h,
        k,
        e_local,
        inter,
    } = match flatten_moe_inputs(
        "moe_swiglu_dispatch_all_to_all",
        x,
        top_idx,
        top_weights,
        w_gate,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let out_2d = if ep_size <= 1 && s_local <= 4 {
        let flat_idx = top_idx.reshape(&[s_local * k]);
        let wg_sel = w_gate.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let wu_sel = w_up.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let wd_sel = w_down.take(&flat_idx).reshape(&[s_local, k, inter, h]);
        let gate = moe_dot("sh,skhi->ski", &x, &wg_sel, cfg.native_fp8_dot);
        let up = moe_dot("sh,skhi->ski", &x, &wu_sel, cfg.native_fp8_dot);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = &(gate.silu() * up) * &top_weights.cast(gate.dtype()).unsqueeze(2);
        moe_dot("ski,skih->sh", &act, &wd_sel, cfg.native_fp8_dot)
    } else {
        moe_all_to_all_dispatch_core(
            &x,
            &top_idx,
            &top_weights,
            s_local,
            h,
            k,
            e_local,
            n_experts_total,
            ep_size,
            ep_axis,
            w_gate.dtype(),
            cfg,
            |recv_x| {
                let (gate, up) = if w_gate.shape() == w_up.shape() && w_gate.dtype() == w_up.dtype()
                {
                    let w_gu = Tensor::concat(&[w_gate, w_up], 2);
                    let gu = moe_dot("ech,ehi->eci", recv_x, &w_gu, cfg.native_fp8_dot);
                    (
                        gu.slice_axis(2, 0, inter),
                        gu.slice_axis(2, inter, inter * 2),
                    )
                } else {
                    (
                        moe_dot("ech,ehi->eci", recv_x, w_gate, cfg.native_fp8_dot),
                        moe_dot("ech,ehi->eci", recv_x, w_up, cfg.native_fp8_dot),
                    )
                };
                let (gate, up) = shape_gate_up(gate, up, cfg);
                let act = gate.silu() * up;
                moe_dot("eci,eih->ech", &act, w_down, cfg.native_fp8_dot)
            },
        )
    };
    if orig_shape.len() == 2 {
        out_2d
    } else {
        out_2d.reshape(&orig_shape)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_swiglu_dispatch_all_to_all_fused_tn(
    x: &Tensor,
    top_idx: &Tensor,
    top_weights: &Tensor,
    w_gate_up_tn: &Tensor,
    w_down_tn: &Tensor,
    n_experts_total: usize,
    ep_size: usize,
    ep_axis: Option<&str>,
    cfg: MoeDispatchConfig,
) -> Tensor {
    let x_shape = x.shape();
    let idx_shape = top_idx.shape();
    let w_shape = w_gate_up_tn.shape();
    if x_shape.len() < 2 || idx_shape.len() < 2 || w_shape.len() != 3 || w_shape[1] % 2 != 0 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "moe_swiglu_dispatch_all_to_all_fused_tn expects x [..., H], top_idx [..., K], w_gate_up_tn [E_local, 2*I, H]; got x={x_shape:?}, top_idx={idx_shape:?}, w={w_shape:?}"
        )));
    }
    let h = *x_shape.last().unwrap();
    let k = *idx_shape.last().unwrap();
    let s_local: usize = x_shape[..x_shape.len() - 1].iter().product();
    let (e_local, two_inter, w_h) = (w_shape[0], w_shape[1], w_shape[2]);
    let inter = two_inter / 2;
    if w_h != h {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "moe_swiglu_dispatch_all_to_all_fused_tn hidden_dim mismatch: x has {h}, w_gate_up_tn has {w_h}"
        )));
    }
    let x_flat = if x_shape.len() == 2 {
        x.clone()
    } else {
        x.reshape(&[s_local, h])
    };
    let idx_flat = if idx_shape.len() == 2 {
        top_idx.clone()
    } else {
        top_idx.reshape(&[s_local, k])
    };
    let wt_flat = if top_weights.ndim() == 2 {
        top_weights.clone()
    } else {
        top_weights.reshape(&[s_local, k])
    };

    let out_2d = if ep_size <= 1 && s_local <= 4 {
        let flat_idx = idx_flat.reshape(&[s_local * k]);
        let wgu_sel = w_gate_up_tn
            .take(&flat_idx)
            .reshape(&[s_local, k, two_inter, h]);
        let wd_sel = w_down_tn.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let gu = moe_dot("sh,skih->ski", &x_flat, &wgu_sel, cfg.native_fp8_dot);
        let gate = gu.slice_axis(2, 0, inter);
        let up = gu.slice_axis(2, inter, two_inter);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = &(gate.silu() * up) * &wt_flat.cast(gate.dtype()).unsqueeze(2);
        moe_dot("ski,skhi->sh", &act, &wd_sel, cfg.native_fp8_dot)
    } else {
        moe_all_to_all_dispatch_core(
            &x_flat,
            &idx_flat,
            &wt_flat,
            s_local,
            h,
            k,
            e_local,
            n_experts_total,
            ep_size,
            ep_axis,
            w_gate_up_tn.dtype(),
            cfg,
            |recv_x| {
                let gu = moe_dot("ech,eih->eci", recv_x, w_gate_up_tn, cfg.native_fp8_dot);
                let gate = gu.slice_axis(2, 0, inter);
                let up = gu.slice_axis(2, inter, two_inter);
                let (gate, up) = shape_gate_up(gate, up, cfg);
                let act = gate.silu() * up;
                moe_dot("eci,ehi->ech", &act, w_down_tn, cfg.native_fp8_dot)
            },
        )
    };
    if x_shape.len() == 2 {
        out_2d
    } else {
        out_2d.reshape(&x_shape)
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_all_to_all_dispatch_core(
    x: &Tensor,
    top_idx: &Tensor,
    top_weights: &Tensor,
    s_local: usize,
    h: usize,
    k: usize,
    e_local: usize,
    n_experts_total: usize,
    ep_size: usize,
    ep_axis: Option<&str>,
    w_dtype: Dtype,
    cfg: MoeDispatchConfig,
    expert_mlp: impl FnOnce(&Tensor) -> Tensor,
) -> Tensor {
    let n_assign = s_local * k;
    let raw_cap =
        ((n_assign as f64) / (n_experts_total.max(1) as f64) * cfg.capacity_factor).ceil() as usize;
    let cap_send = raw_cap.max(8).div_ceil(8) * 8;
    let total_slots = n_experts_total * cap_send;

    let flat_e = top_idx.reshape(&[n_assign]).to_i32();
    let flat_tok = Tensor::arange(0.0, s_local as f64, 1.0)
        .to_i32()
        .unsqueeze(1)
        .broadcast_to(&[s_local, k])
        .reshape(&[n_assign]);

    let perm = flat_e.argsort();
    let e_sorted = flat_e.take(&perm);
    let tok_sorted = flat_tok.take(&perm);

    let counts = Tensor::ones(&[n_assign]).segment_sum(&e_sorted, n_experts_total);
    let starts = counts.cumsum() - &counts;
    let pos_in_sorted = Tensor::arange(0.0, n_assign as f64, 1.0);
    let slot_in_e = &pos_in_sorted - &starts.take(&e_sorted);
    let keep = slot_in_e.lt_scalar(cap_send as f64);

    let valid_dest =
        e_sorted.to_f32() * (cap_send as f64) + slot_in_e.clamp(0.0, (cap_send - 1) as f64);
    let sentinel = Tensor::full(&[n_assign], total_slots as f64, Dtype::F32);
    let dest_idx = Tensor::where_select(&keep, &valid_dest, &sentinel).to_i32();

    let packed_tok = Tensor::full(&[total_slots + 1], s_local as f64, Dtype::I32)
        .scatter_set(0, &dest_idx, &tok_sorted)
        .slice_axis(0, 0, total_slots);

    let packed_assign = Tensor::full(&[total_slots + 1], n_assign as f64, Dtype::I32)
        .scatter_set(0, &dest_idx, &perm)
        .slice_axis(0, 0, total_slots);

    let orig_dest_idx =
        Tensor::full(&[n_assign], total_slots as f64, Dtype::I32).scatter_set(0, &perm, &dest_idx);

    let x_dt = x.dtype();
    let quantize_x = w_dtype.is_fp8_or_fp4() && cfg.native_fp8_dot;
    let packed_tok_fwd = packed_tok.clone();
    let orig_dest_bwd = orig_dest_idx.clone();
    let send_flat = custom_vjp(
        x,
        move |x_in| {
            let x_q = if quantize_x {
                let lim = w_dtype.max_finite();
                x_in.clamp(-lim, lim).cast(w_dtype)
            } else {
                x_in
            };
            let x_pad = x_q.pad(&[(0, 1), (0, 0)], 0.0);
            (x_pad.take(&packed_tok_fwd), ())
        },
        move |(), g_send| {
            let g_cast = if g_send.dtype() != x_dt {
                g_send.cast(x_dt)
            } else {
                g_send
            };
            let g_pad = g_cast.pad(&[(0, 1), (0, 0)], 0.0);
            g_pad
                .take(&orig_dest_bwd)
                .reshape(&[s_local, k, h])
                .sum_axis(1)
        },
    );

    let ax = ep_axis.unwrap_or("ep");
    let send_x = send_flat.reshape(&[ep_size.max(1), e_local, cap_send, h]);
    let recv_x = if ep_size <= 1 {
        send_x.squeeze(0)
    } else {
        all_to_all_axis(&send_x, ax, 0, 2).squeeze(0)
    };

    let y_recv = expert_mlp(&recv_x);

    let use_fp8_a2a = ep_size > 1
        && w_dtype.is_fp8_or_fp4()
        && cfg.native_fp8_dot
        && y_recv.dtype() == Dtype::BF16
        && std::env::var("JACOBI_FP8_A2A").ok().as_deref() != Some("0");
    let y_back = if ep_size <= 1 {
        y_recv.reshape(&[total_slots, h])
    } else if use_fp8_a2a {
        let ax_name = ax.to_string();
        let ax_bwd = ax_name.clone();
        custom_vjp(
            &y_recv.unsqueeze(0),
            move |inp| {
                let q_dt = Dtype::F8E4M3FN;
                let q_max = q_dt.max_finite();
                let local_amax = inp.to_f32().abs().max();
                let global_amax = pmax_axis(&local_amax, &ax_name).max_scalar(1e-12);
                let scale = &Tensor::scalar(q_max) / &global_amax;
                let inv_scale = (&global_amax / q_max).to_bf16();
                let inp_q = (inp.to_f32() * &scale).clamp(-q_max, q_max).cast(q_dt);
                let out_q = all_to_all_axis(&inp_q, &ax_name, 2, 0);
                (out_q.to_bf16() * inv_scale, ())
            },
            move |(), g| {
                let q_dt = Dtype::F8E5M2;
                let q_max = q_dt.max_finite();
                let local_amax = g.to_f32().abs().max();
                let global_amax = pmax_axis(&local_amax, &ax_bwd).max_scalar(1e-12);
                let scale = &Tensor::scalar(q_max) / &global_amax;
                let inv_scale = (&global_amax / q_max).to_bf16();
                let g_q = (g.to_f32() * &scale).clamp(-q_max, q_max).cast(q_dt);
                let dx_q = all_to_all_axis(&g_q, &ax_bwd, 0, 2);
                dx_q.to_bf16() * inv_scale
            },
        )
        .reshape(&[total_slots, h])
    } else {
        all_to_all_axis(&y_recv.unsqueeze(0), ax, 2, 0).reshape(&[total_slots, h])
    };

    let y_dt = y_back.dtype();
    let orig_dest_fwd = orig_dest_idx;
    let packed_assign_bwd = packed_assign;
    let y_tok_k = custom_vjp(
        &y_back,
        move |yb| {
            let y_pad = yb.pad(&[(0, 1), (0, 0)], 0.0);
            (y_pad.take(&orig_dest_fwd).reshape(&[s_local, k, h]), ())
        },
        move |(), g_tok| {
            let g_cast = if g_tok.dtype() != y_dt {
                g_tok.cast(y_dt)
            } else {
                g_tok
            };
            let g_pad = g_cast.reshape(&[n_assign, h]).pad(&[(0, 1), (0, 0)], 0.0);
            g_pad.take(&packed_assign_bwd)
        },
    );
    (&y_tok_k * &top_weights.cast(y_dt).unsqueeze(2)).sum_axis(1)
}
