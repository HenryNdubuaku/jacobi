//! Mixture-of-Experts (MoE) SwiGLU token dispatch for single-device and expert-parallel meshes.

use crate::ir::graph::Dtype;
use crate::tensor::{Tensor, einsum, einsum_in};
use crate::transform::{all_to_all_axis, axis_index, custom_vjp, pmax_axis, psum_axis};

/// Tuning knobs for MoE SwiGLU token dispatch and numerical shaping.
#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchConfig {
    /// Multiplier over average tokens-per-expert controlling per-expert buffer capacity (default `1.25`).
    pub capacity_factor: f64,

    /// Optional tanh softcap applied to the SwiGLU gate projection.
    pub gate_softcap: Option<f64>,

    /// Optional tanh softcap applied to the SwiGLU up projection.
    pub up_softcap: Option<f64>,

    /// Optional symmetric hard clamp `[-limit, limit]` applied when softcaps are unset.
    pub swiglu_clamp: Option<f64>,

    /// Whether to execute FP8/FP4 expert matmuls directly as low-precision dots on CUDA/TPU.
    pub native_fp8_dot: bool,

    /// Whether to rematerialize expert MLP activations during backward passes.
    pub remat_mlp: bool,
}

impl Default for MoeDispatchConfig {
    fn default() -> Self {
        let native_fp8_dot = matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
        let capacity_factor = std::env::var("JACOBI_MOE_CF")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map(|cf| cf.max(1.0))
            .unwrap_or(1.25);
        let remat_mlp = std::env::var("JACOBI_MOE_REMAT_MLP").ok().as_deref() == Some("1");
        Self {
            capacity_factor,
            gate_softcap: None,
            up_softcap: None,
            swiglu_clamp: None,
            native_fp8_dot,
            remat_mlp,
        }
    }
}

impl MoeDispatchConfig {
    /// Sets the expert capacity factor (clamped to `>= 1.0`).
    pub fn capacity_factor(mut self, cf: f64) -> Self {
        self.capacity_factor = cf.max(1.0);
        self
    }

    /// Enables tanh softcapping on both the `gate` and `up` SwiGLU projections.
    pub fn softcap(mut self, gate: f64, up: f64) -> Self {
        self.gate_softcap = Some(gate);
        self.up_softcap = Some(up);
        self
    }

    /// Sets a symmetric hard clamp `[-limit, limit]` on SwiGLU pre-activations.
    pub fn swiglu_clamp(mut self, limit: f64) -> Self {
        self.swiglu_clamp = Some(limit);
        self
    }

    /// Enables or disables native FP8/FP4 dot-product execution for quantized expert weights.
    pub fn native_fp8_dot(mut self, enabled: bool) -> Self {
        self.native_fp8_dot = enabled;
        self
    }

    /// Enables or disables gradient checkpointing (rematerialization) of the expert MLP.
    pub fn remat_mlp(mut self, enabled: bool) -> Self {
        self.remat_mlp = enabled;
        self
    }
}

fn moe_dot(spec: &str, a: &Tensor, w: &Tensor, native_fp8_dot: bool) -> Tensor {
    if w.dtype().is_fp8_or_fp4() {
        // FP4 experts have no native dot without block scales, so they are widened below.
        if native_fp8_dot && w.dtype() != Dtype::F4E2M1FN {
            if a.dtype() == w.dtype() {
                einsum_in(spec, &[a, w], Dtype::BF16)
            } else {
                super::quant::stored_fp8_dot(a, w, |aq, w| einsum_in(spec, &[aq, w], Dtype::BF16))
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

fn fused_shaped_swiglu_gu(
    gu: &Tensor,
    inter: usize,
    cfg: MoeDispatchConfig,
    out_dt: Dtype,
) -> Tensor {
    let orig_dt = gu.dtype();
    let two_inter = 2 * inter;
    let cast_fp8 = out_dt.is_fp8_or_fp4();
    let out_lim = if cast_fp8 { out_dt.max_finite() } else { 0.0 };
    custom_vjp(
        gu,
        move |gu_in| {
            let gf0 = gu_in.slice_axis(2, 0, inter).to_f32();
            let uf0 = gu_in.slice_axis(2, inter, two_inter).to_f32();
            let g = if let Some(cap) = cfg.gate_softcap {
                (&gf0 / cap).tanh() * cap
            } else if let Some(lim) = cfg.swiglu_clamp {
                gf0.clamp(-lim, lim)
            } else {
                gf0
            };
            let u = if let Some(cap) = cfg.up_softcap {
                (&uf0 / cap).tanh() * cap
            } else if let Some(lim) = cfg.swiglu_clamp {
                uf0.clamp(-lim, lim)
            } else {
                uf0
            };
            let act_f = &g * &g.sigmoid() * &u;
            let out = if cast_fp8 {
                act_f.clamp(-out_lim, out_lim).cast(out_dt)
            } else {
                act_f.cast(orig_dt)
            };
            (out, gu_in)
        },
        move |gu_saved, dout| {
            let df = dout.to_f32();
            let gf0 = gu_saved.slice_axis(2, 0, inter).to_f32();
            let uf0 = gu_saved.slice_axis(2, inter, two_inter).to_f32();
            let (g, dg_scale) = if let Some(cap) = cfg.gate_softcap {
                let tg = (&gf0 / cap).tanh();
                let sc = 1.0 - &tg * &tg;
                (&tg * cap, Some(sc))
            } else if let Some(lim) = cfg.swiglu_clamp {
                let in_b = gf0.abs().lt_scalar(lim);
                (gf0.clamp(-lim, lim), Some(in_b.where_scalars(1.0, 0.0)))
            } else {
                (gf0, None)
            };
            let (u, du_scale) = if let Some(cap) = cfg.up_softcap {
                let tu = (&uf0 / cap).tanh();
                let sc = 1.0 - &tu * &tu;
                (&tu * cap, Some(sc))
            } else if let Some(lim) = cfg.swiglu_clamp {
                let in_b = uf0.abs().lt_scalar(lim);
                (uf0.clamp(-lim, lim), Some(in_b.where_scalars(1.0, 0.0)))
            } else {
                (uf0, None)
            };
            let sig = g.sigmoid();
            let silu_g = &g * &sig;
            let dsilu = &sig * (1.0 + &g * (1.0 - &sig));
            let mut dg = &df * &u * dsilu;
            if let Some(sc) = dg_scale {
                dg = dg * sc;
            }
            let mut du = &df * &silu_g;
            if let Some(sc) = du_scale {
                du = du * sc;
            }
            Tensor::concat(&[&dg.cast(orig_dt), &du.cast(orig_dt)], 2)
        },
    )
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

/// Evaluates the local shard of SwiGLU MoE experts for tokens `x` (`[..., H]`) without reducing
/// across the expert-parallel axis.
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

/// Evaluates SwiGLU MoE experts and sums partial outputs across the expert-parallel axis when
/// `ep_size > 1`.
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

/// Routes tokens across expert-parallel devices via `all_to_all`, evaluates SwiGLU experts
/// (`w_gate`, `w_up`, `w_down`), and combines weighted expert outputs back to token positions.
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

/// Expert-parallel `all_to_all` SwiGLU dispatch using fused transposed weights
/// `w_gate_up_tn` (`[E_local, 2*I, H]`) and `w_down_tn` (`[E_local, H, I]`).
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
                let run_mlp = |rx: &Tensor, wgu: &Tensor, wd: &Tensor| {
                    let gu = moe_dot("ech,eih->eci", rx, wgu, cfg.native_fp8_dot);
                    let act_dt = if wd.dtype().is_fp8_or_fp4() && cfg.native_fp8_dot {
                        wd.dtype()
                    } else {
                        gu.dtype()
                    };
                    let act = fused_shaped_swiglu_gu(&gu, inter, cfg, act_dt);
                    moe_dot("eci,ehi->ech", &act, wd, cfg.native_fp8_dot)
                };
                if cfg.remat_mlp {
                    crate::transform::remat(
                        |(rx, wgu, wd): (Tensor, Tensor, Tensor)| run_mlp(&rx, &wgu, &wd),
                        &(recv_x.clone(), w_gate_up_tn.clone(), w_down_tn.clone()),
                    )
                } else {
                    run_mlp(recv_x, w_gate_up_tn, w_down_tn)
                }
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
    let use_fp8_a2a = ep_size > 1
        && quantize_x
        && x_dt == Dtype::BF16
        && std::env::var("JACOBI_FP8_A2A").ok().as_deref() != Some("0");
    let ax = ep_axis.unwrap_or("ep");
    let ax_disp_fwd = ax.to_string();
    let ax_disp_bwd = ax_disp_fwd.clone();
    let packed_tok_fwd = packed_tok.clone();
    let packed_tok_comb_bwd = packed_tok;
    let orig_dest_bwd = orig_dest_idx.clone();
    let recv_x = custom_vjp(
        x,
        move |x_in| {
            let x_q = if quantize_x {
                let lim = w_dtype.max_finite();
                x_in.clamp(-lim, lim).cast(w_dtype)
            } else {
                x_in
            };
            let send_x = x_q
                .pad(&[(0, 1), (0, 0)], 0.0)
                .take(&packed_tok_fwd)
                .reshape(&[ep_size.max(1), e_local, cap_send, h]);
            let recv = if ep_size <= 1 {
                send_x.squeeze(0)
            } else {
                all_to_all_axis(&send_x, &ax_disp_fwd, 0, 0)
                    .permute(&[1, 0, 2, 3])
                    .reshape(&[e_local, ep_size * cap_send, h])
            };
            (recv, ())
        },
        move |(), g_recv| {
            if ep_size <= 1 {
                let g_cast = if g_recv.dtype() != x_dt {
                    g_recv.cast(x_dt)
                } else {
                    g_recv
                };
                return g_cast
                    .reshape(&[total_slots, h])
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&orig_dest_bwd)
                    .reshape(&[s_local, k, h])
                    .sum_axis(1);
            }
            if use_fp8_a2a {
                let q_dt = Dtype::F8E5M2;
                let q_max = q_dt.max_finite();
                let local_amax = g_recv.abs().max().to_f32();
                let global_amax = pmax_axis(&local_amax, &ax_disp_bwd).max_scalar(1e-12);
                let scale = &Tensor::scalar(q_max) / &global_amax;
                let inv_scale = (&global_amax / q_max).cast(x_dt);
                let g_q_send = (g_recv
                    .reshape(&[e_local, ep_size, cap_send, h])
                    .permute(&[1, 0, 2, 3])
                    .to_f32()
                    * &scale)
                    .clamp(-q_max, q_max)
                    .cast(q_dt);
                let g_back_q =
                    all_to_all_axis(&g_q_send, &ax_disp_bwd, 0, 0).reshape(&[total_slots, h]);
                let g_tok = g_back_q
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&orig_dest_bwd)
                    .reshape(&[s_local, k, h])
                    .cast(x_dt)
                    .sum_axis(1);
                g_tok * inv_scale
            } else {
                let g_cast = if g_recv.dtype() != x_dt {
                    g_recv.cast(x_dt)
                } else {
                    g_recv
                };
                let g_send = g_cast
                    .reshape(&[e_local, ep_size, cap_send, h])
                    .permute(&[1, 0, 2, 3]);
                let g_back =
                    all_to_all_axis(&g_send, &ax_disp_bwd, 0, 0).reshape(&[total_slots, h]);
                g_back
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&orig_dest_bwd)
                    .reshape(&[s_local, k, h])
                    .sum_axis(1)
            }
        },
    );

    let y_recv = expert_mlp(&recv_x);

    let y_dt = y_recv.dtype();
    let tw_dt = top_weights.dtype();
    let use_fp8_combine = ep_size > 1
        && quantize_x
        && y_dt == Dtype::BF16
        && std::env::var("JACOBI_FP8_A2A").ok().as_deref() != Some("0");
    let ax_comb_fwd = ax.to_string();
    let ax_comb_bwd = ax_comb_fwd.clone();
    let orig_dest_fwd = orig_dest_idx;
    let packed_assign_bwd = packed_assign;
    if use_fp8_combine {
        custom_vjp(
            &(y_recv, top_weights.clone()),
            move |(yr, tw)| {
                let q_dt = Dtype::F8E4M3FN;
                let q_max = q_dt.max_finite();
                let y_send_q = yr
                    .reshape(&[e_local, ep_size, cap_send, h])
                    .permute(&[1, 0, 2, 3])
                    .clamp(-q_max, q_max)
                    .cast(q_dt);
                let y_back_q =
                    all_to_all_axis(&y_send_q, &ax_comb_fwd, 0, 0).reshape(&[total_slots, h]);
                let y_tok_q = y_back_q
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&orig_dest_fwd)
                    .reshape(&[s_local, k, h]);
                let out = (&y_tok_q.cast(y_dt) * &tw.cast(y_dt).unsqueeze(2)).sum_axis(1);
                (out, (y_tok_q, tw))
            },
            move |(y_tok_q, tw), g_out| {
                let g_cast = if g_out.dtype() != y_dt {
                    g_out.cast(y_dt)
                } else {
                    g_out
                };
                let g_exp = g_cast.unsqueeze(1);
                let d_tw = (g_exp.to_f32() * y_tok_q.to_f32()).sum_axis(2).cast(tw_dt);
                let q_dt = Dtype::F8E5M2;
                let q_max = q_dt.max_finite();
                let local_amax = g_cast.abs().max().to_f32() * tw.abs().max().to_f32();
                let global_amax = pmax_axis(&local_amax, &ax_comb_bwd).max_scalar(1e-12);
                let scale = &Tensor::scalar(q_max) / &global_amax;
                let inv_scale = (&global_amax / q_max).cast(y_dt);
                let g_gathered = g_cast
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&packed_tok_comb_bwd)
                    .to_f32();
                let tw_gathered = tw
                    .reshape(&[n_assign])
                    .pad(&[(0, 1)], 0.0)
                    .take(&packed_assign_bwd)
                    .to_f32()
                    .unsqueeze(1);
                let g_packed_q = (g_gathered * tw_gathered * &scale)
                    .clamp(-q_max, q_max)
                    .cast(q_dt)
                    .reshape(&[ep_size, e_local, cap_send, h]);
                let dy_q = all_to_all_axis(&g_packed_q, &ax_comb_bwd, 0, 0);
                let dy = dy_q
                    .permute(&[1, 0, 2, 3])
                    .reshape(&[e_local, ep_size * cap_send, h])
                    .cast(y_dt);
                (dy * inv_scale, d_tw)
            },
        )
    } else {
        let y_tok_k = custom_vjp(
            &y_recv,
            move |yr| {
                if ep_size <= 1 {
                    let y_pad = yr.reshape(&[total_slots, h]).pad(&[(0, 1), (0, 0)], 0.0);
                    return (y_pad.take(&orig_dest_fwd).reshape(&[s_local, k, h]), ());
                }
                let y_send = yr
                    .reshape(&[e_local, ep_size, cap_send, h])
                    .permute(&[1, 0, 2, 3]);
                let y_back =
                    all_to_all_axis(&y_send, &ax_comb_fwd, 0, 0).reshape(&[total_slots, h]);
                let y_tok = y_back
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&orig_dest_fwd)
                    .reshape(&[s_local, k, h]);
                (y_tok, ())
            },
            move |(), g_tok| {
                let g_cast = if g_tok.dtype() != y_dt {
                    g_tok.cast(y_dt)
                } else {
                    g_tok
                };
                if ep_size <= 1 {
                    return g_cast
                        .reshape(&[n_assign, h])
                        .pad(&[(0, 1), (0, 0)], 0.0)
                        .take(&packed_assign_bwd)
                        .reshape(&[e_local, cap_send, h]);
                }
                let g_packed = g_cast
                    .reshape(&[n_assign, h])
                    .pad(&[(0, 1), (0, 0)], 0.0)
                    .take(&packed_assign_bwd)
                    .reshape(&[ep_size, e_local, cap_send, h]);
                all_to_all_axis(&g_packed, &ax_comb_bwd, 0, 0)
                    .permute(&[1, 0, 2, 3])
                    .reshape(&[e_local, ep_size * cap_send, h])
            },
        );
        (&y_tok_k * &top_weights.cast(y_dt).unsqueeze(2)).sum_axis(1)
    }
}
