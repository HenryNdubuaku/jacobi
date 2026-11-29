//! Native sparse Mixture-of-Experts (MoE) capacity-bounded dispatch for single-GPU and
//! Expert-Parallel training & inference.
//!
//! Absorbs token-to-expert routing, capacity-factor bounding, coalesced gather (`take`),
//! batched FP8/BF16 Tensor Core SwiGLU GEMMs, scatter-add combine (`segment_sum`), and
//! Expert-Parallel `psum_axis` into one differentiable StableHLO primitive.

use crate::ir::graph::Dtype;
use crate::tensor::{Tensor, einsum, einsum_in};
use crate::transform::{all_to_all_axis, axis_index, psum_axis};

/// Configuration for [`moe_swiglu_dispatch`].
#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchConfig {
    /// Capacity factor multiplying the expected tokens per expert (`S * K / E`).
    /// Default `1.25` (standard Switch/GShard/DeepEP setting) cuts MoE FLOPs and activation HBM
    /// by `~E / (K * capacity_factor)` (12x–34x for 128–256 experts) while preserving exact
    /// routing for all balanced batches.
    pub capacity_factor: f64,
    /// Optional tanh softcap applied to the SwiGLU gate projection (e.g. `Some(7.0)` for Inkling-2).
    pub gate_softcap: Option<f64>,
    /// Optional tanh softcap applied to the SwiGLU up projection (e.g. `Some(7.0)` for Inkling-2).
    pub up_softcap: Option<f64>,
    /// Optional symmetric clamp applied to both gate and up projections (e.g. `Some(10.0)` for DeepSeek-V4).
    pub swiglu_clamp: Option<f64>,
    /// Use native FP8 Tensor Core `einsum_in` (`F8E4M3FN x F8E4M3FN -> BF16`) when expert weights
    /// are `Dtype::F8E4M3FN` (CUDA Hopper/Blackwell & TPU). When `false`, upcasts weights to `BF16`.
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
            let lim = w.dtype().max_finite();
            let aq = a.clamp(-lim, lim).cast(w.dtype());
            einsum_in(spec, &[&aq, w], Dtype::BF16)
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

/// Normalize `[..., H]` hidden states and `[..., K]` router indices/weights to flat `[S, H]` / `[S, K]`.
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

/// Sparse capacity-bounded SwiGLU Mixture-of-Experts local shard computation (`[S, H] -> [S, H]`),
/// returning the un-reduced local expert contribution so callers can fuse additional sharded
/// branches (such as a TP-sharded shared expert) before calling `psum_axis`.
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

    // Fast path 1: single-GPU decode (gather only the K active experts per token).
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
        // Build sparse local routing matrix `[S, E_local]` from top-K indices and weights.
        let oh = top_idx.one_hot(n_experts_total); // [S, K, E]
        let routing_all = (&oh * &top_weights.to_f32().unsqueeze(2)).sum_axis(1); // [S, E]
        let local_routing = if ep_size <= 1 {
            routing_all
        } else {
            let ax = ep_axis.unwrap_or("ep");
            let start_e = axis_index(ax).to_f32() * (e_local as f64);
            routing_all
                .transpose()
                .dynamic_slice(&start_e, e_local)
                .transpose()
        }; // [S, E_local]

        // Compute Tensor-Core-aligned per-expert token capacity C = ceil(cf * S * K / E).
        let raw_cap = ((s_tok * k) as f64 / n_experts_total.max(1) as f64 * cfg.capacity_factor)
            .ceil() as usize;
        let cap = raw_cap.max(8).div_ceil(8) * 8;

        if cap < s_tok {
            // Fast path 2: capacity-bounded sparse dispatch (`[E_local, C, H]`) -> 10x-34x less FLOPs & HBM.
            let local_routing_t = local_routing.transpose(); // [E_local, S]
            let (slot_w, slot_tok_idx) = local_routing_t.top_k(cap); // [E_local, C], [E_local, C]
            let flat_tok_idx = slot_tok_idx.reshape(&[e_local * cap]);
            let x_exp = x.take(&flat_tok_idx).reshape(&[e_local, cap, h]);

            let gate = moe_dot("ech,ehi->eci", &x_exp, w_gate, cfg.native_fp8_dot);
            let up = moe_dot("ech,ehi->eci", &x_exp, w_up, cfg.native_fp8_dot);
            let (gate, up) = shape_gate_up(gate, up, cfg);
            // Zero out any unused capacity slots (where slot_w == 0) before down-proj & scatter.
            let act = &(gate.silu() * up) * &slot_w.cast(gate.dtype()).unsqueeze(2);
            let y_exp = moe_dot("eci,eih->ech", &act, w_down, cfg.native_fp8_dot);
            y_exp
                .reshape(&[e_local * cap, h])
                .segment_sum(&flat_tok_idx, s_tok)
        } else {
            // Fast path 3: tiny batch fallback (C >= S) -> single fused dense einsum.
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

/// Sparse capacity-bounded SwiGLU Mixture-of-Experts dispatch (`[S, H] -> [S, H]`).
///
/// Calls [`moe_swiglu_dispatch_local`] and reduces across `ep_axis` when `ep_size > 1`.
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

/// Token-sharded All-to-All sparse SwiGLU Mixture-of-Experts dispatch (`[S_local, H] -> [S_local, H]`).
///
/// Designed for high-MFU Data/Sequence-Parallel Attention + Expert-Parallel MoE training (the
/// Megatron-Core / DeepEP pattern): each EP rank processes its own independent `S_local` tokens
/// through Attention, Norms, and Router, then exchanges only the `K` active assignments per token
/// via two `all_to_all_axis` collectives (dispatch + combine).
///
/// Uses `O(S_local * K)` `argsort` + prefix-sum slot packing with zero dense `[E, S]` one-hot
/// tensors. Exact forward values and exact gradients for `x`, `top_weights`, `w_gate`, `w_up`,
/// and `w_down` whenever routed counts stay within `capacity_factor * S_local * K / E`.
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
    let x = &x;
    let top_idx = &top_idx;
    let top_weights = &top_weights;

    // Single-GPU tiny decode fast path: gather only the K active experts per token.
    let out_2d = if ep_size <= 1 && s_local <= 4 {
        let flat_idx = top_idx.reshape(&[s_local * k]);
        let wg_sel = w_gate.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let wu_sel = w_up.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let wd_sel = w_down.take(&flat_idx).reshape(&[s_local, k, inter, h]);
        let gate = moe_dot("sh,skhi->ski", x, &wg_sel, cfg.native_fp8_dot);
        let up = moe_dot("sh,skhi->ski", x, &wu_sel, cfg.native_fp8_dot);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = &(gate.silu() * up) * &top_weights.cast(gate.dtype()).unsqueeze(2);
        moe_dot("ski,skih->sh", &act, &wd_sel, cfg.native_fp8_dot)
    } else {
        let n_assign = s_local * k;
        let raw_cap = ((n_assign as f64) / (n_experts_total.max(1) as f64) * cfg.capacity_factor)
            .ceil() as usize;
        let cap_send = raw_cap.max(8).div_ceil(8) * 8;
        let total_slots = n_experts_total * cap_send;

        // 1. O(S_local * K) argsort + prefix-sum slot packing into [E, cap_send] (zero [E, S] tensors).
        let flat_e = top_idx.reshape(&[n_assign]).to_i32();
        let flat_w = top_weights.to_f32().reshape(&[n_assign]);
        let flat_tok = Tensor::arange(0.0, s_local as f64, 1.0)
            .to_i32()
            .unsqueeze(1)
            .broadcast_to(&[s_local, k])
            .reshape(&[n_assign]);

        let perm = flat_e.argsort();
        let e_sorted = flat_e.take(&perm);
        let tok_sorted = flat_tok.take(&perm);
        let w_sorted = flat_w.take(&perm);

        let counts = Tensor::ones(&[n_assign]).segment_sum(&e_sorted, n_experts_total);
        let starts = counts.cumsum() - &counts;
        let pos_in_sorted = Tensor::arange(0.0, n_assign as f64, 1.0);
        let slot_in_e = &pos_in_sorted - &starts.take(&e_sorted);
        let keep = slot_in_e.lt_scalar(cap_send as f64);

        // Send overflow assignments to trailing sentinel slot `total_slots` so valid slots never collide.
        let valid_dest =
            e_sorted.to_f32() * (cap_send as f64) + slot_in_e.clamp(0.0, (cap_send - 1) as f64);
        let sentinel = Tensor::full(&[n_assign], total_slots as f64, Dtype::F32);
        let dest_idx = Tensor::where_select(&keep, &valid_dest, &sentinel).to_i32();

        let packed_tok = Tensor::full(&[total_slots + 1], 0.0, Dtype::I32)
            .scatter_set(0, &dest_idx, &tok_sorted)
            .slice_axis(0, 0, total_slots);
        let packed_w = Tensor::zeros(&[total_slots + 1])
            .scatter_add(0, &dest_idx, &(&w_sorted * &keep.to_f32()))
            .slice_axis(0, 0, total_slots);

        // 2. Coalesced gather + All-to-All dispatch directly into [E_local, ep_size * cap_send, H].
        let ax = ep_axis.unwrap_or("ep");
        let send_x = x
            .take(&packed_tok)
            .reshape(&[ep_size.max(1), e_local, cap_send, h]);
        let recv_x = if ep_size <= 1 {
            send_x.squeeze(0)
        } else {
            all_to_all_axis(&send_x, ax, 0, 2).squeeze(0)
        };

        // 3. Local FP8/BF16 Tensor Core SwiGLU expert GEMMs.
        let gate = moe_dot("ech,ehi->eci", &recv_x, w_gate, cfg.native_fp8_dot);
        let up = moe_dot("ech,ehi->eci", &recv_x, w_up, cfg.native_fp8_dot);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = gate.silu() * up;
        let y_recv = moe_dot("eci,eih->ech", &act, w_down, cfg.native_fp8_dot);

        // 4. All-to-All combine back to token owners -> router weighting -> scatter-add to [S_local, H].
        let y_back = if ep_size <= 1 {
            y_recv.reshape(&[total_slots, h])
        } else {
            all_to_all_axis(&y_recv.unsqueeze(0), ax, 2, 0).reshape(&[total_slots, h])
        };
        let y_weighted = &y_back * &packed_w.cast(y_back.dtype()).unsqueeze(1);
        y_weighted.segment_sum(&packed_tok, s_local)
    };
    if orig_shape.len() == 2 {
        out_2d
    } else {
        out_2d.reshape(&orig_shape)
    }
}
