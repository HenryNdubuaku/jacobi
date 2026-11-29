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
        Self {
            capacity_factor: 1.25,
            gate_softcap: None,
            up_softcap: None,
            swiglu_clamp: None,
            native_fp8_dot: true,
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

fn apply_softcap(x: &Tensor, cap: f64) -> Tensor {
    let xf = x.to_f32();
    ((&xf / cap).tanh() * cap).cast(x.dtype())
}

fn moe_dot(spec: &str, a: &Tensor, w: &Tensor, native_fp8_dot: bool) -> Tensor {
    if w.dtype().is_fp8_or_fp4() {
        if native_fp8_dot {
            let lim = w.dtype().max_finite();
            let aq = a.to_f32().clamp(-lim, lim).cast(w.dtype());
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
        apply_softcap(&gate, cap)
    } else if let Some(lim) = cfg.swiglu_clamp {
        gate.clamp(-lim, lim)
    } else {
        gate
    };
    let u = if let Some(cap) = cfg.up_softcap {
        apply_softcap(&up, cap)
    } else if let Some(lim) = cfg.swiglu_clamp {
        up.clamp(-lim, lim)
    } else {
        up
    };
    (g, u)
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
    let x_shape = x.shape();
    let (s_tok, h) = (x_shape[0], x_shape[1]);
    let k = top_idx.shape()[1];
    let e_local = w_gate.shape()[0];
    let inter = w_gate.shape()[2];

    // Fast path 1: single-GPU decode (gather only the K active experts per token).
    if ep_size <= 1 && s_tok <= 4 {
        let flat_idx = top_idx.reshape(&[s_tok * k]);
        let wg_sel = w_gate.take(&flat_idx).reshape(&[s_tok, k, h, inter]);
        let wu_sel = w_up.take(&flat_idx).reshape(&[s_tok, k, h, inter]);
        let wd_sel = w_down.take(&flat_idx).reshape(&[s_tok, k, inter, h]);
        let gate = moe_dot("sh,skhi->ski", x, &wg_sel, cfg.native_fp8_dot);
        let up = moe_dot("sh,skhi->ski", x, &wu_sel, cfg.native_fp8_dot);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = &(gate.silu() * up) * &top_weights.cast(gate.dtype()).unsqueeze(2);
        return moe_dot("ski,skih->sh", &act, &wd_sel, cfg.native_fp8_dot);
    }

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
        // Fast path 2: capacity-bounded sparse dispatch (`[E_local, C, H]`) -> 10x–34x less FLOPs & HBM!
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
    let x_shape = x.shape();
    let (s_local, h) = (x_shape[0], x_shape[1]);
    let k = top_idx.shape()[1];
    let e_local = w_gate.shape()[0];
    let inter = w_gate.shape()[2];

    // Single-GPU tiny decode fast path: gather only the K active experts per token.
    if ep_size <= 1 && s_local <= 4 {
        let flat_idx = top_idx.reshape(&[s_local * k]);
        let wg_sel = w_gate.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let wu_sel = w_up.take(&flat_idx).reshape(&[s_local, k, h, inter]);
        let wd_sel = w_down.take(&flat_idx).reshape(&[s_local, k, inter, h]);
        let gate = moe_dot("sh,skhi->ski", x, &wg_sel, cfg.native_fp8_dot);
        let up = moe_dot("sh,skhi->ski", x, &wu_sel, cfg.native_fp8_dot);
        let (gate, up) = shape_gate_up(gate, up, cfg);
        let act = &(gate.silu() * up) * &top_weights.cast(gate.dtype()).unsqueeze(2);
        return moe_dot("ski,skih->sh", &act, &wd_sel, cfg.native_fp8_dot);
    }

    let n_assign = s_local * k;
    let raw_cap = ((n_assign as f64) / (n_experts_total.max(1) as f64) * cfg.capacity_factor)
        .ceil() as usize;
    let cap_send = raw_cap.max(8).div_ceil(8) * 8;
    let total_slots = n_experts_total * cap_send;

    // 1. O(S_local * K) argsort + prefix-sum slot packing into [E, cap_send] (zero [E, S] tensors!).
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
    let valid_dest = e_sorted.to_f32() * (cap_send as f64)
        + slot_in_e.clamp(0.0, (cap_send - 1) as f64);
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
}
