use crate::error::Result;
use crate::ir::graph::{Dtype, Graph, OpKind, Precision, Val};

impl Graph {
    pub(super) fn is_zero_val(&self, id: usize) -> bool {
        match &self.nodes[id].kind {
            OpKind::Constant(v) => *v == 0.0,
            OpKind::Broadcast(_) => {
                let ins = &self.nodes[id].inputs;
                ins.len() == 1 && matches!(self.nodes[ins[0]].kind, OpKind::Constant(v) if v == 0.0)
            }
            _ => false,
        }
    }

    pub(super) fn extract_zero_scatters(&self, id: usize) -> Option<Vec<(usize, usize)>> {
        match &self.nodes[id].kind {
            OpKind::Scatter => {
                let ins = &self.nodes[id].inputs;
                if ins.len() == 3 && self.is_zero_val(ins[0]) {
                    let idx_shape = &self.nodes[ins[1]].shape;
                    let upd_shape = &self.nodes[ins[2]].shape;
                    if idx_shape.len() == 1 && !upd_shape.is_empty() && upd_shape[0] == idx_shape[0]
                    {
                        return Some(vec![(ins[1], ins[2])]);
                    }
                }
                None
            }
            OpKind::Ewise(name) if name == "add" => {
                let ins = &self.nodes[id].inputs;
                if ins.len() == 2 {
                    let mut left = self.extract_zero_scatters(ins[0])?;
                    let right = self.extract_zero_scatters(ins[1])?;
                    left.extend(right);
                    return Some(left);
                }
                None
            }
            _ => None,
        }
    }

    pub(super) fn use_dynamic_fp8_bwd(g: &Val, other: &Val) -> bool {
        if g.dtype != Dtype::BF16 || other.dtype != Dtype::F8E4M3FN {
            return false;
        }
        if let Ok(v) = std::env::var("JACOBI_FP8_BWD") {
            return v != "0";
        }
        matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        )
    }

    /// `max |v|` over all of `v` (a scalar of `v`'s dtype). When `v` is an elementwise function
    /// of a concatenation, such as the cotangent of a matmul whose output was split into parts
    /// (through casts and scalings), this is the largest of the parts' own maxima: the same
    /// value, but each reduction reads one part alone, contiguously, where the computation that
    /// writes it can fuse it.
    pub(super) fn abs_max(&mut self, v: &Val) -> Result<Val> {
        if let Some(parts) = self.split_over_concat(v, 6)? {
            let mut best: Option<Val> = None;
            for part in &parts {
                let m = self.abs_max(part)?;
                best = Some(match best {
                    None => m,
                    Some(b) => self.ewise("maximum", b, m)?,
                });
            }
            if let Some(best) = best {
                return Ok(best);
            }
        }
        let v_abs = self.unary("abs", v);
        let axes: Vec<usize> = (0..v.shape.len()).collect();
        Ok(self.reduce("maximum", 0.0, &v_abs, &axes))
    }

    /// `v` computed part by part, when `v` is a `Concat` or reaches one through at most `depth`
    /// elementwise ops (casts, unary ops, binary ops whose other operand is a scalar): each part
    /// passed through the same ops, so the parts hold exactly `v`'s elements. `None` otherwise.
    fn split_over_concat(&mut self, v: &Val, depth: usize) -> Result<Option<Vec<Val>>> {
        let node = self.nodes[v.id].clone();
        let val_of = |g: &Self, id: usize| Val {
            id,
            shape: g.nodes[id].shape.clone(),
            dtype: g.nodes[id].dtype,
        };
        if let OpKind::Concat(_) = node.kind {
            if node.inputs.len() < 2 {
                return Ok(None);
            }
            return Ok(Some(node.inputs.iter().map(|&p| val_of(self, p)).collect()));
        }
        if depth == 0 {
            return Ok(None);
        }
        // The scalar behind an operand that is one broadcast everywhere.
        let scalar_of = |g: &Self, id: usize| -> Option<Val> {
            let n = &g.nodes[id];
            match n.kind {
                OpKind::Constant(_) if n.shape.is_empty() => Some(val_of(g, id)),
                OpKind::Broadcast(_) if g.nodes[n.inputs[0]].shape.is_empty() => {
                    Some(val_of(g, n.inputs[0]))
                }
                _ => None,
            }
        };
        match &node.kind {
            OpKind::Convert => {
                let inner = val_of(self, node.inputs[0]);
                let Some(parts) = self.split_over_concat(&inner, depth - 1)? else {
                    return Ok(None);
                };
                Ok(Some(
                    parts.iter().map(|p| self.convert(p, v.dtype)).collect(),
                ))
            }
            OpKind::Unary(name) => {
                let inner = val_of(self, node.inputs[0]);
                let Some(parts) = self.split_over_concat(&inner, depth - 1)? else {
                    return Ok(None);
                };
                Ok(Some(parts.iter().map(|p| self.unary(name, p)).collect()))
            }
            OpKind::Ewise(name) if node.inputs.len() == 2 => {
                let (a, b) = (node.inputs[0], node.inputs[1]);
                let (inner, scalar, scalar_first) = if let Some(s) = scalar_of(self, b) {
                    (val_of(self, a), s, false)
                } else if let Some(s) = scalar_of(self, a) {
                    (val_of(self, b), s, true)
                } else {
                    return Ok(None);
                };
                let Some(parts) = self.split_over_concat(&inner, depth - 1)? else {
                    return Ok(None);
                };
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    out.push(if scalar_first {
                        self.ewise(name, scalar.clone(), p)?
                    } else {
                        self.ewise(name, p, scalar.clone())?
                    });
                }
                Ok(Some(out))
            }
            _ => Ok(None),
        }
    }

    pub(super) fn quantize_fp8_dynamic(&mut self, g: &Val) -> Result<(Val, Val)> {
        let amax_raw = self.abs_max(g)?;
        let amax = if amax_raw.dtype == Dtype::F32 {
            amax_raw
        } else {
            self.convert(&amax_raw, Dtype::F32)
        };
        let eps = self.constant(1e-12, Dtype::F32);
        let safe_amax = self.ewise("maximum", amax, eps)?;
        let q_dtype = Dtype::F8E5M2;
        let fp8_max = self.constant(q_dtype.max_finite(), Dtype::F32);
        let inv_scale_f32 = self.ewise("divide", safe_amax.clone(), fp8_max.clone())?;
        let scale_f32 = self.ewise("divide", fp8_max.clone(), safe_amax)?;
        let g_f32 = if g.dtype == Dtype::F32 {
            g.clone()
        } else {
            self.convert(g, Dtype::F32)
        };
        let scale_b = self.broadcast(&scale_f32, &g.shape);
        let g_scaled = self.ewise("multiply", g_f32, scale_b)?;
        let lo_c = self.constant(-q_dtype.max_finite(), Dtype::F32);
        let lo = self.broadcast(&lo_c, &g.shape);
        let hi = self.broadcast(&fp8_max, &g.shape);
        let above_lo = self.ewise("maximum", g_scaled, lo)?;
        let clamped = self.ewise("minimum", above_lo, hi)?;
        let g_fp8 = self.convert(&clamped, q_dtype);
        let inv_scale_bf16 = self.convert(&inv_scale_f32, Dtype::BF16);
        Ok((g_fp8, inv_scale_bf16))
    }

    pub(super) fn permute_axes(&mut self, v: &Val, perm: &[usize]) -> Val {
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            return v.clone();
        }
        let shape: Vec<usize> = perm.iter().map(|&p| v.shape[p]).collect();
        self.emit(OpKind::Transpose(perm.to_vec()), vec![v.id], shape, v.dtype)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dot_vjp_lhs(
        &mut self,
        g: &Val,
        a: &Val,
        b: &Val,
        lb: &[usize],
        rb: &[usize],
        lc: &[usize],
        rc: &[usize],
        precision: Precision,
        fp8_g: Option<&(Val, Val)>,
    ) -> Result<Val> {
        let nb = lb.len();
        let a_free: Vec<usize> = (0..a.shape.len())
            .filter(|d| !lb.contains(d) && !lc.contains(d))
            .collect();
        let b_free: Vec<usize> = (0..b.shape.len())
            .filter(|d| !rb.contains(d) && !rc.contains(d))
            .collect();

        let g_batch: Vec<usize> = (0..nb).collect();
        let g_contract: Vec<usize> =
            (nb + a_free.len()..nb + a_free.len() + b_free.len()).collect();
        let mut rescale: Option<Val> = None;
        let (gl, br, out_dtype, use_tn) = if Self::use_dynamic_fp8_bwd(g, b) {
            let (g_fp8, inv_scale) = match fp8_g {
                Some((gf, s)) => (gf.clone(), s.clone()),
                None => self.quantize_fp8_dynamic(g)?,
            };
            rescale = Some(inv_scale);
            (g_fp8, b.clone(), Dtype::BF16, true)
        } else if b.dtype.is_fp8_or_fp4() {
            let b_hi = self.convert(b, g.dtype);
            (g.clone(), b_hi, g.dtype, false)
        } else if g.dtype != b.dtype {
            let g_lo = self.convert(g, b.dtype);
            let out_dt = if a.dtype.is_fp8_or_fp4() {
                g.dtype
            } else {
                a.dtype
            };
            (g_lo, b.clone(), out_dt, false)
        } else {
            let out_dt = if a.dtype.is_fp8_or_fp4() {
                g.dtype
            } else {
                a.dtype
            };
            (g.clone(), b.clone(), out_dt, false)
        };
        let (gl, br, lb_d, rb_d, lc_d, rc_d) = if use_tn {
            let mut b_perm: Vec<usize> = Vec::with_capacity(br.shape.len());
            b_perm.extend_from_slice(rb);
            b_perm.extend_from_slice(rc);
            b_perm.extend_from_slice(&b_free);
            let br_tn = self.permute_axes(&br, &b_perm);
            let rb_tn: Vec<usize> = (0..nb).collect();
            let rc_tn: Vec<usize> = (nb + rc.len()..nb + rc.len() + b_free.len()).collect();
            (gl, br_tn, g_batch, rb_tn, g_contract, rc_tn)
        } else {
            (gl, br, g_batch, rb.to_vec(), g_contract, b_free)
        };
        let mut raw = self
            .dot_with_dtype_and_precision(&gl, &br, lb_d, rb_d, lc_d, rc_d, out_dtype, precision);
        if let Some(inv_scale) = rescale {
            let s_b = self.broadcast(&inv_scale, &raw.shape);
            raw = self.ewise("multiply", raw, s_b)?;
        }

        let mut raw_to_a: Vec<usize> = Vec::with_capacity(a.shape.len());
        raw_to_a.extend_from_slice(lb);
        raw_to_a.extend_from_slice(&a_free);
        raw_to_a.extend_from_slice(lc);
        Ok(self.permute_to_order(&raw, &raw_to_a))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dot_vjp_rhs(
        &mut self,
        g: &Val,
        a: &Val,
        b: &Val,
        lb: &[usize],
        rb: &[usize],
        lc: &[usize],
        rc: &[usize],
        precision: Precision,
        fp8_g: Option<&(Val, Val)>,
    ) -> Result<Val> {
        let nb = lb.len();
        let a_free: Vec<usize> = (0..a.shape.len())
            .filter(|d| !lb.contains(d) && !lc.contains(d))
            .collect();
        let b_free: Vec<usize> = (0..b.shape.len())
            .filter(|d| !rb.contains(d) && !rc.contains(d))
            .collect();
        let g_batch: Vec<usize> = (0..nb).collect();
        let g_contract: Vec<usize> = (nb..nb + a_free.len()).collect();
        let mut rescale: Option<Val> = None;
        let (al, gr, out_dtype, use_tn) = if Self::use_dynamic_fp8_bwd(g, a) {
            let (g_fp8, inv_scale) = match fp8_g {
                Some((gf, s)) => (gf.clone(), s.clone()),
                None => self.quantize_fp8_dynamic(g)?,
            };
            rescale = Some(inv_scale);
            (a.clone(), g_fp8, Dtype::BF16, true)
        } else if a.dtype.is_fp8_or_fp4() {
            let a_hi = self.convert(a, g.dtype);
            (a_hi, g.clone(), g.dtype, false)
        } else if g.dtype != a.dtype {
            let g_lo = self.convert(g, a.dtype);
            let out_dt = if b.dtype.is_fp8_or_fp4() {
                g.dtype
            } else {
                b.dtype
            };
            (a.clone(), g_lo, out_dt, false)
        } else {
            let out_dt = if b.dtype.is_fp8_or_fp4() {
                g.dtype
            } else {
                b.dtype
            };
            (a.clone(), g.clone(), out_dt, false)
        };
        let (al, gr, lb_d, rb_d, lc_d, rc_d) = if use_tn {
            let mut a_perm: Vec<usize> = Vec::with_capacity(al.shape.len());
            a_perm.extend_from_slice(lb);
            a_perm.extend_from_slice(lc);
            a_perm.extend_from_slice(&a_free);
            let al_tn = self.permute_axes(&al, &a_perm);
            let lb_tn: Vec<usize> = (0..nb).collect();
            let lc_tn: Vec<usize> = (nb + lc.len()..nb + lc.len() + a_free.len()).collect();

            let mut g_perm: Vec<usize> = Vec::with_capacity(gr.shape.len());
            g_perm.extend_from_slice(&g_batch);
            g_perm.extend(nb + a_free.len()..gr.shape.len());
            g_perm.extend_from_slice(&g_contract);
            let gr_tn = self.permute_axes(&gr, &g_perm);
            let rb_tn: Vec<usize> = (0..nb).collect();
            let rc_tn: Vec<usize> = (gr.shape.len() - a_free.len()..gr.shape.len()).collect();
            (al_tn, gr_tn, lb_tn, rb_tn, lc_tn, rc_tn)
        } else {
            (al, gr, lb.to_vec(), g_batch, a_free, g_contract)
        };
        let mut raw = self
            .dot_with_dtype_and_precision(&al, &gr, lb_d, rb_d, lc_d, rc_d, out_dtype, precision);
        if let Some(inv_scale) = rescale {
            let s_b = self.broadcast(&inv_scale, &raw.shape);
            raw = self.ewise("multiply", raw, s_b)?;
        }

        let mut raw_to_b: Vec<usize> = Vec::with_capacity(b.shape.len());
        raw_to_b.extend_from_slice(rb);
        raw_to_b.extend_from_slice(rc);
        raw_to_b.extend_from_slice(&b_free);
        Ok(self.permute_to_order(&raw, &raw_to_b))
    }

    pub(super) fn permute_to_order(&mut self, v: &Val, current_axis_targets: &[usize]) -> Val {
        let rank = current_axis_targets.len();
        let mut perm = vec![0; rank];
        for (src_pos, &dst_axis) in current_axis_targets.iter().enumerate() {
            perm[dst_axis] = src_pos;
        }
        let identity = (0..rank).all(|i| perm[i] == i);
        if identity {
            return v.clone();
        }
        let shape: Vec<usize> = perm.iter().map(|&p| v.shape[p]).collect();
        self.emit(OpKind::Transpose(perm), vec![v.id], shape, v.dtype)
    }

    pub(super) fn transpose_last2(&mut self, v: &Val) -> Val {
        let rank = v.shape.len();
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(rank - 2, rank - 1);
        let mut shape = v.shape.clone();
        shape.swap(rank - 2, rank - 1);
        self.emit(OpKind::Transpose(perm), vec![v.id], shape, v.dtype)
    }
}
