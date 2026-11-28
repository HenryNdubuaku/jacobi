use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::graph::{Dtype, Graph, OpKind, Val};

impl Graph {
    pub fn backward(&mut self, y: &Val, targets: &[Val], seed: Val) -> Result<Vec<Val>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut cot: HashMap<usize, Val> = HashMap::new();
        cot.insert(y.id, seed);
        let stop = targets.iter().map(|t| t.id).min().unwrap();
        if y.id > stop {
            for id in (stop + 1..=y.id).rev() {
                let Some(g) = cot.get(&id).cloned() else {
                    continue;
                };
                for (input_id, contribution) in self.vjp(id, &g)? {
                    let merged = match cot.remove(&input_id) {
                        Some(prev) => self.ewise("add", prev, contribution)?,
                        None => contribution,
                    };
                    cot.insert(input_id, merged);
                }
            }
        }
        Ok(targets
            .iter()
            .map(|t| match cot.get(&t.id) {
                Some(v) => {
                    if v.dtype != t.dtype && t.dtype.is_float() && !t.dtype.is_fp8_or_fp4() {
                        self.convert(v, t.dtype)
                    } else {
                        v.clone()
                    }
                }
                None => self.zeros_like(t),
            })
            .collect())
    }

    fn vjp(&mut self, id: usize, g: &Val) -> Result<Vec<(usize, Val)>> {
        let node = self.nodes[id].clone();
        let out = self.val(id);
        let ins: Vec<Val> = node.inputs.iter().map(|&i| self.val(i)).collect();
        match &node.kind {
            OpKind::Input
            | OpKind::Iota
            | OpKind::IterArg
            | OpKind::StopGrad
            | OpKind::Constant(_)
            | OpKind::DenseConst(_)
            | OpKind::Compare(_) => Ok(vec![]),
            OpKind::While { .. } | OpKind::Proj(_) => Err(Error::msg(
                "differentiating across a compiled while/for_loop isn't supported; call grad inside the loop body (or for_loop inside grad)",
            )),
            OpKind::Sort { axis, num } => {
                if *num != 1 || *axis != 0 || ins[0].shape.len() != 1 {
                    return Err(Error::msg("differentiating through multi-axis or multi-array sort isn't supported yet"));
                }
                let n = ins[0].shape[0];
                let iota = self.emit(OpKind::Iota, vec![], vec![n], Dtype::F32);
                let s1 = self.emit(
                    OpKind::Sort { axis: 0, num: 2 },
                    vec![ins[0].id, iota.id],
                    vec![n],
                    ins[0].dtype,
                );
                let perm = self.emit(OpKind::Proj(1), vec![s1.id], vec![n], Dtype::F32);
                let s2 = self.emit(
                    OpKind::Sort { axis: 0, num: 2 },
                    vec![perm.id, iota.id],
                    vec![n],
                    Dtype::F32,
                );
                let inv = self.emit(OpKind::Proj(1), vec![s2.id], vec![n], Dtype::F32);
                let idx = self.convert(&inv, Dtype::I64);
                let dx = self.emit(OpKind::Gather(1), vec![g.id, idx.id], vec![n], g.dtype);
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::Gather(1) => {
                let zeros = self.zeros_like(&ins[0]);
                let dx = self.emit(
                    OpKind::Scatter,
                    vec![zeros.id, ins[1].id, g.id],
                    ins[0].shape.clone(),
                    ins[0].dtype,
                );
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::Gather(_) => Err(Error::msg("differentiating through windowed gather isn't supported yet")),
            OpKind::Scatter => Err(Error::msg("differentiating through scatter isn't supported yet")),
            OpKind::Reverse(dims) => {
                let da = self.emit(
                    OpKind::Reverse(dims.clone()),
                    vec![g.id],
                    ins[0].shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Pad { low, high, interior } => {
                if interior.iter().any(|&v| v != 0) || low.iter().any(|&v| v < 0) || high.iter().any(|&v| v < 0) {
                    return Err(Error::msg("differentiating through interior/negative pad isn't supported yet"));
                }
                let mut cur = g.clone();
                for d in 0..ins[0].shape.len() {
                    let lo = low[d] as usize;
                    let extent = ins[0].shape[d];
                    if lo > 0 || lo + extent < cur.shape[d] {
                        let mut next_shape = cur.shape.clone();
                        next_shape[d] = extent;
                        cur = self.emit(
                            OpKind::Slice(d, lo, lo + extent),
                            vec![cur.id],
                            next_shape,
                            cur.dtype,
                        );
                    }
                }
                Ok(vec![(ins[0].id, cur)])
            }
            OpKind::ReduceWindow { reducer, window, stride, pad } => {
                match reducer.as_str() {
                    "maximum" => {
                        let zero = self.constant(0.0, g.dtype);
                        let dx = self.emit(
                            OpKind::SelectAndScatter {
                                window: window.clone(),
                                stride: stride.clone(),
                                pad: pad.clone(),
                            },
                            vec![ins[0].id, g.id, zero.id],
                            ins[0].shape.clone(),
                            ins[0].dtype,
                        );
                        Ok(vec![(ins[0].id, dx)])
                    }
                    "add" => {
                        // Sum-pooling VJP on 4D NHWC [B, H, W, C] with window [1, kh, kw, 1]
                        if ins[0].shape.len() == 4 && window[0] == 1 && window[3] == 1 && stride[0] == 1 && stride[3] == 1 {
                            let (b, h, w, c) = (ins[0].shape[0], ins[0].shape[1], ins[0].shape[2], ins[0].shape[3]);
                            let (kh, kw) = (window[1], window[2]);
                            let (sh, sw) = (stride[1], stride[2]);
                            let (ph_lo, ph_hi) = pad[1];
                            let (pw_lo, pw_hi) = pad[2];
                            let oh = g.shape[1] as i64;
                            let ow = g.shape[2] as i64;
                            let adj_h = (h as i64 + ph_lo + ph_hi - kh as i64) - (oh - 1) * sh as i64;
                            let adj_w = (w as i64 + pw_lo + pw_hi - kw as i64) - (ow - 1) * sw as i64;
                            // Depthwise-like: reshape [B, oh, ow, C] -> [B*C, oh, ow, 1] and conv with ones [kh, kw, 1, 1]
                            let gt = self.emit(OpKind::Transpose(vec![0, 3, 1, 2]), vec![g.id], vec![b, c, g.shape[1], g.shape[2]], g.dtype);
                            let gflat = self.reshape(&gt, vec![b * c, g.shape[1], g.shape[2], 1]);
                            let one = self.constant(1.0, g.dtype);
                            let ones_k = self.broadcast(&one, &[kh, kw, 1, 1]);
                            let dflat = self.emit(
                                OpKind::Conv {
                                    stride: [1, 1],
                                    pad: [
                                        (kh as i64 - 1 - ph_lo, kh as i64 - 1 - ph_hi + adj_h),
                                        (kw as i64 - 1 - pw_lo, kw as i64 - 1 - pw_hi + adj_w),
                                    ],
                                    lhs_dilation: [sh, sw],
                                    rhs_dilation: [1, 1],
                                },
                                vec![gflat.id, ones_k.id],
                                vec![b * c, h, w, 1],
                                g.dtype,
                            );
                            let d4 = self.reshape(&dflat, vec![b, c, h, w]);
                            let dx = self.emit(OpKind::Transpose(vec![0, 2, 3, 1]), vec![d4.id], vec![b, h, w, c], g.dtype);
                            Ok(vec![(ins[0].id, dx)])
                        } else {
                            Err(Error::msg("differentiating through general reduce_window isn't supported yet"))
                        }
                    }
                    _ => Err(Error::msg(format!("no gradient rule for reduce_window({})", reducer))),
                }
            }
            OpKind::SelectAndScatter { .. } => {
                Err(Error::msg("higher-order gradients through max_pool aren't supported yet"))
            }
            OpKind::Conv { stride, pad, lhs_dilation, rhs_dilation } => {
                if *lhs_dilation != [1, 1] || *rhs_dilation != [1, 1] {
                    return Err(Error::msg("differentiating through dilated convolution isn't supported yet"));
                }
                let [sh, sw] = *stride;
                let [(ph_lo, ph_hi), (pw_lo, pw_hi)] = *pad;
                let (x, k) = (&ins[0], &ins[1]);
                let (kh, kw, ci, co) = (k.shape[0], k.shape[1], k.shape[2], k.shape[3]);
                let (h, w) = (x.shape[1] as i64, x.shape[2] as i64);
                let (oh, ow) = (out.shape[1] as i64, out.shape[2] as i64);
                let adj_h = (h + ph_lo + ph_hi - kh as i64) - (oh - 1) * sh as i64;
                let adj_w = (w + pw_lo + pw_hi - kw as i64) - (ow - 1) * sw as i64;

                let rev = self.emit(OpKind::Reverse(vec![0, 1]), vec![k.id], k.shape.clone(), k.dtype);
                let swapped = self.emit(
                    OpKind::Transpose(vec![0, 1, 3, 2]),
                    vec![rev.id],
                    vec![kh, kw, co, ci],
                    k.dtype,
                );
                let dx = self.emit(
                    OpKind::Conv {
                        stride: [1, 1],
                        pad: [
                            (kh as i64 - 1 - ph_lo, kh as i64 - 1 - ph_hi + adj_h),
                            (kw as i64 - 1 - pw_lo, kw as i64 - 1 - pw_hi + adj_w),
                        ],
                        lhs_dilation: [sh, sw],
                        rhs_dilation: [1, 1],
                    },
                    vec![g.id, swapped.id],
                    x.shape.clone(),
                    x.dtype,
                );
                let xt = self.emit(
                    OpKind::Transpose(vec![3, 1, 2, 0]),
                    vec![x.id],
                    vec![x.shape[3], x.shape[1], x.shape[2], x.shape[0]],
                    x.dtype,
                );
                let gt = self.emit(
                    OpKind::Transpose(vec![1, 2, 0, 3]),
                    vec![g.id],
                    vec![g.shape[1], g.shape[2], g.shape[0], g.shape[3]],
                    g.dtype,
                );
                let dkt = self.emit(
                    OpKind::Conv {
                        stride: [1, 1],
                        pad: [(ph_lo, ph_hi - adj_h), (pw_lo, pw_hi - adj_w)],
                        lhs_dilation: [1, 1],
                        rhs_dilation: [sh, sw],
                    },
                    vec![xt.id, gt.id],
                    vec![ci, kh, kw, co],
                    x.dtype,
                );
                let dk = self.emit(
                    OpKind::Transpose(vec![1, 2, 0, 3]),
                    vec![dkt.id],
                    k.shape.clone(),
                    k.dtype,
                );
                Ok(vec![(x.id, dx), (k.id, dk)])
            }
            OpKind::DynUpdateSlice => Err(Error::msg(
                "differentiating through dynamic_update_slice isn't supported yet",
            )),
            OpKind::Ewise(name) => match name.as_str() {
                "add" => Ok(vec![(ins[0].id, g.clone()), (ins[1].id, g.clone())]),
                "subtract" => {
                    let db = self.unary("negate", g);
                    Ok(vec![(ins[0].id, g.clone()), (ins[1].id, db)])
                }
                "multiply" => {
                    let da = self.ewise("multiply", g.clone(), ins[1].clone())?;
                    let db = self.ewise("multiply", g.clone(), ins[0].clone())?;
                    Ok(vec![(ins[0].id, da), (ins[1].id, db)])
                }
                "divide" => {
                    let da = self.ewise("divide", g.clone(), ins[1].clone())?;
                    let g_out = self.ewise("multiply", g.clone(), out)?;
                    let quotient = self.ewise("divide", g_out, ins[1].clone())?;
                    let db = self.unary("negate", &quotient);
                    Ok(vec![(ins[0].id, da), (ins[1].id, db)])
                }
                "maximum" | "minimum" => {
                    let dir = if name == "maximum" { "GE" } else { "LE" };
                    let pred = self.compare(dir, &ins[0], &ins[1]);
                    let zero = self.zeros_like(g);
                    let da = self.select(&pred, g, &zero);
                    let db = self.select(&pred, &zero, g);
                    Ok(vec![(ins[0].id, da), (ins[1].id, db)])
                }
                "power" => {
                    let one = self.constant(1.0, node.dtype);
                    let bm1 = self.ewise("subtract", ins[1].clone(), one)?;
                    let abm1 = self.ewise("power", ins[0].clone(), bm1)?;
                    let slope = self.ewise("multiply", ins[1].clone(), abm1)?;
                    let da = self.ewise("multiply", g.clone(), slope)?;
                    let ln = self.unary("log", &ins[0]);
                    let dout = self.ewise("multiply", out.clone(), ln)?;
                    let db = self.ewise("multiply", g.clone(), dout)?;
                    Ok(vec![(ins[0].id, da), (ins[1].id, db)])
                }
                _ => Err(Error::msg(format!("no gradient rule for {}", name))),
            },
            OpKind::Unary(name) => {
                let da = match name.as_str() {
                    "floor" | "ceil" | "round_nearest_even" | "sign" => return Ok(vec![]),
                    "abs" => {
                        let s = self.unary("sign", &ins[0]);
                        self.ewise("multiply", g.clone(), s)?
                    }
                    "negate" => self.unary("negate", g),
                    "exponential" => self.ewise("multiply", g.clone(), out)?,
                    "log" => self.ewise("divide", g.clone(), ins[0].clone())?,
                    "sqrt" => {
                        let two = self.constant(2.0, node.dtype);
                        let denom = self.ewise("multiply", two, out)?;
                        self.ewise("divide", g.clone(), denom)?
                    }
                    "rsqrt" => {
                        let neg_half = self.constant(-0.5, node.dtype);
                        let o2 = self.ewise("multiply", out.clone(), out.clone())?;
                        let o3 = self.ewise("multiply", o2, out)?;
                        let slope = self.ewise("multiply", neg_half, o3)?;
                        self.ewise("multiply", g.clone(), slope)?
                    }
                    "tanh" => {
                        let one = self.constant(1.0, node.dtype);
                        let squared = self.ewise("multiply", out.clone(), out)?;
                        let sech2 = self.ewise("subtract", one, squared)?;
                        self.ewise("multiply", g.clone(), sech2)?
                    }
                    "logistic" => {
                        let one = self.constant(1.0, node.dtype);
                        let one_minus = self.ewise("subtract", one, out.clone())?;
                        let slope = self.ewise("multiply", out, one_minus)?;
                        self.ewise("multiply", g.clone(), slope)?
                    }
                    "sine" => {
                        let c = self.unary("cosine", &ins[0]);
                        self.ewise("multiply", g.clone(), c)?
                    }
                    "cosine" => {
                        let s = self.unary("sine", &ins[0]);
                        let gs = self.ewise("multiply", g.clone(), s)?;
                        self.unary("negate", &gs)
                    }
                    _ => return Err(Error::msg(format!("no gradient rule for {}", name))),
                };
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Convert => match ins[0].dtype {
                Dtype::I1 | Dtype::I32 | Dtype::I64 | Dtype::U32 => Ok(vec![]),
                _ => Ok(vec![(ins[0].id, self.convert(g, ins[0].dtype))]),
            },
            OpKind::Broadcast(dims) => {
                // Reduce both added axes (not in dims) and stretched size-1 axes!
                let mut axes = Vec::new();
                for d in 0..node.shape.len() {
                    if let Some(src_pos) = dims.iter().position(|&x| x == d) {
                        if ins[0].shape[src_pos] == 1 && node.shape[d] > 1 {
                            axes.push(d);
                        }
                    } else {
                        axes.push(d);
                    }
                }
                let reduced = self.reduce_sum(g, &axes);
                let da = self.reshape(&reduced, ins[0].shape.clone());
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Reshape => Ok(vec![(ins[0].id, self.reshape(g, ins[0].shape.clone()))]),
            OpKind::Transpose(perm) => {
                let mut inv = vec![0; perm.len()];
                for (i, &p) in perm.iter().enumerate() {
                    inv[p] = i;
                }
                let da = self.emit(OpKind::Transpose(inv), vec![g.id], ins[0].shape.clone(), g.dtype);
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Barrier => Ok(vec![(ins[0].id, g.clone())]),
            OpKind::Concat(dim) => {
                let mut contribs = Vec::new();
                let mut offset = 0;
                for &input_id in &node.inputs {
                    let shape = self.nodes[input_id].shape.clone();
                    let extent = shape[*dim];
                    let piece = self.emit(
                        OpKind::Slice(*dim, offset, offset + extent),
                        vec![g.id],
                        shape,
                        g.dtype,
                    );
                    contribs.push((input_id, piece));
                    offset += extent;
                }
                Ok(contribs)
            }
            OpKind::Reduce(reducer, axes) => {
                let kept: Vec<usize> = (0..ins[0].shape.len())
                    .filter(|d| !axes.contains(d))
                    .collect();
                let gb = self.broadcast_along(g, &ins[0].shape.clone(), kept.clone());
                let da = match reducer.as_str() {
                    "add" => gb,
                    _ => {
                        let ob = self.broadcast_along(&out, &ins[0].shape.clone(), kept);
                        let mask = self.compare("EQ", &ins[0], &ob);
                        let zero = self.zeros_like(&gb);
                        self.select(&mask, &gb, &zero)
                    }
                };
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Dot(lb, rb, lc, rc) => {
                let (a, b) = (&ins[0], &ins[1]);
                let da = self.dot_vjp_lhs(g, a, b, lb, rb, lc, rc);
                let db = self.dot_vjp_rhs(g, a, b, lb, rb, lc, rc);
                Ok(vec![(a.id, da), (b.id, db)])
            }
            OpKind::Select => {
                let zero = self.zeros_like(g);
                let dt = self.select(&ins[0], g, &zero);
                let df = self.select(&ins[0], &zero, g);
                Ok(vec![(ins[1].id, dt), (ins[2].id, df)])
            }
            OpKind::Slice(dim, start, limit) => {
                let in_shape = ins[0].shape.clone();
                let mut parts = Vec::new();
                if *start > 0 {
                    let mut shape = in_shape.clone();
                    shape[*dim] = *start;
                    parts.push(self.zeros(&shape, g.dtype).id);
                }
                parts.push(g.id);
                if *limit < in_shape[*dim] {
                    let mut shape = in_shape.clone();
                    shape[*dim] = in_shape[*dim] - *limit;
                    parts.push(self.zeros(&shape, g.dtype).id);
                }
                let da = if parts.len() == 1 {
                    g.clone()
                } else {
                    self.emit(OpKind::Concat(*dim), parts, in_shape, g.dtype)
                };
                Ok(vec![(ins[0].id, da)])
            }
        }
    }

    /// General dot_general VJP with respect to lhs `a`, supporting arbitrary higher-order derivatives!
    fn dot_vjp_lhs(
        &mut self,
        g: &Val,
        a: &Val,
        b: &Val,
        lb: &[usize],
        rb: &[usize],
        lc: &[usize],
        rc: &[usize],
    ) -> Val {
        let nb = lb.len();
        let a_free: Vec<usize> = (0..a.shape.len())
            .filter(|d| !lb.contains(d) && !lc.contains(d))
            .collect();
        let b_free: Vec<usize> = (0..b.shape.len())
            .filter(|d| !rb.contains(d) && !rc.contains(d))
            .collect();
        // g has axes: [batch (0..nb), a_free (nb..nb+a_free.len()), b_free (nb+a_free.len()..)]
        let g_batch: Vec<usize> = (0..nb).collect();
        let g_contract: Vec<usize> = (nb + a_free.len()..nb + a_free.len() + b_free.len()).collect();
        let (gl, br, out_dtype) = if b.dtype.is_fp8_or_fp4() {
            // Compute FP8/FP4 backward in accumulator precision (g.dtype, typically f32) to prevent underflow.
            let b_hi = self.convert(b, g.dtype);
            (g.clone(), b_hi, g.dtype)
        } else if g.dtype != b.dtype {
            // Mixed-precision BF16/F16 forward with F32 accumulator: run backward dot in b.dtype -> g.dtype.
            let g_lo = self.convert(g, b.dtype);
            (g_lo, b.clone(), g.dtype)
        } else {
            (g.clone(), b.clone(), g.dtype)
        };
        let raw = self.dot_with_dtype(&gl, &br, g_batch, rb.to_vec(), g_contract, b_free, out_dtype);
        // raw axes are in order: [lb..., a_free..., lc...]
        let mut raw_to_a: Vec<usize> = Vec::with_capacity(a.shape.len());
        raw_to_a.extend_from_slice(lb);
        raw_to_a.extend_from_slice(&a_free);
        raw_to_a.extend_from_slice(lc);
        self.permute_to_order(&raw, &raw_to_a)
    }

    /// General dot_general VJP with respect to rhs `b`, supporting arbitrary higher-order derivatives!
    fn dot_vjp_rhs(
        &mut self,
        g: &Val,
        a: &Val,
        b: &Val,
        lb: &[usize],
        rb: &[usize],
        lc: &[usize],
        rc: &[usize],
    ) -> Val {
        let nb = lb.len();
        let a_free: Vec<usize> = (0..a.shape.len())
            .filter(|d| !lb.contains(d) && !lc.contains(d))
            .collect();
        let b_free: Vec<usize> = (0..b.shape.len())
            .filter(|d| !rb.contains(d) && !rc.contains(d))
            .collect();
        let g_batch: Vec<usize> = (0..nb).collect();
        let g_contract: Vec<usize> = (nb..nb + a_free.len()).collect();
        let (al, gr, out_dtype) = if a.dtype.is_fp8_or_fp4() {
            let a_hi = self.convert(a, g.dtype);
            (a_hi, g.clone(), g.dtype)
        } else if g.dtype != a.dtype {
            let g_lo = self.convert(g, a.dtype);
            (a.clone(), g_lo, g.dtype)
        } else {
            (a.clone(), g.clone(), g.dtype)
        };
        let raw = self.dot_with_dtype(&al, &gr, lb.to_vec(), g_batch, a_free, g_contract, out_dtype);
        // raw axes are in order: [rb..., rc..., b_free...]
        let mut raw_to_b: Vec<usize> = Vec::with_capacity(b.shape.len());
        raw_to_b.extend_from_slice(rb);
        raw_to_b.extend_from_slice(rc);
        raw_to_b.extend_from_slice(&b_free);
        self.permute_to_order(&raw, &raw_to_b)
    }

    fn permute_to_order(&mut self, v: &Val, current_axis_targets: &[usize]) -> Val {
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
}
