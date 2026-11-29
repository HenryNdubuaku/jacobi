use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::ir::graph::{Dtype, FftKind, Graph, OpKind, Val};

impl Graph {
    /// Forward-mode automatic differentiation (Jacobian-vector product).
    ///
    /// Propagates `tangents` attached to `inputs` forward through the SSA graph up to `outputs`,
    /// returning one tangent `Val` per output (with matching shape and dtype).
    pub fn forward_jvp(
        &mut self,
        inputs: &[Val],
        tangents: &[Val],
        outputs: &[Val],
    ) -> Result<Vec<Val>> {
        if outputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut tan: HashMap<usize, Val> = HashMap::new();
        for (inp, dt) in inputs.iter().zip(tangents) {
            if inp.dtype.is_float() {
                let t = if dt.dtype != inp.dtype {
                    self.convert(dt, inp.dtype)
                } else {
                    dt.clone()
                };
                tan.insert(inp.id, t);
            }
        }
        let start = inputs.iter().map(|v| v.id).min().unwrap_or(0);
        let end = outputs.iter().map(|v| v.id).max().unwrap_or(0);
        if end > start {
            for id in (start + 1)..=end {
                if self.claimed.contains(&id) {
                    continue;
                }
                if let Some(dy) = self.jvp_node(id, &mut tan)? {
                    tan.insert(id, dy);
                }
            }
        }
        Ok(outputs
            .iter()
            .map(|o| match tan.get(&o.id) {
                Some(t) => t.clone(),
                None => self.zeros_like(o),
            })
            .collect())
    }

    fn jvp_node(&mut self, id: usize, tan: &mut HashMap<usize, Val>) -> Result<Option<Val>> {
        let node = self.nodes[id].clone();
        let out = self.val(id);
        match &node.kind {
            OpKind::Input
            | OpKind::Iota
            | OpKind::IterArg
            | OpKind::Constant(_)
            | OpKind::DenseConst(_)
            | OpKind::StopGrad
            | OpKind::Compare(_)
            | OpKind::ReplicaId { .. }
            | OpKind::TopK { .. }
            | OpKind::Remat { .. }
            | OpKind::CustomVjp { .. } => Ok(None),

            OpKind::AllReduce {
                reducer,
                replica_groups,
                channel_id,
            } => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                if reducer != "add" {
                    return Err(Error::msg(format!(
                        "jvp does not support all_reduce({}) yet",
                        reducer
                    )));
                }
                Ok(Some(self.emit(
                    OpKind::AllReduce {
                        reducer: "add".to_string(),
                        replica_groups: replica_groups.clone(),
                        channel_id: channel_id.map(|c| c + 200_000),
                    },
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::AllGather {
                dim,
                replica_groups,
                channel_id,
            } => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::AllGather {
                        dim: *dim,
                        replica_groups: replica_groups.clone(),
                        channel_id: channel_id.map(|c| c + 200_000),
                    },
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::AllToAll {
                split_dim,
                concat_dim,
                split_count,
                replica_groups,
                channel_id,
            } => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::AllToAll {
                        split_dim: *split_dim,
                        concat_dim: *concat_dim,
                        split_count: *split_count,
                        replica_groups: replica_groups.clone(),
                        channel_id: channel_id.map(|c| c + 200_000),
                    },
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Barrier | OpKind::OptBarrier => Ok(tan.get(&node.inputs[0]).cloned()),

            OpKind::ShardingConstraint { sharding } => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::ShardingConstraint {
                        sharding: sharding.clone(),
                    },
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Proj(slot) => {
                let parent = node.inputs[0];
                match &self.nodes[parent].kind {
                    OpKind::Remat { results, .. } | OpKind::CustomVjp { results, .. } => {
                        let rid = results[*slot];
                        Ok(tan.get(&rid).cloned())
                    }
                    OpKind::Fft { kind, length } if *kind != FftKind::Irfft => {
                        let p_ins = self.nodes[parent].inputs.clone();
                        let p_shape = self.nodes[parent].shape.clone();
                        let p_dt = self.nodes[parent].dtype;
                        let kind = *kind;
                        let length = *length;
                        let has_tan = p_ins.iter().any(|i| tan.contains_key(i));
                        if !has_tan {
                            return Ok(None);
                        }
                        let fft_tan_id = match tan.get(&parent) {
                            Some(v) => v.id,
                            None => {
                                let d_ins: Vec<usize> = p_ins
                                    .iter()
                                    .map(|&i| {
                                        tan.get(&i).cloned().unwrap_or_else(|| {
                                            let iv = self.val(i);
                                            self.zeros_like(&iv)
                                        })
                                    })
                                    .map(|v| v.id)
                                    .collect();
                                let f = self.emit(
                                    OpKind::Fft { kind, length },
                                    d_ins,
                                    p_shape.clone(),
                                    p_dt,
                                );
                                tan.insert(parent, f.clone());
                                f.id
                            }
                        };
                        Ok(Some(self.emit(
                            OpKind::Proj(*slot),
                            vec![fft_tan_id],
                            out.shape,
                            out.dtype,
                        )))
                    }
                    OpKind::Case { .. } => {
                        let Some(case_tan) = tan.get(&parent).cloned() else {
                            return Ok(None);
                        };
                        Ok(Some(self.emit(
                            OpKind::Proj(*slot),
                            vec![case_tan.id],
                            out.shape,
                            out.dtype,
                        )))
                    }
                    _ => Ok(None),
                }
            }

            OpKind::Case {
                is_if,
                branches,
                result_types,
            } => {
                let idx_id = node.inputs[0];
                let is_if = *is_if;
                let branches = branches.clone();
                let result_types = result_types.clone();
                let mut tan_branches = Vec::with_capacity(branches.len());
                let mut any_nonzero = false;
                for (body, results) in &branches {
                    let t_start = self.nodes.len();
                    self.push_scope();
                    let mut local_tan = tan.clone();
                    for &nid in body {
                        if let Some(dt) = self.jvp_node(nid, &mut local_tan)? {
                            local_tan.insert(nid, dt);
                        }
                    }
                    let mut res_ids = Vec::with_capacity(results.len());
                    for (&rid, (sh, dt)) in results.iter().zip(&result_types) {
                        if let Some(t) = local_tan.get(&rid) {
                            any_nonzero = true;
                            res_ids.push(t.id);
                        } else {
                            res_ids.push(self.zeros(sh, *dt).id);
                        }
                    }
                    let t_body: Vec<usize> = (t_start..self.nodes.len())
                        .filter(|id| !self.claimed.contains(id))
                        .collect();
                    self.claimed.extend(t_body.iter().copied());
                    self.pop_scope();
                    tan_branches.push((t_body, res_ids));
                }
                if !any_nonzero {
                    return Ok(None);
                }
                let t_case = self.emit(
                    OpKind::Case {
                        is_if,
                        branches: tan_branches,
                        result_types,
                    },
                    vec![idx_id],
                    vec![],
                    Dtype::I64,
                );
                Ok(Some(t_case))
            }

            OpKind::Convert => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                if !out.dtype.is_float() {
                    return Ok(None);
                }
                Ok(Some(self.convert(&da, out.dtype)))
            }

            OpKind::Broadcast(dims) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.broadcast_along(&da, &out.shape, dims.clone())))
            }

            OpKind::Reshape => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.reshape(&da, out.shape)))
            }

            OpKind::Transpose(perm) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::Transpose(perm.clone()),
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Reverse(dims) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::Reverse(dims.clone()),
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Slice(dim, start, limit) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::Slice(*dim, *start, *limit),
                    vec![da.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Pad {
                low,
                high,
                interior,
            } => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                let zero = self.constant(0.0, out.dtype);
                Ok(Some(self.emit(
                    OpKind::Pad {
                        low: low.clone(),
                        high: high.clone(),
                        interior: interior.clone(),
                    },
                    vec![da.id, zero.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Concat(dim) => {
                if !node.inputs.iter().any(|i| tan.contains_key(i)) {
                    return Ok(None);
                }
                let parts: Vec<usize> = node
                    .inputs
                    .iter()
                    .map(|&i| {
                        tan.get(&i).cloned().unwrap_or_else(|| {
                            let iv = self.val(i);
                            self.zeros_like(&iv)
                        })
                    })
                    .map(|v| v.id)
                    .collect();
                Ok(Some(self.emit(
                    OpKind::Concat(*dim),
                    parts,
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Select => {
                let dt = tan.get(&node.inputs[1]).cloned();
                let df = tan.get(&node.inputs[2]).cloned();
                if dt.is_none() && df.is_none() {
                    return Ok(None);
                }
                let cond = self.val(node.inputs[0]);
                let t = dt.unwrap_or_else(|| self.zeros_like(&out));
                let f = df.unwrap_or_else(|| self.zeros_like(&out));
                Ok(Some(self.select(&cond, &t, &f)))
            }

            OpKind::Gather(w) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                Ok(Some(self.emit(
                    OpKind::Gather(*w),
                    vec![da.id, node.inputs[1]],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Scatter | OpKind::ScatterSet => {
                let d_base = tan.get(&node.inputs[0]).cloned();
                let d_upd = tan.get(&node.inputs[2]).cloned();
                if d_base.is_none() && d_upd.is_none() {
                    return Ok(None);
                }
                let base = d_base.unwrap_or_else(|| {
                    let b = self.val(node.inputs[0]);
                    self.zeros_like(&b)
                });
                let upd = d_upd.unwrap_or_else(|| {
                    let u = self.val(node.inputs[2]);
                    self.zeros_like(&u)
                });
                Ok(Some(self.emit(
                    node.kind.clone(),
                    vec![base.id, node.inputs[1], upd.id],
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::DynUpdateSlice => {
                let d_base = tan.get(&node.inputs[0]).cloned();
                let d_upd = tan.get(&node.inputs[1]).cloned();
                if d_base.is_none() && d_upd.is_none() {
                    return Ok(None);
                }
                let base = d_base.unwrap_or_else(|| {
                    let b = self.val(node.inputs[0]);
                    self.zeros_like(&b)
                });
                let upd = d_upd.unwrap_or_else(|| {
                    let u = self.val(node.inputs[1]);
                    self.zeros_like(&u)
                });
                let mut ins = vec![base.id, upd.id];
                ins.extend_from_slice(&node.inputs[2..]);
                Ok(Some(self.emit(
                    OpKind::DynUpdateSlice,
                    ins,
                    out.shape,
                    out.dtype,
                )))
            }

            OpKind::Dot(lb, rb, lc, rc, precision) => {
                let da = tan.get(&node.inputs[0]).cloned();
                let db = tan.get(&node.inputs[1]).cloned();
                if da.is_none() && db.is_none() {
                    return Ok(None);
                }
                let a = self.val(node.inputs[0]);
                let b = self.val(node.inputs[1]);
                let t1 = da.map(|da_v| {
                    self.dot_with_dtype_and_precision(
                        &da_v,
                        &b,
                        lb.clone(),
                        rb.clone(),
                        lc.clone(),
                        rc.clone(),
                        out.dtype,
                        *precision,
                    )
                });
                let t2 = db.map(|db_v| {
                    self.dot_with_dtype_and_precision(
                        &a,
                        &db_v,
                        lb.clone(),
                        rb.clone(),
                        lc.clone(),
                        rc.clone(),
                        out.dtype,
                        *precision,
                    )
                });
                match (t1, t2) {
                    (Some(x), Some(y)) => Ok(Some(self.ewise("add", x, y)?)),
                    (Some(x), None) | (None, Some(x)) => Ok(Some(x)),
                    (None, None) => Ok(None),
                }
            }

            OpKind::Conv {
                stride,
                pad,
                lhs_dilation,
                rhs_dilation,
                feature_group_count,
                precision,
            } => {
                let dx = tan.get(&node.inputs[0]).cloned();
                let dk = tan.get(&node.inputs[1]).cloned();
                if dx.is_none() && dk.is_none() {
                    return Ok(None);
                }
                let x = self.val(node.inputs[0]);
                let k = self.val(node.inputs[1]);
                let kind = OpKind::Conv {
                    stride: stride.clone(),
                    pad: pad.clone(),
                    lhs_dilation: lhs_dilation.clone(),
                    rhs_dilation: rhs_dilation.clone(),
                    feature_group_count: *feature_group_count,
                    precision: *precision,
                };
                let t1 = dx.map(|dx_v| {
                    self.emit(
                        kind.clone(),
                        vec![dx_v.id, k.id],
                        out.shape.clone(),
                        out.dtype,
                    )
                });
                let t2 = dk
                    .map(|dk_v| self.emit(kind, vec![x.id, dk_v.id], out.shape.clone(), out.dtype));
                match (t1, t2) {
                    (Some(a), Some(b)) => Ok(Some(self.ewise("add", a, b)?)),
                    (Some(a), None) | (None, Some(a)) => Ok(Some(a)),
                    (None, None) => Ok(None),
                }
            }

            OpKind::Reduce(reducer, axes) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                match reducer.as_str() {
                    "add" => Ok(Some(self.reduce_sum(&da, axes))),
                    "maximum" | "minimum" => {
                        let a = self.val(node.inputs[0]);
                        let kept: Vec<usize> =
                            (0..a.shape.len()).filter(|d| !axes.contains(d)).collect();
                        let ob = self.broadcast_along(&out, &a.shape, kept);
                        let mask = self.compare("EQ", &a, &ob);
                        let mask_f = self.convert(&mask, da.dtype);
                        let zero = self.zeros_like(&da);
                        let masked = self.select(&mask, &da, &zero);
                        let num = self.reduce_sum(&masked, axes);
                        let cnt = self.reduce_sum(&mask_f, axes);
                        let one = self.constant(1.0, da.dtype);
                        let safe_cnt = self.ewise("maximum", cnt, one)?;
                        Ok(Some(self.ewise("divide", num, safe_cnt)?))
                    }
                    "and" | "or" => Ok(None),
                    _ => Err(Error::msg(format!(
                        "jvp does not support reduce({}) yet",
                        reducer
                    ))),
                }
            }

            OpKind::ReduceWindow {
                reducer,
                window,
                stride,
                pad,
            } => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                if reducer == "add" {
                    let zero = self.constant(0.0, out.dtype);
                    Ok(Some(self.emit(
                        OpKind::ReduceWindow {
                            reducer: "add".to_string(),
                            window: window.clone(),
                            stride: stride.clone(),
                            pad: pad.clone(),
                        },
                        vec![da.id, zero.id],
                        out.shape,
                        out.dtype,
                    )))
                } else {
                    Err(Error::msg(format!(
                        "jvp does not support reduce_window({}) yet",
                        reducer
                    )))
                }
            }

            OpKind::Fft {
                kind: FftKind::Irfft,
                length,
            } => {
                let d0 = tan.get(&node.inputs[0]).cloned();
                let d1 = tan.get(&node.inputs[1]).cloned();
                if d0.is_none() && d1.is_none() {
                    return Ok(None);
                }
                let re = d0.unwrap_or_else(|| {
                    let v = self.val(node.inputs[0]);
                    self.zeros_like(&v)
                });
                let im = d1.unwrap_or_else(|| {
                    let v = self.val(node.inputs[1]);
                    self.zeros_like(&v)
                });
                Ok(Some(self.emit(
                    OpKind::Fft {
                        kind: FftKind::Irfft,
                        length: *length,
                    },
                    vec![re.id, im.id],
                    out.shape,
                    out.dtype,
                )))
            }
            OpKind::Fft { .. } => Ok(None),

            OpKind::Ewise(name) => {
                let da = tan.get(&node.inputs[0]).cloned();
                let db = tan.get(&node.inputs[1]).cloned();
                if da.is_none() && db.is_none() {
                    return Ok(None);
                }
                let a = self.val(node.inputs[0]);
                let b = self.val(node.inputs[1]);
                let res = match name.as_str() {
                    "add" => match (da, db) {
                        (Some(x), Some(y)) => self.ewise("add", x, y)?,
                        (Some(x), None) | (None, Some(x)) => x,
                        (None, None) => unreachable!(),
                    },
                    "subtract" => match (da, db) {
                        (Some(x), Some(y)) => self.ewise("subtract", x, y)?,
                        (Some(x), None) => x,
                        (None, Some(y)) => self.unary("negate", &y),
                        (None, None) => unreachable!(),
                    },
                    "multiply" => match (da, db) {
                        (Some(dx), Some(dy)) => {
                            let t1 = self.ewise("multiply", dx, b)?;
                            let t2 = self.ewise("multiply", a, dy)?;
                            self.ewise("add", t1, t2)?
                        }
                        (Some(dx), None) => self.ewise("multiply", dx, b)?,
                        (None, Some(dy)) => self.ewise("multiply", a, dy)?,
                        (None, None) => unreachable!(),
                    },
                    "divide" => match (da, db) {
                        (Some(dx), Some(dy)) => {
                            let t1 = self.ewise("divide", dx, b.clone())?;
                            let o_dy = self.ewise("multiply", out, dy)?;
                            let t2 = self.ewise("divide", o_dy, b)?;
                            self.ewise("subtract", t1, t2)?
                        }
                        (Some(dx), None) => self.ewise("divide", dx, b)?,
                        (None, Some(dy)) => {
                            let o_dy = self.ewise("multiply", out, dy)?;
                            let t2 = self.ewise("divide", o_dy, b)?;
                            self.unary("negate", &t2)
                        }
                        (None, None) => unreachable!(),
                    },
                    "maximum" | "minimum" => {
                        let dir = if name == "maximum" { "GT" } else { "LT" };
                        let strict = self.compare(dir, &a, &b);
                        let eq = self.compare("EQ", &a, &b);
                        let dx = da.unwrap_or_else(|| self.zeros_like(&out));
                        let dy = db.unwrap_or_else(|| self.zeros_like(&out));
                        let sum = self.ewise("add", dx.clone(), dy.clone())?;
                        let half = self.constant(0.5, out.dtype);
                        let avg = self.ewise("multiply", sum, half)?;
                        let non_eq = self.select(&strict, &dx, &dy);
                        self.select(&eq, &avg, &non_eq)
                    }
                    "power" => {
                        let mut acc: Option<Val> = None;
                        if let Some(dx) = da {
                            let one = self.constant(1.0, out.dtype);
                            let bm1 = self.ewise("subtract", b.clone(), one)?;
                            let abm1 = self.ewise("power", a.clone(), bm1)?;
                            let slope = self.ewise("multiply", b, abm1)?;
                            acc = Some(self.ewise("multiply", dx, slope)?);
                        }
                        if let Some(dy) = db {
                            let ln_a = self.unary("log", &a);
                            let slope = self.ewise("multiply", out, ln_a)?;
                            let term = self.ewise("multiply", dy, slope)?;
                            acc = Some(match acc {
                                Some(prev) => self.ewise("add", prev, term)?,
                                None => term,
                            });
                        }
                        acc.unwrap()
                    }
                    "atan2" => {
                        let y2 = self.ewise("multiply", a.clone(), a.clone())?;
                        let x2 = self.ewise("multiply", b.clone(), b.clone())?;
                        let r2 = self.ewise("add", x2, y2)?;
                        let num = match (da, db) {
                            (Some(dy), Some(dx)) => {
                                let t1 = self.ewise("multiply", b, dy)?;
                                let t2 = self.ewise("multiply", a, dx)?;
                                self.ewise("subtract", t1, t2)?
                            }
                            (Some(dy), None) => self.ewise("multiply", b, dy)?,
                            (None, Some(dx)) => {
                                let t = self.ewise("multiply", a, dx)?;
                                self.unary("negate", &t)
                            }
                            (None, None) => unreachable!(),
                        };
                        self.ewise("divide", num, r2)?
                    }
                    "and" | "or" | "xor" => return Ok(None),
                    _ => return Err(Error::msg(format!("no jvp rule for {}", name))),
                };
                Ok(Some(res))
            }

            OpKind::Unary(name) => {
                let Some(da) = tan.get(&node.inputs[0]).cloned() else {
                    return Ok(None);
                };
                let a = self.val(node.inputs[0]);
                let res = match name.as_str() {
                    "floor" | "ceil" | "round_nearest_even" | "sign" | "not" => return Ok(None),
                    "negate" => self.unary("negate", &da),
                    "abs" => {
                        let s = self.unary("sign", &a);
                        self.ewise("multiply", da, s)?
                    }
                    "exponential" => self.ewise("multiply", da, out)?,
                    "exponential_minus_one" => {
                        let one = self.constant(1.0, out.dtype);
                        let ex = self.ewise("add", out, one)?;
                        self.ewise("multiply", da, ex)?
                    }
                    "log" => self.ewise("divide", da, a)?,
                    "log_plus_one" => {
                        let one = self.constant(1.0, out.dtype);
                        let denom = self.ewise("add", a, one)?;
                        self.ewise("divide", da, denom)?
                    }
                    "sqrt" => {
                        let two = self.constant(2.0, out.dtype);
                        let denom = self.ewise("multiply", two, out)?;
                        self.ewise("divide", da, denom)?
                    }
                    "rsqrt" => {
                        let neg_half = self.constant(-0.5, out.dtype);
                        let o2 = self.ewise("multiply", out.clone(), out.clone())?;
                        let o3 = self.ewise("multiply", o2, out)?;
                        let slope = self.ewise("multiply", neg_half, o3)?;
                        self.ewise("multiply", da, slope)?
                    }
                    "tanh" => {
                        let one = self.constant(1.0, out.dtype);
                        let sq = self.ewise("multiply", out.clone(), out)?;
                        let sech2 = self.ewise("subtract", one, sq)?;
                        self.ewise("multiply", da, sech2)?
                    }
                    "logistic" => {
                        let one = self.constant(1.0, out.dtype);
                        let om = self.ewise("subtract", one, out.clone())?;
                        let slope = self.ewise("multiply", out, om)?;
                        self.ewise("multiply", da, slope)?
                    }
                    "sine" => {
                        let c = self.unary("cosine", &a);
                        self.ewise("multiply", da, c)?
                    }
                    "cosine" => {
                        let s = self.unary("sine", &a);
                        let ds = self.ewise("multiply", da, s)?;
                        self.unary("negate", &ds)
                    }
                    "erf" => {
                        let c = self.constant(std::f64::consts::FRAC_2_SQRT_PI, out.dtype);
                        let x2 = self.ewise("multiply", a.clone(), a)?;
                        let neg_x2 = self.unary("negate", &x2);
                        let e = self.unary("exponential", &neg_x2);
                        let slope = self.ewise("multiply", c, e)?;
                        self.ewise("multiply", da, slope)?
                    }
                    _ => return Err(Error::msg(format!("no jvp rule for {}", name))),
                };
                Ok(Some(res))
            }

            OpKind::While { .. }
            | OpKind::Sort { .. }
            | OpKind::SelectAndScatter { .. }
            | OpKind::Cholesky { .. }
            | OpKind::TriangularSolve { .. }
            | OpKind::CustomCall { .. } => {
                if node.inputs.iter().any(|i| tan.contains_key(i)) {
                    Err(Error::msg(format!(
                        "jvp through {:?} isn't supported yet",
                        node.kind
                    )))
                } else {
                    Ok(None)
                }
            }
        }
    }
}
