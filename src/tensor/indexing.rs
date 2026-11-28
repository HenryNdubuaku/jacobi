use super::Tensor;
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, OpKind, Val, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};

impl Tensor {
    // ------------------------------------------------------------------
    // Indexing, Gather, Sort, Argmax, One-Hot, Cumsum
    // ------------------------------------------------------------------

    /// Gather rows along axis 0 using scalar or 1D vector indices. Differentiable.
    pub fn take(&self, indices: &Tensor) -> Self {
        let eng = match find_engine(&[self, indices]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let xper = per_shape(&x);
            if xper.is_empty() {
                return Err(Error::msg("take needs rank >= 1"));
            }
            if x.bdims > 0 || idx.bdims > 0 {
                if xper.len() > 2 {
                    return Err(Error::msg(format!(
                        "take inside vmap expects rank 1 or 2, got {:?}",
                        xper
                    )));
                }
                let oh = one_hot_bval(&mut tr.graph, idx, xper[0])?;
                let ohv = tr.graph.convert(&oh.val, x.val.dtype);
                return tr.graph.bmatmul(
                    BVal {
                        val: ohv,
                        bdims: oh.bdims,
                    },
                    x,
                );
            }
            let iper = per_shape(&idx);
            if iper.len() > 1 {
                return Err(Error::msg(format!(
                    "take indices must be scalar or 1D vector, got {:?}",
                    iper
                )));
            }
            let scalar = iper.is_empty();
            let iv = if scalar {
                tr.graph.reshape(&idx.val, vec![1])
            } else {
                idx.val.clone()
            };
            let iv = tr.graph.convert(&iv, Dtype::I64);
            let mut shape = vec![iv.shape[0]];
            shape.extend(&x.val.shape[1..]);
            let val = tr
                .graph
                .emit(OpKind::Gather(1), vec![x.val.id, iv.id], shape, x.val.dtype);
            let val = if scalar {
                tr.graph.reshape(&val, x.val.shape[1..].to_vec())
            } else {
                val
            };
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Select a single row along axis 0 by static index (supports negative indices like `-1`).
    pub fn index(&self, idx: isize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let per = per_shape(&x);
            if per.is_empty() {
                return Err(Error::msg("index needs rank >= 1"));
            }
            let n = per[0] as isize;
            let resolved = if idx < 0 { n + idx } else { idx };
            if resolved < 0 || resolved >= n {
                return Err(Error::msg(format!(
                    "index {} out of range for length {}",
                    idx, n
                )));
            }
            let r = resolved as usize;
            let full_axis = x.bdims;
            let mut sliced_shape = x.val.shape.clone();
            sliced_shape[full_axis] = 1;
            let sliced = tr.graph.emit(
                OpKind::Slice(full_axis, r, r + 1),
                vec![x.val.id],
                sliced_shape,
                x.val.dtype,
            );
            let mut out_shape = x.val.shape[..x.bdims].to_vec();
            out_shape.extend(&per[1..]);
            let val = tr.graph.reshape(&sliced, out_shape);
            Ok(BVal {
                val,
                bdims: x.bdims,
            })
        })
    }

    pub fn sort(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if per_shape(&v).len() != 1 {
                return Err(Error::msg(format!(
                    "sort expects a 1D vector, got {:?} (use vmap for batches)",
                    per_shape(&v)
                )));
            }
            let val = tr.graph.emit(
                OpKind::Sort {
                    axis: v.bdims,
                    num: 1,
                },
                vec![v.val.id],
                v.val.shape.clone(),
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn argsort(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if per_shape(&v).len() != 1 {
                return Err(Error::msg(format!(
                    "argsort expects a 1D vector, got {:?} (use vmap for batches)",
                    per_shape(&v)
                )));
            }
            let shape = v.val.shape.clone();
            let idx = tr.graph.iota_along(&shape, v.bdims, Dtype::I32);
            let s = tr.graph.emit(
                OpKind::Sort {
                    axis: v.bdims,
                    num: 2,
                },
                vec![v.val.id, idx.id],
                shape.clone(),
                v.val.dtype,
            );
            let val = tr
                .graph
                .emit(OpKind::Proj(1), vec![s.id], shape, Dtype::I32);
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    /// Return `(values, indices)` of the `k` largest elements along the last axis.
    /// Differentiable with respect to `self` and works inside `jit` and `vmap`.
    pub fn top_k(&self, k: usize) -> (Self, Self) {
        if let Err(e) = find_engine(&[self]) {
            return (Self::from_error(e.clone()), Self::from_error(e));
        }
        if crate::ir::trace::is_tracing() {
            return crate::ir::trace::with_active_trace(|tr| match top_k_in_trace(tr, self, k) {
                Ok((v, i)) => (tr.wrap(v), tr.wrap(i)),
                Err(err) => {
                    tr.record_error(err);
                    let d1 = tr.dummy();
                    let d2 = tr.dummy();
                    (tr.wrap(d1), tr.wrap(d2))
                }
            })
            .unwrap();
        }
        match crate::transform::eval(|| self.top_k(k)) {
            Ok(pair) => pair,
            Err(e) => (Self::from_error(e.clone()), Self::from_error(e)),
        }
    }

    /// Return `(values, indices)` of the `k` largest elements along `axis`.
    pub fn top_k_axis(&self, k: usize, axis: usize) -> (Self, Self) {
        let rank = self.ndim();
        if axis >= rank {
            let err = Error::msg(format!(
                "top_k_axis {} out of range for shape {:?}",
                axis,
                self.shape()
            ));
            return (Self::from_error(err.clone()), Self::from_error(err));
        }
        if axis == rank - 1 {
            return self.top_k(k);
        }
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(axis, rank - 1);
        let (vals, idx) = self.permute(&perm).top_k(k);
        (vals.permute(&perm), idx.permute(&perm))
    }

    pub fn argmax(&self) -> Self {
        self.arg_extreme(true)
    }

    pub fn argmin(&self) -> Self {
        self.arg_extreme(false)
    }

    fn arg_extreme(&self, largest: bool) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if per.is_empty() {
                return Err(Error::msg("argmax/argmin expects rank >= 1"));
            }
            let n: usize = per.iter().product();
            let mut fshape: Vec<usize> = v.val.shape[..v.bdims].to_vec();
            fshape.push(n);
            let flat = tr.graph.reshape(&v.val, fshape.clone());
            let (reducer, init) = if largest {
                ("maximum", f64::NEG_INFINITY)
            } else {
                ("minimum", f64::INFINITY)
            };
            let ext = tr.graph.reduce(reducer, init, &flat, &[v.bdims]);
            let ext_b = tr
                .graph
                .broadcast_along(&ext, &fshape, (0..v.bdims).collect());
            let mask = tr.graph.compare("EQ", &flat, &ext_b);
            let idx = tr.graph.iota_along(&fshape, v.bdims, Dtype::F32);
            let big = tr.graph.constant(n as f64, Dtype::F32);
            let big_b = tr.graph.broadcast(&big, &fshape);
            let masked = tr.graph.select(&mask, &idx, &big_b);
            let arg = tr
                .graph
                .reduce("minimum", f64::INFINITY, &masked, &[v.bdims]);
            let arg = tr.graph.convert(&arg, Dtype::I32);
            Ok(BVal {
                val: arg,
                bdims: v.bdims,
            })
        })
    }

    pub fn one_hot(&self, depth: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            one_hot_bval(&mut tr.graph, v, depth)
        })
    }

    pub fn bincount(&self, bins: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if v.bdims != 0 {
                return Err(Error::msg("bincount inside vmap isn't supported yet"));
            }
            if v.val.shape.len() != 1 {
                return Err(Error::msg("bincount expects a 1D vector"));
            }
            if bins == 0 {
                return Err(Error::msg("bincount needs at least one bin"));
            }
            let n = v.val.shape[0];
            let idx = tr.graph.convert(&v.val, Dtype::I64);
            let zeros = tr.graph.zeros(&[bins], Dtype::F32);
            let one = tr.graph.constant(1.0, Dtype::F32);
            let ones = tr.graph.broadcast(&one, &[n]);
            let val = tr.graph.emit(
                OpKind::Scatter,
                vec![zeros.id, idx.id, ones.id],
                vec![bins],
                Dtype::F32,
            );
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// General N-D gather along `axis` (PyTorch `torch.gather` semantics).
    ///
    /// `indices` must have the same rank as `self` and match `self.shape()` on every axis except `axis`.
    /// Fully differentiable (including higher-order gradients).
    pub fn gather(&self, axis: usize, indices: &Tensor) -> Self {
        let eng = match find_engine(&[self, indices]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let xper = per_shape(&x);
            let iper = per_shape(&idx);
            let rank = xper.len();
            if axis >= rank {
                return Err(Error::msg(format!(
                    "gather axis {} out of range for rank {}",
                    axis, rank
                )));
            }
            if iper.len() != rank {
                return Err(Error::msg(format!(
                    "gather expects indices rank {} to match input rank {}",
                    iper.len(),
                    rank
                )));
            }
            for d in 0..rank {
                if d != axis && iper[d] != xper[d] {
                    return Err(Error::msg(format!(
                        "gather shape mismatch on axis {}: input {} vs indices {}",
                        d, xper[d], iper[d]
                    )));
                }
            }
            let prefix = crate::ir::graph::Graph::batch_prefix(&x, &idx);
            let bdims = prefix.len();
            let xv = tr.graph.align(&x, &prefix, &xper);
            let iv = tr.graph.align(&idx, &prefix, &iper);
            let full_axis = bdims + axis;
            let flat_idx = build_flat_gather_indices(&mut tr.graph, &xv.shape, &iv, full_axis)?;
            let x_numel: usize = xv.shape.iter().product();
            let flat_x = tr.graph.reshape(&xv, vec![x_numel]);
            let gathered = tr.graph.emit(
                OpKind::Gather(1),
                vec![flat_x.id, flat_idx.id],
                vec![flat_idx.shape[0]],
                xv.dtype,
            );
            let out = tr.graph.reshape(&gathered, iv.shape.clone());
            Ok(BVal { val: out, bdims })
        })
    }

    /// General N-D additive scatter along `axis` (PyTorch `Tensor::scatter_add` semantics).
    ///
    /// Adds `updates` into a copy of `self` at positions given by `indices` along `axis`.
    /// Fully differentiable with respect to both `self` and `updates`.
    pub fn scatter_add(&self, axis: usize, indices: &Tensor, updates: &Tensor) -> Self {
        let eng = match find_engine(&[self, indices, updates]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let upd = tr.lift(updates)?;
            let xper = per_shape(&x);
            let iper = per_shape(&idx);
            let uper = per_shape(&upd);
            let rank = xper.len();
            if axis >= rank {
                return Err(Error::msg(format!(
                    "scatter_add axis {} out of range for rank {}",
                    axis, rank
                )));
            }
            if iper != uper || iper.len() != rank {
                return Err(Error::msg(format!(
                    "scatter_add expects indices {:?} and updates {:?} to match rank {}",
                    iper, uper, rank
                )));
            }
            for d in 0..rank {
                if d != axis && iper[d] != xper[d] {
                    return Err(Error::msg(format!(
                        "scatter_add shape mismatch on axis {}: input {} vs indices {}",
                        d, xper[d], iper[d]
                    )));
                }
            }
            let p1 = crate::ir::graph::Graph::batch_prefix(&x, &idx);
            let prefix = if upd.bdims > p1.len() {
                upd.val.shape[..upd.bdims].to_vec()
            } else {
                p1
            };
            let bdims = prefix.len();
            let xv = tr.graph.align(&x, &prefix, &xper);
            let iv = tr.graph.align(&idx, &prefix, &iper);
            let uv = tr.graph.align(&upd, &prefix, &uper);
            let full_axis = bdims + axis;
            let flat_idx = build_flat_gather_indices(&mut tr.graph, &xv.shape, &iv, full_axis)?;
            let x_numel: usize = xv.shape.iter().product();
            let u_numel: usize = uv.shape.iter().product();
            let flat_x = tr.graph.reshape(&xv, vec![x_numel]);
            let flat_u = tr.graph.reshape(&uv, vec![u_numel]);
            let scattered = tr.graph.emit(
                OpKind::Scatter,
                vec![flat_x.id, flat_idx.id, flat_u.id],
                vec![x_numel],
                xv.dtype,
            );
            let out = tr.graph.reshape(&scattered, xv.shape.clone());
            Ok(BVal { val: out, bdims })
        })
    }

    /// Evaluate Einstein summation notation over one or more tensors.
    pub fn einsum(subscripts: &str, operands: &[&Tensor]) -> Self {
        crate::tensor::einsum::einsum(subscripts, operands)
    }

    /// Log-depth work-efficient Blelloch parallel prefix sum (`O(n)` work, `O(log n)` depth)
    /// along the last axis (or the single axis for 1D vectors). Differentiable and `vmap`-safe.
    pub fn cumsum(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("cumsum requires rank >= 1"));
        }
        self.cumsum_axis(rank - 1)
    }

    /// Log-depth work-efficient Blelloch parallel prefix sum along `axis`.
    pub fn cumsum_axis(&self, axis: usize) -> Self {
        self.prefix_scan_axis(axis, "add", 0.0, "cumsum_axis")
    }

    /// Log-depth work-efficient Blelloch parallel prefix product along the last axis.
    pub fn cumprod(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("cumprod requires rank >= 1"));
        }
        self.cumprod_axis(rank - 1)
    }

    /// Log-depth work-efficient Blelloch parallel prefix product along `axis`.
    pub fn cumprod_axis(&self, axis: usize) -> Self {
        self.prefix_scan_axis(axis, "multiply", 1.0, "cumprod_axis")
    }

    fn prefix_scan_axis(&self, axis: usize, op: &str, identity: f64, label: &str) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let op = op.to_string();
        let label = label.to_string();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "{} {} out of range for shape {:?}",
                    label, axis, per
                )));
            }
            let full_axis = v.bdims + axis;
            let val = blelloch_scan(&mut tr.graph, &v.val, full_axis, &op, identity)?;
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }
}

fn top_k_in_trace(
    tr: &mut crate::ir::trace::ActiveTrace,
    x: &Tensor,
    k: usize,
) -> Result<(BVal, BVal)> {
    let v = tr.lift(x)?;
    let per = per_shape(&v);
    if per.is_empty() {
        return Err(Error::msg("top_k expects rank >= 1"));
    }
    let last_dim = *per.last().unwrap();
    if k == 0 || k > last_dim {
        return Err(Error::msg(format!(
            "top_k k={} out of range for last axis size {}",
            k, last_dim
        )));
    }
    let mut out_shape = v.val.shape.clone();
    *out_shape.last_mut().unwrap() = k;
    let tk = tr.graph.emit(
        OpKind::TopK { k },
        vec![v.val.id],
        out_shape.clone(),
        v.val.dtype,
    );
    let vals = tr
        .graph
        .emit(OpKind::Proj(0), vec![tk.id], out_shape.clone(), v.val.dtype);
    let idx = tr
        .graph
        .emit(OpKind::Proj(1), vec![tk.id], out_shape, Dtype::I32);
    Ok((
        BVal {
            val: vals,
            bdims: v.bdims,
        },
        BVal {
            val: idx,
            bdims: v.bdims,
        },
    ))
}

fn build_flat_gather_indices(
    graph: &mut crate::ir::graph::Graph,
    x_shape: &[usize],
    indices: &Val,
    axis: usize,
) -> Result<Val> {
    let rank = x_shape.len();
    let idx_shape = &indices.shape;
    let mut strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * x_shape[d + 1];
    }
    let mut acc: Option<Val> = None;
    for (d, &stride) in strides.iter().enumerate() {
        let coord = if d == axis {
            graph.convert(indices, Dtype::I64)
        } else {
            graph.iota_along(idx_shape, d, Dtype::I64)
        };
        let term = if stride == 1 {
            coord
        } else {
            let st = graph.constant(stride as f64, Dtype::I64);
            graph.ewise("multiply", coord, st)?
        };
        acc = Some(match acc {
            Some(prev) => graph.ewise("add", prev, term)?,
            None => term,
        });
    }
    let flat_n: usize = idx_shape.iter().product();
    Ok(graph.reshape(&acc.unwrap(), vec![flat_n]))
}

/// Work-efficient recursive Blelloch parallel prefix scan (`O(n)` work, `O(log n)` depth)
/// supporting arbitrary associative binary `op` (e.g. `"add"`, `"multiply"`), arbitrary
/// sequence length `n` (even or odd), and arbitrary rank/axis.
fn blelloch_scan(
    graph: &mut crate::ir::graph::Graph,
    x: &Val,
    axis: usize,
    op: &str,
    identity: f64,
) -> Result<Val> {
    let n = x.shape[axis];
    if n <= 1 {
        return Ok(x.clone());
    }
    let m = n / 2;
    let even_len = m * 2;
    let x_even_part = if even_len < n {
        let mut s = x.shape.clone();
        s[axis] = even_len;
        graph.emit(OpKind::Slice(axis, 0, even_len), vec![x.id], s, x.dtype)
    } else {
        x.clone()
    };

    // Reshape [..., 2*m, ...] -> [..., m, 2, ...]
    let mut paired_shape = Vec::with_capacity(x.shape.len() + 1);
    paired_shape.extend_from_slice(&x.shape[..axis]);
    paired_shape.push(m);
    paired_shape.push(2);
    paired_shape.extend_from_slice(&x.shape[axis + 1..]);
    let paired = graph.reshape(&x_even_part, paired_shape.clone());

    let mut half_shape = x.shape.clone();
    half_shape[axis] = m;
    let mut half_u_shape = paired_shape.clone();
    half_u_shape[axis + 1] = 1;

    let even_u = graph.emit(
        OpKind::Slice(axis + 1, 0, 1),
        vec![paired.id],
        half_u_shape.clone(),
        x.dtype,
    );
    let odd_u = graph.emit(
        OpKind::Slice(axis + 1, 1, 2),
        vec![paired.id],
        half_u_shape.clone(),
        x.dtype,
    );
    let even = graph.reshape(&even_u, half_shape.clone());
    let odd = graph.reshape(&odd_u, half_shape.clone());

    let pair_combined = graph.ewise(op, even.clone(), odd)?;
    let scanned_pairs = blelloch_scan(graph, &pair_combined, axis, op, identity)?;

    let new_even = if m > 1 {
        let mut z_shape = x.shape.clone();
        z_shape[axis] = 1;
        let id_c = graph.constant(identity, x.dtype);
        let id_head = graph.broadcast(&id_c, &z_shape);
        let mut pref_shape = x.shape.clone();
        pref_shape[axis] = m - 1;
        let prev_pairs = graph.emit(
            OpKind::Slice(axis, 0, m - 1),
            vec![scanned_pairs.id],
            pref_shape,
            x.dtype,
        );
        let shifted = graph.emit(
            OpKind::Concat(axis),
            vec![id_head.id, prev_pairs.id],
            half_shape.clone(),
            x.dtype,
        );
        graph.ewise(op, even, shifted)?
    } else {
        even
    };

    let ne_u = graph.reshape(&new_even, half_u_shape.clone());
    let no_u = graph.reshape(&scanned_pairs, half_u_shape);
    let merged = graph.emit(
        OpKind::Concat(axis + 1),
        vec![ne_u.id, no_u.id],
        paired_shape,
        x.dtype,
    );
    let mut even_out_shape = x.shape.clone();
    even_out_shape[axis] = even_len;
    let interleaved = graph.reshape(&merged, even_out_shape);

    if even_len == n {
        Ok(interleaved)
    } else {
        let mut one_shape = x.shape.clone();
        one_shape[axis] = 1;
        let last_in = graph.emit(
            OpKind::Slice(axis, n - 1, n),
            vec![x.id],
            one_shape.clone(),
            x.dtype,
        );
        let last_pref = graph.emit(
            OpKind::Slice(axis, m - 1, m),
            vec![scanned_pairs.id],
            one_shape,
            x.dtype,
        );
        let last_out = graph.ewise(op, last_in, last_pref)?;
        Ok(graph.emit(
            OpKind::Concat(axis),
            vec![interleaved.id, last_out.id],
            x.shape.clone(),
            x.dtype,
        ))
    }
}

fn one_hot_bval(graph: &mut crate::ir::graph::Graph, v: BVal, depth: usize) -> Result<BVal> {
    let per = per_shape(&v);
    if per.len() > 1 {
        return Err(Error::msg(format!(
            "one_hot expects a scalar or 1D vector, got shape {:?}",
            per
        )));
    }
    if depth == 0 {
        return Err(Error::msg("one_hot depth must be positive"));
    }
    let vi = graph.convert(&v.val, Dtype::I32);
    let mut shape = v.val.shape.clone();
    shape.push(depth);
    let vb = graph.broadcast_along(&vi, &shape, (0..vi.shape.len()).collect());
    let ib = graph.iota_along(&shape, shape.len() - 1, Dtype::I32);
    let mask = graph.compare("EQ", &vb, &ib);
    let one = graph.constant(1.0, Dtype::F32);
    let one_b = graph.broadcast(&one, &shape);
    let zero_b = graph.zeros(&shape, Dtype::F32);
    let val = graph.select(&mask, &one_b, &zero_b);
    Ok(BVal {
        val,
        bdims: v.bdims,
    })
}
