use super::Tensor;
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, OpKind, Val, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};

impl Tensor {
    #[track_caller]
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
            let total_idx: usize = iper.iter().product::<usize>().max(1);
            let iv = if iper.len() == 1 {
                idx.val.clone()
            } else {
                tr.graph.reshape(&idx.val, vec![total_idx])
            };
            let iv = tr.graph.convert(&iv, Dtype::I64);
            let mut gather_shape = vec![total_idx];
            gather_shape.extend(&x.val.shape[1..]);
            let val = tr.graph.emit(
                OpKind::Gather(1),
                vec![x.val.id, iv.id],
                gather_shape,
                x.val.dtype,
            );
            let mut out_shape = iper;
            out_shape.extend(&x.val.shape[1..]);
            let val = if val.shape == out_shape {
                val
            } else {
                tr.graph.reshape(&val, out_shape)
            };
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Gathers slices from `self` along `axis` at positions given by `indices`.
    ///
    /// For `self` of shape `[d_0, ..., d_{axis-1}, d_{axis}, d_{axis+1}, ..., d_{r-1}]` and
    /// `indices` of shape `[i_0, ..., i_{k-1}]`, the output has shape
    /// `[d_0, ..., d_{axis-1}, i_0, ..., i_{k-1}, d_{axis+1}, ..., d_{r-1}]`.
    /// Supports reverse-mode differentiation through `self`.
    #[track_caller]
    pub fn take_axis(&self, indices: &Tensor, axis: usize) -> Self {
        if let Err(e) = self.check().and_then(|()| indices.check()) {
            return Self::from_error(e.with_location(std::panic::Location::caller()));
        }
        let rank = self.ndim();
        if axis >= rank {
            return Self::from_error(
                Error::msg(format!(
                    "take_axis {} out of range for shape {:?}",
                    axis,
                    self.shape()
                ))
                .with_location(std::panic::Location::caller()),
            );
        }
        if axis == 0 {
            return self.take(indices);
        }
        let mut perm_in = Vec::with_capacity(rank);
        perm_in.push(axis);
        for d in 0..rank {
            if d != axis {
                perm_in.push(d);
            }
        }
        let moved = self.permute(&perm_in);
        let gathered = moved.take(indices);
        let idx_rank = indices.ndim();
        let out_rank = rank - 1 + idx_rank;
        let mut perm_out = Vec::with_capacity(out_rank);
        for d in 0..axis {
            perm_out.push(idx_rank + d);
        }
        for d in 0..idx_rank {
            perm_out.push(d);
        }
        for d in axis..(rank - 1) {
            perm_out.push(idx_rank + d);
        }
        if perm_out.iter().enumerate().all(|(i, &p)| i == p) {
            gathered
        } else {
            gathered.permute(&perm_out)
        }
    }

    #[track_caller]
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
                    "sort expects a 1D vector, got {:?} (use sort_axis for higher ranks)",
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

    pub fn sort_axis(&self, axis: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "sort_axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            let full_axis = v.bdims + axis;
            let val = tr.graph.emit(
                OpKind::Sort {
                    axis: full_axis,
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
                    "argsort expects a 1D vector, got {:?} (use argsort_axis for higher ranks)",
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

    pub fn argsort_axis(&self, axis: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "argsort_axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            let full_axis = v.bdims + axis;
            let shape = v.val.shape.clone();
            let idx = tr.graph.iota_along(&shape, full_axis, Dtype::I32);
            let s = tr.graph.emit(
                OpKind::Sort {
                    axis: full_axis,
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

    /// Returns the ascending indices that stably sort a 1D tensor, preserving original order on ties.
    ///
    /// Lowered via `stablehlo.sort` with `is_stable = true`.
    pub fn argsort_stable(&self) -> Self {
        self.argsort()
    }

    /// Returns the ascending indices that stably sort `self` along `axis`, preserving original order on ties.
    ///
    /// Lowered via `stablehlo.sort` with `is_stable = true`.
    pub fn argsort_stable_axis(&self, axis: usize) -> Self {
        self.argsort_axis(axis)
    }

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
        self.arg_extreme(true, None)
    }

    pub fn argmin(&self) -> Self {
        self.arg_extreme(false, None)
    }

    pub fn argmax_axis(&self, axis: usize) -> Self {
        self.arg_extreme(true, Some(axis))
    }

    pub fn argmin_axis(&self, axis: usize) -> Self {
        self.arg_extreme(false, Some(axis))
    }

    fn arg_extreme(&self, largest: bool, axis: Option<usize>) -> Self {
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
            let (work, reduce_axis, n) = match axis {
                None => {
                    let n: usize = per.iter().product();
                    let mut fshape: Vec<usize> = v.val.shape[..v.bdims].to_vec();
                    fshape.push(n);
                    (tr.graph.reshape(&v.val, fshape), v.bdims, n)
                }
                Some(ax) => {
                    if ax >= per.len() {
                        return Err(Error::msg(format!(
                            "argmax/argmin axis {} out of range for shape {:?}",
                            ax, per
                        )));
                    }
                    (v.val.clone(), v.bdims + ax, per[ax])
                }
            };
            let wshape = work.shape.clone();
            let (reducer, init) = extreme_init(work.dtype, largest);
            let ext = tr.graph.reduce(reducer, init, &work, &[reduce_axis]);
            let kept: Vec<usize> = (0..wshape.len()).filter(|&d| d != reduce_axis).collect();
            let ext_b = tr.graph.broadcast_along(&ext, &wshape, kept);
            let mask = tr.graph.compare("EQ", &work, &ext_b);
            let idx = tr.graph.iota_along(&wshape, reduce_axis, Dtype::I32);
            let big = tr.graph.constant(n as f64, Dtype::I32);
            let big_b = tr.graph.broadcast(&big, &wshape);
            let masked = tr.graph.select(&mask, &idx, &big_b);
            let arg = tr
                .graph
                .reduce("minimum", i32::MAX as f64, &masked, &[reduce_axis]);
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

    pub fn scatter_add(&self, axis: usize, indices: &Tensor, updates: &Tensor) -> Self {
        self.scatter_nd(axis, indices, updates, true)
    }

    pub fn scatter_set(&self, axis: usize, indices: &Tensor, updates: &Tensor) -> Self {
        self.scatter_nd(axis, indices, updates, false)
    }

    pub fn scatter_add_rows(&self, indices: &Tensor, updates: &Tensor) -> Self {
        self.scatter_rows_impl(indices, updates, true)
    }

    pub fn scatter_set_rows(&self, indices: &Tensor, updates: &Tensor) -> Self {
        self.scatter_rows_impl(indices, updates, false)
    }

    fn scatter_rows_impl(&self, indices: &Tensor, updates: &Tensor, is_add: bool) -> Self {
        let eng = match find_engine(&[self, indices, updates]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let label = if is_add {
            "scatter_add_rows"
        } else {
            "scatter_set_rows"
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let upd = tr.lift(updates)?;
            let xper = per_shape(&x);
            let iper = per_shape(&idx);
            let uper = per_shape(&upd);
            if xper.is_empty() {
                return Err(Error::msg(format!("{} expects target rank >= 1", label)));
            }
            if iper.len() != 1 {
                return Err(Error::msg(format!(
                    "{} expects 1D indices, got {:?}",
                    label, iper
                )));
            }
            if uper.len() != xper.len() || uper[0] != iper[0] || uper[1..] != xper[1..] {
                return Err(Error::msg(format!(
                    "{} shape mismatch: target {:?}, indices {:?}, updates {:?}",
                    label, xper, iper, uper
                )));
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
            let op = if is_add {
                OpKind::Scatter
            } else {
                OpKind::ScatterSet
            };
            if bdims == 0 {
                let idx_i64 = tr.graph.convert(&iv, Dtype::I64);
                let out = tr.graph.emit(
                    op,
                    vec![xv.id, idx_i64.id, uv.id],
                    xv.shape.clone(),
                    xv.dtype,
                );
                return Ok(BVal { val: out, bdims: 0 });
            }
            let b_prod: usize = prefix.iter().product();
            let n_rows = xper[0];
            let m_rows = iper[0];
            let flat_i = tr.graph.reshape(&iv, vec![b_prod, m_rows]);
            let i_i64 = tr.graph.convert(&flat_i, Dtype::I64);
            let zero_i64 = tr.graph.constant(0.0, Dtype::I64);
            let max_i64 = tr.graph.constant(n_rows as f64, Dtype::I64);
            let zero_b = tr.graph.broadcast(&zero_i64, &[b_prod, m_rows]);
            let max_b = tr.graph.broadcast(&max_i64, &[b_prod, m_rows]);
            let ge0 = tr.graph.compare("GE", &i_i64, &zero_b);
            let lt_n = tr.graph.compare("LT", &i_i64, &max_b);
            let valid = tr.graph.ewise("and", ge0, lt_n)?;
            let batch_idx = tr.graph.iota_along(&[b_prod, m_rows], 0, Dtype::I64);
            let stride = tr.graph.constant(n_rows as f64, Dtype::I64);
            let offset = tr.graph.ewise("multiply", batch_idx, stride)?;
            let valid_idx = tr.graph.ewise("add", offset, i_i64)?;
            let oob = tr.graph.constant((b_prod * n_rows) as f64, Dtype::I64);
            let oob_b = tr.graph.broadcast(&oob, &[b_prod, m_rows]);
            let masked_idx = tr.graph.select(&valid, &valid_idx, &oob_b);
            let flat_idx = tr.graph.reshape(&masked_idx, vec![b_prod * m_rows]);

            let mut flat_x_shape = vec![b_prod * n_rows];
            flat_x_shape.extend_from_slice(&xper[1..]);
            let flat_x = tr.graph.reshape(&xv, flat_x_shape.clone());
            let mut flat_u_shape = vec![b_prod * m_rows];
            flat_u_shape.extend_from_slice(&uper[1..]);
            let flat_u = tr.graph.reshape(&uv, flat_u_shape);
            let scattered = tr.graph.emit(
                op,
                vec![flat_x.id, flat_idx.id, flat_u.id],
                flat_x_shape,
                xv.dtype,
            );
            let out = tr.graph.reshape(&scattered, xv.shape.clone());
            Ok(BVal { val: out, bdims })
        })
    }

    fn scatter_nd(&self, axis: usize, indices: &Tensor, updates: &Tensor, is_add: bool) -> Self {
        let eng = match find_engine(&[self, indices, updates]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let label = if is_add { "scatter_add" } else { "scatter_set" };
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
                    "{} axis {} out of range for rank {}",
                    label, axis, rank
                )));
            }
            if iper != uper || iper.len() != rank {
                return Err(Error::msg(format!(
                    "{} expects indices {:?} and updates {:?} to match rank {}",
                    label, iper, uper, rank
                )));
            }
            for d in 0..rank {
                if d != axis && iper[d] != xper[d] {
                    return Err(Error::msg(format!(
                        "{} shape mismatch on axis {}: input {} vs indices {}",
                        label, d, xper[d], iper[d]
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
            let op = if is_add {
                OpKind::Scatter
            } else {
                OpKind::ScatterSet
            };
            let scattered = tr.graph.emit(
                op,
                vec![flat_x.id, flat_idx.id, flat_u.id],
                vec![x_numel],
                xv.dtype,
            );
            let out = tr.graph.reshape(&scattered, xv.shape.clone());
            Ok(BVal { val: out, bdims })
        })
    }

    pub fn segment_sum(&self, segment_ids: &Tensor, num_segments: usize) -> Self {
        let eng = match find_engine(&[self, segment_ids]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let seg = tr.lift(segment_ids)?;
            let xper = per_shape(&x);
            let sper = per_shape(&seg);
            if xper.is_empty() {
                return Err(Error::msg("segment_sum expects data rank >= 1"));
            }
            if sper.len() != 1 || sper[0] != xper[0] {
                return Err(Error::msg(format!(
                    "segment_sum expects 1D segment_ids of length {}, got {:?}",
                    xper[0], sper
                )));
            }
            if num_segments == 0 {
                return Err(Error::msg("segment_sum num_segments must be positive"));
            }
            let prefix = crate::ir::graph::Graph::batch_prefix(&x, &seg);
            let bdims = prefix.len();
            let xv = tr.graph.align(&x, &prefix, &xper);
            let sv = tr.graph.align(&seg, &prefix, &sper);
            if bdims == 0 {
                let idx = tr.graph.convert(&sv, Dtype::I64);
                let mut out_shape = vec![num_segments];
                out_shape.extend_from_slice(&xper[1..]);
                let zeros = tr.graph.zeros(&out_shape, xv.dtype);
                let out = tr.graph.emit(
                    OpKind::Scatter,
                    vec![zeros.id, idx.id, xv.id],
                    out_shape,
                    xv.dtype,
                );
                return Ok(BVal { val: out, bdims: 0 });
            }
            let b_prod: usize = prefix.iter().product();
            let n = xper[0];
            let flat_s = tr.graph.reshape(&sv, vec![b_prod, n]);
            let s_i64 = tr.graph.convert(&flat_s, Dtype::I64);
            let zero_i64 = tr.graph.constant(0.0, Dtype::I64);
            let max_i64 = tr.graph.constant(num_segments as f64, Dtype::I64);
            let zero_b = tr.graph.broadcast(&zero_i64, &[b_prod, n]);
            let ge0 = tr.graph.compare("GE", &s_i64, &zero_b);
            let max_b = tr.graph.broadcast(&max_i64, &[b_prod, n]);
            let lt_m = tr.graph.compare("LT", &s_i64, &max_b);
            let valid = tr.graph.ewise("and", ge0, lt_m)?;
            let batch_idx = tr.graph.iota_along(&[b_prod, n], 0, Dtype::I64);
            let stride = tr.graph.constant(num_segments as f64, Dtype::I64);
            let offset = tr.graph.ewise("multiply", batch_idx, stride)?;
            let valid_idx = tr.graph.ewise("add", offset, s_i64)?;
            let oob = tr
                .graph
                .constant((b_prod * num_segments) as f64, Dtype::I64);
            let oob_b = tr.graph.broadcast(&oob, &[b_prod, n]);
            let masked_idx = tr.graph.select(&valid, &valid_idx, &oob_b);
            let flat_idx = tr.graph.reshape(&masked_idx, vec![b_prod * n]);

            let mut flat_x_shape = vec![b_prod * n];
            flat_x_shape.extend_from_slice(&xper[1..]);
            let flat_x = tr.graph.reshape(&xv, flat_x_shape);
            let mut flat_out_shape = vec![b_prod * num_segments];
            flat_out_shape.extend_from_slice(&xper[1..]);
            let zeros = tr.graph.zeros(&flat_out_shape, xv.dtype);
            let scattered = tr.graph.emit(
                OpKind::Scatter,
                vec![zeros.id, flat_idx.id, flat_x.id],
                flat_out_shape,
                xv.dtype,
            );
            let mut out_shape = prefix;
            out_shape.push(num_segments);
            out_shape.extend_from_slice(&xper[1..]);
            let out = tr.graph.reshape(&scattered, out_shape);
            Ok(BVal { val: out, bdims })
        })
    }

    pub fn searchsorted(&self, values: &Tensor, right: bool) -> Self {
        let eng = match find_engine(&[self, values]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let arr = tr.lift(self)?;
            let vals = tr.lift(values)?;
            let aper = per_shape(&arr);
            if aper.len() != 1 {
                return Err(Error::msg(format!(
                    "searchsorted expects a sorted 1D tensor, got shape {:?}",
                    aper
                )));
            }
            if arr.bdims != 0 {
                return Err(Error::msg(
                    "searchsorted with batched sorted array isn't supported yet",
                ));
            }
            let n = aper[0];
            let v_shape = vals.val.shape.clone();
            let v_numel: usize = v_shape.iter().product::<usize>().max(1);
            if n == 0 {
                return Ok(BVal {
                    val: tr.graph.zeros(&v_shape, Dtype::I32),
                    bdims: vals.bdims,
                });
            }
            let cmp_vals = if vals.val.dtype != arr.val.dtype {
                tr.graph.convert(&vals.val, arr.val.dtype)
            } else {
                vals.val.clone()
            };
            let flat_vals = tr.graph.reshape(&cmp_vals, vec![v_numel]);
            let mut lo = tr.graph.zeros(&[v_numel], Dtype::I32);
            let n_c = tr.graph.constant(n as f64, Dtype::I32);
            let mut hi = tr.graph.broadcast(&n_c, &[v_numel]);
            let one = tr.graph.constant(1.0, Dtype::I32);
            let two = tr.graph.constant(2.0, Dtype::I32);
            let max_idx = tr.graph.constant((n - 1) as f64, Dtype::I32);
            let dir = if right { "LE" } else { "LT" };
            let steps = ((n + 1) as f64).log2().ceil() as usize;
            for _ in 0..steps.max(1) {
                let active = tr.graph.compare("LT", &lo, &hi);
                let sum = tr.graph.ewise("add", lo.clone(), hi.clone())?;
                let mid = tr.graph.ewise("divide", sum, two.clone())?;
                let mid_clamped = tr.graph.ewise("minimum", mid.clone(), max_idx.clone())?;
                let mid_i64 = tr.graph.convert(&mid_clamped, Dtype::I64);
                let a_mid = tr.graph.emit(
                    OpKind::Gather(1),
                    vec![arr.val.id, mid_i64.id],
                    vec![v_numel],
                    arr.val.dtype,
                );
                let go_right = tr.graph.compare(dir, &a_mid, &flat_vals);
                let move_lo = tr.graph.ewise("and", active.clone(), go_right.clone())?;
                let not_right = tr.graph.unary("not", &go_right);
                let move_hi = tr.graph.ewise("and", active, not_right)?;
                let mid_p1 = tr.graph.ewise("add", mid.clone(), one.clone())?;
                lo = tr.graph.select(&move_lo, &mid_p1, &lo);
                hi = tr.graph.select(&move_hi, &mid, &hi);
            }
            let out = tr.graph.reshape(&lo, v_shape);
            Ok(BVal {
                val: out,
                bdims: vals.bdims,
            })
        })
    }

    pub fn unique(&self, size: usize, fill_value: f64) -> Self {
        let dtype = self.dtype();
        let flat = self.flatten();
        let n = flat.shape()[0];
        if n == 0 || size == 0 {
            return Self::full(&[size], fill_value, dtype);
        }
        let sorted = flat.sort();
        let is_first = if n == 1 {
            Self::from_bool(&[true], &[1])
        } else {
            let head = Self::from_bool(&[true], &[1]);
            let diff = sorted
                .slice_axis(0, 1, n)
                .ne_tensor(&sorted.slice_axis(0, 0, n - 1));
            Self::concat(&[&head, &diff], 0)
        };
        let pos = is_first.to_i32().cumsum() - 1.0;
        let oob = Self::scalar_i32(size as i32);
        let dest = Self::where_select(&is_first, &pos, &oob);
        let out = Self::full(&[size], fill_value, dtype);
        out.scatter_set(0, &dest, &sorted)
    }

    pub fn einsum(subscripts: &str, operands: &[&Tensor]) -> Self {
        crate::tensor::einsum::einsum(subscripts, operands)
    }

    pub fn einsum_in(subscripts: &str, operands: &[&Tensor], out_dtype: Dtype) -> Self {
        crate::tensor::einsum::einsum_in(subscripts, operands, out_dtype)
    }

    pub fn cumsum(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("cumsum requires rank >= 1"));
        }
        self.cumsum_axis(rank - 1)
    }

    pub fn cumsum_axis(&self, axis: usize) -> Self {
        self.prefix_scan_axis(axis, ScanOp::Add, "cumsum_axis")
    }

    pub fn cumprod(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("cumprod requires rank >= 1"));
        }
        self.cumprod_axis(rank - 1)
    }

    pub fn cumprod_axis(&self, axis: usize) -> Self {
        self.prefix_scan_axis(axis, ScanOp::Mul, "cumprod_axis")
    }

    pub fn cumlogsumexp(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("cumlogsumexp requires rank >= 1"));
        }
        self.cumlogsumexp_axis(rank - 1)
    }

    pub fn cumlogsumexp_axis(&self, axis: usize) -> Self {
        self.prefix_scan_axis(axis, ScanOp::LogAddExp, "cumlogsumexp_axis")
    }

    fn prefix_scan_axis(&self, axis: usize, op: ScanOp, label: &str) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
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
            if op == ScanOp::LogAddExp && !v.val.dtype.is_float() {
                return Err(Error::msg("cumlogsumexp requires a floating-point tensor"));
            }
            let full_axis = v.bdims + axis;
            let val = blelloch_scan(&mut tr.graph, &v.val, full_axis, op)?;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanOp {
    Add,
    Mul,
    LogAddExp,
}

impl ScanOp {
    fn identity(self) -> f64 {
        match self {
            ScanOp::Add => 0.0,
            ScanOp::Mul => 1.0,
            ScanOp::LogAddExp => f64::NEG_INFINITY,
        }
    }

    fn combine(self, graph: &mut crate::ir::graph::Graph, a: Val, b: Val) -> Result<Val> {
        match self {
            ScanOp::Add => graph.ewise("add", a, b),
            ScanOp::Mul => graph.ewise("multiply", a, b),
            ScanOp::LogAddExp => {
                let m_raw = graph.ewise("maximum", a.clone(), b.clone())?;
                let m = graph.emit(
                    OpKind::StopGrad,
                    vec![m_raw.id],
                    m_raw.shape.clone(),
                    m_raw.dtype,
                );
                let neg_inf = graph.constant(f64::NEG_INFINITY, m.dtype);
                let neg_inf_b = graph.broadcast(&neg_inf, &m.shape);
                let m_neginf = graph.compare("EQ", &m, &neg_inf_b);
                let zero = graph.zeros_like(&m);
                let sa = graph.select(&m_neginf, &zero, &a);
                let sb = graph.select(&m_neginf, &zero, &b);
                let sm = graph.select(&m_neginf, &zero, &m);
                let da = graph.ewise("subtract", sa, sm.clone())?;
                let db = graph.ewise("subtract", sb, sm.clone())?;
                let ea = graph.unary("exponential", &da);
                let eb = graph.unary("exponential", &db);
                let s = graph.ewise("add", ea, eb)?;
                let ls = graph.unary("log", &s);
                let sum = graph.ewise("add", sm, ls)?;
                Ok(graph.select(&m_neginf, &m, &sum))
            }
        }
    }
}

fn extreme_init(dtype: Dtype, largest: bool) -> (&'static str, f64) {
    let reducer = if largest { "maximum" } else { "minimum" };
    let init = match (dtype, largest) {
        (Dtype::I8, true) => i8::MIN as f64,
        (Dtype::I8, false) => i8::MAX as f64,
        (Dtype::I16, true) => i16::MIN as f64,
        (Dtype::I16, false) => i16::MAX as f64,
        (Dtype::I32, true) => i32::MIN as f64,
        (Dtype::I32, false) => i32::MAX as f64,
        (Dtype::I64, true) => (i64::MIN / 2) as f64,
        (Dtype::I64, false) => (i64::MAX / 2) as f64,
        (Dtype::U8, true) => 0.0,
        (Dtype::U8, false) => u8::MAX as f64,
        (Dtype::U32, true) => 0.0,
        (Dtype::U32, false) => u32::MAX as f64,
        (Dtype::I1, true) => 0.0,
        (Dtype::I1, false) => 1.0,
        (_, true) => f64::NEG_INFINITY,
        (_, false) => f64::INFINITY,
    };
    (reducer, init)
}

fn blelloch_scan(
    graph: &mut crate::ir::graph::Graph,
    x: &Val,
    axis: usize,
    op: ScanOp,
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

    let pair_combined = op.combine(graph, even.clone(), odd)?;
    let scanned_pairs = blelloch_scan(graph, &pair_combined, axis, op)?;

    let new_even = if m > 1 {
        let mut z_shape = x.shape.clone();
        z_shape[axis] = 1;
        let id_c = graph.constant(op.identity(), x.dtype);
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
        op.combine(graph, even, shifted)?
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
        let last_out = op.combine(graph, last_in, last_pref)?;
        Ok(graph.emit(
            OpKind::Concat(axis),
            vec![interleaved.id, last_out.id],
            x.shape.clone(),
            x.dtype,
        ))
    }
}

fn one_hot_bval(graph: &mut crate::ir::graph::Graph, v: BVal, depth: usize) -> Result<BVal> {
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
