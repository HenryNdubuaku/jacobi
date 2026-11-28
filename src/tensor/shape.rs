use super::Tensor;
use crate::error::Error;
use crate::ir::graph::{BVal, Dtype, OpKind, Val, broadcast_shape, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};

impl Tensor {
    #[track_caller]
    pub fn reshape(&self, dims: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        let dims = dims.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if dims.iter().product::<usize>() != per.iter().product::<usize>() {
                return Err(Error::msg(format!(
                    "reshape from {:?} to {:?} changes element count",
                    per, dims
                )));
            }
            let mut shape: Vec<usize> = v.val.shape[..v.bdims].to_vec();
            shape.extend(&dims);
            let val = tr.graph.reshape(&v.val, shape);
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    #[track_caller]
    pub fn flatten(&self) -> Self {
        let n: usize = self.shape().iter().product();
        self.reshape(&[n])
    }

    #[track_caller]
    pub fn unsqueeze(&self, axis: usize) -> Self {
        let mut s = self.shape();
        if axis > s.len() {
            return Self::from_error(
                Error::msg(format!(
                    "unsqueeze axis {} out of range for shape {:?}",
                    axis, s
                ))
                .with_location(std::panic::Location::caller()),
            );
        }
        s.insert(axis, 1);
        self.reshape(&s)
    }

    #[track_caller]
    pub fn squeeze(&self, axis: usize) -> Self {
        let mut s = self.shape();
        if axis >= s.len() || s[axis] != 1 {
            return Self::from_error(
                Error::msg(format!("cannot squeeze axis {} of shape {:?}", axis, s))
                    .with_location(std::panic::Location::caller()),
            );
        }
        s.remove(axis);
        self.reshape(&s)
    }

    #[track_caller]
    pub fn broadcast_to(&self, target: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        let target = target.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            let checked = broadcast_shape(&per, &target)?;
            if checked != target {
                return Err(Error::msg(format!(
                    "cannot broadcast shape {:?} to {:?}",
                    per, target
                )));
            }
            let prefix = v.val.shape[..v.bdims].to_vec();
            let val = tr.graph.align(&v, &prefix, &target);
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    /// 2D matrix transpose (swaps the last two axes for higher-rank tensors too if `transpose_last2`,
    /// or requires rank 2 for `transpose`).
    #[track_caller]
    pub fn transpose(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if per.len() != 2 {
                return Err(Error::msg(format!(
                    "transpose expects rank 2, got shape {:?} (use permute for higher ranks)",
                    per
                )));
            }
            let k = v.bdims;
            let mut perm: Vec<usize> = (0..k).collect();
            perm.push(k + 1);
            perm.push(k);
            let mut shape: Vec<usize> = v.val.shape[..k].to_vec();
            shape.push(per[1]);
            shape.push(per[0]);
            let val = tr
                .graph
                .emit(OpKind::Transpose(perm), vec![v.val.id], shape, v.val.dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    #[track_caller]
    pub fn permute(&self, axes: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let axes = axes.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            let mut seen = axes.clone();
            seen.sort();
            if seen != (0..per.len()).collect::<Vec<_>>() {
                return Err(Error::msg(format!(
                    "permute axes {:?} must be a permutation of 0..{}",
                    axes,
                    per.len()
                )));
            }
            let k = v.bdims;
            let mut perm: Vec<usize> = (0..k).collect();
            perm.extend(axes.iter().map(|a| k + a));
            let mut shape: Vec<usize> = v.val.shape[..k].to_vec();
            shape.extend(axes.iter().map(|&a| per[a]));
            let val = tr
                .graph
                .emit(OpKind::Transpose(perm), vec![v.val.id], shape, v.val.dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    pub fn reverse(&self, dims: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let dims = dims.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            for &d in &dims {
                if d >= per.len() {
                    return Err(Error::msg(format!(
                        "reverse axis {} out of range for shape {:?}",
                        d, per
                    )));
                }
            }
            let full_dims: Vec<usize> = dims.iter().map(|&d| v.bdims + d).collect();
            let val = tr.graph.emit(
                OpKind::Reverse(full_dims),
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

    pub fn pad(&self, pads: &[(i64, i64)], pad_value: f64) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let pads = pads.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if pads.len() != per.len() {
                return Err(Error::msg(format!(
                    "pad expects {} pairs for shape {:?}, got {}",
                    per.len(),
                    per,
                    pads.len()
                )));
            }
            let mut low = vec![0i64; v.bdims];
            let mut high = vec![0i64; v.bdims];
            let interior = vec![0i64; v.val.shape.len()];
            let mut out_shape = v.val.shape[..v.bdims].to_vec();
            for (d, &(lo, hi)) in pads.iter().enumerate() {
                low.push(lo);
                high.push(hi);
                let dim = per[d] as i64 + lo + hi;
                if dim < 0 {
                    return Err(Error::msg(format!(
                        "pad produces negative dimension {} on axis {}",
                        dim, d
                    )));
                }
                out_shape.push(dim as usize);
            }
            let pv = tr.graph.constant(pad_value, v.val.dtype);
            let val = tr.graph.emit(
                OpKind::Pad {
                    low,
                    high,
                    interior,
                },
                vec![v.val.id, pv.id],
                out_shape,
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn concat(tensors: &[&Tensor], axis: usize) -> Self {
        if tensors.is_empty() {
            return Self::from_error(Error::msg("concat expects at least one tensor"));
        }
        let eng = match find_engine(tensors) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let mut parts = Vec::with_capacity(tensors.len());
            for t in tensors {
                parts.push(tr.lift(t)?);
            }
            let dtype = parts[0].val.dtype;
            if parts.iter().any(|p| p.val.dtype != dtype) {
                return Err(Error::msg("concat expects matching dtypes"));
            }
            let first_per = per_shape(&parts[0]);
            if axis >= first_per.len() {
                return Err(Error::msg(format!(
                    "concat axis {} out of range for shape {:?}",
                    axis, first_per
                )));
            }
            for p in &parts[1..] {
                let per = per_shape(p);
                if per.len() != first_per.len() {
                    return Err(Error::msg(format!(
                        "concat rank mismatch: {:?} vs {:?}",
                        first_per, per
                    )));
                }
                for d in 0..per.len() {
                    if d != axis && per[d] != first_per[d] {
                        return Err(Error::msg(format!(
                            "concat shape mismatch on non-concat axis {}: {:?} vs {:?}",
                            d, first_per, per
                        )));
                    }
                }
            }
            let k = parts.iter().map(|p| p.bdims).max().unwrap();
            let prefix: Vec<usize> = parts
                .iter()
                .find(|p| p.bdims == k)
                .map(|p| p.val.shape[..k].to_vec())
                .unwrap();
            let vals: Vec<Val> = parts
                .iter()
                .map(|p| {
                    let per = per_shape(p);
                    tr.graph.align(p, &prefix, &per)
                })
                .collect();
            let mut shape = vals[0].shape.clone();
            shape[k + axis] = vals.iter().map(|v| v.shape[k + axis]).sum();
            let inputs: Vec<usize> = vals.iter().map(|v| v.id).collect();
            let val = tr
                .graph
                .emit(OpKind::Concat(k + axis), inputs, shape, dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    pub fn stack(tensors: &[&Tensor], axis: usize) -> Self {
        if tensors.is_empty() {
            return Self::from_error(Error::msg("stack expects at least one tensor"));
        }
        let eng = match find_engine(tensors) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let mut parts = Vec::with_capacity(tensors.len());
            for t in tensors {
                parts.push(tr.lift(t)?);
            }
            let dtype = parts[0].val.dtype;
            let first_per = per_shape(&parts[0]);
            if axis > first_per.len() {
                return Err(Error::msg(format!(
                    "stack axis {} out of range for shape {:?}",
                    axis, first_per
                )));
            }
            for p in &parts[1..] {
                if p.val.dtype != dtype {
                    return Err(Error::msg("stack expects matching dtypes"));
                }
                if per_shape(p) != first_per {
                    return Err(Error::msg(format!(
                        "stack expects matching shapes: {:?} vs {:?}",
                        first_per,
                        per_shape(p)
                    )));
                }
            }
            let k = parts.iter().map(|p| p.bdims).max().unwrap();
            let prefix: Vec<usize> = parts
                .iter()
                .find(|p| p.bdims == k)
                .map(|p| p.val.shape[..k].to_vec())
                .unwrap();
            let mut expanded_shape = prefix.clone();
            expanded_shape.extend(&first_per[..axis]);
            expanded_shape.push(1);
            expanded_shape.extend(&first_per[axis..]);

            let vals: Vec<Val> = parts
                .iter()
                .map(|p| {
                    let aligned = tr.graph.align(p, &prefix, &first_per);
                    tr.graph.reshape(&aligned, expanded_shape.clone())
                })
                .collect();
            let mut shape = expanded_shape;
            shape[k + axis] = vals.len();
            let inputs: Vec<usize> = vals.iter().map(|v| v.id).collect();
            let val = tr
                .graph
                .emit(OpKind::Concat(k + axis), inputs, shape, dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    /// Static slice along `axis` (`start..end`).
    pub fn slice_axis(&self, axis: usize, start: usize, end: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "slice axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            if start >= end || end > per[axis] {
                return Err(Error::msg(format!(
                    "invalid slice {}..{} for axis {} of size {}",
                    start, end, axis, per[axis]
                )));
            }
            let full_axis = v.bdims + axis;
            let mut shape = v.val.shape.clone();
            shape[full_axis] = end - start;
            let val = tr.graph.emit(
                OpKind::Slice(full_axis, start, end),
                vec![v.val.id],
                shape,
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    /// Dynamic slice along axis 0 with runtime scalar or 1D vector of start indices and static `size`.
    pub fn dynamic_slice(&self, start: &Tensor, size: usize) -> Self {
        let eng = match find_engine(&[self, start]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            if x.bdims != 0 {
                return Err(Error::msg("dynamic_slice inside vmap isn't supported yet"));
            }
            if x.val.shape.is_empty() {
                return Err(Error::msg("dynamic_slice needs rank >= 1"));
            }
            if size == 0 || size > x.val.shape[0] {
                return Err(Error::msg(format!(
                    "dynamic_slice size {} out of range for leading dim {}",
                    size, x.val.shape[0]
                )));
            }
            let st = tr.lift(start)?;
            if st.bdims != 0 || st.val.shape.len() > 1 {
                return Err(Error::msg(
                    "dynamic_slice start must be a scalar or 1D vector of starts",
                ));
            }
            if let [count] = st.val.shape[..] {
                let idx = tr.graph.convert(&st.val, Dtype::I64);
                let mut shape = vec![count, size];
                shape.extend(&x.val.shape[1..]);
                let val = tr.graph.emit(
                    OpKind::Gather(size),
                    vec![x.val.id, idx.id],
                    shape,
                    x.val.dtype,
                );
                return Ok(BVal { val, bdims: 0 });
            }
            let idx = tr.graph.convert(&st.val, Dtype::I64);
            let iota = tr.graph.emit(OpKind::Iota, vec![], vec![size], Dtype::I32);
            let offsets = tr.graph.convert(&iota, Dtype::I64);
            let indices = tr.graph.ewise("add", offsets, idx)?;
            let mut shape = vec![size];
            shape.extend(&x.val.shape[1..]);
            let val = tr.graph.emit(
                OpKind::Gather(1),
                vec![x.val.id, indices.id],
                shape,
                x.val.dtype,
            );
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Update a slice of `self` in place (functionally) with `update` at dynamic scalar start indices
    /// `starts` (one scalar per axis of `self`). Lowers to `stablehlo.dynamic_update_slice` so XLA
    /// can donate `self`'s buffer in place across `jit` calls (ideal for fixed-shape KV caches).
    pub fn dynamic_update_slice(&self, update: &Tensor, starts: &[&Tensor]) -> Self {
        let mut all = Vec::with_capacity(2 + starts.len());
        all.push(self);
        all.push(update);
        all.extend_from_slice(starts);
        let eng = match find_engine(&all) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let base = tr.lift(self)?;
            let upd = tr.lift(update)?;
            let bper = per_shape(&base);
            let uper = per_shape(&upd);
            if uper.len() != bper.len() {
                return Err(Error::msg(format!(
                    "dynamic_update_slice rank mismatch: base {:?} vs update {:?}",
                    bper, uper
                )));
            }
            if starts.len() != bper.len() {
                return Err(Error::msg(format!(
                    "dynamic_update_slice expects {} start indices for shape {:?}, got {}",
                    bper.len(),
                    bper,
                    starts.len()
                )));
            }
            for (d, (&bs, &us)) in bper.iter().zip(&uper).enumerate() {
                if us > bs {
                    return Err(Error::msg(format!(
                        "dynamic_update_slice update dim {} ({}) exceeds base dim ({})",
                        d, us, bs
                    )));
                }
            }
            if base.bdims != 0 || upd.bdims != 0 {
                return Err(Error::msg(
                    "dynamic_update_slice inside vmap isn't supported yet",
                ));
            }
            let upd_val = if upd.val.dtype != base.val.dtype {
                tr.graph.convert(&upd.val, base.val.dtype)
            } else {
                upd.val.clone()
            };
            let mut ins = Vec::with_capacity(2 + starts.len());
            ins.push(base.val.id);
            ins.push(upd_val.id);
            for s in starts {
                let sv = tr.lift(s)?;
                if !per_shape(&sv).is_empty() || sv.bdims != 0 {
                    return Err(Error::msg(format!(
                        "dynamic_update_slice start index must be scalar, got shape {:?}",
                        per_shape(&sv)
                    )));
                }
                let s_i64 = tr.graph.convert(&sv.val, Dtype::I64);
                ins.push(s_i64.id);
            }
            let val = tr.graph.emit(
                OpKind::DynUpdateSlice,
                ins,
                base.val.shape.clone(),
                base.val.dtype,
            );
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Update a slice of `self` along a single `axis` at dynamic scalar offset `start` (zeros on all other axes).
    pub fn dynamic_update_slice_axis(&self, update: &Tensor, axis: usize, start: &Tensor) -> Self {
        let rank = self.ndim();
        if axis >= rank {
            return Self::from_error(Error::msg(format!(
                "dynamic_update_slice_axis {} out of range for shape {:?}",
                axis,
                self.shape()
            )));
        }
        let zero = Self::constant(0.0, Dtype::I64);
        let starts: Vec<&Tensor> = (0..rank)
            .map(|d| if d == axis { start } else { &zero })
            .collect();
        self.dynamic_update_slice(update, &starts)
    }

    /// Create an `n x n` `f32` identity matrix.
    pub fn eye(n: usize) -> Self {
        if n == 0 {
            return Self::full(&[0, 0], 0.0, Dtype::F32);
        }
        let rows = Self::arange(0.0, n as f64, 1.0).reshape(&[n, 1]);
        let cols = Self::arange(0.0, n as f64, 1.0).reshape(&[1, n]);
        rows.eq_tensor(&cols).where_scalars(1.0, 0.0)
    }

    /// Upper triangular part of a matrix (or batch of matrices along the last two axes).
    /// Elements below the `diagonal`-th diagonal are zeroed.
    pub fn triu(&self, diagonal: isize) -> Self {
        let shape = self.shape();
        if shape.len() < 2 {
            return Self::from_error(Error::msg(format!(
                "triu requires rank >= 2, got shape {:?}",
                shape
            )));
        }
        let m = shape[shape.len() - 2];
        let n = shape[shape.len() - 1];
        let rows = Self::arange(0.0, m as f64, 1.0).reshape(&[m, 1]);
        let cols = Self::arange(0.0, n as f64, 1.0).reshape(&[1, n]);
        let mask = (cols - rows).ge_scalar(diagonal as f64);
        Self::where_select(&mask, self, &self.zeros_like())
    }

    /// Lower triangular part of a matrix (or batch of matrices along the last two axes).
    /// Elements above the `diagonal`-th diagonal are zeroed.
    pub fn tril(&self, diagonal: isize) -> Self {
        let shape = self.shape();
        if shape.len() < 2 {
            return Self::from_error(Error::msg(format!(
                "tril requires rank >= 2, got shape {:?}",
                shape
            )));
        }
        let m = shape[shape.len() - 2];
        let n = shape[shape.len() - 1];
        let rows = Self::arange(0.0, m as f64, 1.0).reshape(&[m, 1]);
        let cols = Self::arange(0.0, n as f64, 1.0).reshape(&[1, n]);
        let mask = (cols - rows).le_scalar(diagonal as f64);
        Self::where_select(&mask, self, &self.zeros_like())
    }

    /// Extract the diagonal of a 2D matrix as a 1D vector, or construct a diagonal 2D matrix from a 1D vector.
    pub fn diag(&self) -> Self {
        let shape = self.shape();
        match shape.as_slice() {
            [n] => {
                let n = *n;
                if n == 0 {
                    return Self::full(&[0, 0], 0.0, self.dtype());
                }
                let rows = Self::arange(0.0, n as f64, 1.0).reshape(&[n, 1]);
                let cols = Self::arange(0.0, n as f64, 1.0).reshape(&[1, n]);
                let mask = rows.eq_tensor(&cols);
                let zeros = Self::full(&[n, n], 0.0, self.dtype());
                Self::where_select(&mask, &self.unsqueeze(1), &zeros)
            }
            [m, n] => {
                let k = (*m).min(*n);
                if k == 0 {
                    return Self::full(&[0], 0.0, self.dtype());
                }
                let idx = (Self::arange(0.0, k as f64, 1.0) * ((*n + 1) as f64)).to_i64();
                self.flatten().take(&idx)
            }
            _ => Self::from_error(Error::msg(format!(
                "diag expects a 1D or 2D tensor, got shape {:?}",
                shape
            ))),
        }
    }

    /// Split tensor into up to `chunks` contiguous slices along `axis`.
    pub fn chunk(&self, chunks: usize, axis: usize) -> Vec<Self> {
        let shape = self.shape();
        if chunks == 0 {
            return vec![Self::from_error(Error::msg("chunk count must be positive"))];
        }
        if axis >= shape.len() {
            return vec![Self::from_error(Error::msg(format!(
                "chunk axis {} out of range for shape {:?}",
                axis, shape
            )))];
        }
        let dim = shape[axis];
        let step = dim.div_ceil(chunks);
        let mut out = Vec::new();
        let mut start = 0;
        while start < dim {
            let end = (start + step).min(dim);
            out.push(self.slice_axis(axis, start, end));
            start = end;
        }
        out
    }

    /// Split tensor into slices with explicit `sizes` along `axis`.
    pub fn split(&self, sizes: &[usize], axis: usize) -> Vec<Self> {
        let shape = self.shape();
        if axis >= shape.len() {
            return vec![Self::from_error(Error::msg(format!(
                "split axis {} out of range for shape {:?}",
                axis, shape
            )))];
        }
        let total: usize = sizes.iter().sum();
        if total != shape[axis] {
            return vec![Self::from_error(Error::msg(format!(
                "split sizes {:?} sum to {}, expected axis {} size {}",
                sizes, total, axis, shape[axis]
            )))];
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut start = 0;
        for &sz in sizes {
            out.push(self.slice_axis(axis, start, start + sz));
            start += sz;
        }
        out
    }

    /// Tile/repeat tensor `repeats[d]` times along each dimension (PyTorch `Tensor::repeat` semantics).
    pub fn repeat(&self, repeats: &[usize]) -> Self {
        let shape = self.shape();
        if repeats.len() < shape.len() {
            return Self::from_error(Error::msg(format!(
                "repeat expects at least {} dimensions for shape {:?}, got {}",
                shape.len(),
                shape,
                repeats.len()
            )));
        }
        let mut cur = self.clone();
        let mut cur_shape = shape;
        while cur_shape.len() < repeats.len() {
            cur = cur.unsqueeze(0);
            cur_shape.insert(0, 1);
        }
        for (d, &r) in repeats.iter().enumerate() {
            if r == 0 {
                return Self::from_error(Error::msg("repeat count must be positive"));
            }
            if r == 1 {
                continue;
            }
            let dim_size = cur_shape[d];
            let mut expanded = cur_shape.clone();
            expanded.insert(d, 1);
            let mut bcast = expanded.clone();
            bcast[d] = r;
            cur_shape[d] = r * dim_size;
            cur = cur
                .reshape(&expanded)
                .broadcast_to(&bcast)
                .reshape(&cur_shape);
        }
        cur
    }

    /// Repeat each element along `axis` `repeats` times consecutively (PyTorch `repeat_interleave` / NumPy `repeat`).
    pub fn repeat_interleave(&self, repeats: usize, axis: usize) -> Self {
        let shape = self.shape();
        if axis >= shape.len() {
            return Self::from_error(Error::msg(format!(
                "repeat_interleave axis {} out of range for shape {:?}",
                axis, shape
            )));
        }
        if repeats == 0 {
            return Self::from_error(Error::msg("repeat_interleave count must be positive"));
        }
        if repeats == 1 {
            return self.clone();
        }
        let mut expanded = shape.clone();
        expanded.insert(axis + 1, 1);
        let mut bcast = expanded.clone();
        bcast[axis + 1] = repeats;
        let mut out_shape = shape;
        out_shape[axis] *= repeats;
        self.reshape(&expanded)
            .broadcast_to(&bcast)
            .reshape(&out_shape)
    }

    /// Circularly shift elements along `axis` by `shift` positions.
    pub fn roll(&self, shift: isize, axis: usize) -> Self {
        let shape = self.shape();
        if axis >= shape.len() {
            return Self::from_error(Error::msg(format!(
                "roll axis {} out of range for shape {:?}",
                axis, shape
            )));
        }
        let n = shape[axis];
        if n <= 1 {
            return self.clone();
        }
        let s = ((shift % n as isize) + n as isize) as usize % n;
        if s == 0 {
            return self.clone();
        }
        let tail = self.slice_axis(axis, n - s, n);
        let head = self.slice_axis(axis, 0, n - s);
        Self::concat(&[&tail, &head], axis)
    }
}
