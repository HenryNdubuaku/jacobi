use super::Tensor;
use crate::error::Error;
use crate::ir::graph::{BVal, Dtype, OpKind, Val, broadcast_shape, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};

impl Tensor {
    pub fn reshape(&self, dims: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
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

    pub fn flatten(&self) -> Self {
        let n: usize = self.shape().iter().product();
        self.reshape(&[n])
    }

    pub fn unsqueeze(&self, axis: usize) -> Self {
        let mut s = self.shape();
        if axis > s.len() {
            return Self::from_error(Error::msg(format!(
                "unsqueeze axis {} out of range for shape {:?}",
                axis, s
            )));
        }
        s.insert(axis, 1);
        self.reshape(&s)
    }

    pub fn squeeze(&self, axis: usize) -> Self {
        let mut s = self.shape();
        if axis >= s.len() || s[axis] != 1 {
            return Self::from_error(Error::msg(format!(
                "cannot squeeze axis {} of shape {:?}",
                axis, s
            )));
        }
        s.remove(axis);
        self.reshape(&s)
    }

    pub fn broadcast_to(&self, target: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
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
    pub fn transpose(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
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
}
