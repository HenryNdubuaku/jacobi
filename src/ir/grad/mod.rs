mod control;
mod dot;
mod ops;

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};

use crate::error::Result;
use crate::ir::graph::{Dtype, FftKind, Graph, OpKind, Val};

pub(crate) const FP8_GRAD_INV_SCALE: f64 = 1.0 / 256.0;

pub(super) type SliceCot = (usize, usize, usize, Val);

thread_local! {
    pub(super) static DEFER_FP8_GRAD_UNSCALE: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn with_deferred_fp8_grad_unscale<R>(f: impl FnOnce() -> R) -> R {
    let prev = DEFER_FP8_GRAD_UNSCALE.with(|c| {
        let old = c.get();
        c.set(true);
        old
    });
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            DEFER_FP8_GRAD_UNSCALE.with(|c| c.set(self.0));
        }
    }
    let _guard = Reset(prev);
    f()
}

impl Graph {
    pub fn backward(&mut self, y: &Val, targets: &[Val], seed: Val) -> Result<Vec<Val>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let mut cot: HashMap<usize, Val> = HashMap::new();
        let mut while_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut remat_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut custom_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut case_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut fft_cots: HashMap<usize, (Option<Val>, Option<Val>)> = HashMap::new();
        let mut slice_cots: HashMap<usize, Vec<SliceCot>> = HashMap::new();
        cot.insert(y.id, seed);
        let stop = targets.iter().map(|t| t.id).min().unwrap();
        if y.id > stop {
            for id in (stop + 1..=y.id).rev() {
                if let Some(cots) = while_cots.remove(&id) {
                    for (input_id, mut contribution) in self.vjp_checkpointed_while(id, &cots)? {
                        let merged = match cot.remove(&input_id) {
                            Some(mut prev) => {
                                if contribution.dtype == Dtype::F8E5M2
                                    && prev.dtype != Dtype::F8E5M2
                                    && DEFER_FP8_GRAD_UNSCALE.with(|c| c.get())
                                {
                                    let bf16 = self.convert(&contribution, Dtype::BF16);
                                    let inv_c = self.constant(FP8_GRAD_INV_SCALE, Dtype::BF16);
                                    let inv_s = self.broadcast(&inv_c, &bf16.shape);
                                    contribution = self.ewise("multiply", bf16, inv_s)?;
                                }
                                if prev.dtype != contribution.dtype {
                                    let target = if prev.dtype == Dtype::F64
                                        || contribution.dtype == Dtype::F64
                                    {
                                        Dtype::F64
                                    } else if prev.dtype == Dtype::F32
                                        || contribution.dtype == Dtype::F32
                                    {
                                        Dtype::F32
                                    } else {
                                        Dtype::BF16
                                    };
                                    if prev.dtype != target {
                                        prev = self.convert(&prev, target);
                                    }
                                    if contribution.dtype != target {
                                        contribution = self.convert(&contribution, target);
                                    }
                                }
                                self.ewise("add", prev, contribution)?
                            }
                            None => contribution,
                        };
                        cot.insert(input_id, merged);
                    }
                    continue;
                }
                if let Some(cots) = remat_cots.remove(&id) {
                    for (input_id, contribution) in self.vjp_remat(id, &cots)? {
                        let merged = match cot.remove(&input_id) {
                            Some(prev) => self.ewise("add", prev, contribution)?,
                            None => contribution,
                        };
                        cot.insert(input_id, merged);
                    }
                    continue;
                }
                if let Some(cots) = custom_cots.remove(&id) {
                    for (input_id, contribution) in self.vjp_custom(id, &cots)? {
                        let merged = match cot.remove(&input_id) {
                            Some(prev) => self.ewise("add", prev, contribution)?,
                            None => contribution,
                        };
                        cot.insert(input_id, merged);
                    }
                    continue;
                }
                if let Some(cots) = case_cots.remove(&id) {
                    for (input_id, contribution) in self.vjp_case(id, &cots)? {
                        let merged = match cot.remove(&input_id) {
                            Some(prev) => self.ewise("add", prev, contribution)?,
                            None => contribution,
                        };
                        cot.insert(input_id, merged);
                    }
                    continue;
                }
                if let Some((g_re, g_im)) = fft_cots.remove(&id) {
                    for (input_id, contribution) in self.vjp_fft(id, g_re, g_im)? {
                        let merged = match cot.remove(&input_id) {
                            Some(prev) => self.ewise("add", prev, contribution)?,
                            None => contribution,
                        };
                        cot.insert(input_id, merged);
                    }
                    continue;
                }
                if let Some(slices) = slice_cots.remove(&id) {
                    let contribution = self.assemble_slice_cots(id, slices)?;
                    let merged = self.merge_cot_val(cot.remove(&id), contribution)?;
                    cot.insert(id, merged);
                }
                let Some(g) = cot.get(&id).cloned() else {
                    continue;
                };
                if let OpKind::Slice(dim, start, limit) = self.nodes[id].kind {
                    let parent = self.nodes[id].inputs[0];
                    slice_cots
                        .entry(parent)
                        .or_default()
                        .push((dim, start, limit, g));
                    continue;
                }
                if let OpKind::Proj(k) = self.nodes[id].kind {
                    let parent = self.nodes[id].inputs[0];
                    if matches!(
                        self.nodes[parent].kind,
                        OpKind::While {
                            checkpoint: Some(_),
                            ..
                        }
                    ) {
                        let entry = while_cots.entry(parent).or_default();
                        let merged = match entry.remove(&k) {
                            Some(prev) => self.ewise("add", prev, g)?,
                            None => g,
                        };
                        entry.insert(k, merged);
                        continue;
                    }
                    if matches!(self.nodes[parent].kind, OpKind::Remat { .. }) {
                        let entry = remat_cots.entry(parent).or_default();
                        let merged = match entry.remove(&k) {
                            Some(prev) => self.ewise("add", prev, g)?,
                            None => g,
                        };
                        entry.insert(k, merged);
                        continue;
                    }
                    if matches!(self.nodes[parent].kind, OpKind::CustomVjp { .. }) {
                        let entry = custom_cots.entry(parent).or_default();
                        let merged = match entry.remove(&k) {
                            Some(prev) => self.ewise("add", prev, g)?,
                            None => g,
                        };
                        entry.insert(k, merged);
                        continue;
                    }
                    if matches!(self.nodes[parent].kind, OpKind::Case { .. }) {
                        let entry = case_cots.entry(parent).or_default();
                        let merged = match entry.remove(&k) {
                            Some(prev) => self.ewise("add", prev, g)?,
                            None => g,
                        };
                        entry.insert(k, merged);
                        continue;
                    }
                    if matches!(
                        self.nodes[parent].kind,
                        OpKind::Fft {
                            kind: FftKind::Fft | FftKind::Ifft | FftKind::Rfft,
                            ..
                        }
                    ) {
                        let entry = fft_cots.entry(parent).or_insert((None, None));
                        if k == 0 {
                            entry.0 = Some(match entry.0.take() {
                                Some(prev) => self.ewise("add", prev, g)?,
                                None => g,
                            });
                        } else {
                            entry.1 = Some(match entry.1.take() {
                                Some(prev) => self.ewise("add", prev, g)?,
                                None => g,
                            });
                        }
                        continue;
                    }
                }
                for (input_id, contribution) in self.vjp(id, &g)? {
                    let merged = self.merge_cot_val(cot.remove(&input_id), contribution)?;
                    cot.insert(input_id, merged);
                }
            }
        }
        let mut remaining_slices: Vec<(usize, Vec<SliceCot>)> = slice_cots.into_iter().collect();
        remaining_slices.sort_by_key(|(parent_id, _)| *parent_id);
        for (parent_id, slices) in remaining_slices {
            let contribution = self.assemble_slice_cots(parent_id, slices)?;
            let merged = self.merge_cot_val(cot.remove(&parent_id), contribution)?;
            cot.insert(parent_id, merged);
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

    pub(super) fn merge_cot_val(
        &mut self,
        prev: Option<Val>,
        mut contribution: Val,
    ) -> Result<Val> {
        match prev {
            Some(mut prev) => {
                if prev.dtype != contribution.dtype {
                    let target = if prev.dtype == Dtype::F64 || contribution.dtype == Dtype::F64 {
                        Dtype::F64
                    } else if prev.dtype == Dtype::F32 || contribution.dtype == Dtype::F32 {
                        Dtype::F32
                    } else {
                        Dtype::BF16
                    };
                    if prev.dtype != target {
                        prev = self.convert(&prev, target);
                    }
                    if contribution.dtype != target {
                        contribution = self.convert(&contribution, target);
                    }
                }
                self.ewise("add", prev, contribution)
            }
            None => Ok(contribution),
        }
    }

    pub(super) fn assemble_slice_cots(
        &mut self,
        parent_id: usize,
        slices: Vec<SliceCot>,
    ) -> Result<Val> {
        let in_shape = self.nodes[parent_id].shape.clone();
        let mut by_dim: BTreeMap<usize, Vec<(usize, usize, Val)>> = BTreeMap::new();
        for (dim, start, limit, g) in slices {
            by_dim.entry(dim).or_default().push((start, limit, g));
        }
        let mut total: Option<Val> = None;
        for (dim, mut segs) in by_dim {
            let mut target_dt = segs[0].2.dtype;
            for (_, _, g) in &segs[1..] {
                if g.dtype != target_dt {
                    target_dt = if target_dt == Dtype::F64 || g.dtype == Dtype::F64 {
                        Dtype::F64
                    } else if target_dt == Dtype::F32 || g.dtype == Dtype::F32 {
                        Dtype::F32
                    } else {
                        Dtype::BF16
                    };
                }
            }
            for (_, _, g) in &mut segs {
                if g.dtype != target_dt {
                    *g = self.convert(g, target_dt);
                }
            }
            segs.sort_by_key(|(start, limit, _)| (*start, *limit));
            let mut layers: Vec<Vec<(usize, usize, Val)>> = Vec::new();
            for (start, limit, g) in segs {
                let mut placed = false;
                for layer in &mut layers {
                    if layer
                        .last()
                        .map(|&(_, last_end, _)| last_end <= start)
                        .unwrap_or(true)
                    {
                        layer.push((start, limit, g.clone()));
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    layers.push(vec![(start, limit, g)]);
                }
            }
            let dim_len = in_shape[dim];
            for layer in layers {
                let mut parts: Vec<usize> = Vec::new();
                let mut cursor = 0usize;
                for (start, limit, g) in layer {
                    if start > cursor {
                        let mut z_shape = in_shape.clone();
                        z_shape[dim] = start - cursor;
                        parts.push(self.zeros(&z_shape, target_dt).id);
                    }
                    parts.push(g.id);
                    cursor = limit;
                }
                if cursor < dim_len {
                    let mut z_shape = in_shape.clone();
                    z_shape[dim] = dim_len - cursor;
                    parts.push(self.zeros(&z_shape, target_dt).id);
                }
                let assembled = if parts.len() == 1 {
                    let id = parts[0];
                    Val {
                        id,
                        shape: in_shape.clone(),
                        dtype: target_dt,
                    }
                } else {
                    self.emit(OpKind::Concat(dim), parts, in_shape.clone(), target_dt)
                };
                total = Some(self.merge_cot_val(total, assembled)?);
            }
        }
        Ok(total.unwrap())
    }

    pub(super) fn vjp_fft(
        &mut self,
        id: usize,
        g_re: Option<Val>,
        g_im: Option<Val>,
    ) -> Result<Vec<(usize, Val)>> {
        let node = self.nodes[id].clone();
        let OpKind::Fft { kind, length } = node.kind else {
            unreachable!();
        };
        let dt = node.dtype;
        let out_shape = node.shape.clone();
        let du = g_re.unwrap_or_else(|| self.zeros(&out_shape, dt));
        let dv = g_im.unwrap_or_else(|| self.zeros(&out_shape, dt));
        match kind {
            FftKind::Fft | FftKind::Ifft => {
                let neg_dv = self.unary("negate", &dv);
                let f = self.emit(
                    OpKind::Fft { kind, length },
                    vec![du.id, neg_dv.id],
                    out_shape.clone(),
                    dt,
                );
                let da = self.emit(OpKind::Proj(0), vec![f.id], out_shape.clone(), dt);
                let f_im = self.emit(OpKind::Proj(1), vec![f.id], out_shape, dt);
                let db = self.unary("negate", &f_im);
                Ok(vec![(node.inputs[0], da), (node.inputs[1], db)])
            }
            FftKind::Rfft => {
                let n = length;
                let m = n / 2 + 1;
                let mut scales = vec![0.5_f64; m];
                scales[0] = 1.0;
                if n % 2 == 0 {
                    scales[m - 1] = 1.0;
                }
                let s_vec = self.emit(OpKind::DenseConst(scales), vec![], vec![m], dt);
                let du_s = self.ewise("multiply", du, s_vec.clone())?;
                let dv_s = self.ewise("multiply", dv, s_vec)?;
                let x_shape = self.nodes[node.inputs[0]].shape.clone();
                let inv = self.emit(
                    OpKind::Fft {
                        kind: FftKind::Irfft,
                        length: n,
                    },
                    vec![du_s.id, dv_s.id],
                    x_shape,
                    dt,
                );
                let n_c = self.constant(n as f64, dt);
                let dx = self.ewise("multiply", inv, n_c)?;
                Ok(vec![(node.inputs[0], dx)])
            }
            FftKind::Irfft => unreachable!("Irfft is single-output"),
        }
    }

    pub(super) fn mask_scatter_gather_oob(
        &mut self,
        idx: &Val,
        dim: usize,
        gathered: &Val,
    ) -> Result<Val> {
        let zero_i = self.constant(0.0, idx.dtype);
        let zero_b = self.broadcast(&zero_i, &idx.shape);
        let dim_i = self.constant(dim as f64, idx.dtype);
        let dim_b = self.broadcast(&dim_i, &idx.shape);
        let ge0 = self.compare("GE", idx, &zero_b);
        let lt_d = self.compare("LT", idx, &dim_b);
        let valid = self.ewise("and", ge0, lt_d)?;
        let valid_b = self.broadcast_along(&valid, &gathered.shape, vec![0]);
        let zeros = self.zeros_like(gathered);
        Ok(self.select(&valid_b, gathered, &zeros))
    }
}
