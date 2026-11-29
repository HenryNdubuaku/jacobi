use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::{Error, Result};
use crate::ir::graph::{CheckpointedLoop, Dtype, FftKind, Graph, OpKind, Precision, Val};

pub(crate) const FP8_GRAD_INV_SCALE: f64 = 1.0 / 256.0;

type SliceCot = (usize, usize, usize, Val);

thread_local! {
    static DEFER_FP8_GRAD_UNSCALE: Cell<bool> = const { Cell::new(false) };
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

    fn merge_cot_val(&mut self, prev: Option<Val>, mut contribution: Val) -> Result<Val> {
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

    fn assemble_slice_cots(&mut self, parent_id: usize, slices: Vec<SliceCot>) -> Result<Val> {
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

    fn vjp_checkpointed_while(
        &mut self,
        w_id: usize,
        cots: &HashMap<usize, Val>,
    ) -> Result<Vec<(usize, Val)>> {
        let (fwd_iter_args, fwd_inputs, cp): (Vec<usize>, Vec<usize>, CheckpointedLoop) =
            match &self.nodes[w_id].kind {
                OpKind::While {
                    iter_args,
                    checkpoint: Some(cp),
                    ..
                } => (
                    iter_args.clone(),
                    self.nodes[w_id].inputs.clone(),
                    (**cp).clone(),
                ),
                _ => {
                    return Err(Error::msg(
                        "differentiating across an uncheckpointed while loop isn't supported",
                    ));
                }
            };

        let steps = cp.steps;
        let m = cp.state_count;
        let compute_body = cp.compute_body;
        let compute_results = cp.compute_results;

        let body_set: HashSet<usize> = compute_body.iter().copied().collect();
        let iter_set: HashSet<usize> = fwd_iter_args.iter().copied().collect();

        let mut outer_seen = HashSet::new();
        let mut outer_ids: Vec<usize> = Vec::new();
        let excluded: HashSet<usize> = body_set
            .iter()
            .copied()
            .filter(|&id| !matches!(self.nodes[id].kind, OpKind::Input))
            .chain(iter_set.iter().copied())
            .collect();
        for &nid in &compute_body {
            Self::collect_node_externals(
                &self.nodes,
                nid,
                &excluded,
                true,
                &mut outer_seen,
                &mut outer_ids,
            );
        }
        for &rid in &compute_results {
            if !excluded.contains(&rid)
                && self.nodes[rid].dtype.is_float()
                && outer_seen.insert(rid)
            {
                outer_ids.push(rid);
            }
        }

        let mut tape_vals: Vec<Val> = Vec::with_capacity(m);
        for i in 0..m {
            let tape_slot = 1 + m + i;
            let tnode = &self.nodes[fwd_iter_args[tape_slot]];
            let tv = self.emit(
                OpKind::Proj(tape_slot),
                vec![w_id],
                tnode.shape.clone(),
                tnode.dtype,
            );
            tape_vals.push(tv);
        }
        let rng_tape_val = cp.rng_tape_idx.map(|slot| {
            let tnode = &self.nodes[fwd_iter_args[slot]];
            self.emit(
                OpKind::Proj(slot),
                vec![w_id],
                tnode.shape.clone(),
                tnode.dtype,
            )
        });

        let float_state_indices: Vec<usize> = (0..m)
            .filter(|&i| self.nodes[fwd_iter_args[1 + i]].dtype.is_float())
            .collect();

        let rev_limit = self.constant(steps as f64, Dtype::I64);
        let rev_counter_init = self.constant(0.0, Dtype::I64);
        let mut g_state_inits: Vec<Val> = Vec::with_capacity(float_state_indices.len());
        for &i in &float_state_indices {
            let slot = 1 + i;
            let st_val = self.val(fwd_iter_args[slot]);
            let g0 = match cots.get(&slot) {
                Some(g) => g.clone(),
                None => self.zeros_like(&st_val),
            };
            g_state_inits.push(g0);
        }
        let fp8_grad_acc_enabled =
            std::env::var("JACOBI_FP8_GRAD_ACC").ok().as_deref() != Some("0");
        let mut g_outer_inits: Vec<Val> = Vec::with_capacity(outer_ids.len());
        let mut outer_fp8_scaled: Vec<bool> = Vec::with_capacity(outer_ids.len());
        for &oid in &outer_ids {
            let ov = self.val(oid);
            let numel: usize = ov.shape.iter().product::<usize>().max(1);
            let use_fp8_acc =
                fp8_grad_acc_enabled && ov.dtype.is_fp8_or_fp4() && numel >= 16_777_216;
            let acc_dt = if use_fp8_acc {
                Dtype::F8E5M2
            } else if ov.dtype.is_fp8_or_fp4() {
                Dtype::BF16
            } else {
                ov.dtype
            };
            g_outer_inits.push(self.zeros(&ov.shape, acc_dt));
            outer_fp8_scaled.push(use_fp8_acc);
        }

        let rev_body_start = self.nodes.len();
        self.push_scope();
        let rev_counter_arg = self.emit(OpKind::IterArg, vec![], vec![], Dtype::I64);
        let mut g_state_args: Vec<Val> = Vec::with_capacity(float_state_indices.len());
        for g0 in &g_state_inits {
            g_state_args.push(self.emit(OpKind::IterArg, vec![], g0.shape.clone(), g0.dtype));
        }
        let mut g_outer_args: Vec<Val> = Vec::with_capacity(outer_ids.len());
        for g0 in &g_outer_inits {
            g_outer_args.push(self.emit(OpKind::IterArg, vec![], g0.shape.clone(), g0.dtype));
        }

        let last_step = self.constant((steps - 1) as f64, Dtype::I64);
        let fwd_k = self.ewise("subtract", last_step, rev_counter_arg.clone())?;
        let fwd_k_1d = self.reshape(&fwd_k, vec![1]);

        let mut s_k_vals: Vec<Val> = Vec::with_capacity(m);
        for i in 0..m {
            let st_node = self.nodes[fwd_iter_args[1 + i]].clone();
            let mut gathered_shape = vec![1];
            gathered_shape.extend_from_slice(&st_node.shape);
            let gathered = self.emit(
                OpKind::Gather(1),
                vec![tape_vals[i].id, fwd_k_1d.id],
                gathered_shape,
                st_node.dtype,
            );
            let s_k = self.reshape(&gathered, st_node.shape);
            s_k_vals.push(s_k);
        }
        let rng_k_val = rng_tape_val.as_ref().map(|rt| {
            let gathered = self.emit(
                OpKind::Gather(1),
                vec![rt.id, fwd_k_1d.id],
                vec![1, 2],
                Dtype::U32,
            );
            self.reshape(&gathered, vec![2])
        });

        let mut remap: HashMap<usize, usize> = HashMap::new();
        remap.insert(fwd_iter_args[0], fwd_k.id);
        for i in 0..m {
            remap.insert(fwd_iter_args[1 + i], s_k_vals[i].id);
        }
        if let (Some(rng_slot), Some(rk)) = (cp.rng_iter_idx, rng_k_val) {
            remap.insert(fwd_iter_args[rng_slot], rk.id);
        }

        let mut remat_ids: Vec<usize> = Vec::with_capacity(compute_body.len());
        for &old_id in &compute_body {
            if matches!(self.nodes[old_id].kind, OpKind::While { .. }) {
                self.pop_scope();
                return Err(Error::msg(
                    "nested compiled while loops inside checkpointed for_loop VJP aren't supported yet",
                ));
            }
            let before = self.nodes.len();
            let new_id = self.clone_subgraph_node(old_id, &mut remap);
            if new_id >= before {
                remat_ids.push(new_id);
            }
        }

        let mut step_cot: HashMap<usize, Val> = HashMap::new();
        let mut step_remat_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut step_custom_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut step_case_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut step_fft_cots: HashMap<usize, (Option<Val>, Option<Val>)> = HashMap::new();
        let mut step_slice_cots: HashMap<usize, Vec<SliceCot>> = HashMap::new();
        for (pos, &i) in float_state_indices.iter().enumerate() {
            let old_res = compute_results[i];
            let new_res = *remap.get(&old_res).unwrap_or(&old_res);
            let g_in = g_state_args[pos].clone();
            let merged = match step_cot.remove(&new_res) {
                Some(prev) => self.ewise("add", prev, g_in)?,
                None => g_in,
            };
            step_cot.insert(new_res, merged);
        }
        for &nid in remat_ids.iter().rev() {
            if let Some(rc) = step_remat_cots.remove(&nid) {
                for (input_id, contribution) in self.vjp_remat(nid, &rc)? {
                    let merged = match step_cot.remove(&input_id) {
                        Some(prev) => self.ewise("add", prev, contribution)?,
                        None => contribution,
                    };
                    step_cot.insert(input_id, merged);
                }
                continue;
            }
            if let Some(cc) = step_custom_cots.remove(&nid) {
                for (input_id, contribution) in self.vjp_custom_with_remap(nid, &cc, &remap)? {
                    let merged = match step_cot.remove(&input_id) {
                        Some(prev) => self.ewise("add", prev, contribution)?,
                        None => contribution,
                    };
                    step_cot.insert(input_id, merged);
                }
                continue;
            }
            if let Some(cc) = step_case_cots.remove(&nid) {
                for (input_id, contribution) in self.vjp_case(nid, &cc)? {
                    let merged = match step_cot.remove(&input_id) {
                        Some(prev) => self.ewise("add", prev, contribution)?,
                        None => contribution,
                    };
                    step_cot.insert(input_id, merged);
                }
                continue;
            }
            if let Some((gre, gim)) = step_fft_cots.remove(&nid) {
                for (input_id, contribution) in self.vjp_fft(nid, gre, gim)? {
                    let merged = match step_cot.remove(&input_id) {
                        Some(prev) => self.ewise("add", prev, contribution)?,
                        None => contribution,
                    };
                    step_cot.insert(input_id, merged);
                }
                continue;
            }
            if let Some(slices) = step_slice_cots.remove(&nid) {
                let contribution = self.assemble_slice_cots(nid, slices)?;
                let merged = self.merge_cot_val(step_cot.remove(&nid), contribution)?;
                step_cot.insert(nid, merged);
            }
            let Some(g) = step_cot.get(&nid).cloned() else {
                continue;
            };
            if let OpKind::Slice(dim, start, limit) = self.nodes[nid].kind {
                let parent = self.nodes[nid].inputs[0];
                step_slice_cots
                    .entry(parent)
                    .or_default()
                    .push((dim, start, limit, g));
                continue;
            }
            if let OpKind::Proj(k) = self.nodes[nid].kind {
                let parent = self.nodes[nid].inputs[0];
                if matches!(self.nodes[parent].kind, OpKind::Remat { .. }) {
                    let entry = step_remat_cots.entry(parent).or_default();
                    let merged = match entry.remove(&k) {
                        Some(prev) => self.ewise("add", prev, g)?,
                        None => g,
                    };
                    entry.insert(k, merged);
                    continue;
                }
                if matches!(self.nodes[parent].kind, OpKind::CustomVjp { .. }) {
                    let entry = step_custom_cots.entry(parent).or_default();
                    let merged = match entry.remove(&k) {
                        Some(prev) => self.ewise("add", prev, g)?,
                        None => g,
                    };
                    entry.insert(k, merged);
                    continue;
                }
                if matches!(self.nodes[parent].kind, OpKind::Case { .. }) {
                    let entry = step_case_cots.entry(parent).or_default();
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
                    let entry = step_fft_cots.entry(parent).or_insert((None, None));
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
            for (input_id, contribution) in self.vjp(nid, &g)? {
                let merged = self.merge_cot_val(step_cot.remove(&input_id), contribution)?;
                step_cot.insert(input_id, merged);
            }
        }
        let mut rem_step_slices: Vec<(usize, Vec<SliceCot>)> =
            step_slice_cots.into_iter().collect();
        rem_step_slices.sort_by_key(|(pid, _)| *pid);
        for (pid, slices) in rem_step_slices {
            let contribution = self.assemble_slice_cots(pid, slices)?;
            let merged = self.merge_cot_val(step_cot.remove(&pid), contribution)?;
            step_cot.insert(pid, merged);
        }

        let one = self.constant(1.0, Dtype::I64);
        let next_rev_counter = self.ewise("add", rev_counter_arg.clone(), one)?;

        let mut rev_results: Vec<usize> = vec![next_rev_counter.id];
        for (pos, &i) in float_state_indices.iter().enumerate() {
            let next_g = match step_cot.get(&s_k_vals[i].id) {
                Some(v) => {
                    let target_dt = g_state_args[pos].dtype;
                    if v.dtype != target_dt && target_dt.is_float() && !target_dt.is_fp8_or_fp4() {
                        self.convert(v, target_dt)
                    } else {
                        v.clone()
                    }
                }
                None => self.zeros_like(&g_state_args[pos]),
            };
            rev_results.push(next_g.id);
        }
        const FP8_GRAD_SCALE: f64 = 256.0;
        const FP8_GRAD_INV_SCALE: f64 = 1.0 / 256.0;
        for (j, &oid) in outer_ids.iter().enumerate() {
            let next_g = match step_cot.get(&oid) {
                Some(contrib) => {
                    let target_dt = g_outer_args[j].dtype;
                    if outer_fp8_scaled[j] {
                        if let Some(scatters) = self.extract_zero_scatters(contrib.id) {
                            let mut cur = g_outer_args[j].clone();
                            for (idx_id, upd_id) in scatters {
                                let upd = self.val(upd_id);
                                let old_f8 = self.emit(
                                    OpKind::Gather(1),
                                    vec![cur.id, idx_id],
                                    upd.shape.clone(),
                                    Dtype::F8E5M2,
                                );
                                let old_bf16 = self.convert(&old_f8, Dtype::BF16);
                                let inv_c = self.constant(FP8_GRAD_INV_SCALE, Dtype::BF16);
                                let inv_s = self.broadcast(&inv_c, &upd.shape);
                                let old_unscaled = self.ewise("multiply", old_bf16, inv_s)?;
                                let upd_bf16 = if upd.dtype != Dtype::BF16 {
                                    self.convert(&upd, Dtype::BF16)
                                } else {
                                    upd
                                };
                                let sum_bf16 = self.ewise("add", old_unscaled, upd_bf16)?;
                                let s_c = self.constant(FP8_GRAD_SCALE, Dtype::BF16);
                                let s = self.broadcast(&s_c, &sum_bf16.shape);
                                let scaled = self.ewise("multiply", sum_bf16, s)?;
                                let lim = Dtype::F8E5M2.max_finite();
                                let lo_c = self.constant(-lim, Dtype::BF16);
                                let lo = self.broadcast(&lo_c, &scaled.shape);
                                let hi_c = self.constant(lim, Dtype::BF16);
                                let hi = self.broadcast(&hi_c, &scaled.shape);
                                let above_lo = self.ewise("maximum", scaled, lo)?;
                                let clamped = self.ewise("minimum", above_lo, hi)?;
                                let new_f8 = self.convert(&clamped, Dtype::F8E5M2);
                                cur = self.emit(
                                    OpKind::ScatterSet,
                                    vec![cur.id, idx_id, new_f8.id],
                                    cur.shape.clone(),
                                    Dtype::F8E5M2,
                                );
                            }
                            cur
                        } else {
                            let old_bf16 = self.convert(&g_outer_args[j], Dtype::BF16);
                            let inv_c = self.constant(FP8_GRAD_INV_SCALE, Dtype::BF16);
                            let inv_s = self.broadcast(&inv_c, &old_bf16.shape);
                            let old_unscaled = self.ewise("multiply", old_bf16, inv_s)?;
                            let c_bf16 = if contrib.dtype != Dtype::BF16 {
                                self.convert(contrib, Dtype::BF16)
                            } else {
                                contrib.clone()
                            };
                            let sum_bf16 = self.ewise("add", old_unscaled, c_bf16)?;
                            let s_c = self.constant(FP8_GRAD_SCALE, Dtype::BF16);
                            let s = self.broadcast(&s_c, &sum_bf16.shape);
                            let scaled = self.ewise("multiply", sum_bf16, s)?;
                            let lim = Dtype::F8E5M2.max_finite();
                            let lo_c = self.constant(-lim, Dtype::BF16);
                            let lo = self.broadcast(&lo_c, &scaled.shape);
                            let hi_c = self.constant(lim, Dtype::BF16);
                            let hi = self.broadcast(&hi_c, &scaled.shape);
                            let above_lo = self.ewise("maximum", scaled, lo)?;
                            let clamped = self.ewise("minimum", above_lo, hi)?;
                            self.convert(&clamped, Dtype::F8E5M2)
                        }
                    } else if let Some(scatters) = self.extract_zero_scatters(contrib.id) {
                        let mut cur = g_outer_args[j].clone();
                        for (idx_id, upd_id) in scatters {
                            let upd = self.val(upd_id);
                            let u = if upd.dtype != target_dt
                                && target_dt.is_float()
                                && !target_dt.is_fp8_or_fp4()
                            {
                                self.convert(&upd, target_dt)
                            } else {
                                upd
                            };
                            cur = self.emit(
                                OpKind::Scatter,
                                vec![cur.id, idx_id, u.id],
                                cur.shape.clone(),
                                target_dt,
                            );
                        }
                        cur
                    } else {
                        let c = if contrib.dtype != target_dt
                            && target_dt.is_float()
                            && !target_dt.is_fp8_or_fp4()
                        {
                            self.convert(contrib, target_dt)
                        } else {
                            contrib.clone()
                        };
                        self.ewise("add", g_outer_args[j].clone(), c)?
                    }
                }
                None => g_outer_args[j].clone(),
            };
            rev_results.push(next_g.id);
        }

        let rev_body_nodes: Vec<usize> = (rev_body_start..self.nodes.len())
            .filter(|id| !self.claimed.contains(id))
            .collect();
        self.claimed.extend(rev_body_nodes.iter().copied());
        self.pop_scope();

        let mut rev_iter_args = vec![rev_counter_arg.id];
        rev_iter_args.extend(g_state_args.iter().map(|v| v.id));
        rev_iter_args.extend(g_outer_args.iter().map(|v| v.id));

        let mut rev_inputs = vec![rev_counter_init.id];
        rev_inputs.extend(g_state_inits.iter().map(|v| v.id));
        rev_inputs.extend(g_outer_inits.iter().map(|v| v.id));

        let rev_w = self.emit(
            OpKind::While {
                iter_args: rev_iter_args,
                results: rev_results,
                body: rev_body_nodes,
                limit: rev_limit.id,
                cond: None,
                checkpoint: None,
            },
            rev_inputs,
            vec![],
            Dtype::I64,
        );

        let mut contribs: Vec<(usize, Val)> =
            Vec::with_capacity(float_state_indices.len() + outer_ids.len());
        for (pos, &i) in float_state_indices.iter().enumerate() {
            let g0 = &g_state_inits[pos];
            let d_init = self.emit(
                OpKind::Proj(1 + pos),
                vec![rev_w.id],
                g0.shape.clone(),
                g0.dtype,
            );
            contribs.push((fwd_inputs[1 + i], d_init));
        }
        for (j, &oid) in outer_ids.iter().enumerate() {
            let g0 = &g_outer_inits[j];
            let mut d_outer = self.emit(
                OpKind::Proj(1 + float_state_indices.len() + j),
                vec![rev_w.id],
                g0.shape.clone(),
                g0.dtype,
            );
            if outer_fp8_scaled[j] && !DEFER_FP8_GRAD_UNSCALE.with(|c| c.get()) {
                let bf16 = self.convert(&d_outer, Dtype::BF16);
                let inv_c = self.constant(FP8_GRAD_INV_SCALE, Dtype::BF16);
                let inv_s = self.broadcast(&inv_c, &bf16.shape);
                d_outer = self.ewise("multiply", bf16, inv_s)?;
            }
            contribs.push((oid, d_outer));
        }
        Ok(contribs)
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
            | OpKind::Compare(_)
            | OpKind::ReplicaId { .. } => Ok(vec![]),
            OpKind::ShardingConstraint { sharding } => {
                let dx = self.emit(
                    OpKind::ShardingConstraint {
                        sharding: sharding.clone(),
                    },
                    vec![g.id],
                    g.shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::AllReduce {
                reducer,
                replica_groups,
                channel_id,
            } => {
                if reducer != "add" {
                    return Err(Error::msg(format!(
                        "VJP through all_reduce({}) isn't supported yet",
                        reducer
                    )));
                }
                let next_ch = channel_id.map(|c| c + 100_000);
                let dx = self.emit(
                    OpKind::AllReduce {
                        reducer: "add".to_string(),
                        replica_groups: replica_groups.clone(),
                        channel_id: next_ch,
                    },
                    vec![g.id],
                    ins[0].shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::AllGather {
                dim,
                replica_groups,
                channel_id,
            } => {
                let group_size = replica_groups.first().map(|r| r.len()).unwrap_or(1);
                if group_size <= 1 {
                    return Ok(vec![(ins[0].id, g.clone())]);
                }
                let next_ch = channel_id.map(|c| c + 100_000);
                let g_sum = self.emit(
                    OpKind::AllReduce {
                        reducer: "add".to_string(),
                        replica_groups: replica_groups.clone(),
                        channel_id: next_ch,
                    },
                    vec![g.id],
                    g.shape.clone(),
                    g.dtype,
                );

                let total_devs =
                    replica_groups.iter().flatten().copied().max().unwrap_or(0) as usize + 1;
                let mut rank_map = vec![0.0f64; total_devs];
                for grp in replica_groups {
                    for (local_pos, &dev_id) in grp.iter().enumerate() {
                        if (dev_id as usize) < total_devs {
                            rank_map[dev_id as usize] = local_pos as f64;
                        }
                    }
                }
                let rid = self.emit(
                    OpKind::ReplicaId {
                        is_partition: channel_id.is_some(),
                    },
                    vec![],
                    vec![],
                    Dtype::U32,
                );
                let rid_i64 = self.convert(&rid, Dtype::I64);
                let rid_1d = self.reshape(&rid_i64, vec![1]);
                let table = self.emit(
                    OpKind::DenseConst(rank_map),
                    vec![],
                    vec![total_devs],
                    Dtype::I64,
                );
                let local_pos = self.emit(
                    OpKind::Gather(1),
                    vec![table.id, rid_1d.id],
                    vec![1],
                    Dtype::I64,
                );

                let local_dim = ins[0].shape[*dim];
                let mut split_shape = Vec::with_capacity(g.shape.len() + 1);
                split_shape.extend_from_slice(&g.shape[..*dim]);
                split_shape.push(group_size);
                split_shape.push(local_dim);
                split_shape.extend_from_slice(&g.shape[*dim + 1..]);
                let split = self.reshape(&g_sum, split_shape.clone());

                let mut perm = vec![*dim];
                for d in 0..split_shape.len() {
                    if d != *dim {
                        perm.push(d);
                    }
                }
                let tr_shape: Vec<usize> = perm.iter().map(|&d| split_shape[d]).collect();
                let transposed = if *dim == 0 {
                    split
                } else {
                    self.emit(
                        OpKind::Transpose(perm),
                        vec![split.id],
                        tr_shape.clone(),
                        g.dtype,
                    )
                };
                let mut gathered_shape = vec![1];
                gathered_shape.extend_from_slice(&ins[0].shape);
                let gathered = self.emit(
                    OpKind::Gather(1),
                    vec![transposed.id, local_pos.id],
                    gathered_shape,
                    g.dtype,
                );
                let dx = self.reshape(&gathered, ins[0].shape.clone());
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::AllToAll {
                split_dim,
                concat_dim,
                split_count,
                replica_groups,
                channel_id,
            } => {
                let next_ch = channel_id.map(|c| c + 100_000);
                let g_numel: usize = g.shape.iter().product::<usize>().max(1);
                let use_fp8_a2a = g.dtype == Dtype::BF16
                    && g_numel >= 1_048_576
                    && std::env::var("JACOBI_FP8_A2A").ok().as_deref() != Some("0")
                    && std::env::var("JACOBI_FP8_BWD").ok().as_deref() != Some("0")
                    && matches!(
                        crate::runtime::backend_name().ok().as_deref(),
                        Some("cuda" | "tpu")
                    );
                if use_fp8_a2a {
                    let g_f32 = self.convert(g, Dtype::F32);
                    let g_abs = self.unary("abs", &g_f32);
                    let all_axes: Vec<usize> = (0..g.shape.len()).collect();
                    let local_amax = self.reduce("maximum", 0.0, &g_abs, &all_axes);
                    let global_amax = self.emit(
                        OpKind::AllReduce {
                            reducer: "maximum".to_string(),
                            replica_groups: replica_groups.clone(),
                            channel_id: channel_id.map(|c| c + 200_000),
                        },
                        vec![local_amax.id],
                        vec![],
                        Dtype::F32,
                    );
                    let eps = self.constant(1e-12, Dtype::F32);
                    let safe_amax = self.ewise("maximum", global_amax, eps)?;
                    let q_dt = Dtype::F8E5M2;
                    let fp8_max = self.constant(q_dt.max_finite(), Dtype::F32);
                    let inv_scale_f32 = self.ewise("divide", safe_amax.clone(), fp8_max.clone())?;
                    let scale_f32 = self.ewise("divide", fp8_max.clone(), safe_amax)?;
                    let scale_b = self.broadcast(&scale_f32, &g.shape);
                    let g_scaled = self.ewise("multiply", g_f32, scale_b)?;
                    let lo_c = self.constant(-q_dt.max_finite(), Dtype::F32);
                    let lo = self.broadcast(&lo_c, &g.shape);
                    let hi = self.broadcast(&fp8_max, &g.shape);
                    let above_lo = self.ewise("maximum", g_scaled, lo)?;
                    let clamped = self.ewise("minimum", above_lo, hi)?;
                    let g_q = self.convert(&clamped, q_dt);
                    let dx_q = self.emit(
                        OpKind::AllToAll {
                            split_dim: *concat_dim,
                            concat_dim: *split_dim,
                            split_count: *split_count,
                            replica_groups: replica_groups.clone(),
                            channel_id: next_ch,
                        },
                        vec![g_q.id],
                        ins[0].shape.clone(),
                        q_dt,
                    );
                    let dx_bf16 = self.convert(&dx_q, Dtype::BF16);
                    let inv_scale_bf16 = self.convert(&inv_scale_f32, Dtype::BF16);
                    let inv_b = self.broadcast(&inv_scale_bf16, &dx_bf16.shape);
                    let dx = self.ewise("multiply", dx_bf16, inv_b)?;
                    Ok(vec![(ins[0].id, dx)])
                } else {
                    let dx = self.emit(
                        OpKind::AllToAll {
                            split_dim: *concat_dim,
                            concat_dim: *split_dim,
                            split_count: *split_count,
                            replica_groups: replica_groups.clone(),
                            channel_id: next_ch,
                        },
                        vec![g.id],
                        ins[0].shape.clone(),
                        g.dtype,
                    );
                    Ok(vec![(ins[0].id, dx)])
                }
            }
            OpKind::While { .. } => Err(Error::msg(
                "differentiating across a compiled while/for_loop isn't supported; call grad inside the loop body (or for_loop inside grad)",
            )),
            OpKind::CustomCall { target, .. } => Err(Error::msg(format!(
                "differentiating through custom_call '{}' requires wrapping with ffi_call_with_vjp or custom_vjp",
                target
            ))),
            OpKind::TopK { .. }
            | OpKind::Remat { .. }
            | OpKind::CustomVjp { .. }
            | OpKind::Case { .. } => Ok(vec![]),
            OpKind::Cholesky { lower } => {
                if !*lower {
                    return Err(Error::msg("Cholesky VJP currently expects lower=true"));
                }

                let l = out;
                let rank = l.shape.len();
                let n = l.shape[rank - 1];
                let rows = self.iota_along(&[n, n], 0, Dtype::I32);
                let cols = self.iota_along(&[n, n], 1, Dtype::I32);
                let is_lower_2d = self.compare("GE", &rows, &cols);
                let is_diag_2d = self.compare("EQ", &rows, &cols);
                let is_strict_lower_2d = self.compare("GT", &rows, &cols);
                let tail = vec![rank - 2, rank - 1];
                let is_lower = self.broadcast_along(&is_lower_2d, &l.shape, tail.clone());
                let is_diag = self.broadcast_along(&is_diag_2d, &l.shape, tail.clone());
                let is_strict_lower = self.broadcast_along(&is_strict_lower_2d, &l.shape, tail);

                let zero = self.zeros_like(&l);
                let gl = self.select(&is_lower, g, &zero);
                let lt = self.transpose_last2(&l);
                let batch: Vec<usize> = (0..rank - 2).collect();
                let m = self.dot(
                    &lt,
                    &gl,
                    batch.clone(),
                    batch,
                    vec![rank - 1],
                    vec![rank - 2],
                );
                let half = self.constant(0.5, l.dtype);
                let half_m = self.ewise("multiply", m.clone(), half.clone())?;
                let strict_part = self.select(&is_strict_lower, &m, &zero);
                let p = self.select(&is_diag, &half_m, &strict_part);

                let y_sol = self.emit(
                    OpKind::TriangularSolve {
                        left_side: true,
                        lower: true,
                        transpose_a: true,
                        unit_diagonal: false,
                    },
                    vec![l.id, p.id],
                    l.shape.clone(),
                    l.dtype,
                );
                let x_sol = self.emit(
                    OpKind::TriangularSolve {
                        left_side: false,
                        lower: true,
                        transpose_a: false,
                        unit_diagonal: false,
                    },
                    vec![l.id, y_sol.id],
                    l.shape.clone(),
                    l.dtype,
                );
                let xt = self.transpose_last2(&x_sol);
                let sym = self.ewise("add", x_sol, xt)?;
                let da = self.ewise("multiply", sym, half)?;
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            } => {
                let a = &ins[0];
                let b = &ins[1];
                let x = out;
                let db = self.emit(
                    OpKind::TriangularSolve {
                        left_side: *left_side,
                        lower: *lower,
                        transpose_a: !*transpose_a,
                        unit_diagonal: *unit_diagonal,
                    },
                    vec![a.id, g.id],
                    b.shape.clone(),
                    b.dtype,
                );
                let rank = a.shape.len();
                let batch: Vec<usize> = (0..rank - 2).collect();
                let da_raw = if *left_side {
                    if !*transpose_a {
                        let xt = self.transpose_last2(&x);
                        let p = self.dot(
                            &db,
                            &xt,
                            batch.clone(),
                            batch,
                            vec![rank - 1],
                            vec![rank - 2],
                        );
                        self.unary("negate", &p)
                    } else {
                        let dbt = self.transpose_last2(&db);
                        let p = self.dot(
                            &x,
                            &dbt,
                            batch.clone(),
                            batch,
                            vec![rank - 1],
                            vec![rank - 2],
                        );
                        self.unary("negate", &p)
                    }
                } else if !*transpose_a {
                    let xt = self.transpose_last2(&x);
                    let p = self.dot(
                        &xt,
                        &db,
                        batch.clone(),
                        batch,
                        vec![rank - 1],
                        vec![rank - 2],
                    );
                    self.unary("negate", &p)
                } else {
                    let dbt = self.transpose_last2(&db);
                    let p = self.dot(
                        &dbt,
                        &x,
                        batch.clone(),
                        batch,
                        vec![rank - 1],
                        vec![rank - 2],
                    );
                    self.unary("negate", &p)
                };
                let n = a.shape[rank - 1];
                let rows = self.iota_along(&[n, n], 0, Dtype::I32);
                let cols = self.iota_along(&[n, n], 1, Dtype::I32);
                let dir = match (*lower, *unit_diagonal) {
                    (true, false) => "GE",
                    (true, true) => "GT",
                    (false, false) => "LE",
                    (false, true) => "LT",
                };
                let mask_2d = self.compare(dir, &rows, &cols);
                let mask = self.broadcast_along(&mask_2d, &a.shape, vec![rank - 2, rank - 1]);
                let zero = self.zeros_like(a);
                let da = self.select(&mask, &da_raw, &zero);
                Ok(vec![(a.id, da), (b.id, db)])
            }
            OpKind::Fft {
                kind: FftKind::Irfft,
                length,
            } => {
                let n = *length;
                let m = n / 2 + 1;
                let re_shape = ins[0].shape.clone();
                let dt = ins[0].dtype;
                let r = self.emit(
                    OpKind::Fft {
                        kind: FftKind::Rfft,
                        length: n,
                    },
                    vec![g.id],
                    re_shape.clone(),
                    dt,
                );
                let gre = self.emit(OpKind::Proj(0), vec![r.id], re_shape.clone(), dt);
                let gim = self.emit(OpKind::Proj(1), vec![r.id], re_shape.clone(), dt);
                let mut re_scales = vec![2.0 / n as f64; m];
                let mut im_scales = vec![2.0 / n as f64; m];
                re_scales[0] = 1.0 / n as f64;
                im_scales[0] = 0.0;
                if n % 2 == 0 {
                    re_scales[m - 1] = 1.0 / n as f64;
                    im_scales[m - 1] = 0.0;
                }
                let s_re = self.emit(OpKind::DenseConst(re_scales), vec![], vec![m], dt);
                let s_im = self.emit(OpKind::DenseConst(im_scales), vec![], vec![m], dt);
                let d_re = self.ewise("multiply", gre, s_re)?;
                let d_im = self.ewise("multiply", gim, s_im)?;
                Ok(vec![(ins[0].id, d_re), (ins[1].id, d_im)])
            }
            OpKind::Fft { .. } => Ok(vec![]),
            OpKind::Proj(slot) => {
                let parent_id = node.inputs[0];
                if let OpKind::TopK { k } = self.nodes[parent_id].kind {
                    if *slot != 0 {
                        return Ok(vec![]);
                    }
                    let x = self.val(self.nodes[parent_id].inputs[0]);
                    let top_shape = self.nodes[parent_id].shape.clone();
                    let idx = self.emit(OpKind::Proj(1), vec![parent_id], top_shape, Dtype::I32);
                    let rank = x.shape.len();
                    let n = x.shape[rank - 1];
                    let dx = if rank == 1 {
                        let flat_idx = self.convert(&idx, Dtype::I64);
                        let zeros = self.zeros(&x.shape, g.dtype);
                        self.emit(
                            OpKind::Scatter,
                            vec![zeros.id, flat_idx.id, g.id],
                            x.shape.clone(),
                            g.dtype,
                        )
                    } else {
                        let batch: usize = x.shape[..rank - 1].iter().product();
                        let idx_2d = self.reshape(&idx, vec![batch, k]);
                        let idx_i64 = self.convert(&idx_2d, Dtype::I64);
                        let row_iota = self.emit(OpKind::Iota, vec![], vec![batch], Dtype::I32);
                        let row_i64 = self.convert(&row_iota, Dtype::I64);
                        let stride_c = self.constant(n as f64, Dtype::I64);
                        let row_off = self.ewise("multiply", row_i64, stride_c)?;
                        let row_off_2d = self.reshape(&row_off, vec![batch, 1]);
                        let flat_2d = self.ewise("add", row_off_2d, idx_i64)?;
                        let flat_idx = self.reshape(&flat_2d, vec![batch * k]);
                        let flat_g = self.reshape(g, vec![batch * k]);
                        let zeros = self.zeros(&[batch * n], g.dtype);
                        let dx_flat = self.emit(
                            OpKind::Scatter,
                            vec![zeros.id, flat_idx.id, flat_g.id],
                            vec![batch * n],
                            g.dtype,
                        );
                        self.reshape(&dx_flat, x.shape.clone())
                    };
                    return Ok(vec![(x.id, dx)]);
                }
                if let OpKind::CustomCall { target, .. } = &self.nodes[parent_id].kind {
                    return Err(Error::msg(format!(
                        "differentiating through custom_call '{}' requires wrapping with ffi_call_with_vjp or custom_vjp",
                        target
                    )));
                }
                Err(Error::msg(
                    "differentiating across a compiled while/for_loop isn't supported; call grad inside the loop body (or for_loop inside grad)",
                ))
            }
            OpKind::Sort { axis, num } => {
                if *num != 1 || *axis != 0 || ins[0].shape.len() != 1 {
                    return Err(Error::msg(
                        "differentiating through multi-axis or multi-array sort isn't supported yet",
                    ));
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
                let zeros = self.zeros(&ins[0].shape, g.dtype);
                let dx = self.emit(
                    OpKind::Scatter,
                    vec![zeros.id, ins[1].id, g.id],
                    ins[0].shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::Gather(window) => {
                let n = ins[1].shape[0];
                let w = *window;
                let iota = self.emit(OpKind::Iota, vec![], vec![w], Dtype::I32);
                let offsets = self.convert(&iota, Dtype::I64);
                let offsets_2d = self.reshape(&offsets, vec![1, w]);
                let idx_2d = self.reshape(&ins[1], vec![n, 1]);
                let full_2d = self.ewise("add", idx_2d, offsets_2d)?;
                let full_idx = self.reshape(&full_2d, vec![n * w]);
                let mut flat_g_shape = vec![n * w];
                flat_g_shape.extend(&g.shape[2..]);
                let flat_g = self.reshape(g, flat_g_shape);
                let zeros = self.zeros(&ins[0].shape, g.dtype);
                let dx = self.emit(
                    OpKind::Scatter,
                    vec![zeros.id, full_idx.id, flat_g.id],
                    ins[0].shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, dx)])
            }
            OpKind::Scatter => {
                let raw_upd = self.emit(
                    OpKind::Gather(1),
                    vec![g.id, ins[1].id],
                    ins[2].shape.clone(),
                    ins[2].dtype,
                );
                let d_updates = self.mask_scatter_gather_oob(&ins[1], ins[0].shape[0], &raw_upd)?;
                Ok(vec![(ins[0].id, g.clone()), (ins[2].id, d_updates)])
            }
            OpKind::ScatterSet => {
                let zero_upd = self.zeros_like(&ins[2]);
                let d_operand = self.emit(
                    OpKind::ScatterSet,
                    vec![g.id, ins[1].id, zero_upd.id],
                    ins[0].shape.clone(),
                    ins[0].dtype,
                );
                let raw_upd = self.emit(
                    OpKind::Gather(1),
                    vec![g.id, ins[1].id],
                    ins[2].shape.clone(),
                    ins[2].dtype,
                );
                let d_updates = self.mask_scatter_gather_oob(&ins[1], ins[0].shape[0], &raw_upd)?;
                Ok(vec![(ins[0].id, d_operand), (ins[2].id, d_updates)])
            }
            OpKind::Reverse(dims) => {
                let da = self.emit(
                    OpKind::Reverse(dims.clone()),
                    vec![g.id],
                    ins[0].shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Pad {
                low,
                high,
                interior,
            } => {
                if interior.iter().any(|&v| v != 0)
                    || low.iter().any(|&v| v < 0)
                    || high.iter().any(|&v| v < 0)
                {
                    return Err(Error::msg(
                        "differentiating through interior/negative pad isn't supported yet",
                    ));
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
            OpKind::ReduceWindow {
                reducer,
                window,
                stride,
                pad,
            } => match reducer.as_str() {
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
                    if ins[0].shape.len() == 4
                        && window[0] == 1
                        && window[3] == 1
                        && stride[0] == 1
                        && stride[3] == 1
                    {
                        let (b, h, w, c) = (
                            ins[0].shape[0],
                            ins[0].shape[1],
                            ins[0].shape[2],
                            ins[0].shape[3],
                        );
                        let (kh, kw) = (window[1], window[2]);
                        let (sh, sw) = (stride[1], stride[2]);
                        let (ph_lo, ph_hi) = pad[1];
                        let (pw_lo, pw_hi) = pad[2];
                        let oh = g.shape[1] as i64;
                        let ow = g.shape[2] as i64;
                        let adj_h = (h as i64 + ph_lo + ph_hi - kh as i64) - (oh - 1) * sh as i64;
                        let adj_w = (w as i64 + pw_lo + pw_hi - kw as i64) - (ow - 1) * sw as i64;

                        let gt = self.emit(
                            OpKind::Transpose(vec![0, 3, 1, 2]),
                            vec![g.id],
                            vec![b, c, g.shape[1], g.shape[2]],
                            g.dtype,
                        );
                        let gflat = self.reshape(&gt, vec![b * c, g.shape[1], g.shape[2], 1]);
                        let one = self.constant(1.0, g.dtype);
                        let ones_k = self.broadcast(&one, &[kh, kw, 1, 1]);
                        let dflat = self.emit(
                            OpKind::Conv {
                                stride: vec![1, 1],
                                pad: vec![
                                    (kh as i64 - 1 - ph_lo, kh as i64 - 1 - ph_hi + adj_h),
                                    (kw as i64 - 1 - pw_lo, kw as i64 - 1 - pw_hi + adj_w),
                                ],
                                lhs_dilation: vec![sh, sw],
                                rhs_dilation: vec![1, 1],
                                feature_group_count: 1,
                                precision: Precision::Default,
                            },
                            vec![gflat.id, ones_k.id],
                            vec![b * c, h, w, 1],
                            g.dtype,
                        );
                        let d4 = self.reshape(&dflat, vec![b, c, h, w]);
                        let dx = self.emit(
                            OpKind::Transpose(vec![0, 2, 3, 1]),
                            vec![d4.id],
                            vec![b, h, w, c],
                            g.dtype,
                        );
                        Ok(vec![(ins[0].id, dx)])
                    } else {
                        Err(Error::msg(
                            "differentiating through general reduce_window isn't supported yet",
                        ))
                    }
                }
                _ => Err(Error::msg(format!(
                    "no gradient rule for reduce_window({})",
                    reducer
                ))),
            },
            OpKind::SelectAndScatter { .. } => Err(Error::msg(
                "higher-order gradients through max_pool aren't supported yet",
            )),
            OpKind::Conv {
                stride,
                pad,
                lhs_dilation,
                rhs_dilation,
                feature_group_count,
                precision,
            } => {
                if rhs_dilation.iter().any(|&d| d != 1) {
                    return Err(Error::msg(
                        "differentiating through rhs-dilated convolution isn't supported yet",
                    ));
                }
                if lhs_dilation.iter().any(|&d| d != 1) {
                    if stride.iter().any(|&s| s != 1) || *feature_group_count != 1 {
                        return Err(Error::msg(
                            "differentiating through strided or grouped lhs-dilated convolution isn't supported yet",
                        ));
                    }
                    let d = stride.len();
                    let (x, k) = (&ins[0], &ins[1]);
                    let ci = k.shape[d];
                    let co = k.shape[d + 1];
                    let b = x.shape[0];
                    let g_in = if g.dtype != k.dtype {
                        self.convert(g, k.dtype)
                    } else {
                        g.clone()
                    };
                    let bwd_out_dtype = g.dtype;

                    let mut bwd_pad = Vec::with_capacity(d);
                    for (i, &(p_lo, p_hi)) in pad.iter().enumerate().take(d) {
                        let k_sz = k.shape[i] as i64;
                        bwd_pad.push((k_sz - 1 - p_lo, k_sz - 1 - p_hi));
                    }

                    let spatial_axes: Vec<usize> = (0..d).collect();
                    let k_rev = self.emit(
                        OpKind::Reverse(spatial_axes.clone()),
                        vec![k.id],
                        k.shape.clone(),
                        k.dtype,
                    );
                    let mut perm: Vec<usize> = (0..d).collect();
                    perm.push(d + 1);
                    perm.push(d);
                    let mut k_bwd_shape: Vec<usize> = k.shape[..d].to_vec();
                    k_bwd_shape.push(co);
                    k_bwd_shape.push(ci);
                    let k_bwd = self.emit(
                        OpKind::Transpose(perm),
                        vec![k_rev.id],
                        k_bwd_shape,
                        k.dtype,
                    );
                    let dx_raw = self.emit(
                        OpKind::Conv {
                            stride: lhs_dilation.clone(),
                            pad: bwd_pad.clone(),
                            lhs_dilation: vec![1; d],
                            rhs_dilation: vec![1; d],
                            feature_group_count: 1,
                            precision: *precision,
                        },
                        vec![g_in.id, k_bwd.id],
                        x.shape.clone(),
                        bwd_out_dtype,
                    );
                    let dx = if dx_raw.dtype != x.dtype {
                        self.convert(&dx_raw, x.dtype)
                    } else {
                        dx_raw
                    };

                    let mut gt_perm = vec![d + 1];
                    gt_perm.extend(1..=d);
                    gt_perm.push(0);
                    let mut gt_shape = vec![co];
                    gt_shape.extend_from_slice(&g_in.shape[1..=d]);
                    gt_shape.push(b);
                    let gt = self.emit(
                        OpKind::Transpose(gt_perm),
                        vec![g_in.id],
                        gt_shape,
                        g_in.dtype,
                    );
                    let mut xt_perm: Vec<usize> = (1..=d).collect();
                    xt_perm.push(0);
                    xt_perm.push(d + 1);
                    let mut xt_shape: Vec<usize> = x.shape[1..=d].to_vec();
                    xt_shape.push(b);
                    xt_shape.push(ci);
                    let xt = self.emit(OpKind::Transpose(xt_perm), vec![x.id], xt_shape, x.dtype);
                    let mut dk_rev_t_shape = vec![co];
                    dk_rev_t_shape.extend_from_slice(&k.shape[..d]);
                    dk_rev_t_shape.push(ci);
                    let dk_rev_t = self.emit(
                        OpKind::Conv {
                            stride: vec![1; d],
                            pad: bwd_pad,
                            lhs_dilation: vec![1; d],
                            rhs_dilation: lhs_dilation.clone(),
                            feature_group_count: 1,
                            precision: *precision,
                        },
                        vec![gt.id, xt.id],
                        dk_rev_t_shape,
                        bwd_out_dtype,
                    );
                    let mut dk_perm: Vec<usize> = (1..=d).collect();
                    dk_perm.push(d + 1);
                    dk_perm.push(0);
                    let dk_rev = self.emit(
                        OpKind::Transpose(dk_perm),
                        vec![dk_rev_t.id],
                        k.shape.clone(),
                        bwd_out_dtype,
                    );
                    let dk_raw = self.emit(
                        OpKind::Reverse(spatial_axes),
                        vec![dk_rev.id],
                        k.shape.clone(),
                        bwd_out_dtype,
                    );
                    let dk = if dk_raw.dtype != k.dtype {
                        self.convert(&dk_raw, k.dtype)
                    } else {
                        dk_raw
                    };
                    return Ok(vec![(x.id, dx), (k.id, dk)]);
                }
                let d = stride.len();
                let groups = *feature_group_count;
                let (x, k) = (&ins[0], &ins[1]);
                let ci_g = k.shape[d];
                let co = k.shape[d + 1];
                let ci = x.shape[d + 1];
                let co_g = co / groups;

                let g_in = if g.dtype != k.dtype {
                    self.convert(g, k.dtype)
                } else {
                    g.clone()
                };
                let bwd_out_dtype = g.dtype;

                let mut adj = Vec::with_capacity(d);
                let mut dx_pad = Vec::with_capacity(d);
                let mut dk_pad = Vec::with_capacity(d);
                for i in 0..d {
                    let s_in = x.shape[1 + i] as i64;
                    let k_sz = k.shape[i] as i64;
                    let s_out = out.shape[1 + i] as i64;
                    let (p_lo, p_hi) = pad[i];
                    let st = stride[i] as i64;
                    let a = (s_in + p_lo + p_hi - k_sz) - (s_out - 1) * st;
                    adj.push(a);
                    dx_pad.push((k_sz - 1 - p_lo, k_sz - 1 - p_hi + a));
                    dk_pad.push((p_lo, p_hi - a));
                }

                let spatial_axes: Vec<usize> = (0..d).collect();
                let rev = self.emit(
                    OpKind::Reverse(spatial_axes),
                    vec![k.id],
                    k.shape.clone(),
                    k.dtype,
                );
                let k_bwd = if groups == 1 {
                    let mut perm: Vec<usize> = (0..d).collect();
                    perm.push(d + 1);
                    perm.push(d);
                    let mut shape: Vec<usize> = k.shape[..d].to_vec();
                    shape.push(co);
                    shape.push(ci);
                    self.emit(OpKind::Transpose(perm), vec![rev.id], shape, k.dtype)
                } else {
                    let mut split_shape = k.shape[..d].to_vec();
                    split_shape.extend_from_slice(&[ci_g, groups, co_g]);
                    let split = self.reshape(&rev, split_shape);
                    let mut perm: Vec<usize> = (0..d).collect();
                    perm.extend_from_slice(&[d + 2, d + 1, d]);
                    let mut tr_shape = k.shape[..d].to_vec();
                    tr_shape.extend_from_slice(&[co_g, groups, ci_g]);
                    let tr = self.emit(OpKind::Transpose(perm), vec![split.id], tr_shape, k.dtype);
                    let mut final_shape = k.shape[..d].to_vec();
                    final_shape.extend_from_slice(&[co_g, ci]);
                    self.reshape(&tr, final_shape)
                };
                let dx_raw = self.emit(
                    OpKind::Conv {
                        stride: vec![1; d],
                        pad: dx_pad,
                        lhs_dilation: stride.clone(),
                        rhs_dilation: vec![1; d],
                        feature_group_count: groups,
                        precision: *precision,
                    },
                    vec![g_in.id, k_bwd.id],
                    x.shape.clone(),
                    bwd_out_dtype,
                );
                let dx = if dx_raw.dtype != x.dtype {
                    self.convert(&dx_raw, x.dtype)
                } else {
                    dx_raw
                };

                let b = x.shape[0];
                let xt = if groups == 1 {
                    let mut perm = vec![d + 1];
                    perm.extend(1..=d);
                    perm.push(0);
                    let mut shape = vec![ci];
                    shape.extend_from_slice(&x.shape[1..=d]);
                    shape.push(b);
                    self.emit(OpKind::Transpose(perm), vec![x.id], shape, x.dtype)
                } else {
                    let mut split_shape = vec![b];
                    split_shape.extend_from_slice(&x.shape[1..=d]);
                    split_shape.extend_from_slice(&[groups, ci_g]);
                    let split = self.reshape(x, split_shape);
                    let mut perm = vec![d + 2];
                    perm.extend(1..=d);
                    perm.push(d + 1);
                    perm.push(0);
                    let mut tr_shape = vec![ci_g];
                    tr_shape.extend_from_slice(&x.shape[1..=d]);
                    tr_shape.extend_from_slice(&[groups, b]);
                    let tr = self.emit(OpKind::Transpose(perm), vec![split.id], tr_shape, x.dtype);
                    let mut final_shape = vec![ci_g];
                    final_shape.extend_from_slice(&x.shape[1..=d]);
                    final_shape.push(groups * b);
                    self.reshape(&tr, final_shape)
                };

                let mut g_perm: Vec<usize> = (1..=d).collect();
                g_perm.push(0);
                g_perm.push(d + 1);
                let mut gt_shape: Vec<usize> = g_in.shape[1..=d].to_vec();
                gt_shape.push(b);
                gt_shape.push(co);
                let gt = self.emit(
                    OpKind::Transpose(g_perm),
                    vec![g_in.id],
                    gt_shape,
                    g_in.dtype,
                );

                let mut dkt_shape = vec![ci_g];
                dkt_shape.extend_from_slice(&k.shape[..d]);
                dkt_shape.push(co);
                let dkt = self.emit(
                    OpKind::Conv {
                        stride: vec![1; d],
                        pad: dk_pad,
                        lhs_dilation: vec![1; d],
                        rhs_dilation: stride.clone(),
                        feature_group_count: groups,
                        precision: *precision,
                    },
                    vec![xt.id, gt.id],
                    dkt_shape,
                    bwd_out_dtype,
                );

                let mut dk_perm: Vec<usize> = (1..=d).collect();
                dk_perm.push(0);
                dk_perm.push(d + 1);
                let dk_raw = self.emit(
                    OpKind::Transpose(dk_perm),
                    vec![dkt.id],
                    k.shape.clone(),
                    bwd_out_dtype,
                );
                let dk = if dk_raw.dtype != k.dtype {
                    self.convert(&dk_raw, k.dtype)
                } else {
                    dk_raw
                };
                Ok(vec![(x.id, dx), (k.id, dk)])
            }
            OpKind::DynUpdateSlice => {
                let base = &ins[0];
                let update = &ins[1];
                let idx0 = &ins[2];
                if update.shape.is_empty() || update.shape[0] != 1 {
                    return Err(Error::msg(
                        "differentiating through multi-row dynamic_update_slice isn't supported yet",
                    ));
                }
                let zero_upd = self.zeros_like(update);
                let mut dus_inputs = vec![g.id, zero_upd.id];
                dus_inputs.extend(ins[2..].iter().map(|v| v.id));
                let d_base = self.emit(
                    OpKind::DynUpdateSlice,
                    dus_inputs,
                    base.shape.clone(),
                    base.dtype,
                );
                let idx0_i64 = self.convert(idx0, Dtype::I64);
                let idx0_1d = self.reshape(&idx0_i64, vec![1]);
                let d_update = self.emit(
                    OpKind::Gather(1),
                    vec![g.id, idx0_1d.id],
                    update.shape.clone(),
                    update.dtype,
                );
                Ok(vec![(base.id, d_base), (update.id, d_update)])
            }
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
                    let dir = if name == "maximum" { "GT" } else { "LT" };
                    let strict = self.compare(dir, &ins[0], &ins[1]);
                    let eq = self.compare("EQ", &ins[0], &ins[1]);
                    let half = self.constant(0.5, g.dtype);
                    let half_g = self.ewise("multiply", g.clone(), half)?;
                    let zero = self.zeros_like(g);
                    let da_tie = self.select(&eq, &half_g, &zero);
                    let da = self.select(&strict, g, &da_tie);
                    let db_tie = self.select(&eq, &half_g, g);
                    let db = self.select(&strict, &zero, &db_tie);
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
                "atan2" => {
                    let y = &ins[0];
                    let x = &ins[1];
                    let y2 = self.ewise("multiply", y.clone(), y.clone())?;
                    let x2 = self.ewise("multiply", x.clone(), x.clone())?;
                    let r2 = self.ewise("add", x2, y2)?;
                    let g_over_r2 = self.ewise("divide", g.clone(), r2)?;
                    let dy = self.ewise("multiply", g_over_r2.clone(), x.clone())?;
                    let gy = self.ewise("multiply", g_over_r2, y.clone())?;
                    let dx = self.unary("negate", &gy);
                    Ok(vec![(y.id, dy), (x.id, dx)])
                }
                "and" | "or" | "xor" => Ok(vec![]),
                _ => Err(Error::msg(format!("no gradient rule for {}", name))),
            },
            OpKind::Unary(name) => {
                let da = match name.as_str() {
                    "floor" | "ceil" | "round_nearest_even" | "sign" | "not" => return Ok(vec![]),
                    "abs" => {
                        let s = self.unary("sign", &ins[0]);
                        self.ewise("multiply", g.clone(), s)?
                    }
                    "negate" => self.unary("negate", g),
                    "exponential" => self.ewise("multiply", g.clone(), out)?,
                    "exponential_minus_one" => {
                        let one = self.constant(1.0, node.dtype);
                        let exp_x = self.ewise("add", out, one)?;
                        self.ewise("multiply", g.clone(), exp_x)?
                    }
                    "log" => self.ewise("divide", g.clone(), ins[0].clone())?,
                    "log_plus_one" => {
                        let one = self.constant(1.0, node.dtype);
                        let denom = self.ewise("add", ins[0].clone(), one)?;
                        self.ewise("divide", g.clone(), denom)?
                    }
                    "erf" => {
                        let c = self.constant(std::f64::consts::FRAC_2_SQRT_PI, node.dtype);
                        let x2 = self.ewise("multiply", ins[0].clone(), ins[0].clone())?;
                        let neg_x2 = self.unary("negate", &x2);
                        let e = self.unary("exponential", &neg_x2);
                        let slope = self.ewise("multiply", c, e)?;
                        self.ewise("multiply", g.clone(), slope)?
                    }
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
                Dtype::I1
                | Dtype::I8
                | Dtype::I16
                | Dtype::I32
                | Dtype::I64
                | Dtype::U8
                | Dtype::U32 => Ok(vec![]),
                dt if dt.is_fp8_or_fp4() => Ok(vec![(ins[0].id, g.clone())]),
                _ => Ok(vec![(ins[0].id, self.convert(g, ins[0].dtype))]),
            },
            OpKind::Broadcast(dims) => {
                let mut axes = Vec::new();
                for (d, &out_dim) in node.shape.iter().enumerate() {
                    if let Some(src_pos) = dims.iter().position(|&x| x == d) {
                        if ins[0].shape[src_pos] == 1 && out_dim > 1 {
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
                let da = self.emit(
                    OpKind::Transpose(inv),
                    vec![g.id],
                    ins[0].shape.clone(),
                    g.dtype,
                );
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Barrier | OpKind::OptBarrier => Ok(vec![(ins[0].id, g.clone())]),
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
                    "multiply" => {
                        let x = &ins[0];
                        let zero_s = self.constant(0.0, x.dtype);
                        let zero_b = self.broadcast(&zero_s, &x.shape);
                        let one_s = self.constant(1.0, x.dtype);
                        let one_b = self.broadcast(&one_s, &x.shape);
                        let is_zero = self.compare("EQ", x, &zero_b);
                        let safe_x = self.select(&is_zero, &one_b, x);
                        let nz_prod = self.reduce("multiply", 1.0, &safe_x, axes);
                        let nz_prod_b = self.broadcast_along(&nz_prod, &x.shape, kept.clone());
                        let is_zero_f = self.convert(&is_zero, x.dtype);
                        let zero_cnt = self.reduce("add", 0.0, &is_zero_f, axes);
                        let zero_cnt_b = self.broadcast_along(&zero_cnt, &x.shape, kept);

                        let cnt_eq_0 = self.compare("EQ", &zero_cnt_b, &zero_b);
                        let cnt_eq_1 = self.compare("EQ", &zero_cnt_b, &one_b);
                        let ratio = self.ewise("divide", nz_prod_b.clone(), safe_x)?;
                        let grad_no_zero = self.ewise("multiply", gb.clone(), ratio)?;
                        let grad_one_zero_pos = self.ewise("multiply", gb, nz_prod_b)?;
                        let grad_one_zero = self.select(&is_zero, &grad_one_zero_pos, &zero_b);
                        let grad_with_zeros = self.select(&cnt_eq_1, &grad_one_zero, &zero_b);
                        self.select(&cnt_eq_0, &grad_no_zero, &grad_with_zeros)
                    }
                    "and" | "or" => return Ok(vec![]),
                    "maximum" | "minimum" => {
                        let ob = self.broadcast_along(&out, &ins[0].shape.clone(), kept.clone());
                        let mask = self.compare("EQ", &ins[0], &ob);
                        let mask_f = self.convert(&mask, gb.dtype);
                        let tie_cnt = self.reduce("add", 0.0, &mask_f, axes);
                        let tie_cnt_b = self.broadcast_along(&tie_cnt, &ins[0].shape.clone(), kept);
                        let one = self.constant(1.0, gb.dtype);
                        let safe_cnt = self.ewise("maximum", tie_cnt_b, one)?;
                        let split_g = self.ewise("divide", gb, safe_cnt)?;
                        let zero = self.zeros_like(&split_g);
                        self.select(&mask, &split_g, &zero)
                    }
                    other => {
                        return Err(Error::msg(format!(
                            "no gradient rule for reduce({})",
                            other
                        )));
                    }
                };
                Ok(vec![(ins[0].id, da)])
            }
            OpKind::Dot(lb, rb, lc, rc, precision) => {
                let (a, b) = (&ins[0], &ins[1]);
                let fp8_g = if Self::use_dynamic_fp8_bwd(g, b) || Self::use_dynamic_fp8_bwd(g, a) {
                    Some(self.quantize_fp8_dynamic(g)?)
                } else {
                    None
                };
                let da = self.dot_vjp_lhs(g, a, b, lb, rb, lc, rc, *precision, fp8_g.as_ref())?;
                let db = self.dot_vjp_rhs(g, a, b, lb, rb, lc, rc, *precision, fp8_g.as_ref())?;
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

    fn is_zero_val(&self, id: usize) -> bool {
        match &self.nodes[id].kind {
            OpKind::Constant(v) => *v == 0.0,
            OpKind::Broadcast(_) => {
                let ins = &self.nodes[id].inputs;
                ins.len() == 1 && matches!(self.nodes[ins[0]].kind, OpKind::Constant(v) if v == 0.0)
            }
            _ => false,
        }
    }

    fn extract_zero_scatters(&self, id: usize) -> Option<Vec<(usize, usize)>> {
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

    fn use_dynamic_fp8_bwd(g: &Val, other: &Val) -> bool {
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

    fn quantize_fp8_dynamic(&mut self, g: &Val) -> Result<(Val, Val)> {
        let g_abs = self.unary("abs", g);
        let all_axes: Vec<usize> = (0..g.shape.len()).collect();
        let amax_raw = if all_axes.is_empty() {
            g_abs
        } else {
            self.reduce("maximum", 0.0, &g_abs, &all_axes)
        };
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

    fn permute_axes(&mut self, v: &Val, perm: &[usize]) -> Val {
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            return v.clone();
        }
        let shape: Vec<usize> = perm.iter().map(|&p| v.shape[p]).collect();
        self.emit(OpKind::Transpose(perm.to_vec()), vec![v.id], shape, v.dtype)
    }

    #[allow(clippy::too_many_arguments)]
    fn dot_vjp_lhs(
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
    fn dot_vjp_rhs(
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

    fn transpose_last2(&mut self, v: &Val) -> Val {
        let rank = v.shape.len();
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(rank - 2, rank - 1);
        let mut shape = v.shape.clone();
        shape.swap(rank - 2, rank - 1);
        self.emit(OpKind::Transpose(perm), vec![v.id], shape, v.dtype)
    }

    fn clone_subgraph_node(&mut self, old_id: usize, remap: &mut HashMap<usize, usize>) -> usize {
        if let Some(&mapped) = remap.get(&old_id) {
            return mapped;
        }
        let old_node = self.nodes[old_id].clone();
        if matches!(old_node.kind, OpKind::Input) {
            remap.insert(old_id, old_id);
            return old_id;
        }
        let new_kind = match old_node.kind {
            OpKind::While {
                iter_args,
                results,
                body,
                limit,
                cond,
                checkpoint,
            } => {
                let mut inner_map = remap.clone();
                let mut new_iter_args = Vec::with_capacity(iter_args.len());
                for &ia in &iter_args {
                    let ia_node = self.nodes[ia].clone();
                    let new_ia = self.emit(OpKind::IterArg, vec![], ia_node.shape, ia_node.dtype);
                    inner_map.insert(ia, new_ia.id);
                    new_iter_args.push(new_ia.id);
                }
                let new_cond = cond.map(|(cond_nodes, cond_val)| {
                    self.push_scope();
                    let mut new_cn = Vec::with_capacity(cond_nodes.len());
                    for nid in cond_nodes {
                        if !inner_map.contains_key(&nid) {
                            let before = self.nodes.len();
                            let new_id = self.clone_subgraph_node(nid, &mut inner_map);
                            if new_id >= before {
                                new_cn.push(new_id);
                            }
                        }
                    }
                    self.claimed.extend(new_cn.iter().copied());
                    self.pop_scope();
                    let new_cv = *inner_map.get(&cond_val).unwrap_or(&cond_val);
                    (new_cn, new_cv)
                });
                self.push_scope();
                let mut new_body = Vec::with_capacity(body.len());
                for nid in body {
                    if !inner_map.contains_key(&nid) {
                        let before = self.nodes.len();
                        let new_id = self.clone_subgraph_node(nid, &mut inner_map);
                        if new_id >= before {
                            new_body.push(new_id);
                        }
                    }
                }
                self.claimed.extend(new_body.iter().copied());
                self.claimed.extend(new_iter_args.iter().copied());
                self.pop_scope();
                OpKind::While {
                    iter_args: new_iter_args,
                    results: results
                        .iter()
                        .map(|i| *inner_map.get(i).unwrap_or(i))
                        .collect(),
                    body: new_body,
                    limit: *remap.get(&limit).unwrap_or(&limit),
                    cond: new_cond,
                    checkpoint,
                }
            }
            OpKind::Remat {
                inputs: r_in,
                body: r_body,
                results: r_res,
            } => OpKind::Remat {
                inputs: r_in.iter().map(|i| *remap.get(i).unwrap_or(i)).collect(),
                body: r_body.iter().map(|i| *remap.get(i).unwrap_or(i)).collect(),
                results: r_res.iter().map(|i| *remap.get(i).unwrap_or(i)).collect(),
            },
            OpKind::CustomVjp {
                inputs: c_in,
                results: c_res,
                cot_args,
                bwd_body,
                bwd_results,
            } => {
                let mut inner_map = remap.clone();
                self.push_scope();
                let mut new_cot_args = Vec::with_capacity(cot_args.len());
                let mut new_bwd_body = Vec::with_capacity(bwd_body.len());
                for &ca in &cot_args {
                    let ca_node = self.nodes[ca].clone();
                    let new_ca = self.emit(OpKind::IterArg, vec![], ca_node.shape, ca_node.dtype);
                    inner_map.insert(ca, new_ca.id);
                    new_cot_args.push(new_ca.id);
                    new_bwd_body.push(new_ca.id);
                }
                for nid in bwd_body {
                    if !inner_map.contains_key(&nid) {
                        let before = self.nodes.len();
                        let new_id = self.clone_subgraph_node(nid, &mut inner_map);
                        if new_id >= before {
                            new_bwd_body.push(new_id);
                        }
                    }
                }
                self.claimed.extend(new_bwd_body.iter().copied());
                self.pop_scope();
                OpKind::CustomVjp {
                    inputs: c_in.iter().map(|i| *remap.get(i).unwrap_or(i)).collect(),
                    results: c_res.iter().map(|i| *remap.get(i).unwrap_or(i)).collect(),
                    cot_args: new_cot_args,
                    bwd_body: new_bwd_body,
                    bwd_results: bwd_results
                        .iter()
                        .map(|i| *inner_map.get(i).unwrap_or(i))
                        .collect(),
                }
            }
            OpKind::Case {
                is_if,
                branches,
                result_types,
            } => {
                let mut new_branches = Vec::with_capacity(branches.len());
                for (body, results) in branches {
                    self.push_scope();
                    let mut bmap = remap.clone();
                    let mut new_body = Vec::with_capacity(body.len());
                    for nid in body {
                        if !bmap.contains_key(&nid) {
                            let before = self.nodes.len();
                            let new_id = self.clone_subgraph_node(nid, &mut bmap);
                            if new_id >= before {
                                new_body.push(new_id);
                            }
                        }
                    }
                    self.claimed.extend(new_body.iter().copied());
                    self.pop_scope();
                    let new_res = results.iter().map(|r| *bmap.get(r).unwrap_or(r)).collect();
                    new_branches.push((new_body, new_res));
                }
                OpKind::Case {
                    is_if,
                    branches: new_branches,
                    result_types,
                }
            }
            other => other,
        };
        let new_inputs: Vec<usize> = old_node
            .inputs
            .iter()
            .map(|inp| *remap.get(inp).unwrap_or(inp))
            .collect();
        let new_val = self.emit(new_kind, new_inputs, old_node.shape, old_node.dtype);
        remap.insert(old_id, new_val.id);
        new_val.id
    }

    fn vjp_custom(
        &mut self,
        custom_id: usize,
        cots: &HashMap<usize, Val>,
    ) -> Result<Vec<(usize, Val)>> {
        self.vjp_custom_with_remap(custom_id, cots, &HashMap::new())
    }

    fn vjp_custom_with_remap(
        &mut self,
        custom_id: usize,
        cots: &HashMap<usize, Val>,
        outer_remap: &HashMap<usize, usize>,
    ) -> Result<Vec<(usize, Val)>> {
        let (inputs, cot_args, bwd_body, bwd_results) = match &self.nodes[custom_id].kind {
            OpKind::CustomVjp {
                inputs,
                cot_args,
                bwd_body,
                bwd_results,
                ..
            } => (
                inputs.clone(),
                cot_args.clone(),
                bwd_body.clone(),
                bwd_results.clone(),
            ),
            _ => unreachable!(),
        };
        let mut remap: HashMap<usize, usize> = outer_remap.clone();
        for (slot, &arg_id) in cot_args.iter().enumerate() {
            let g_val = match cots.get(&slot) {
                Some(g) => g.clone(),
                None => {
                    let arg_val = self.val(arg_id);
                    self.zeros_like(&arg_val)
                }
            };
            remap.insert(arg_id, g_val.id);
        }
        self.push_scope();
        for &old_id in &bwd_body {
            if !remap.contains_key(&old_id) {
                self.clone_subgraph_node(old_id, &mut remap);
            }
        }
        self.pop_scope();

        let mut contribs = Vec::new();
        for (&in_id, &res_id) in inputs.iter().zip(&bwd_results) {
            let in_dtype = self.nodes[in_id].dtype;
            if !in_dtype.is_float() {
                continue;
            }
            let mapped = *remap.get(&res_id).unwrap_or(&res_id);
            let mut dv = self.val(mapped);
            if dv.dtype != in_dtype && !in_dtype.is_fp8_or_fp4() {
                dv = self.convert(&dv, in_dtype);
            }
            contribs.push((in_id, dv));
        }
        Ok(contribs)
    }

    fn collect_node_externals(
        nodes: &[crate::ir::graph::Node],
        nid: usize,
        excluded: &HashSet<usize>,
        float_only: bool,
        seen: &mut HashSet<usize>,
        out: &mut Vec<usize>,
    ) {
        let mut push_if = |id: usize| {
            if !excluded.contains(&id)
                && (!float_only || nodes[id].dtype.is_float())
                && seen.insert(id)
            {
                out.push(id);
            }
        };
        for &inp in &nodes[nid].inputs {
            push_if(inp);
        }
        match &nodes[nid].kind {
            OpKind::CustomVjp {
                inputs: c_in,
                cot_args,
                bwd_body,
                bwd_results,
                ..
            } => {
                for &inp in c_in {
                    push_if(inp);
                }
                let mut inner_ex = excluded.clone();
                inner_ex.extend(cot_args.iter().copied());
                inner_ex.extend(bwd_body.iter().copied());
                for &bn in bwd_body {
                    Self::collect_node_externals(nodes, bn, &inner_ex, float_only, seen, out);
                }
                for &br in bwd_results {
                    if !inner_ex.contains(&br)
                        && (!float_only || nodes[br].dtype.is_float())
                        && seen.insert(br)
                    {
                        out.push(br);
                    }
                }
            }
            OpKind::Case { branches, .. } => {
                for (b_nodes, b_res) in branches {
                    let mut inner_ex = excluded.clone();
                    inner_ex.extend(b_nodes.iter().copied());
                    for &bn in b_nodes {
                        Self::collect_node_externals(nodes, bn, &inner_ex, float_only, seen, out);
                    }
                    for &br in b_res {
                        if !inner_ex.contains(&br)
                            && (!float_only || nodes[br].dtype.is_float())
                            && seen.insert(br)
                        {
                            out.push(br);
                        }
                    }
                }
            }
            OpKind::Remat {
                inputs: r_in,
                body: r_body,
                results: r_res,
            } => {
                for &inp in r_in {
                    push_if(inp);
                }
                let mut inner_ex = excluded.clone();
                inner_ex.extend(r_body.iter().copied());
                for &rn in r_body {
                    Self::collect_node_externals(nodes, rn, &inner_ex, float_only, seen, out);
                }
                for &rr in r_res {
                    if !inner_ex.contains(&rr)
                        && (!float_only || nodes[rr].dtype.is_float())
                        && seen.insert(rr)
                    {
                        out.push(rr);
                    }
                }
            }
            OpKind::While {
                iter_args,
                body: w_body,
                results: w_res,
                cond,
                ..
            } => {
                let mut inner_ex = excluded.clone();
                inner_ex.extend(iter_args.iter().copied());
                inner_ex.extend(w_body.iter().copied());
                if let Some((cn, cv)) = cond {
                    inner_ex.extend(cn.iter().copied());
                    for &c in cn {
                        Self::collect_node_externals(nodes, c, &inner_ex, float_only, seen, out);
                    }
                    if !inner_ex.contains(cv)
                        && (!float_only || nodes[*cv].dtype.is_float())
                        && seen.insert(*cv)
                    {
                        out.push(*cv);
                    }
                }
                for &wn in w_body {
                    Self::collect_node_externals(nodes, wn, &inner_ex, float_only, seen, out);
                }
                for &wr in w_res {
                    if !inner_ex.contains(&wr)
                        && (!float_only || nodes[wr].dtype.is_float())
                        && seen.insert(wr)
                    {
                        out.push(wr);
                    }
                }
            }
            _ => {}
        }
    }

    fn vjp_case(
        &mut self,
        case_id: usize,
        cots: &HashMap<usize, Val>,
    ) -> Result<Vec<(usize, Val)>> {
        let idx_id = self.nodes[case_id].inputs[0];
        let (is_if, branches) = match &self.nodes[case_id].kind {
            OpKind::Case {
                is_if, branches, ..
            } => (*is_if, branches.clone()),
            _ => unreachable!(),
        };

        let mut ext_seen = HashSet::new();
        let mut ext_ids: Vec<usize> = Vec::new();
        for (body, results) in &branches {
            let body_set: HashSet<usize> = body.iter().copied().collect();
            for &nid in body {
                Self::collect_node_externals(
                    &self.nodes,
                    nid,
                    &body_set,
                    true,
                    &mut ext_seen,
                    &mut ext_ids,
                );
            }
            for &rid in results {
                if !body_set.contains(&rid)
                    && self.nodes[rid].dtype.is_float()
                    && ext_seen.insert(rid)
                {
                    ext_ids.push(rid);
                }
            }
        }
        if ext_ids.is_empty() {
            return Ok(vec![]);
        }

        let ext_types: Vec<(Vec<usize>, Dtype)> = ext_ids
            .iter()
            .map(|&eid| (self.nodes[eid].shape.clone(), self.nodes[eid].dtype))
            .collect();

        let mut bwd_branches: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(branches.len());
        for (body, results) in &branches {
            let bwd_start = self.nodes.len();
            self.push_scope();
            let mut remap: HashMap<usize, usize> = HashMap::new();
            let mut cloned_ids: Vec<usize> = Vec::with_capacity(body.len());
            for &old_id in body {
                if !remap.contains_key(&old_id) {
                    let before = self.nodes.len();
                    let new_id = self.clone_subgraph_node(old_id, &mut remap);
                    if new_id >= before {
                        cloned_ids.push(new_id);
                    }
                }
            }

            let mut local_cot: HashMap<usize, Val> = HashMap::new();
            let mut inner_case_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
            let mut inner_custom_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
            let mut inner_remat_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
            let mut inner_fft_cots: HashMap<usize, (Option<Val>, Option<Val>)> = HashMap::new();
            let mut inner_slice_cots: HashMap<usize, Vec<SliceCot>> = HashMap::new();
            for (&slot, g) in cots {
                let old_res = results[slot];
                let new_res = *remap.get(&old_res).unwrap_or(&old_res);
                let merged = match local_cot.remove(&new_res) {
                    Some(prev) => self.ewise("add", prev, g.clone())?,
                    None => g.clone(),
                };
                local_cot.insert(new_res, merged);
            }

            for &nid in cloned_ids.iter().rev() {
                if let Some(cc) = inner_case_cots.remove(&nid) {
                    for (inp, contrib) in self.vjp_case(nid, &cc)? {
                        let merged = match local_cot.remove(&inp) {
                            Some(prev) => self.ewise("add", prev, contrib)?,
                            None => contrib,
                        };
                        local_cot.insert(inp, merged);
                    }
                    continue;
                }
                if let Some(cc) = inner_custom_cots.remove(&nid) {
                    for (inp, contrib) in self.vjp_custom_with_remap(nid, &cc, &remap)? {
                        let merged = match local_cot.remove(&inp) {
                            Some(prev) => self.ewise("add", prev, contrib)?,
                            None => contrib,
                        };
                        local_cot.insert(inp, merged);
                    }
                    continue;
                }
                if let Some(rc) = inner_remat_cots.remove(&nid) {
                    for (inp, contrib) in self.vjp_remat(nid, &rc)? {
                        let merged = match local_cot.remove(&inp) {
                            Some(prev) => self.ewise("add", prev, contrib)?,
                            None => contrib,
                        };
                        local_cot.insert(inp, merged);
                    }
                    continue;
                }
                if let Some((gre, gim)) = inner_fft_cots.remove(&nid) {
                    for (inp, contrib) in self.vjp_fft(nid, gre, gim)? {
                        let merged = match local_cot.remove(&inp) {
                            Some(prev) => self.ewise("add", prev, contrib)?,
                            None => contrib,
                        };
                        local_cot.insert(inp, merged);
                    }
                    continue;
                }
                if let Some(slices) = inner_slice_cots.remove(&nid) {
                    let contrib = self.assemble_slice_cots(nid, slices)?;
                    let merged = self.merge_cot_val(local_cot.remove(&nid), contrib)?;
                    local_cot.insert(nid, merged);
                }
                let Some(g) = local_cot.get(&nid).cloned() else {
                    continue;
                };
                if let OpKind::Slice(dim, start, limit) = self.nodes[nid].kind {
                    let parent = self.nodes[nid].inputs[0];
                    inner_slice_cots
                        .entry(parent)
                        .or_default()
                        .push((dim, start, limit, g));
                    continue;
                }
                if let OpKind::Proj(k) = self.nodes[nid].kind {
                    let parent = self.nodes[nid].inputs[0];
                    if matches!(self.nodes[parent].kind, OpKind::Case { .. }) {
                        let entry = inner_case_cots.entry(parent).or_default();
                        let merged = match entry.remove(&k) {
                            Some(prev) => self.ewise("add", prev, g)?,
                            None => g,
                        };
                        entry.insert(k, merged);
                        continue;
                    }
                    if matches!(self.nodes[parent].kind, OpKind::CustomVjp { .. }) {
                        let entry = inner_custom_cots.entry(parent).or_default();
                        let merged = match entry.remove(&k) {
                            Some(prev) => self.ewise("add", prev, g)?,
                            None => g,
                        };
                        entry.insert(k, merged);
                        continue;
                    }
                    if matches!(self.nodes[parent].kind, OpKind::Remat { .. }) {
                        let entry = inner_remat_cots.entry(parent).or_default();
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
                        let entry = inner_fft_cots.entry(parent).or_insert((None, None));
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
                for (inp, contrib) in self.vjp(nid, &g)? {
                    let merged = self.merge_cot_val(local_cot.remove(&inp), contrib)?;
                    local_cot.insert(inp, merged);
                }
            }
            let mut rem_case_slices: Vec<(usize, Vec<SliceCot>)> =
                inner_slice_cots.into_iter().collect();
            rem_case_slices.sort_by_key(|(pid, _)| *pid);
            for (pid, slices) in rem_case_slices {
                let contrib = self.assemble_slice_cots(pid, slices)?;
                let merged = self.merge_cot_val(local_cot.remove(&pid), contrib)?;
                local_cot.insert(pid, merged);
            }

            let mut branch_res = Vec::with_capacity(ext_ids.len());
            for (&eid, (sh, dt)) in ext_ids.iter().zip(&ext_types) {
                let dv = match local_cot.remove(&eid) {
                    Some(v) => {
                        if v.dtype != *dt && !dt.is_fp8_or_fp4() {
                            self.convert(&v, *dt)
                        } else {
                            v
                        }
                    }
                    None => self.zeros(sh, *dt),
                };
                branch_res.push(dv.id);
            }
            let bwd_body: Vec<usize> = (bwd_start..self.nodes.len())
                .filter(|id| !self.claimed.contains(id))
                .collect();
            self.claimed.extend(bwd_body.iter().copied());
            self.pop_scope();
            bwd_branches.push((bwd_body, branch_res));
        }

        let bwd_case = self.emit(
            OpKind::Case {
                is_if,
                branches: bwd_branches,
                result_types: ext_types.clone(),
            },
            vec![idx_id],
            vec![],
            Dtype::I64,
        );
        let mut contribs = Vec::with_capacity(ext_ids.len());
        for (slot, (&eid, (sh, dt))) in ext_ids.iter().zip(&ext_types).enumerate() {
            let proj = self.emit(OpKind::Proj(slot), vec![bwd_case.id], sh.clone(), *dt);
            contribs.push((eid, proj));
        }
        Ok(contribs)
    }

    fn vjp_remat(
        &mut self,
        remat_id: usize,
        cots: &HashMap<usize, Val>,
    ) -> Result<Vec<(usize, Val)>> {
        let (inputs, body, results) = match &self.nodes[remat_id].kind {
            OpKind::Remat {
                inputs,
                body,
                results,
            } => (inputs.clone(), body.clone(), results.clone()),
            _ => unreachable!(),
        };
        let body_set: HashSet<usize> = body.iter().copied().collect();

        let mut ext_seen = HashSet::new();
        let mut ext_ids: Vec<usize> = Vec::new();
        for &id in &inputs {
            if !body_set.contains(&id) && ext_seen.insert(id) {
                ext_ids.push(id);
            }
        }
        for &nid in &body {
            Self::collect_node_externals(
                &self.nodes,
                nid,
                &body_set,
                false,
                &mut ext_seen,
                &mut ext_ids,
            );
        }

        self.push_scope();
        let mut remap: HashMap<usize, usize> = HashMap::new();
        let mut barrier_to_ext: HashMap<usize, usize> = HashMap::new();
        for &ext_id in &ext_ids {
            let ext_val = self.val(ext_id);
            if ext_val.dtype.is_float() {
                let fenced = self.emit(
                    OpKind::OptBarrier,
                    vec![ext_id],
                    ext_val.shape,
                    ext_val.dtype,
                );
                remap.insert(ext_id, fenced.id);
                barrier_to_ext.insert(fenced.id, ext_id);
            }
        }

        let mut remat_ids: Vec<usize> = Vec::with_capacity(body.len());
        for &old_id in &body {
            if !remap.contains_key(&old_id) {
                let before = self.nodes.len();
                let new_id = self.clone_subgraph_node(old_id, &mut remap);
                if new_id >= before {
                    remat_ids.push(new_id);
                }
            }
        }

        let mut local_cot: HashMap<usize, Val> = HashMap::new();
        let mut inner_remat_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut inner_custom_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut inner_case_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut inner_while_cots: HashMap<usize, HashMap<usize, Val>> = HashMap::new();
        let mut inner_fft_cots: HashMap<usize, (Option<Val>, Option<Val>)> = HashMap::new();
        let mut inner_slice_cots: HashMap<usize, Vec<SliceCot>> = HashMap::new();
        for (&slot, g) in cots {
            let old_res = results[slot];
            let new_res = *remap.get(&old_res).unwrap_or(&old_res);
            let merged = match local_cot.remove(&new_res) {
                Some(prev) => self.ewise("add", prev, g.clone())?,
                None => g.clone(),
            };
            local_cot.insert(new_res, merged);
        }

        for &nid in remat_ids.iter().rev() {
            if let Some(rc) = inner_remat_cots.remove(&nid) {
                for (inp, contrib) in self.vjp_remat(nid, &rc)? {
                    let merged = match local_cot.remove(&inp) {
                        Some(prev) => self.ewise("add", prev, contrib)?,
                        None => contrib,
                    };
                    local_cot.insert(inp, merged);
                }
                continue;
            }
            if let Some(cc) = inner_custom_cots.remove(&nid) {
                for (inp, contrib) in self.vjp_custom_with_remap(nid, &cc, &remap)? {
                    let merged = match local_cot.remove(&inp) {
                        Some(prev) => self.ewise("add", prev, contrib)?,
                        None => contrib,
                    };
                    local_cot.insert(inp, merged);
                }
                continue;
            }
            if let Some(cc) = inner_case_cots.remove(&nid) {
                for (inp, contrib) in self.vjp_case(nid, &cc)? {
                    let merged = match local_cot.remove(&inp) {
                        Some(prev) => self.ewise("add", prev, contrib)?,
                        None => contrib,
                    };
                    local_cot.insert(inp, merged);
                }
                continue;
            }
            if let Some(wc) = inner_while_cots.remove(&nid) {
                for (inp, contrib) in self.vjp_checkpointed_while(nid, &wc)? {
                    let merged = match local_cot.remove(&inp) {
                        Some(prev) => self.ewise("add", prev, contrib)?,
                        None => contrib,
                    };
                    local_cot.insert(inp, merged);
                }
                continue;
            }
            if let Some((gre, gim)) = inner_fft_cots.remove(&nid) {
                for (inp, contrib) in self.vjp_fft(nid, gre, gim)? {
                    let merged = match local_cot.remove(&inp) {
                        Some(prev) => self.ewise("add", prev, contrib)?,
                        None => contrib,
                    };
                    local_cot.insert(inp, merged);
                }
                continue;
            }
            if let Some(slices) = inner_slice_cots.remove(&nid) {
                let contrib = self.assemble_slice_cots(nid, slices)?;
                let merged = self.merge_cot_val(local_cot.remove(&nid), contrib)?;
                local_cot.insert(nid, merged);
            }
            let Some(g) = local_cot.get(&nid).cloned() else {
                continue;
            };
            if let OpKind::Slice(dim, start, limit) = self.nodes[nid].kind {
                let parent = self.nodes[nid].inputs[0];
                inner_slice_cots
                    .entry(parent)
                    .or_default()
                    .push((dim, start, limit, g));
                continue;
            }
            if let OpKind::Proj(k) = self.nodes[nid].kind {
                let parent = self.nodes[nid].inputs[0];
                if matches!(self.nodes[parent].kind, OpKind::Remat { .. }) {
                    let entry = inner_remat_cots.entry(parent).or_default();
                    let merged = match entry.remove(&k) {
                        Some(prev) => self.ewise("add", prev, g)?,
                        None => g,
                    };
                    entry.insert(k, merged);
                    continue;
                }
                if matches!(self.nodes[parent].kind, OpKind::CustomVjp { .. }) {
                    let entry = inner_custom_cots.entry(parent).or_default();
                    let merged = match entry.remove(&k) {
                        Some(prev) => self.ewise("add", prev, g)?,
                        None => g,
                    };
                    entry.insert(k, merged);
                    continue;
                }
                if matches!(self.nodes[parent].kind, OpKind::Case { .. }) {
                    let entry = inner_case_cots.entry(parent).or_default();
                    let merged = match entry.remove(&k) {
                        Some(prev) => self.ewise("add", prev, g)?,
                        None => g,
                    };
                    entry.insert(k, merged);
                    continue;
                }
                if matches!(
                    self.nodes[parent].kind,
                    OpKind::While {
                        checkpoint: Some(_),
                        ..
                    }
                ) {
                    let entry = inner_while_cots.entry(parent).or_default();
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
                    let entry = inner_fft_cots.entry(parent).or_insert((None, None));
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
            for (inp, contrib) in self.vjp(nid, &g)? {
                let merged = self.merge_cot_val(local_cot.remove(&inp), contrib)?;
                local_cot.insert(inp, merged);
            }
        }
        let mut rem_remat_slices: Vec<(usize, Vec<SliceCot>)> =
            inner_slice_cots.into_iter().collect();
        rem_remat_slices.sort_by_key(|(pid, _)| *pid);
        for (pid, slices) in rem_remat_slices {
            let contrib = self.assemble_slice_cots(pid, slices)?;
            let merged = self.merge_cot_val(local_cot.remove(&pid), contrib)?;
            local_cot.insert(pid, merged);
        }
        self.pop_scope();

        let mut contribs = Vec::new();
        for (fenced_id, ext_id) in barrier_to_ext {
            if let Some(g) = local_cot.remove(&fenced_id) {
                contribs.push((ext_id, g));
            }
        }
        for &ext_id in &ext_ids {
            if let Some(g) = local_cot.remove(&ext_id) {
                contribs.push((ext_id, g));
            }
        }
        Ok(contribs)
    }

    fn vjp_fft(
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

    fn mask_scatter_gather_oob(&mut self, idx: &Val, dim: usize, gathered: &Val) -> Result<Val> {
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
