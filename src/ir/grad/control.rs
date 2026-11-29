use std::collections::{HashMap, HashSet};

use super::{DEFER_FP8_GRAD_UNSCALE, SliceCot};
use crate::error::{Error, Result};
use crate::ir::graph::{CheckpointedLoop, Dtype, FftKind, Graph, OpKind, Val};

impl Graph {
    pub(super) fn vjp_checkpointed_while(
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

    pub(super) fn clone_subgraph_node(
        &mut self,
        old_id: usize,
        remap: &mut HashMap<usize, usize>,
    ) -> usize {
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

    pub(super) fn vjp_custom(
        &mut self,
        custom_id: usize,
        cots: &HashMap<usize, Val>,
    ) -> Result<Vec<(usize, Val)>> {
        self.vjp_custom_with_remap(custom_id, cots, &HashMap::new())
    }

    pub(super) fn vjp_custom_with_remap(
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

    pub(super) fn collect_node_externals(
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

    pub(super) fn vjp_case(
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

    pub(super) fn vjp_remat(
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
}
