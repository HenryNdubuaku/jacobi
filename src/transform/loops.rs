use super::{CloneViaLeaves, eval, module_error_like};
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, OpKind, Val};
use crate::ir::trace::{is_tracing, with_active_trace};
use crate::module::{Module, leaves, unflatten};
use crate::tensor::Tensor;

pub fn for_loop<S: Module>(steps: usize, init: S, body: impl Fn(Tensor, S) -> S) -> S {
    if !is_tracing() {
        return match eval(|| for_loop_traced(steps, init.clone_via_leaves(), &body)) {
            Ok(s) => s,
            Err(e) => module_error_like(&init, &e),
        };
    }
    for_loop_traced(steps, init, &body)
}

pub fn for_loop_selective<S: Module>(
    steps: usize,
    ckpt_steps: usize,
    init: S,
    body: impl Fn(Tensor, S) -> S,
) -> S {
    let ckpt = ckpt_steps.min(steps);
    let mut state = if ckpt > 0 {
        for_loop(ckpt, init, &body)
    } else {
        init
    };
    for i in ckpt..steps {
        state = body(Tensor::scalar_i64(i as i64), state);
    }
    state
}

/// Estimates how many leading iterations out of `steps` should be activation-checkpointed
/// based on the carried state footprint and the active accelerator's HBM budget.
///
/// Honors an explicit `JACOBI_CKPT_LAYERS=<N>` override when set. Otherwise queries the active
/// device's `MemoryStats::bytes_limit` (when reported, e.g. on CUDA/TPU) and keeps as many
/// trailing layers uncheckpointed as fit within 65% of device HBM (`state_bytes * mult` per layer,
/// default `mult = 24`, overridable via `JACOBI_AUTO_CKPT_MULT`). On backends without a reported
/// device memory limit (such as CPU), defaults to full checkpointing (`steps`).
pub fn auto_ckpt_steps<S: Module>(steps: usize, sample_state: &S) -> usize {
    if steps == 0 {
        return 0;
    }
    if let Ok(raw) = std::env::var("JACOBI_CKPT_LAYERS") {
        if let Ok(n) = raw.parse::<usize>() {
            return n.min(steps);
        }
    }
    let limit_bytes = crate::runtime::default_engine()
        .ok()
        .and_then(|e| {
            if matches!(e.backend_name(), "cuda" | "tpu" | "rocm") {
                e.memory_stats(0).ok().and_then(|ms| ms.bytes_limit)
            } else {
                None
            }
        })
        .filter(|&b| b > 0)
        .map(|b| b as u128);

    let Some(limit) = limit_bytes else {
        return steps;
    };

    let state_bytes: u128 = leaves(sample_state)
        .iter()
        .map(|t| {
            let elems: u128 = t
                .shape()
                .iter()
                .map(|&d| d as u128)
                .product::<u128>()
                .max(1);
            elems * (t.dtype().byte_size().max(1) as u128)
        })
        .sum();
    if state_bytes == 0 {
        return 0;
    }
    let mult: u128 = std::env::var("JACOBI_AUTO_CKPT_MULT")
        .ok()
        .and_then(|v| v.parse::<u128>().ok())
        .filter(|&m| m >= 1)
        .unwrap_or(24);
    let per_layer = state_bytes.saturating_mul(mult).max(1);
    let budget = (limit * 65) / 100;
    let max_unckpd = ((budget / per_layer) as usize).min(steps);
    steps.saturating_sub(max_unckpd)
}

/// Runs `steps` iterations with memory-aware automatic selective checkpointing (see [`auto_ckpt_steps`]).
///
/// Unrolls trailing layers when device HBM permits (avoiding ~33% backward activation recomputation
/// on high-memory accelerators like B200/H200) while automatically checkpointing leading layers when
/// activation footprints approach the device limit.
pub fn for_loop_auto<S: Module>(steps: usize, init: S, body: impl Fn(Tensor, S) -> S) -> S {
    let ckpt = auto_ckpt_steps(steps, &init);
    for_loop_selective(steps, ckpt, init, body)
}

/// Like [`scan`], but checkpoints only the first `ckpt_steps` steps and unrolls the remaining
/// `ckpt_steps..steps` steps without activation recomputation, concatenating stacked `Y` outputs
/// along axis 0.
pub fn scan_selective<S, X, Y>(
    xs: &X,
    ckpt_steps: usize,
    init: S,
    body: impl Fn(S, X) -> (S, Y),
) -> (S, Y)
where
    S: Module,
    X: Module,
    Y: Module,
{
    let x_leaves = leaves(xs);
    let steps = match x_leaves.first().and_then(|t| t.shape().first().copied()) {
        Some(n) if n > 0 => n,
        _ => return scan(xs, init, body),
    };
    let ckpt = ckpt_steps.min(steps);
    if ckpt >= steps {
        return scan(xs, init, body);
    }

    let mut carry = init;
    let mut y_chunks: Vec<Vec<Tensor>> = Vec::with_capacity(steps - ckpt + usize::from(ckpt > 0));
    let mut y_template: Option<Y> = None;

    if ckpt > 0 {
        let head_leaves: Vec<Tensor> = x_leaves.iter().map(|t| t.slice_axis(0, 0, ckpt)).collect();
        let xs_head = unflatten(xs, &head_leaves).expect("scan_selective head unflatten");
        let (next_carry, y_head) = scan(&xs_head, carry, &body);
        carry = next_carry;
        y_chunks.push(leaves(&y_head));
        y_template = Some(y_head);
    }

    for k in ckpt..steps {
        let step_leaves: Vec<Tensor> = x_leaves
            .iter()
            .map(|t| {
                let mut elem_shape = t.shape();
                elem_shape.remove(0);
                t.slice_axis(0, k, k + 1).reshape(&elem_shape)
            })
            .collect();
        let x_k = unflatten(xs, &step_leaves).expect("scan_selective step unflatten");
        let (next_carry, y_k) = body(carry, x_k);
        carry = next_carry;
        let y_k_unsqueezed: Vec<Tensor> =
            leaves(&y_k).into_iter().map(|t| t.unsqueeze(0)).collect();
        if y_template.is_none() {
            let tpl = unflatten(&y_k, &y_k_unsqueezed).expect("scan_selective y template");
            y_template = Some(tpl);
        }
        y_chunks.push(y_k_unsqueezed);
    }

    let tpl = y_template.expect("steps > 0");
    let n_y = y_chunks[0].len();
    let mut merged = Vec::with_capacity(n_y);
    for leaf_idx in 0..n_y {
        let parts: Vec<&Tensor> = y_chunks.iter().map(|c| &c[leaf_idx]).collect();
        merged.push(Tensor::concat(&parts, 0));
    }
    let ys = unflatten(&tpl, &merged).expect("scan_selective y unflatten");
    (carry, ys)
}

/// Like [`scan`], with memory-aware automatic selective checkpointing (see [`auto_ckpt_steps`]).
pub fn scan_auto<S, X, Y>(xs: &X, init: S, body: impl Fn(S, X) -> (S, Y)) -> (S, Y)
where
    S: Module,
    X: Module,
    Y: Module,
{
    let steps = leaves(xs)
        .first()
        .and_then(|t| t.shape().first().copied())
        .unwrap_or(0);
    let ckpt = auto_ckpt_steps(steps, &init);
    scan_selective(xs, ckpt, init, body)
}

pub fn scan<S, X, Y>(xs: &X, init: S, body: impl Fn(S, X) -> (S, Y)) -> (S, Y)
where
    S: Module,
    X: Module,
    Y: Module,
{
    if !is_tracing() {
        let init_c = init.clone_via_leaves();
        return match eval(|| scan_traced(xs, init_c, &body)) {
            Ok(pair) => pair,
            Err(e) => {
                let dummy_x_leaves: Vec<Tensor> = leaves(xs)
                    .iter()
                    .map(|t| Tensor::zeros(&t.shape()[1..]).to_dtype(t.dtype()))
                    .collect();
                let dummy_x = unflatten(xs, &dummy_x_leaves).unwrap();
                let (_, y_tpl) = body(init.clone_via_leaves(), dummy_x);
                (module_error_like(&init, &e), module_error_like(&y_tpl, &e))
            }
        };
    }
    scan_traced(xs, init, &body)
}

/// Applies `f` across axis 0 of `inputs` in chunks of at most `chunk_size`, concatenating outputs
/// along axis 0 and checkpointing each chunk during reverse-mode differentiation.
///
/// Peak activation memory during `grad` scales with `chunk_size` rather than the full leading
/// dimension `n`. All tensor leaves of `inputs` must have rank >= 1 and share the same leading
/// dimension `n`; every tensor leaf produced by `f` must likewise have rank >= 1 with leading
/// dimension matching the chunk size passed into `f`.
pub fn map_chunks<I: Module, O: Module>(chunk_size: usize, inputs: &I, f: impl Fn(I) -> O) -> O {
    if !is_tracing() {
        let inp = inputs.clone_via_leaves();
        return match eval(|| map_chunks_traced(chunk_size, &inp, &f)) {
            Ok(out) => out,
            Err(e) => {
                let tpl = f(inputs.clone_via_leaves());
                module_error_like(&tpl, &e)
            }
        };
    }
    map_chunks_traced(chunk_size, inputs, &f)
}

fn map_chunks_traced<I: Module, O: Module>(chunk_size: usize, inputs: &I, f: &dyn Fn(I) -> O) -> O {
    let record_err = |err: Error| -> O {
        with_active_trace(|tr| tr.record_error(err.clone()));
        let tpl = f(inputs.clone_via_leaves());
        module_error_like(&tpl, &err)
    };
    if chunk_size == 0 {
        return record_err(Error::msg("map_chunks requires chunk_size >= 1"));
    }
    let in_leaves = leaves(inputs);
    let n = match in_leaves.first() {
        Some(t) if !t.shape().is_empty() => t.shape()[0],
        _ => {
            return record_err(Error::msg(
                "map_chunks requires at least one tensor leaf with rank >= 1",
            ));
        }
    };
    for t in &in_leaves {
        if t.shape().first().copied() != Some(n) {
            return record_err(Error::msg(format!(
                "map_chunks inputs must share leading length {}, got {:?}",
                n,
                t.shape()
            )));
        }
    }
    if n <= chunk_size {
        return f(inputs.clone_via_leaves());
    }

    let num_chunks = n.div_ceil(chunk_size);
    let mut chunk_outputs: Vec<Vec<Tensor>> = Vec::with_capacity(num_chunks);
    let mut template_out: Option<O> = None;

    for c in 0..num_chunks {
        let start = c * chunk_size;
        let end = (start + chunk_size).min(n);
        let cur_len = end - start;
        let chunk_leaves: Vec<Tensor> = in_leaves
            .iter()
            .map(|t| t.slice_axis(0, start, end))
            .collect();
        let chunk_in = unflatten(inputs, &chunk_leaves).expect("map_chunks input unflatten");
        let out = crate::transform::checkpoint(f, &chunk_in);
        let out_leaves = leaves(&out);
        for (leaf_idx, ot) in out_leaves.iter().enumerate() {
            if ot.shape().first().copied() != Some(cur_len) {
                let err = Error::msg(format!(
                    "map_chunks output leaf {} has shape {:?}, expected leading dimension {}",
                    leaf_idx,
                    ot.shape(),
                    cur_len
                ));
                with_active_trace(|tr| tr.record_error(err.clone()));
                return module_error_like(&out, &err);
            }
        }
        if template_out.is_none() {
            template_out = Some(out);
        }
        chunk_outputs.push(out_leaves);
    }

    let tpl = template_out.expect("num_chunks >= 2");
    let num_out_leaves = chunk_outputs[0].len();
    let mut merged = Vec::with_capacity(num_out_leaves);
    for leaf_idx in 0..num_out_leaves {
        let parts: Vec<&Tensor> = chunk_outputs.iter().map(|co| &co[leaf_idx]).collect();
        merged.push(Tensor::concat(&parts, 0));
    }
    unflatten(&tpl, &merged).expect("map_chunks output unflatten")
}

fn scan_traced<S, X, Y>(xs: &X, init: S, body: &dyn Fn(S, X) -> (S, Y)) -> (S, Y)
where
    S: Module,
    X: Module,
    Y: Module,
{
    let x_leaves = leaves(xs);
    let steps = match x_leaves.first() {
        Some(t) if !t.shape().is_empty() => t.shape()[0],
        _ => {
            let err = Error::msg("scan requires at least one tensor with rank >= 1");
            with_active_trace(|tr| tr.record_error(err.clone()));
            let (_, y_tpl) = body(init.clone_via_leaves(), xs.clone_via_leaves());
            return (
                module_error_like(&init, &err),
                module_error_like(&y_tpl, &err),
            );
        }
    };
    for t in &x_leaves {
        if t.shape().first().copied() != Some(steps) {
            let err = Error::msg(format!(
                "scan inputs must share leading length {}, got {:?}",
                steps,
                t.shape()
            ));
            with_active_trace(|tr| tr.record_error(err.clone()));
            let (_, y_tpl) = body(init.clone_via_leaves(), xs.clone_via_leaves());
            return (
                module_error_like(&init, &err),
                module_error_like(&y_tpl, &err),
            );
        }
    }

    let probe_x_leaves: Vec<Tensor> = x_leaves.iter().map(|t| t.index(0)).collect();
    let probe_x = unflatten(xs, &probe_x_leaves).unwrap();
    let (_, y_probe) = body(init.clone_via_leaves(), probe_x);
    let y_probe_leaves = leaves(&y_probe);
    let y_buf_leaves: Vec<Tensor> = y_probe_leaves
        .iter()
        .map(|yt| {
            let mut sh = vec![steps];
            sh.extend(yt.shape());
            Tensor::zeros(&sh).to_dtype(yt.dtype())
        })
        .collect();
    let ys_init = unflatten(&y_probe, &y_buf_leaves).unwrap();

    for_loop_traced(steps, (init, ys_init), &|step, (carry, ys)| {
        let cur_x_leaves: Vec<Tensor> = x_leaves
            .iter()
            .map(|xt| {
                let mut elem_shape = xt.shape();
                elem_shape.remove(0);
                xt.dynamic_slice(&step, 1).reshape(&elem_shape)
            })
            .collect();
        let cur_x = unflatten(xs, &cur_x_leaves).unwrap();
        let (next_carry, y_step) = body(carry, cur_x);
        let y_step_leaves = leaves(&y_step);
        let ys_leaves = leaves(&ys);
        let next_ys_leaves: Vec<Tensor> = ys_leaves
            .iter()
            .zip(&y_step_leaves)
            .map(|(buf, yt)| dynamic_update_row(buf, yt, &step))
            .collect();
        let next_ys = unflatten(&ys, &next_ys_leaves).unwrap();
        (next_carry, next_ys)
    })
}

fn dynamic_update_row(buf: &Tensor, row: &Tensor, idx: &Tensor) -> Tensor {
    with_active_trace(|tr| {
        let res = (|| -> Result<BVal> {
            let b = tr.lift(buf)?;
            let r = tr.lift(row)?;
            let k = tr.lift(idx)?;
            let mut upd_shape = vec![1];
            upd_shape.extend_from_slice(&r.val.shape);
            let upd = tr.graph.reshape(&r.val, upd_shape);
            let k_i64 = tr.graph.convert(&k.val, Dtype::I64);
            let zero_i64 = tr.graph.constant(0.0, Dtype::I64);
            let mut inputs = vec![b.val.id, upd.id, k_i64.id];
            for _ in 1..b.val.shape.len() {
                inputs.push(zero_i64.id);
            }
            let out = tr.graph.emit(
                OpKind::DynUpdateSlice,
                inputs,
                b.val.shape.clone(),
                b.val.dtype,
            );
            Ok(BVal {
                val: out,
                bdims: b.bdims,
            })
        })();
        match res {
            Ok(bv) => tr.wrap(bv),
            Err(e) => {
                tr.record_error(e);
                let d = tr.dummy();
                tr.wrap(d)
            }
        }
    })
    .unwrap()
}

fn for_loop_traced<S: Module>(steps: usize, init: S, body: &dyn Fn(Tensor, S) -> S) -> S {
    if steps == 0 {
        return init;
    }
    let (grad_depth, region_depth) =
        with_active_trace(|tr| (tr.grad_depth, tr.region_depth)).unwrap();

    if grad_depth > 1 || (grad_depth == 1 && region_depth > 0) {
        let mut state = init;
        for k in 0..steps {
            let step_t = with_active_trace(|tr| {
                let val = tr.graph.constant(k as f64, Dtype::I64);
                tr.wrap(BVal { val, bdims: 0 })
            })
            .unwrap();
            state = body(step_t, state);
        }
        return state;
    }

    struct ForLoopSetup {
        body_start: usize,
        limit: Val,
        counter_init: Val,
        counter_arg: Val,
        lifted_init: Vec<BVal>,
        arg_bvals: Vec<BVal>,
        arg_tensors: Vec<Tensor>,
        tape_inits: Vec<Val>,
        tape_args: Vec<Val>,
        compute_start: usize,
    }

    let checkpoint = grad_depth == 1;
    let init_leaves = leaves(&init);
    let setup: Result<ForLoopSetup> = with_active_trace(|tr| {
        let mut lifted_init = Vec::with_capacity(init_leaves.len());
        for t in &init_leaves {
            lifted_init.push(tr.lift(t)?);
        }
        let limit = tr.graph.constant(steps as f64, Dtype::I64);
        let counter_init = tr.graph.constant(0.0, Dtype::I64);

        let mut tape_inits = Vec::new();
        if checkpoint {
            for b in &lifted_init {
                let mut tshape = vec![steps];
                tshape.extend_from_slice(&b.val.shape);
                tape_inits.push(tr.graph.zeros(&tshape, b.val.dtype));
            }
        }

        let body_start = tr.graph.nodes.len();
        tr.graph.push_scope();
        let counter_arg = tr.graph.emit(OpKind::IterArg, vec![], vec![], Dtype::I64);
        let arg_bvals: Vec<BVal> = lifted_init
            .iter()
            .map(|b| {
                let val = tr
                    .graph
                    .emit(OpKind::IterArg, vec![], b.val.shape.clone(), b.val.dtype);
                BVal {
                    val,
                    bdims: b.bdims,
                }
            })
            .collect();
        let mut tape_args = Vec::new();
        if checkpoint {
            for ti in &tape_inits {
                tape_args.push(
                    tr.graph
                        .emit(OpKind::IterArg, vec![], ti.shape.clone(), ti.dtype),
                );
            }
        }
        let arg_tensors: Vec<Tensor> = arg_bvals.iter().map(|b| tr.wrap(b.clone())).collect();
        tr.region_depth += 1;
        tr.push_loop_rng();
        let compute_start = tr.graph.nodes.len();
        Ok(ForLoopSetup {
            body_start,
            limit,
            counter_init,
            counter_arg,
            lifted_init,
            arg_bvals,
            arg_tensors,
            tape_inits,
            tape_args,
            compute_start,
        })
    })
    .unwrap();

    let ForLoopSetup {
        body_start,
        limit,
        counter_init,
        counter_arg,
        lifted_init,
        arg_bvals,
        arg_tensors,
        tape_inits,
        tape_args,
        compute_start,
    } = match setup {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            return module_error_like(&init, &e);
        }
    };

    let counter_t = with_active_trace(|tr| {
        tr.wrap(BVal {
            val: counter_arg.clone(),
            bdims: 0,
        })
    })
    .unwrap();
    let state_in = unflatten(&init, &arg_tensors).unwrap();
    let state_out = body(counter_t, state_in);
    let out_leaves = leaves(&state_out);

    let finish: Result<Vec<Tensor>> = with_active_trace(|tr| {
        let compute_end = tr.graph.nodes.len();
        tr.region_depth -= 1;
        let loop_rng = tr.pop_loop_rng();
        if out_leaves.len() != arg_bvals.len() {
            tr.graph.pop_scope();
            return Err(Error::msg(format!(
                "for_loop body returned {} leaves, expected {}",
                out_leaves.len(),
                arg_bvals.len()
            )));
        }

        let mut compute_results = Vec::with_capacity(arg_bvals.len());
        for (i, (t, expected)) in out_leaves.iter().zip(&arg_bvals).enumerate() {
            let b = tr.lift(t)?;
            if b.val.shape != expected.val.shape || b.val.dtype != expected.val.dtype {
                tr.graph.pop_scope();
                return Err(Error::msg(format!(
                    "for_loop carried leaf {} changed type: {:?}:{} vs {:?}:{}",
                    i, expected.val.shape, expected.val.dtype, b.val.shape, b.val.dtype
                )));
            }
            compute_results.push(b.val.id);
        }

        let compute_body: Vec<usize> = (compute_start..compute_end)
            .filter(|id| {
                !tr.graph.claimed.contains(id)
                    && !matches!(tr.graph.nodes[*id].kind, OpKind::IterArg)
            })
            .collect();

        let mut tape_results = Vec::new();
        if checkpoint {
            let zero_i64 = tr.graph.constant(0.0, Dtype::I64);
            for (arg_b, tape_arg) in arg_bvals.iter().zip(&tape_args) {
                let mut upd_shape = vec![1];
                upd_shape.extend_from_slice(&arg_b.val.shape);
                let upd = tr.graph.reshape(&arg_b.val, upd_shape);
                let mut dus_in = vec![tape_arg.id, upd.id, counter_arg.id];
                for _ in 1..tape_arg.shape.len() {
                    dus_in.push(zero_i64.id);
                }
                let next_tape = tr.graph.emit(
                    OpKind::DynUpdateSlice,
                    dus_in,
                    tape_arg.shape.clone(),
                    tape_arg.dtype,
                );
                tape_results.push(next_tape.id);
            }
        }

        let mut rng_tape_arg: Option<Val> = None;
        let mut rng_tape_result: Option<usize> = None;
        if checkpoint {
            if let Some((ref rng_iter_arg, _)) = loop_rng {
                let rt_arg = tr
                    .graph
                    .emit(OpKind::IterArg, vec![], vec![steps, 2], Dtype::U32);
                let upd = tr.graph.reshape(rng_iter_arg, vec![1, 2]);
                let zero_i64 = tr.graph.constant(0.0, Dtype::I64);
                let next_rt = tr.graph.emit(
                    OpKind::DynUpdateSlice,
                    vec![rt_arg.id, upd.id, counter_arg.id, zero_i64.id],
                    vec![steps, 2],
                    Dtype::U32,
                );
                rng_tape_arg = Some(rt_arg);
                rng_tape_result = Some(next_rt.id);
            }
        }

        let one = tr.graph.constant(1.0, Dtype::I64);
        let next_counter = tr.graph.ewise("add", counter_arg.clone(), one)?;

        let body_nodes: Vec<usize> = (body_start..tr.graph.nodes.len())
            .filter(|id| !tr.graph.claimed.contains(id))
            .collect();
        tr.graph.claimed.extend(body_nodes.iter().copied());
        tr.graph.pop_scope();

        let mut iter_args = vec![counter_arg.id];
        iter_args.extend(arg_bvals.iter().map(|b| b.val.id));
        iter_args.extend(tape_args.iter().map(|v| v.id));

        let mut inputs = vec![counter_init.id];
        inputs.extend(lifted_init.iter().map(|b| b.val.id));
        inputs.extend(tape_inits.iter().map(|v| v.id));

        let mut results = vec![next_counter.id];
        results.extend_from_slice(&compute_results);
        results.extend_from_slice(&tape_results);

        let mut rng_iter_idx = None;
        let mut rng_tape_idx = None;
        let rng_out_idx = if let Some((rng_iter_arg, body_rng_out)) = loop_rng {
            let outer_rng_in = tr.ensure_rng_key();
            let idx = iter_args.len();
            iter_args.push(rng_iter_arg.id);
            inputs.push(outer_rng_in.id);
            results.push(body_rng_out.id);
            rng_iter_idx = Some(idx);
            if let (Some(rt_arg), Some(rt_res)) = (rng_tape_arg, rng_tape_result) {
                let rt_init = tr.graph.zeros(&[steps, 2], Dtype::U32);
                let tidx = iter_args.len();
                iter_args.push(rt_arg.id);
                inputs.push(rt_init.id);
                results.push(rt_res);
                rng_tape_idx = Some(tidx);
            }
            Some(idx)
        } else {
            None
        };

        let cp_meta = if checkpoint {
            Some(Box::new(crate::ir::graph::CheckpointedLoop {
                steps,
                state_count: arg_bvals.len(),
                compute_body,
                compute_results,
                rng_iter_idx,
                rng_tape_idx,
            }))
        } else {
            None
        };

        let w = tr.graph.emit(
            OpKind::While {
                iter_args,
                results,
                body: body_nodes,
                limit: limit.id,
                cond: None,
                checkpoint: cp_meta,
            },
            inputs,
            vec![],
            Dtype::I64,
        );
        let mut proj = Vec::with_capacity(arg_bvals.len());
        for (k, b) in arg_bvals.iter().enumerate() {
            let val = tr.graph.emit(
                OpKind::Proj(k + 1),
                vec![w.id],
                b.val.shape.clone(),
                b.val.dtype,
            );
            proj.push(tr.wrap(BVal {
                val,
                bdims: b.bdims,
            }));
        }
        if let Some(idx) = rng_out_idx {
            let rng_proj = tr
                .graph
                .emit(OpKind::Proj(idx), vec![w.id], vec![2], Dtype::U32);
            tr.rng_current = Some(rng_proj);
        }
        Ok(proj)
    })
    .unwrap();

    match finish {
        Ok(proj) => unflatten(&init, &proj).unwrap(),
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            module_error_like(&init, &e)
        }
    }
}

pub fn while_loop<S: Module>(init: S, cond: impl Fn(&S) -> Tensor, body: impl Fn(S) -> S) -> S {
    if !is_tracing() {
        return match eval(|| while_loop_traced(init.clone_via_leaves(), &cond, &body)) {
            Ok(s) => s,
            Err(e) => module_error_like(&init, &e),
        };
    }
    while_loop_traced(init, &cond, &body)
}

fn while_loop_traced<S: Module>(init: S, cond: &dyn Fn(&S) -> Tensor, body: &dyn Fn(S) -> S) -> S {
    struct WhileLoopSetup {
        cond_start: usize,
        lifted_init: Vec<BVal>,
        arg_bvals: Vec<BVal>,
        arg_tensors: Vec<Tensor>,
    }

    let init_leaves = leaves(&init);
    let setup: Result<WhileLoopSetup> = with_active_trace(|tr| {
        if tr.grad_depth > 0 {
            return Err(Error::msg(
                "differentiating through while_loop isn't supported; use for_loop",
            ));
        }
        let mut lifted_init = Vec::with_capacity(init_leaves.len());
        for t in &init_leaves {
            lifted_init.push(tr.lift(t)?);
        }
        let cond_start = tr.graph.nodes.len();
        tr.graph.push_scope();
        let arg_bvals: Vec<BVal> = lifted_init
            .iter()
            .map(|b| {
                let val = tr
                    .graph
                    .emit(OpKind::IterArg, vec![], b.val.shape.clone(), b.val.dtype);
                BVal {
                    val,
                    bdims: b.bdims,
                }
            })
            .collect();
        let arg_tensors: Vec<Tensor> = arg_bvals.iter().map(|b| tr.wrap(b.clone())).collect();
        tr.region_depth += 1;
        Ok(WhileLoopSetup {
            cond_start,
            lifted_init,
            arg_bvals,
            arg_tensors,
        })
    })
    .unwrap();

    let WhileLoopSetup {
        cond_start,
        lifted_init,
        arg_bvals,
        arg_tensors,
    } = match setup {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            return module_error_like(&init, &e);
        }
    };

    let state_in = unflatten(&init, &arg_tensors).unwrap();
    let c_tensor = cond(&state_in);

    let mid: Result<(Vec<usize>, usize, usize)> = with_active_trace(|tr| {
        let cb = tr.lift(&c_tensor)?;
        if cb.val.dtype != Dtype::I1 || !cb.val.shape.is_empty() {
            tr.graph.pop_scope();
            tr.region_depth -= 1;
            return Err(Error::msg("while_loop condition must be a scalar boolean"));
        }
        let cond_nodes: Vec<usize> = (cond_start..tr.graph.nodes.len())
            .filter(|id| !tr.graph.claimed.contains(id))
            .collect();
        tr.graph.claimed.extend(cond_nodes.iter().copied());
        tr.graph.pop_scope();

        let body_start = tr.graph.nodes.len();
        tr.graph.push_scope();
        tr.push_loop_rng();
        Ok((cond_nodes, cb.val.id, body_start))
    })
    .unwrap();

    let (cond_nodes, cond_val_id, body_start) = match mid {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            return module_error_like(&init, &e);
        }
    };

    let state_out = body(state_in);
    let out_leaves = leaves(&state_out);

    let finish: Result<Vec<Tensor>> = with_active_trace(|tr| {
        tr.region_depth -= 1;
        let loop_rng = tr.pop_loop_rng();
        let mut results = Vec::with_capacity(arg_bvals.len() + usize::from(loop_rng.is_some()));
        for (i, (t, expected)) in out_leaves.iter().zip(&arg_bvals).enumerate() {
            let b = tr.lift(t)?;
            if b.val.shape != expected.val.shape || b.val.dtype != expected.val.dtype {
                tr.graph.pop_scope();
                return Err(Error::msg(format!(
                    "while_loop carried leaf {} changed type",
                    i
                )));
            }
            results.push(b.val.id);
        }
        let body_nodes: Vec<usize> = (body_start..tr.graph.nodes.len())
            .filter(|id| !tr.graph.claimed.contains(id))
            .collect();
        tr.graph.claimed.extend(body_nodes.iter().copied());
        tr.graph.pop_scope();

        let mut iter_args: Vec<usize> = arg_bvals.iter().map(|b| b.val.id).collect();
        let mut inputs: Vec<usize> = lifted_init.iter().map(|b| b.val.id).collect();
        let rng_out_idx = if let Some((rng_iter_arg, body_rng_out)) = loop_rng {
            let outer_rng_in = tr.ensure_rng_key();
            let idx = iter_args.len();
            iter_args.push(rng_iter_arg.id);
            inputs.push(outer_rng_in.id);
            results.push(body_rng_out.id);
            Some(idx)
        } else {
            None
        };
        let w = tr.graph.emit(
            OpKind::While {
                iter_args,
                results,
                body: body_nodes,
                limit: 0,
                cond: Some((cond_nodes, cond_val_id)),
                checkpoint: None,
            },
            inputs,
            vec![],
            Dtype::I64,
        );
        let mut proj = Vec::with_capacity(arg_bvals.len());
        for (k, b) in arg_bvals.iter().enumerate() {
            let val = tr.graph.emit(
                OpKind::Proj(k),
                vec![w.id],
                b.val.shape.clone(),
                b.val.dtype,
            );
            proj.push(tr.wrap(BVal {
                val,
                bdims: b.bdims,
            }));
        }
        if let Some(idx) = rng_out_idx {
            let rng_proj = tr
                .graph
                .emit(OpKind::Proj(idx), vec![w.id], vec![2], Dtype::U32);
            tr.rng_current = Some(rng_proj);
        }
        Ok(proj)
    })
    .unwrap();

    match finish {
        Ok(proj) => unflatten(&init, &proj).unwrap(),
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            module_error_like(&init, &e)
        }
    }
}

pub fn cond<I: Module, O: Module>(
    pred: &Tensor,
    operand: &I,
    on_true: impl Fn(I) -> O,
    on_false: impl Fn(I) -> O,
) -> O {
    if !is_tracing() {
        let op = operand.clone_via_leaves();
        return match eval(|| cond_traced(pred, &op, &on_true, &on_false)) {
            Ok(out) => out,
            Err(e) => {
                let tpl = on_true(operand.clone_via_leaves());
                module_error_like(&tpl, &e)
            }
        };
    }
    cond_traced(pred, operand, &on_true, &on_false)
}

fn cond_traced<I: Module, O: Module>(
    pred: &Tensor,
    operand: &I,
    on_true: &dyn Fn(I) -> O,
    on_false: &dyn Fn(I) -> O,
) -> O {
    let pred_bdims = with_active_trace(|tr| tr.lift(pred).map(|b| b.bdims))
        .unwrap()
        .unwrap_or(0);
    if pred_bdims > 0 {
        let t_out = on_true(operand.clone_via_leaves());
        let f_out = on_false(operand.clone_via_leaves());
        let tl = leaves(&t_out);
        let fl = leaves(&f_out);
        let merged: Vec<Tensor> = tl
            .iter()
            .zip(&fl)
            .map(|(a, b)| Tensor::where_select(pred, a, b))
            .collect();
        return unflatten(&t_out, &merged).expect("cond vmap select unflatten");
    }
    switch_inner(pred, true, operand, &[on_true, on_false])
}

pub fn switch<I: Module, O: Module>(
    index: &Tensor,
    operand: &I,
    branches: &[&dyn Fn(I) -> O],
) -> O {
    if !is_tracing() {
        let op = operand.clone_via_leaves();
        return match eval(|| switch_inner(index, false, &op, branches)) {
            Ok(out) => out,
            Err(e) => {
                let tpl = branches[0](operand.clone_via_leaves());
                module_error_like(&tpl, &e)
            }
        };
    }
    switch_inner(index, false, operand, branches)
}

fn switch_inner<I: Module, O: Module>(
    selector: &Tensor,
    is_if: bool,
    operand: &I,
    branches: &[&dyn Fn(I) -> O],
) -> O {
    if branches.is_empty() {
        panic!("switch requires at least one branch");
    }
    let sel_id: Result<usize> = with_active_trace(|tr| {
        let sb = tr.lift(selector)?;
        if sb.bdims != 0 || !sb.val.shape.is_empty() {
            return Err(Error::msg(format!(
                "{} selector must be a scalar, got shape {:?}",
                if is_if { "cond" } else { "switch" },
                sb.val.shape
            )));
        }
        if is_if {
            if sb.val.dtype != Dtype::I1 {
                return Err(Error::msg(format!(
                    "cond predicate must be boolean (I1), got {}",
                    sb.val.dtype
                )));
            }
            Ok(sb.val.id)
        } else {
            let idx_i32 = tr.graph.convert(&sb.val, Dtype::I32);
            Ok(idx_i32.id)
        }
    })
    .unwrap();

    let sel_id = match sel_id {
        Ok(id) => id,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            let tpl = branches[0](operand.clone_via_leaves());
            return module_error_like(&tpl, &e);
        }
    };

    let mut template_out: Option<O> = None;
    let mut expected_bvals: Option<Vec<BVal>> = None;
    let mut traced_branches: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(branches.len());

    for (b_idx, branch_fn) in branches.iter().enumerate() {
        let start = with_active_trace(|tr| {
            tr.region_depth += 1;
            tr.graph.push_scope();
            tr.graph.nodes.len()
        })
        .unwrap();

        let out = branch_fn(operand.clone_via_leaves());
        let out_leaves = leaves(&out);

        let res: Result<(Vec<usize>, Vec<usize>, Vec<BVal>)> = with_active_trace(|tr| {
            tr.region_depth -= 1;
            let mut bvals = Vec::with_capacity(out_leaves.len());
            for t in &out_leaves {
                bvals.push(tr.lift(t)?);
            }
            let body: Vec<usize> = (start..tr.graph.nodes.len())
                .filter(|id| !tr.graph.claimed.contains(id))
                .collect();
            tr.graph.claimed.extend(body.iter().copied());
            tr.graph.pop_scope();
            let results: Vec<usize> = bvals.iter().map(|b| b.val.id).collect();
            Ok((body, results, bvals))
        })
        .unwrap();

        let (body, results, bvals) = match res {
            Ok(v) => v,
            Err(e) => {
                with_active_trace(|tr| tr.record_error(e.clone()));
                return module_error_like(&out, &e);
            }
        };

        if let Some(ref exp) = expected_bvals {
            if exp.len() != bvals.len()
                || exp
                    .iter()
                    .zip(&bvals)
                    .any(|(a, b)| a.val.shape != b.val.shape || a.val.dtype != b.val.dtype)
            {
                let err = Error::msg(format!(
                    "{} branch {} output shape/dtype mismatch with branch 0",
                    if is_if { "cond" } else { "switch" },
                    b_idx
                ));
                with_active_trace(|tr| tr.record_error(err.clone()));
                return module_error_like(template_out.as_ref().unwrap(), &err);
            }
        } else {
            expected_bvals = Some(bvals);
            template_out = Some(out);
        }
        traced_branches.push((body, results));
    }

    let out_bvals = expected_bvals.unwrap();
    let tpl = template_out.unwrap();
    let result_types: Vec<(Vec<usize>, Dtype)> = out_bvals
        .iter()
        .map(|b| (b.val.shape.clone(), b.val.dtype))
        .collect();

    let proj_tensors: Vec<Tensor> = with_active_trace(|tr| {
        let case_node = tr.graph.emit(
            OpKind::Case {
                is_if,
                branches: traced_branches,
                result_types,
            },
            vec![sel_id],
            vec![],
            Dtype::I64,
        );
        out_bvals
            .iter()
            .enumerate()
            .map(|(slot, b)| {
                let val = tr.graph.emit(
                    OpKind::Proj(slot),
                    vec![case_node.id],
                    b.val.shape.clone(),
                    b.val.dtype,
                );
                tr.wrap(BVal {
                    val,
                    bdims: b.bdims,
                })
            })
            .collect()
    })
    .unwrap();

    unflatten(&tpl, &proj_tensors).expect("cond/switch output unflatten")
}

#[cfg(test)]
mod selective_tests {
    use super::*;
    use crate::transform::{jit, value_and_grad};

    #[test]
    fn scan_selective_matches_scan_values_and_grads_across_split_points() {
        let _ = crate::runtime::use_backend(crate::runtime::Backend::Cpu);
        let xs = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5, 1]);
        let w = Tensor::from_f32(&[0.75], &[1]);
        let init = Tensor::from_f32(&[0.5], &[1]);

        let ref_fn = jit(|(xs_i, w_i, s0): (Tensor, Tensor, Tensor)| {
            value_and_grad(
                |wi: Tensor| {
                    let (final_s, ys) = scan(&xs_i, s0.clone(), |s, x| {
                        let ns = &s * &wi + &x;
                        (ns.clone(), ns)
                    });
                    (final_s.sum() + ys.sum()) * 0.5
                },
                &w_i,
            )
        });
        let (ref_loss, ref_grad) = ref_fn.call((xs.clone(), w.clone(), init.clone())).unwrap();
        let rl = ref_loss.to_vec_f32().unwrap()[0];
        let rg = ref_grad.to_vec_f32().unwrap()[0];

        for ckpt in [0usize, 2, 5] {
            let sel_fn = jit(move |(xs_i, w_i, s0): (Tensor, Tensor, Tensor)| {
                value_and_grad(
                    |wi: Tensor| {
                        let (final_s, ys) = scan_selective(&xs_i, ckpt, s0.clone(), |s, x| {
                            let ns = &s * &wi + &x;
                            (ns.clone(), ns)
                        });
                        (final_s.sum() + ys.sum()) * 0.5
                    },
                    &w_i,
                )
            });
            let (sl, sg) = sel_fn.call((xs.clone(), w.clone(), init.clone())).unwrap();
            assert!(
                (sl.to_vec_f32().unwrap()[0] - rl).abs() < 1e-4,
                "scan_selective(ckpt={ckpt}) loss mismatch"
            );
            assert!(
                (sg.to_vec_f32().unwrap()[0] - rg).abs() < 1e-4,
                "scan_selective(ckpt={ckpt}) grad mismatch"
            );
        }
    }
}
