use super::{CloneViaLeaves, eval, module_error_like};
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, OpKind, Val, per_shape};
use crate::ir::trace::{is_tracing, with_active_trace};
use crate::module::{Module, leaves, unflatten};
use crate::tensor::Tensor;

/// Activation checkpointing (gradient rematerialization, JAX-style `remat` / PyTorch `checkpoint`).
///
/// Outside `grad`, runs `f(input)` directly with zero overhead. Inside `grad`, drops intermediate
/// activations of `f` after forward and recomputes them behind `stablehlo.optimization_barrier`
/// during backward to trade compute for VRAM on deep blocks (e.g. Transformer layers).
pub fn checkpoint<I: Module, O: Module>(f: impl Fn(I) -> O, input: &I) -> O {
    let active_grad = with_active_trace(|tr| tr.grad_depth > 0).unwrap_or(false);
    if !active_grad {
        return f(input.clone_via_leaves());
    }
    checkpoint_traced(&f, input)
}

/// Alias for [`checkpoint`] (JAX naming).
pub fn remat<I: Module, O: Module>(f: impl Fn(I) -> O, input: &I) -> O {
    checkpoint(f, input)
}

/// Attach a custom reverse-mode derivative rule (`bwd`) to a forward computation (`fwd`).
///
/// `fwd(input)` returns `(output, residuals)`. During `grad`, `bwd(residuals, cotangent_output)`
/// computes the gradient matching `input`'s structure, allowing straight-through estimators,
/// custom chunked losses (e.g. vocab cross-entropy), or custom-precision backward passes.
/// Works inside `jit`, `vmap`, `checkpoint`, `for_loop`, and higher-order `grad`.
pub fn custom_vjp<I, O, R>(input: &I, fwd: impl FnOnce(I) -> (O, R), bwd: impl Fn(R, O) -> I) -> O
where
    I: Module,
    O: Module,
    R: Module,
{
    let active_grad = with_active_trace(|tr| tr.grad_depth > 0).unwrap_or(false);
    if !active_grad {
        return fwd(input.clone_via_leaves()).0;
    }

    let in_leaves = leaves(input);
    let prep: Result<(Vec<usize>, usize)> = with_active_trace(|tr| {
        let mut in_ids = Vec::with_capacity(in_leaves.len());
        for t in &in_leaves {
            in_ids.push(tr.lift(t)?.val.id);
        }
        let saved_depth = tr.grad_depth;
        tr.grad_depth = 0;
        Ok((in_ids, saved_depth))
    })
    .unwrap();

    let (in_ids, saved_depth) = match prep {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e));
            return fwd(input.clone_via_leaves()).0;
        }
    };

    let (out, res) = fwd(input.clone_via_leaves());
    let out_leaves = leaves(&out);

    struct BwdPrep {
        out_bvals: Vec<BVal>,
        cot_args: Vec<usize>,
        cot_tensors: Vec<Tensor>,
        bwd_start: usize,
    }

    let bwd_prep: Result<BwdPrep> = with_active_trace(|tr| {
        tr.grad_depth = saved_depth.saturating_sub(1);
        let mut out_bvals = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            out_bvals.push(tr.lift(t)?);
        }
        tr.graph.push_scope();
        let bwd_start = tr.graph.nodes.len();
        let mut cot_args = Vec::with_capacity(out_bvals.len());
        let mut cot_tensors = Vec::with_capacity(out_bvals.len());
        for b in &out_bvals {
            let arg = tr
                .graph
                .emit(OpKind::IterArg, vec![], b.val.shape.clone(), b.val.dtype);
            cot_args.push(arg.id);
            cot_tensors.push(tr.wrap(BVal {
                val: arg,
                bdims: b.bdims,
            }));
        }
        Ok(BwdPrep {
            out_bvals,
            cot_args,
            cot_tensors,
            bwd_start,
        })
    })
    .unwrap();

    let BwdPrep {
        out_bvals,
        cot_args,
        cot_tensors,
        bwd_start,
    } = match bwd_prep {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| {
                tr.grad_depth = saved_depth;
                tr.record_error(e);
            });
            return out;
        }
    };

    let cot_out = unflatten(&out, &cot_tensors).expect("custom_vjp cotangent unflatten");
    let dx_tree = bwd(res, cot_out);
    let dx_leaves = leaves(&dx_tree);

    let wrapped: Result<Vec<Tensor>> = with_active_trace(|tr| {
        tr.grad_depth = saved_depth;
        let mut bwd_results = Vec::with_capacity(dx_leaves.len());
        for t in &dx_leaves {
            bwd_results.push(tr.lift(t)?.val.id);
        }
        let bwd_body: Vec<usize> = (bwd_start..tr.graph.nodes.len())
            .filter(|id| !tr.graph.claimed.contains(id))
            .collect();
        tr.graph.claimed.extend(bwd_body.iter().copied());
        tr.graph.pop_scope();

        let results: Vec<usize> = out_bvals.iter().map(|b| b.val.id).collect();
        let custom_node = tr.graph.emit(
            OpKind::CustomVjp {
                inputs: in_ids,
                results,
                cot_args,
                bwd_body,
                bwd_results,
            },
            vec![],
            vec![],
            Dtype::F32,
        );
        let mut projs = Vec::with_capacity(out_bvals.len());
        for (slot, b) in out_bvals.into_iter().enumerate() {
            let pv = tr.graph.emit(
                OpKind::Proj(slot),
                vec![custom_node.id],
                b.val.shape,
                b.val.dtype,
            );
            projs.push(tr.wrap(BVal {
                val: pv,
                bdims: b.bdims,
            }));
        }
        Ok(projs)
    })
    .unwrap();

    match wrapped {
        Ok(ls) => unflatten(&out, &ls).expect("custom_vjp output unflatten"),
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e));
            out
        }
    }
}

fn checkpoint_traced<I: Module, O: Module>(f: &dyn Fn(I) -> O, input: &I) -> O {
    let in_leaves = leaves(input);
    let prep: Result<(Vec<usize>, usize)> = with_active_trace(|tr| {
        let mut in_ids = Vec::with_capacity(in_leaves.len());
        for t in &in_leaves {
            let b = tr.lift(t)?;
            in_ids.push(b.val.id);
        }
        tr.graph.push_scope();
        let body_start = tr.graph.nodes.len();
        Ok((in_ids, body_start))
    })
    .unwrap();

    let (in_ids, body_start) = match prep {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e));
            return f(input.clone_via_leaves());
        }
    };

    let out = f(input.clone_via_leaves());
    let out_leaves = leaves(&out);

    let wrapped: Result<Vec<Tensor>> = with_active_trace(|tr| {
        tr.graph.pop_scope();
        let body: Vec<usize> = (body_start..tr.graph.nodes.len())
            .filter(|id| !tr.graph.claimed.contains(id))
            .collect();
        let mut out_bvals = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            out_bvals.push(tr.lift(t)?);
        }
        let results: Vec<usize> = out_bvals.iter().map(|b| b.val.id).collect();
        let remat_node = tr.graph.emit(
            OpKind::Remat {
                inputs: in_ids,
                body,
                results,
            },
            vec![],
            vec![],
            Dtype::F32,
        );
        let mut projs = Vec::with_capacity(out_bvals.len());
        for (slot, b) in out_bvals.into_iter().enumerate() {
            let pv = tr.graph.emit(
                OpKind::Proj(slot),
                vec![remat_node.id],
                b.val.shape,
                b.val.dtype,
            );
            projs.push(tr.wrap(BVal {
                val: pv,
                bdims: b.bdims,
            }));
        }
        Ok(projs)
    })
    .unwrap();

    match wrapped {
        Ok(ls) => unflatten(&out, &ls).expect("checkpoint output unflatten"),
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e));
            out
        }
    }
}

/// Reverse-mode automatic differentiation returning both `(value, gradients)` with respect to `params`.
pub fn value_and_grad<P: Module>(f: impl Fn(P) -> Tensor, params: &P) -> (Tensor, P) {
    if !is_tracing() {
        return match eval(|| value_and_grad_traced(&f, params)) {
            Ok(pair) => pair,
            Err(e) => (Tensor::from_error(e.clone()), module_error_like(params, &e)),
        };
    }
    value_and_grad_traced(&f, params)
}

fn value_and_grad_traced<P: Module>(f: &dyn Fn(P) -> Tensor, params: &P) -> (Tensor, P) {
    let in_leaves = leaves(params);
    let barrier_res: Result<(Vec<Tensor>, Vec<BVal>)> = with_active_trace(|tr| {
        let mut barrier_tensors = Vec::with_capacity(in_leaves.len());
        let mut barrier_bvals = Vec::with_capacity(in_leaves.len());
        let vmap_prefix = tr.vmap_prefix.clone();
        for t in &in_leaves {
            let mut b = tr.lift(t)?;
            if b.bdims < vmap_prefix.len() {
                let per = per_shape(&b);
                let lifted = tr.graph.align(&b, &vmap_prefix, &per);
                b = BVal {
                    val: lifted,
                    bdims: vmap_prefix.len(),
                };
            }
            let val = tr.graph.emit(
                OpKind::Barrier,
                vec![b.val.id],
                b.val.shape.clone(),
                b.val.dtype,
            );
            let bv = BVal {
                val,
                bdims: b.bdims,
            };
            barrier_tensors.push(tr.wrap(bv.clone()));
            barrier_bvals.push(bv);
        }
        tr.grad_depth += 1;
        Ok((barrier_tensors, barrier_bvals))
    })
    .unwrap();

    let (barrier_tensors, barrier_bvals) = match barrier_res {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            return (Tensor::from_error(e.clone()), module_error_like(params, &e));
        }
    };

    let target_tree = match unflatten(params, &barrier_tensors) {
        Ok(t) => t,
        Err(e) => {
            with_active_trace(|tr| {
                tr.grad_depth -= 1;
                tr.record_error(e.clone());
            });
            return (Tensor::from_error(e.clone()), module_error_like(params, &e));
        }
    };

    let y = f(target_tree);

    let grad_res: Result<Vec<Tensor>> = with_active_trace(|tr| {
        tr.grad_depth -= 1;
        let yb = tr.lift(&y)?;
        let per = per_shape(&yb);
        if !per.is_empty() {
            return Err(Error::msg(format!(
                "grad requires a scalar-valued function, got shape {:?}",
                per
            )));
        }
        let seed = {
            let one = tr.graph.constant(1.0, yb.val.dtype);
            if yb.bdims > 0 {
                tr.graph.broadcast(&one, &yb.val.shape.clone())
            } else {
                one
            }
        };
        let target_vals: Vec<Val> = barrier_bvals.iter().map(|b| b.val.clone()).collect();
        let grads = tr.graph.backward(&yb.val, &target_vals, seed)?;
        Ok(grads
            .into_iter()
            .zip(&barrier_bvals)
            .map(|(val, b)| {
                tr.wrap(BVal {
                    val,
                    bdims: b.bdims,
                })
            })
            .collect())
    })
    .unwrap();

    match grad_res {
        Ok(grad_leaves) => match unflatten(params, &grad_leaves) {
            Ok(g) => (y, g),
            Err(e) => {
                with_active_trace(|tr| tr.record_error(e.clone()));
                (y, module_error_like(params, &e))
            }
        },
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            (y, module_error_like(params, &e))
        }
    }
}

/// Reverse-mode automatic differentiation returning gradients matching `params`.
pub fn grad<P: Module>(f: impl Fn(P) -> Tensor, params: &P) -> P {
    value_and_grad(f, params).1
}

/// Forward-mode automatic differentiation returning `(primal_output, tangent_output)`.
///
/// Computes the directional derivative (Jacobian-vector product) `df(primals)[tangents]`
/// in a single forward pass for any `#[module]` input `I` and output `O`.
/// Works eagerly and inside `jit`, `vmap`, and `grad`.
pub fn jvp<I: Module, O: Module>(f: impl Fn(I) -> O, primals: &I, tangents: &I) -> (O, O) {
    if !is_tracing() {
        return match eval(|| jvp_traced(&f, primals, tangents)) {
            Ok(pair) => pair,
            Err(e) => {
                let tpl = f(primals.clone_via_leaves());
                (module_error_like(&tpl, &e), module_error_like(&tpl, &e))
            }
        };
    }
    jvp_traced(&f, primals, tangents)
}

fn jvp_traced<I: Module, O: Module>(f: &dyn Fn(I) -> O, primals: &I, tangents: &I) -> (O, O) {
    let p_leaves = leaves(primals);
    let t_leaves = leaves(tangents);
    if p_leaves.len() != t_leaves.len() {
        let err = Error::msg(format!(
            "jvp primals/tangents leaf count mismatch: {} vs {}",
            p_leaves.len(),
            t_leaves.len()
        ));
        with_active_trace(|tr| tr.record_error(err.clone()));
        let tpl = f(primals.clone_via_leaves());
        return (module_error_like(&tpl, &err), module_error_like(&tpl, &err));
    }

    struct JvpSetup {
        barrier_tensors: Vec<Tensor>,
        barrier_vals: Vec<Val>,
        tangent_vals: Vec<Val>,
    }

    let setup: Result<JvpSetup> = with_active_trace(|tr| {
        let mut barrier_tensors = Vec::with_capacity(p_leaves.len());
        let mut barrier_vals = Vec::with_capacity(p_leaves.len());
        let mut tangent_vals = Vec::with_capacity(t_leaves.len());
        let vmap_prefix = tr.vmap_prefix.clone();
        for (pt, tt) in p_leaves.iter().zip(&t_leaves) {
            let mut pb = tr.lift(pt)?;
            let mut tb = tr.lift(tt)?;
            let max_b = pb.bdims.max(tb.bdims).max(vmap_prefix.len());
            let prefix: Vec<usize> = if max_b == vmap_prefix.len() {
                vmap_prefix.clone()
            } else if pb.bdims == max_b {
                pb.val.shape[..max_b].to_vec()
            } else {
                tb.val.shape[..max_b].to_vec()
            };
            if pb.bdims < max_b {
                let per = per_shape(&pb);
                pb = BVal {
                    val: tr.graph.align(&pb, &prefix, &per),
                    bdims: max_b,
                };
            }
            if tb.bdims < max_b {
                let per = per_shape(&tb);
                tb = BVal {
                    val: tr.graph.align(&tb, &prefix, &per),
                    bdims: max_b,
                };
            }
            if pb.val.shape != tb.val.shape {
                return Err(Error::msg(format!(
                    "jvp primal shape {:?} != tangent shape {:?}",
                    pb.val.shape, tb.val.shape
                )));
            }
            let bar = tr.graph.emit(
                OpKind::Barrier,
                vec![pb.val.id],
                pb.val.shape.clone(),
                pb.val.dtype,
            );
            barrier_tensors.push(tr.wrap(BVal {
                val: bar.clone(),
                bdims: pb.bdims,
            }));
            barrier_vals.push(bar);
            tangent_vals.push(tb.val);
        }
        Ok(JvpSetup {
            barrier_tensors,
            barrier_vals,
            tangent_vals,
        })
    })
    .unwrap();

    let JvpSetup {
        barrier_tensors,
        barrier_vals,
        tangent_vals,
    } = match setup {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            let tpl = f(primals.clone_via_leaves());
            return (module_error_like(&tpl, &e), module_error_like(&tpl, &e));
        }
    };

    let p_in = unflatten(primals, &barrier_tensors).expect("jvp primal unflatten");
    let out = f(p_in);
    let out_leaves = leaves(&out);

    let tan_res: Result<Vec<Tensor>> = with_active_trace(|tr| {
        let mut out_bvals = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            out_bvals.push(tr.lift(t)?);
        }
        let out_vals: Vec<Val> = out_bvals.iter().map(|b| b.val.clone()).collect();
        let dy_vals = tr
            .graph
            .forward_jvp(&barrier_vals, &tangent_vals, &out_vals)?;
        Ok(dy_vals
            .into_iter()
            .zip(&out_bvals)
            .map(|(val, b)| {
                tr.wrap(BVal {
                    val,
                    bdims: b.bdims,
                })
            })
            .collect())
    })
    .unwrap();

    match tan_res {
        Ok(tan_leaves) => {
            let tan_out = unflatten(&out, &tan_leaves).expect("jvp tangent unflatten");
            (out, tan_out)
        }
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            let err_out = module_error_like(&out, &e);
            (out, err_out)
        }
    }
}

/// Forward-mode Jacobian of `f: Tensor -> Tensor` (efficient for tall Jacobians where `out_dim >= in_dim`).
///
/// Given `x` of shape `in_shape` and `f(x)` of shape `out_shape`, returns a tensor of shape
/// `[out_shape..., in_shape...]`.
pub fn jacfwd(f: impl Fn(Tensor) -> Tensor, x: &Tensor) -> Tensor {
    let in_shape = x.shape();
    let in_numel: usize = in_shape.iter().product::<usize>().max(1);
    let basis = Tensor::eye(in_numel).to_dtype(x.dtype());
    let cols = vmap(
        |e_i: Tensor| {
            let tangent = e_i.reshape(&in_shape);
            jvp(&f, x, &tangent).1
        },
        &basis,
    );
    // cols has shape [in_numel, out_shape...] -> permute to [out_shape..., in_numel] -> reshape [out_shape..., in_shape...]
    let cshape = cols.shape();
    let out_shape = &cshape[1..];
    let mut perm: Vec<usize> = (1..cshape.len()).collect();
    perm.push(0);
    let mut final_shape = out_shape.to_vec();
    final_shape.extend_from_slice(&in_shape);
    cols.permute(&perm).reshape(&final_shape)
}

/// Hessian-vector product `H(f)(primals) @ tangents` computed via forward-over-reverse autodiff
/// (`jvp(grad(f), primals, tangents)`).
///
/// Works on arbitrary `#[module]` parameter trees in O(1) passes regardless of parameter count.
pub fn hvp<P: Module>(f: impl Fn(P) -> Tensor, primals: &P, tangents: &P) -> P {
    jvp(|p| grad(&f, &p), primals, tangents).1
}

/// Compute the full Jacobian of a vector-valued function `f: Tensor -> Tensor`.
/// Full Hessian matrix of a scalar-valued function `f: R^n -> R` at `x`
/// via forward-over-reverse autodiff (`jacfwd(grad(f))`).
pub fn hessian(f: impl Fn(Tensor) -> Tensor, x: &Tensor) -> Tensor {
    jacfwd(|p| grad(&f, &p), x)
}

pub fn jacobian(f: impl Fn(Tensor) -> Tensor, x: &Tensor) -> Tensor {
    if !is_tracing() {
        return match eval(|| jacobian_traced(&f, x)) {
            Ok(j) => j,
            Err(e) => Tensor::from_error(e),
        };
    }
    jacobian_traced(&f, x)
}

fn jacobian_traced(f: &dyn Fn(Tensor) -> Tensor, x: &Tensor) -> Tensor {
    let barrier_res: Result<(Tensor, BVal)> = with_active_trace(|tr| {
        let b = tr.lift(x)?;
        let val = tr.graph.emit(
            OpKind::Barrier,
            vec![b.val.id],
            b.val.shape.clone(),
            b.val.dtype,
        );
        let bv = BVal {
            val,
            bdims: b.bdims,
        };
        tr.grad_depth += 1;
        Ok((tr.wrap(bv.clone()), bv))
    })
    .unwrap();

    let (x_bar, xb) = match barrier_res {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e.clone()));
            return Tensor::from_error(e);
        }
    };

    let y = f(x_bar);

    with_active_trace(|tr| {
        tr.grad_depth -= 1;
        let res = (|| -> Result<BVal> {
            let yb = tr.lift(&y)?;
            let per = per_shape(&yb);
            if per.len() != 1 {
                return Err(Error::msg(format!(
                    "jacobian requires a 1D vector output, got shape {:?} (use grad for scalars)",
                    per
                )));
            }
            let m = per[0];
            let mut row_shape: Vec<usize> = xb.val.shape[..xb.bdims].to_vec();
            row_shape.push(1);
            row_shape.extend(&xb.val.shape[xb.bdims..]);
            let mut rows = Vec::with_capacity(m);
            for i in 0..m {
                let mut oh = vec![0.0f64; m];
                oh[i] = 1.0;
                let hot = tr
                    .graph
                    .emit(OpKind::DenseConst(oh), vec![], vec![m], yb.val.dtype);
                let seed = if yb.bdims == 0 {
                    hot
                } else {
                    tr.graph
                        .broadcast_along(&hot, &yb.val.shape.clone(), vec![yb.bdims])
                };
                let row = tr
                    .graph
                    .backward(&yb.val, std::slice::from_ref(&xb.val), seed)?
                    .remove(0);
                rows.push(tr.graph.reshape(&row, row_shape.clone()).id);
            }
            let mut shape: Vec<usize> = xb.val.shape[..xb.bdims].to_vec();
            shape.push(m);
            shape.extend(&xb.val.shape[xb.bdims..]);
            let val = if rows.len() == 1 {
                tr.graph.val(rows[0])
            } else {
                tr.graph
                    .emit(OpKind::Concat(xb.bdims), rows, shape, xb.val.dtype)
            };
            Ok(BVal {
                val,
                bdims: xb.bdims,
            })
        })();
        match res {
            Ok(bval) => tr.wrap(bval),
            Err(e) => {
                tr.record_error(e.clone());
                let dummy = tr.dummy();
                tr.wrap(dummy)
            }
        }
    })
    .unwrap()
}

/// Vectorizing map over axis 0 of all tensor leaves in `inputs`.
pub fn vmap<I: Module, O: Module>(f: impl Fn(I) -> O, inputs: &I) -> O {
    if !is_tracing() {
        return eval(|| vmap_traced(&f, inputs)).expect("eager vmap failed");
    }
    vmap_traced(&f, inputs)
}

fn vmap_traced<I: Module, O: Module>(f: &dyn Fn(I) -> O, inputs: &I) -> O {
    let in_leaves = leaves(inputs);
    let prep: Result<(Vec<Tensor>, usize, Vec<usize>, usize)> = with_active_trace(|tr| {
        if in_leaves.is_empty() {
            return Err(Error::msg(
                "vmap requires at least one tensor input to map over",
            ));
        }
        let mut bvals = Vec::with_capacity(in_leaves.len());
        let mut k = 0usize;
        let mut prefix = Vec::new();
        for t in &in_leaves {
            let b = tr.lift(t)?;
            if b.bdims > k {
                k = b.bdims;
                prefix = b.val.shape[..k].to_vec();
            }
            bvals.push(b);
        }
        let mut lifted = Vec::with_capacity(bvals.len());
        let mut axis_len: Option<usize> = None;
        for b in bvals {
            let lb = if b.bdims == k {
                b
            } else {
                let per = per_shape(&b);
                let mut target = prefix.clone();
                target.extend(&per);
                let mut dims: Vec<usize> = (0..b.bdims).collect();
                dims.extend(k..k + per.len());
                let val = tr.graph.broadcast_along(&b.val, &target, dims);
                BVal { val, bdims: k }
            };
            let n = *lb
                .val
                .shape
                .get(k)
                .ok_or_else(|| Error::msg("vmap arguments must have rank >= 1"))?;
            if *axis_len.get_or_insert(n) != n {
                return Err(Error::msg(format!(
                    "vmap arguments must share axis 0 size: {} vs {}",
                    axis_len.unwrap(),
                    n
                )));
            }
            lifted.push(tr.wrap(BVal {
                val: lb.val,
                bdims: k + 1,
            }));
        }
        Ok((lifted, k, prefix, axis_len.unwrap()))
    })
    .unwrap();

    let (mapped_leaves, k, prefix, n) = match prep {
        Ok(v) => v,
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e));
            return f(unflatten(inputs, &in_leaves).unwrap());
        }
    };

    let mapped_in = unflatten(inputs, &mapped_leaves).unwrap();
    let prev_prefix = with_active_trace(|tr| {
        let prev = tr.vmap_prefix.clone();
        let mut next = prefix.clone();
        next.push(n);
        tr.vmap_prefix = next;
        prev
    })
    .unwrap();
    let out = f(mapped_in);
    with_active_trace(|tr| {
        tr.vmap_prefix = prev_prefix;
    });
    let out_leaves = leaves(&out);

    let unmapped: Result<Vec<Tensor>> = with_active_trace(|tr| {
        let mut res = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            let y = tr.lift(t)?;
            let val = if y.bdims == k + 1 {
                y.val
            } else {
                let per = per_shape(&y);
                let mut target = prefix.clone();
                target.push(n);
                target.extend(&per);
                let mut dims: Vec<usize> = (0..y.bdims).collect();
                dims.extend(k + 1..k + 1 + per.len());
                tr.graph.broadcast_along(&y.val, &target, dims)
            };
            res.push(tr.wrap(BVal { val, bdims: k }));
        }
        Ok(res)
    })
    .unwrap();

    match unmapped {
        Ok(ls) => unflatten(&out, &ls).unwrap(),
        Err(e) => {
            with_active_trace(|tr| tr.record_error(e));
            out
        }
    }
}
