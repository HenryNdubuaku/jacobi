use std::cell::RefCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;

use crate::emit::{build_module, build_module_with_aliasing};
use crate::error::{Error, Result};
use crate::graph::{per_shape, BVal, Dtype, OpKind, Val};
use crate::module::{leaves, unflatten, Module};
use crate::pjrt::{Buffer, LoadedExecutable, PendingEvent};
use crate::runtime::{default_engine, Engine};
use crate::tensor::{ConcreteTensor, Tensor};
use crate::trace::{find_engine, is_tracing, with_active_trace, with_autocast, with_new_trace};

type SigKey = Vec<(Vec<usize>, Dtype)>;

struct CompiledEntry<O> {
    executable: Rc<LoadedExecutable>,
    mlir: String,
    captured: Vec<ConcreteTensor>,
    out_template: O,
    out_meta: Vec<(Vec<usize>, Dtype)>,
    uses_rng: bool,
}

/// Handle to an asynchronously dispatched [`JitFn::call_async`] execution.
///
/// While the device executes in the background, the host thread can prepare or prefetch the next
/// batch, then call [`PendingCall::wait`] to materialize the output [`Module`].
pub struct PendingCall<O> {
    engine: Engine,
    _input_buffers: Vec<Buffer>,
    out_buffers: Vec<Buffer>,
    event: Option<PendingEvent>,
    out_template: O,
    out_meta: Vec<(Vec<usize>, Dtype)>,
    uses_rng: bool,
}

impl<O: Module> PendingCall<O> {
    /// Non-blocking check for whether the device execution has finished.
    pub fn is_ready(&self) -> Result<bool> {
        match &self.event {
            Some(ev) => ev.is_ready(),
            None => Ok(true),
        }
    }

    /// Block until device execution finishes and return the output [`Module`].
    pub fn wait(mut self) -> Result<O> {
        if let Some(ev) = self.event.take() {
            ev.wait()?;
        }
        if self.uses_rng {
            if let Some(next_rng_buf) = self.out_buffers.pop() {
                crate::rng::store_rng_device_buffer(self.engine.clone(), next_rng_buf);
            }
        }
        let out_tensors: Vec<Tensor> = self
            .out_buffers
            .into_iter()
            .zip(&self.out_meta)
            .map(|(buf, (shape, dtype))| {
                Tensor::from_device_buffer(self.engine.clone(), buf, shape.clone(), *dtype)
            })
            .collect();
        unflatten(&self.out_template, &out_tensors)
    }
}

/// A JIT-compiled function backed by XLA/PJRT.
///
/// Traces and compiles once per unique input `(shape, dtype)` signature and caches
/// the resulting `LoadedExecutable` in memory (and on disk).
pub struct JitFn<I, O, F> {
    engine: Option<Engine>,
    func: F,
    cache: RefCell<HashMap<SigKey, CompiledEntry<O>>>,
    donate_buffers: bool,
    autocast_dtype: Option<Dtype>,
    _marker: PhantomData<fn(I) -> O>,
}

/// Compile a Rust closure `I -> O` (for any [`Module`] input and output) into an XLA executable
/// using the active default backend.
pub fn jit<I, O, F>(func: F) -> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    JitFn {
        engine: None,
        func,
        cache: RefCell::new(HashMap::new()),
        donate_buffers: true,
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

/// Compile a closure with automatic mixed precision (`Dtype::BF16` or `Dtype::F16`).
///
/// Parameters, reductions, norms, and losses stay in `f32` while matmuls and convolutions
/// cast `f32` inputs to `dtype` with `f32` accumulation.
pub fn jit_autocast<I, O, F>(dtype: Dtype, func: F) -> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    jit(func).autocast(dtype)
}

/// Compile a closure onto an explicit [`Engine`] instance.
pub fn jit_on<I, O, F>(engine: &Engine, func: F) -> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    JitFn {
        engine: Some(engine.clone()),
        func,
        cache: RefCell::new(HashMap::new()),
        donate_buffers: true,
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

impl<I, O, F> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    /// Enable or disable PJRT buffer donation (`tf.aliasing_output`) for matching uniquely-owned
    /// input/output buffers (enabled by default).
    pub fn donate(mut self, enabled: bool) -> Self {
        self.donate_buffers = enabled;
        self
    }

    /// Enable an automatic mixed-precision policy (`Dtype::BF16` or `Dtype::F16`) for this compiled
    /// function, keeping parameters and reductions in `f32` while lowering matmuls/convs to `dtype`.
    pub fn autocast(mut self, dtype: Dtype) -> Self {
        self.autocast_dtype = Some(dtype);
        self
    }

    fn resolve_engine(&self, in_leaves: &[Tensor]) -> Result<Engine> {
        if let Some(ref e) = self.engine {
            return Ok(e.clone());
        }
        let refs: Vec<&Tensor> = in_leaves.iter().collect();
        if let Some(e) = find_engine(&refs)? {
            return Ok(e);
        }
        default_engine()
    }

    fn get_or_compile(&self, engine: &Engine, input: &I) -> Result<SigKey> {
        let in_leaves = leaves(input);
        for t in &in_leaves {
            t.check()?;
        }
        let key: SigKey = in_leaves.iter().map(|t| (t.shape(), t.dtype())).collect();
        if self.cache.borrow().contains_key(&key) {
            return Ok(key);
        }

        let (out_tree, trace) = with_new_trace(|| {
            let param_tensors: Vec<Tensor> = with_active_trace(|tr| {
                in_leaves
                    .iter()
                    .map(|t| {
                        let bval = tr.add_param(t.shape(), t.dtype());
                        tr.wrap(bval)
                    })
                    .collect()
            })
            .unwrap();
            let traced_in = match unflatten(input, &param_tensors) {
                Ok(v) => v,
                Err(e) => {
                    with_active_trace(|tr| tr.record_error(e));
                    return None;
                }
            };
            let run = || (self.func)(traced_in);
            let out = match self.autocast_dtype {
                Some(dt) => with_autocast(dt, run),
                None => run(),
            };
            Some(out)
        });

        if let Some(err) = trace.error {
            return Err(err);
        }
        let out_template = out_tree.ok_or_else(|| Error::msg("jit tracing failed"))?;
        let out_leaves = leaves(&out_template);
        let mut trace = trace;
        let mut out_vals: Vec<Val> = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            let b = trace.lift(t)?;
            if b.bdims != 0 {
                return Err(Error::msg("jit output still has unclosed vmap batch dims"));
            }
            out_vals.push(b.val);
        }

        let uses_rng = trace.rng_param_id.is_some();
        let user_out_count = out_vals.len();
        let out_meta = out_vals
            .iter()
            .map(|v| (v.shape.clone(), v.dtype))
            .collect();
        if uses_rng {
            if let Some(rng_out) = trace.rng_current.clone() {
                out_vals.push(rng_out);
            }
        }

        let param_ids = trace.all_param_ids();
        let mut aliases: Vec<(usize, usize)> = Vec::new();
        if self.donate_buffers && !engine.is_metal() {
            let mut used_out = vec![false; out_vals.len()];
            // Alias matching user input params (never captured constants) to outputs of identical
            // shape & dtype so weight/optimizer updates reuse device memory in-place.
            for p_idx in 0..in_leaves.len() {
                let pnode = &trace.graph.nodes[param_ids[p_idx]];
                for o_idx in 0..user_out_count {
                    if !used_out[o_idx]
                        && out_vals[o_idx].shape == pnode.shape
                        && out_vals[o_idx].dtype == pnode.dtype
                    {
                        aliases.push((p_idx, o_idx));
                        used_out[o_idx] = true;
                        break;
                    }
                }
            }
            // Hidden RNG state parameter is always uniquely owned and updated in-place.
            if uses_rng && out_vals.len() > user_out_count {
                aliases.push((param_ids.len() - 1, out_vals.len() - 1));
            }
        }

        let mlir = build_module_with_aliasing(&trace.graph.nodes, &param_ids, &out_vals, &aliases);
        let executable = engine.compile(&mlir)?;
        let captured = trace.captured.into_iter().map(|(_, c)| c).collect();

        self.cache.borrow_mut().insert(
            key.clone(),
            CompiledEntry {
                executable,
                mlir,
                captured,
                out_template,
                out_meta,
                uses_rng,
            },
        );
        Ok(key)
    }

    /// Dispatch the compiled function asynchronously on device, returning a [`PendingCall`] so
    /// host data loading or prefetching can overlap with device execution.
    pub fn call_async(&self, input: I) -> Result<PendingCall<O>> {
        let in_leaves_check = leaves(&input);
        let engine = self.resolve_engine(&in_leaves_check)?;
        let key = self.get_or_compile(&engine, &input)?;
        drop(in_leaves_check);
        let in_leaves = leaves(&input);
        drop(input); // Drop input so uniquely-owned device buffers move with zero copy.

        let cache = self.cache.borrow();
        let entry = cache.get(&key).unwrap();
        let mut buffers =
            Vec::with_capacity(in_leaves.len() + entry.captured.len() + usize::from(entry.uses_rng));
        for t in in_leaves {
            buffers.push(t.take_or_duplicate_buffer(&engine)?);
        }
        for c in &entry.captured {
            buffers.push(engine.duplicate(&c.buffer)?);
        }
        if entry.uses_rng {
            buffers.push(crate::rng::take_rng_device_buffer(&engine)?);
        }

        let (out_buffers, event) = engine.run_buffers_async(&entry.executable, &buffers)?;
        Ok(PendingCall {
            engine,
            _input_buffers: buffers,
            out_buffers,
            event,
            out_template: entry.out_template.clone_via_leaves(),
            out_meta: entry.out_meta.clone(),
            uses_rng: entry.uses_rng,
        })
    }

    /// Execute the compiled function on concrete [`Module`] inputs, keeping buffers on device.
    pub fn call(&self, input: I) -> Result<O> {
        self.call_async(input)?.wait()
    }

    /// Return the StableHLO MLIR module generated for the given example input shapes/dtypes.
    pub fn mlir(&self, example: &I) -> Result<String> {
        let in_leaves = leaves(example);
        let engine = self.resolve_engine(&in_leaves)?;
        let key = self.get_or_compile(&engine, example)?;
        Ok(self.cache.borrow().get(&key).unwrap().mlir.clone())
    }
}

/// Trace, compile, and immediately run a computation on the active default backend.
pub fn eval<O: Module>(f: impl FnOnce() -> O) -> Result<O> {
    let (out_template, mut trace) = with_new_trace(f);
    if let Some(err) = trace.error {
        return Err(err);
    }
    let out_leaves = leaves(&out_template);
    let mut out_vals = Vec::with_capacity(out_leaves.len());
    for t in &out_leaves {
        let b = trace.lift(t)?;
        out_vals.push(b.val);
    }
    let uses_rng = trace.rng_param_id.is_some();
    let user_out_count = out_vals.len();
    if uses_rng {
        if let Some(rng_out) = trace.rng_current.clone() {
            out_vals.push(rng_out);
        }
    }
    let engine = match trace.captured.first() {
        Some((_, c)) => c.engine.clone(),
        None => default_engine()?,
    };
    let param_ids = trace.all_param_ids();
    let mlir = build_module(&trace.graph.nodes, &param_ids, &out_vals);
    let exec = engine.compile(&mlir)?;
    let mut buffers = Vec::with_capacity(trace.captured.len() + usize::from(uses_rng));
    for (_, c) in &trace.captured {
        buffers.push(engine.duplicate(&c.buffer)?);
    }
    if uses_rng {
        buffers.push(crate::rng::take_rng_device_buffer(&engine)?);
    }
    let mut out_buffers = engine.run_buffers(&exec, buffers)?;
    if uses_rng {
        if let Some(next_rng_buf) = out_buffers.pop() {
            crate::rng::store_rng_device_buffer(engine.clone(), next_rng_buf);
        }
    }
    let out_tensors: Vec<Tensor> = out_buffers
        .into_iter()
        .zip(&out_vals[..user_out_count])
        .map(|(buf, v)| {
            Tensor::from_device_buffer(engine.clone(), buf, v.shape.clone(), v.dtype)
        })
        .collect();
    unflatten(&out_template, &out_tensors)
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
            let bv = BVal { val, bdims: b.bdims };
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
            .map(|(val, b)| tr.wrap(BVal { val, bdims: b.bdims }))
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

/// Compute the full Jacobian of a vector-valued function `f: Tensor -> Tensor`.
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
        let bv = BVal { val, bdims: b.bdims };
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
                let row = tr.graph.backward(&yb.val, &[xb.val.clone()], seed)?.remove(0);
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

/// Fused fixed-count loop compiled to a single `stablehlo.while` op on device.
///
/// Inside `grad(...)`, uses compiled reverse-mode differentiation with gradient checkpointing
/// (rematerializing step activations in a reverse `stablehlo.while` loop without unrolling),
/// keeping compiled graph size `O(1)` regardless of `steps`.
pub fn for_loop<S: Module>(steps: usize, init: S, body: impl Fn(Tensor, S) -> S) -> S {
    if !is_tracing() {
        return match eval(|| for_loop_traced(steps, init.clone_via_leaves(), &body)) {
            Ok(s) => s,
            Err(e) => module_error_like(&init, &e),
        };
    }
    for_loop_traced(steps, init, &body)
}

/// Fused sequence scan over axis 0 of `xs` (like `jax.lax.scan`), compiled without unrolling.
///
/// Runs `(carry, y_t) = body(carry, x_t)` for `t = 0..T` and returns `(final_carry, ys)` where
/// every leaf in `ys` has leading dimension `T`. Fully differentiable via checkpointed `for_loop`.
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
            return (module_error_like(&init, &err), module_error_like(&y_tpl, &err));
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
            return (module_error_like(&init, &err), module_error_like(&y_tpl, &err));
        }
    }

    // Determine output template and shapes from a lightweight dry-run slice at index 0.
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
            let out = tr
                .graph
                .emit(OpKind::DynUpdateSlice, inputs, b.val.shape.clone(), b.val.dtype);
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
    let grad_depth = with_active_trace(|tr| tr.grad_depth).unwrap();
    // Higher-order derivatives (grad(grad(...))) still unroll cleanly; first-order grad uses
    // compiled gradient-checkpointed While VJP with O(1) graph size (no unrolling!).
    if grad_depth > 1 {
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

    let checkpoint = grad_depth == 1;
    let init_leaves = leaves(&init);
    let setup: Result<(
        usize,
        Val,
        Val,
        Val,
        Vec<BVal>,
        Vec<BVal>,
        Vec<Tensor>,
        Vec<Val>,
        Vec<Val>,
        usize,
    )> = with_active_trace(|tr| {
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
                BVal { val, bdims: b.bdims }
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
        Ok((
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
        ))
    })
    .unwrap();

    let (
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
    ) = match setup {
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

        // Capture pure computation nodes (excluding tape bookkeeping and counter increment).
        let compute_body: Vec<usize> = (compute_start..compute_end)
            .filter(|id| {
                !tr.graph.claimed.contains(id)
                    && !matches!(tr.graph.nodes[*id].kind, OpKind::IterArg)
            })
            .collect();

        // Emit checkpoint tape updates inside the loop body when checkpointing.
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
                let rt_arg =
                    tr.graph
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
            Some(Box::new(crate::graph::CheckpointedLoop {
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
            let val = tr
                .graph
                .emit(OpKind::Proj(k + 1), vec![w.id], b.val.shape.clone(), b.val.dtype);
            proj.push(tr.wrap(BVal { val, bdims: b.bdims }));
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

/// Fused condition-driven loop compiled to a single `stablehlo.while` op on device.
pub fn while_loop<S: Module>(
    init: S,
    cond: impl Fn(&S) -> Tensor,
    body: impl Fn(S) -> S,
) -> S {
    if !is_tracing() {
        return match eval(|| while_loop_traced(init.clone_via_leaves(), &cond, &body)) {
            Ok(s) => s,
            Err(e) => module_error_like(&init, &e),
        };
    }
    while_loop_traced(init, &cond, &body)
}

fn while_loop_traced<S: Module>(
    init: S,
    cond: &dyn Fn(&S) -> Tensor,
    body: &dyn Fn(S) -> S,
) -> S {
    let init_leaves = leaves(&init);
    let setup: Result<(usize, Vec<BVal>, Vec<BVal>, Vec<Tensor>)> = with_active_trace(|tr| {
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
                BVal { val, bdims: b.bdims }
            })
            .collect();
        let arg_tensors: Vec<Tensor> = arg_bvals.iter().map(|b| tr.wrap(b.clone())).collect();
        tr.region_depth += 1;
        Ok((cond_start, lifted_init, arg_bvals, arg_tensors))
    })
    .unwrap();

    let (cond_start, lifted_init, arg_bvals, arg_tensors) = match setup {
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
            let val = tr
                .graph
                .emit(OpKind::Proj(k), vec![w.id], b.val.shape.clone(), b.val.dtype);
            proj.push(tr.wrap(BVal { val, bdims: b.bdims }));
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

fn module_error_like<M: Module>(template: &M, err: &Error) -> M {
    let ls = leaves(template);
    let errs: Vec<Tensor> = ls.iter().map(|_| Tensor::from_error(err.clone())).collect();
    unflatten(template, &errs).expect("error template matches structure")
}

trait CloneViaLeaves: Module {
    fn clone_via_leaves(&self) -> Self {
        let ls = leaves(self);
        unflatten(self, &ls).expect("clone_via_leaves preserves structure")
    }
}

impl<M: Module> CloneViaLeaves for M {}
