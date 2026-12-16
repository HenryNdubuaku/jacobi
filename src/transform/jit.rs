use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;

use super::{BoundedCache, CloneViaLeaves, DEFAULT_FN_CACHE_MAX};
use crate::backend::pjrt::{Buffer, LoadedExecutable, PendingEvent};
use crate::error::{Error, Result};
use crate::ir::emit::build_module_for_target;
use crate::ir::graph::{Dtype, Precision, Val};
use crate::ir::trace::{
    active_autocast, active_precision, check_tensor_nans, emit_debug_host, find_engine,
    with_active_trace, with_autocast, with_new_trace,
};
use crate::module::{Module, leaves, unflatten};
use crate::runtime::{Engine, default_engine};
use crate::tensor::{ConcreteTensor, Tensor};

type SigKey = (usize, Precision, Option<Dtype>, Vec<(Vec<usize>, Dtype)>);

enum InputBuf {
    Owned(Buffer),
    Shared(Rc<Buffer>),
}

impl InputBuf {
    fn as_ref(&self) -> &Buffer {
        match self {
            InputBuf::Owned(b) => b,
            InputBuf::Shared(rc) => rc,
        }
    }

    fn into_owned(self) -> Option<Buffer> {
        match self {
            InputBuf::Owned(b) => Some(b),
            InputBuf::Shared(_) => None,
        }
    }
}

struct CompiledEntry<O> {
    executable: Option<Rc<LoadedExecutable>>,
    native_metal: Option<Rc<crate::backend::metal_native::MetalExecutable>>,
    captured: Vec<ConcreteTensor>,
    donated: Vec<bool>,
    out_template: O,
    out_meta: Vec<(Vec<usize>, Dtype)>,
    uses_rng: bool,
    debug_meta: Vec<(String, Dtype)>,
}

/// Handle to an asynchronously launched [`JitFn`] execution whose results can be polled or awaited.
pub struct PendingCall<O> {
    engine: Engine,
    _input_buffers: Vec<InputBuf>,
    out_buffers: Vec<Buffer>,
    event: Option<PendingEvent>,
    out_template: O,
    out_meta: Vec<(Vec<usize>, Dtype)>,
    uses_rng: bool,
    debug_meta: Vec<(String, Dtype)>,
}

impl<O: Module> PendingCall<O> {
    pub fn is_ready(&self) -> Result<bool> {
        match &self.event {
            Some(ev) => ev.is_ready(),
            None => Ok(true),
        }
    }

    /// The outputs without waiting for the computation to finish, with a [`CallCompletion`] that
    /// keeps the call's event and inputs alive until it is waited on or dropped. The outputs'
    /// device buffers become ready when the computation does; passing them to another call queues
    /// that call behind this one on the device, and reading one on the host waits for it. A
    /// training loop can so dispatch step `n + 1` before step `n` has finished and read step `n`'s
    /// loss afterwards, which keeps the device busy while the host prepares the next call. Calls
    /// with debug prints fall back to [`PendingCall::wait`], and outputs are not checked for NaNs.
    pub fn outputs(mut self) -> Result<(O, CallCompletion)> {
        if !self.debug_meta.is_empty() {
            return Ok((
                self.wait()?,
                CallCompletion {
                    _input_buffers: Vec::new(),
                    event: None,
                },
            ));
        }
        if self.uses_rng {
            if let Some(next_rng_buf) = self.out_buffers.pop() {
                crate::rng::store_rng_device_buffer(self.engine.clone(), next_rng_buf);
            }
        }
        let engine = self.engine.clone();
        let out_tensors: Vec<Tensor> = std::mem::take(&mut self.out_buffers)
            .into_iter()
            .zip(&self.out_meta)
            .map(|(buf, (shape, dtype))| {
                Tensor::from_device_buffer(engine.clone(), buf, shape.clone(), *dtype)
            })
            .collect();
        let done = CallCompletion {
            _input_buffers: std::mem::take(&mut self._input_buffers),
            event: self.event.take(),
        };
        Ok((unflatten(&self.out_template, &out_tensors)?, done))
    }

    pub fn wait(mut self) -> Result<O> {
        if let Some(ev) = self.event.take() {
            ev.wait()?;
        }
        self._input_buffers.clear();
        if !self.debug_meta.is_empty() {
            let split_at = self.out_buffers.len().saturating_sub(self.debug_meta.len());
            let debug_bufs = self.out_buffers.split_off(split_at);
            for (buf, (label, dt)) in debug_bufs.iter().zip(&self.debug_meta) {
                if let Ok(host) = self.engine.download(buf) {
                    emit_debug_host(label, &host, *dt);
                }
            }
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
        for (idx, t) in out_tensors.iter().enumerate() {
            check_tensor_nans(&format!("jit output[{}]", idx), t)?;
        }
        unflatten(&self.out_template, &out_tensors)
    }
}

/// Completion of a call whose outputs were taken with [`PendingCall::outputs`]. It holds the
/// call's inputs and completion event; waiting on it or dropping it blocks until the call has
/// finished on the device.
pub struct CallCompletion {
    _input_buffers: Vec<InputBuf>,
    event: Option<PendingEvent>,
}

impl CallCompletion {
    pub fn is_ready(&self) -> Result<bool> {
        match &self.event {
            Some(ev) => ev.is_ready(),
            None => Ok(true),
        }
    }

    pub fn wait(mut self) -> Result<()> {
        if let Some(ev) = self.event.take() {
            ev.wait()?;
        }
        Ok(())
    }
}

/// A JIT-compiled callable wrapping a traced function `F: Fn(I) -> O`.
///
/// Compiles and caches XLA/PJRT executables keyed by input shapes, dtypes, precision, and
/// autocast settings, with optional input buffer donation.
pub struct JitFn<I, O, F> {
    engine: Option<Engine>,
    func: F,
    cache: RefCell<BoundedCache<SigKey, CompiledEntry<O>>>,
    donate_buffers: bool,
    strict_donation: bool,
    donation_copy_count: std::cell::Cell<usize>,
    autocast_dtype: Option<Dtype>,
    _marker: PhantomData<fn(I) -> O>,
}

/// Traces and JIT-compiles `func` via XLA/PJRT, returning a reusable [`JitFn`].
pub fn jit<I, O, F>(func: F) -> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    JitFn {
        engine: None,
        func,
        cache: RefCell::new(BoundedCache::new(DEFAULT_FN_CACHE_MAX)),
        donate_buffers: true,
        strict_donation: false,
        donation_copy_count: std::cell::Cell::new(0),
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

/// Traces and JIT-compiles `func` with mixed-precision autocasting to `dtype`.
pub fn jit_autocast<I, O, F>(dtype: Dtype, func: F) -> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    jit(func).autocast(dtype)
}

/// Traces and JIT-compiles `func` bound to a specific [`Engine`].
pub fn jit_on<I, O, F>(engine: &Engine, func: F) -> JitFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    JitFn {
        engine: Some(engine.clone()),
        func,
        cache: RefCell::new(BoundedCache::new(DEFAULT_FN_CACHE_MAX)),
        donate_buffers: true,
        strict_donation: false,
        donation_copy_count: std::cell::Cell::new(0),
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
    pub fn donate(mut self, enabled: bool) -> Self {
        self.donate_buffers = enabled;
        self
    }

    /// Require donated buffers to have a unique reference count (`Rc::strong_count == 1`).
    ///
    /// When enabled, calling the compiled function while another clone of a donated
    /// tensor is still live returns an error instead of copying the device buffer.
    pub fn donate_strict(mut self, enabled: bool) -> Self {
        self.strict_donation = enabled;
        self
    }

    /// Number of times a donated input buffer had to be duplicated because another clone was live.
    pub fn donation_copies(&self) -> usize {
        self.donation_copy_count.get()
    }

    pub fn autocast(mut self, dtype: Dtype) -> Self {
        self.autocast_dtype = Some(dtype);
        self
    }

    /// Caps the number of signature-specialized entries cached by this `JitFn` (default `64`).
    pub fn max_cache_entries(self, max_entries: usize) -> Self {
        self.cache.borrow_mut().set_max_entries(max_entries);
        self
    }

    /// Drops all cached executables and captured device buffers held by this `JitFn`.
    pub fn clear_cache(&self) {
        self.cache.borrow_mut().clear();
    }

    /// Number of compiled signature entries currently cached by this `JitFn`.
    pub fn cache_len(&self) -> usize {
        self.cache.borrow().len()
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

    fn get_or_compile(
        &self,
        engine: &Engine,
        input: &I,
        need_mlir: bool,
    ) -> Result<(SigKey, Option<String>)> {
        let in_leaves = leaves(input);
        for t in &in_leaves {
            t.check()?;
        }
        let sig: Vec<(Vec<usize>, Dtype)> =
            in_leaves.iter().map(|t| (t.shape(), t.dtype())).collect();
        let key: SigKey = (
            engine.id(),
            active_precision(),
            self.autocast_dtype.or_else(active_autocast),
            sig,
        );
        let already_cached = self.cache.borrow().contains_key(&key);
        if already_cached && !need_mlir {
            return Ok((key, None));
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
        let mut rng_out_idx = None;
        if uses_rng {
            if let Some(rng_out) = trace.rng_current.clone() {
                rng_out_idx = Some(out_vals.len());
                out_vals.push(rng_out);
            }
        }
        let mut debug_meta: Vec<(String, Dtype)> = Vec::with_capacity(trace.debug_prints.len());
        for (label, val) in &trace.debug_prints {
            debug_meta.push((label.clone(), val.dtype));
            out_vals.push(val.clone());
        }

        let param_ids = trace.all_param_ids();
        let mut aliases: Vec<(usize, usize)> = Vec::new();
        let mut donated = vec![false; in_leaves.len()];
        if self.donate_buffers && !engine.is_metal() {
            let mut used_out = vec![false; out_vals.len()];

            for (p_idx, &pid) in param_ids.iter().enumerate().take(in_leaves.len()) {
                let pnode = &trace.graph.nodes[pid];
                for o_idx in 0..user_out_count {
                    if !used_out[o_idx]
                        && out_vals[o_idx].shape == pnode.shape
                        && out_vals[o_idx].dtype == pnode.dtype
                    {
                        aliases.push((p_idx, o_idx));
                        donated[p_idx] = true;
                        used_out[o_idx] = true;
                        break;
                    }
                }
            }

            if let Some(r_idx) = rng_out_idx {
                aliases.push((param_ids.len() - 1, r_idx));
            }
        }

        let mlir = build_module_for_target(
            &trace.graph.nodes,
            &param_ids,
            &out_vals,
            &aliases,
            &[],
            &[],
            engine.emit_target(),
        );
        if already_cached {
            return Ok((key, Some(mlir)));
        }
        let native_metal = if engine.is_metal() && !uses_rng && debug_meta.is_empty() {
            crate::backend::metal_native::try_compile(&trace.graph.nodes, &param_ids, &out_vals)
                .map(Rc::new)
        } else {
            None
        };
        let executable = if native_metal.is_some() {
            None
        } else {
            Some(engine.compile(&mlir)?)
        };
        let captured = trace.captured.into_iter().map(|(_, c)| c).collect();

        self.cache.borrow_mut().insert(
            key.clone(),
            CompiledEntry {
                executable,
                native_metal,
                captured,
                donated,
                out_template,
                out_meta,
                uses_rng,
                debug_meta,
            },
        );
        Ok((key, need_mlir.then_some(mlir)))
    }

    pub fn call_async(&self, input: I) -> Result<PendingCall<O>> {
        let in_leaves_check = leaves(&input);
        let engine = self.resolve_engine(&in_leaves_check)?;
        let (key, _) = self.get_or_compile(&engine, &input, false)?;
        drop(in_leaves_check);
        let in_leaves = leaves(&input);
        drop(input);

        let mut cache = self.cache.borrow_mut();
        let entry = cache.touch_and_get(&key).unwrap();
        let mut buffers = Vec::with_capacity(
            in_leaves.len() + entry.captured.len() + usize::from(entry.uses_rng),
        );
        for (i, t) in in_leaves.into_iter().enumerate() {
            if entry.donated[i] {
                let (buf, copied) =
                    t.take_or_duplicate_buffer_checked(&engine, self.strict_donation)?;
                if copied {
                    self.donation_copy_count
                        .set(self.donation_copy_count.get() + 1);
                }
                buffers.push(InputBuf::Owned(buf));
            } else {
                buffers.push(InputBuf::Shared(t.share_buffer(&engine)?));
            }
        }
        for c in &entry.captured {
            buffers.push(InputBuf::Shared(Rc::clone(&c.buffer)));
        }
        if entry.uses_rng {
            buffers.push(InputBuf::Owned(crate::rng::take_rng_device_buffer(
                &engine,
            )?));
        }

        let buf_refs: Vec<&Buffer> = buffers.iter().map(InputBuf::as_ref).collect();
        let (out_buffers, event) = if let Some(ref mtl) = entry.native_metal {
            (mtl.execute(&engine, &buf_refs)?, None)
        } else {
            engine.run_buffers_async(entry.executable.as_ref().unwrap(), &buf_refs)?
        };
        Ok(PendingCall {
            engine,
            _input_buffers: buffers,
            out_buffers,
            event,
            out_template: entry.out_template.clone_via_leaves(),
            out_meta: entry.out_meta.clone(),
            uses_rng: entry.uses_rng,
            debug_meta: entry.debug_meta.clone(),
        })
    }

    /// Runs the compiled function on `input` and returns its outputs without waiting for the
    /// device: they become ready when the computation is done, a call that reads them is queued
    /// behind it, and reading one on the host waits for it. A training loop that reads step `n`'s
    /// loss after calling step `n + 1` so keeps the device busy while the host prepares the next
    /// step. With debug prints or NaN checks on, waits for the call and checks its outputs.
    pub fn call(&self, input: I) -> Result<O> {
        let pending = self.call_async(input)?;
        if !pending.debug_meta.is_empty() || crate::ir::trace::debug_nans_enabled() {
            return pending.wait();
        }
        let engine = pending.engine.clone();
        let (out, done) = pending.outputs()?;
        // The buffers made for this call alone (donated inputs, copies) are held until it is
        // done; shared ones are released now, so a later call can take them (PJRT frees a
        // released buffer once the calls reading it end).
        let CallCompletion {
            _input_buffers,
            event,
        } = done;
        let held: Vec<Buffer> = _input_buffers
            .into_iter()
            .filter_map(InputBuf::into_owned)
            .collect();
        engine.hold_until_done(event.into_iter().collect(), Box::new(held))?;
        Ok(out)
    }

    pub fn compile_for(&self, example: &I) -> Result<String> {
        let in_leaves = leaves(example);
        let engine = self.resolve_engine(&in_leaves)?;
        let (_, mlir) = self.get_or_compile(&engine, example, true)?;
        Ok(mlir.unwrap_or_default())
    }

    pub fn mlir(&self, example: &I) -> Result<String> {
        self.compile_for(example)
    }
}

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
    let mut debug_meta: Vec<(String, Dtype)> = Vec::with_capacity(trace.debug_prints.len());
    for (label, val) in &trace.debug_prints {
        debug_meta.push((label.clone(), val.dtype));
        out_vals.push(val.clone());
    }
    let engine = match trace.captured.first() {
        Some((_, c)) => c.engine.clone(),
        None => default_engine()?,
    };
    let param_ids = trace.all_param_ids();
    let mlir = build_module_for_target(
        &trace.graph.nodes,
        &param_ids,
        &out_vals,
        &[],
        &[],
        &[],
        engine.emit_target(),
    );
    let exec = engine.compile(&mlir)?;
    let mut owned_rng: Option<Buffer> = None;
    if uses_rng {
        owned_rng = Some(crate::rng::take_rng_device_buffer(&engine)?);
    }
    let mut buf_refs: Vec<&Buffer> =
        Vec::with_capacity(trace.captured.len() + usize::from(uses_rng));
    for (_, c) in &trace.captured {
        buf_refs.push(&c.buffer);
    }
    if let Some(ref rng_buf) = owned_rng {
        buf_refs.push(rng_buf);
    }
    let mut out_buffers = engine.run_buffer_refs(&exec, &buf_refs)?;
    if !debug_meta.is_empty() {
        let split_at = out_buffers.len().saturating_sub(debug_meta.len());
        let debug_bufs = out_buffers.split_off(split_at);
        for (buf, (label, dt)) in debug_bufs.iter().zip(&debug_meta) {
            if let Ok(host) = engine.download(buf) {
                emit_debug_host(label, &host, *dt);
            }
        }
    }
    if uses_rng {
        if let Some(next_rng_buf) = out_buffers.pop() {
            crate::rng::store_rng_device_buffer(engine.clone(), next_rng_buf);
        }
    }
    let out_tensors: Vec<Tensor> = out_buffers
        .into_iter()
        .zip(&out_vals[..user_out_count])
        .map(|(buf, v)| Tensor::from_device_buffer(engine.clone(), buf, v.shape.clone(), v.dtype))
        .collect();
    for (idx, t) in out_tensors.iter().enumerate() {
        check_tensor_nans(&format!("eval output[{}]", idx), t)?;
    }
    unflatten(&out_template, &out_tensors)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

impl TensorSpec {
    pub fn new(shape: &[usize], dtype: Dtype) -> Self {
        Self {
            name: String::new(),
            shape: shape.to_vec(),
            dtype,
        }
    }

    pub fn named(name: impl Into<String>, shape: &[usize], dtype: Dtype) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
            dtype,
        }
    }

    pub fn to_tensor(&self) -> Tensor {
        Tensor::spec(&self.shape, self.dtype)
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product::<usize>().max(1)
    }
}

pub fn eval_shape<I: Module, O: Module>(
    input: &I,
    f: impl FnOnce(I) -> O,
) -> Result<Vec<TensorSpec>> {
    let in_leaves = leaves(input);
    for t in &in_leaves {
        t.check()?;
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
        Some(f(traced_in))
    });
    if let Some(err) = trace.error {
        return Err(err);
    }
    let out_tree = out_tree.ok_or_else(|| Error::msg("eval_shape tracing failed"))?;
    let mut specs = Vec::new();
    for (name, t) in crate::module::named_leaves(&out_tree) {
        t.check()?;
        specs.push(TensorSpec {
            name,
            shape: t.shape(),
            dtype: t.dtype(),
        });
    }
    Ok(specs)
}
