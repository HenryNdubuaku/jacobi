use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::ir::emit::build_module;
use crate::ir::graph::{BVal, Dtype, Graph, OpKind, Precision, Val};
use crate::runtime::Engine;
use crate::tensor::{ConcreteTensor, Tensor, TensorInner, TracedTensor};

static NEXT_TRACE_ID: AtomicU64 = AtomicU64::new(1);

pub struct LoopRngFrame {
    pub outer_rng: Option<Val>,
    pub iter_arg: Option<Val>,
}

/// Active multi-device collective topology attached to a traced `pmap` or `shard_map` scope.
#[derive(Debug, Clone)]
pub struct CollectiveContext {
    pub num_devices: usize,
    pub is_spmd: bool,
    pub default_groups: Vec<Vec<i64>>,
    pub axis_groups: HashMap<String, Vec<Vec<i64>>>,
    pub axis_coords: HashMap<String, Vec<i64>>,
    pub next_channel_id: i64,
}

impl CollectiveContext {
    pub fn pmap(num_devices: usize) -> Self {
        let group: Vec<i64> = (0..num_devices as i64).collect();
        Self {
            num_devices,
            is_spmd: false,
            default_groups: vec![group],
            axis_groups: HashMap::new(),
            axis_coords: HashMap::new(),
            next_channel_id: 1,
        }
    }

    pub fn mesh(
        num_devices: usize,
        is_spmd: bool,
        axis_groups: HashMap<String, Vec<Vec<i64>>>,
        axis_coords: HashMap<String, Vec<i64>>,
    ) -> Self {
        let group: Vec<i64> = (0..num_devices as i64).collect();
        Self {
            num_devices,
            is_spmd,
            default_groups: vec![group],
            axis_groups,
            axis_coords,
            next_channel_id: 1,
        }
    }

    pub fn alloc_channel_id(&mut self) -> Option<i64> {
        if self.is_spmd {
            let cid = self.next_channel_id;
            self.next_channel_id += 1;
            Some(cid)
        } else {
            None
        }
    }
}

pub struct ActiveTrace {
    pub trace_id: u64,
    pub graph: Graph,
    pub params: Vec<usize>,
    pub(crate) captured: Vec<(usize, ConcreteTensor)>,
    captured_by_ptr: HashMap<usize, usize>,
    pub grad_depth: usize,
    pub region_depth: usize,
    pub vmap_prefix: Vec<usize>,
    pub rng_param_id: Option<usize>,
    pub rng_current: Option<Val>,
    pub loop_rng_stack: Vec<LoopRngFrame>,
    pub collective: Option<CollectiveContext>,
    pub error: Option<Error>,
}

impl ActiveTrace {
    pub fn new() -> Self {
        Self {
            trace_id: NEXT_TRACE_ID.fetch_add(1, Ordering::Relaxed),
            graph: Graph::new(),
            params: Vec::new(),
            captured: Vec::new(),
            captured_by_ptr: HashMap::new(),
            grad_depth: 0,
            region_depth: 0,
            vmap_prefix: Vec::new(),
            rng_param_id: None,
            rng_current: None,
            loop_rng_stack: Vec::new(),
            collective: None,
            error: None,
        }
    }

    pub fn add_param(&mut self, shape: Vec<usize>, dtype: Dtype) -> BVal {
        let val = self.graph.emit(OpKind::Input, vec![], shape, dtype);
        self.params.push(val.id);
        BVal { val, bdims: 0 }
    }

    pub fn record_error(&mut self, err: Error) {
        if self.error.is_none() {
            self.error = Some(err);
        }
    }

    pub fn dummy(&mut self) -> BVal {
        let val = self.graph.constant(0.0, Dtype::F32);
        BVal { val, bdims: 0 }
    }

    /// Ensure an RNG key (`tensor<2xui32>`) is active in the current scope (lazily creating
    /// either a hidden loop-carried `IterArg` or a hidden function `Input` parameter).
    pub fn ensure_rng_key(&mut self) -> Val {
        if let Some(ref cur) = self.rng_current {
            return cur.clone();
        }
        if let Some(frame) = self.loop_rng_stack.last_mut() {
            let arg = self
                .graph
                .emit(OpKind::IterArg, vec![], vec![2], Dtype::U32);
            frame.iter_arg = Some(arg.clone());
            self.rng_current = Some(arg.clone());
            return arg;
        }
        let param = self.graph.emit(OpKind::Input, vec![], vec![2], Dtype::U32);
        self.rng_param_id = Some(param.id);
        self.rng_current = Some(param.clone());
        param
    }

    /// Draw a fresh independent PRNG key inside this trace and advance the implicit RNG state.
    pub fn next_rng_key(&mut self) -> Result<Val> {
        let cur = self.ensure_rng_key();
        let (draw, next) = crate::rng::threefry_split(&mut self.graph, &cur)?;
        self.rng_current = Some(next);
        Ok(draw)
    }

    /// Push a loop-carried RNG scope before tracing a compiled `while`/`for_loop` body.
    pub fn push_loop_rng(&mut self) {
        let outer_rng = self.rng_current.take();
        self.loop_rng_stack.push(LoopRngFrame {
            outer_rng,
            iter_arg: None,
        });
    }

    /// Pop the current loop RNG scope, restoring the outer RNG state and returning
    /// `(loop_iter_arg, body_final_rng)` if any random op ran inside the loop body.
    pub fn pop_loop_rng(&mut self) -> Option<(Val, Val)> {
        let body_final = self.rng_current.take();
        let frame = self.loop_rng_stack.pop()?;
        self.rng_current = frame.outer_rng;
        match (frame.iter_arg, body_final) {
            (Some(iter_arg), Some(final_rng)) => Some((iter_arg, final_rng)),
            _ => None,
        }
    }

    /// Lift any `Tensor` (already traced in this trace, or concrete captured from outer scope)
    /// into a `BVal` inside this `ActiveTrace`.
    pub fn lift(&mut self, t: &Tensor) -> Result<BVal> {
        match &t.inner {
            TensorInner::Traced(tr) => {
                if tr.trace_id != self.trace_id {
                    return Err(Error::msg(
                        "traced tensor used outside the jit/grad/vmap scope that created it",
                    ));
                }
                Ok(tr.bval.clone())
            }
            TensorInner::Concrete(c) => {
                let key = Rc::as_ptr(&c.buffer) as usize;
                if let Some(&node_id) = self.captured_by_ptr.get(&key) {
                    return Ok(BVal {
                        val: self.graph.val(node_id),
                        bdims: 0,
                    });
                }
                let val = self
                    .graph
                    .emit(OpKind::Input, vec![], c.shape.clone(), c.dtype);
                self.captured_by_ptr.insert(key, val.id);
                self.captured.push((val.id, c.clone()));
                Ok(BVal { val, bdims: 0 })
            }
            TensorInner::Abstract { .. } => Err(Error::msg(
                "abstract Tensor::spec cannot be captured directly inside a trace; pass it as a function argument",
            )),
            TensorInner::Error(e) => Err(e.clone()),
        }
    }

    pub fn wrap(&self, bval: BVal) -> Tensor {
        Tensor {
            inner: TensorInner::Traced(TracedTensor {
                trace_id: self.trace_id,
                bval,
            }),
        }
    }

    pub fn all_param_ids(&self) -> Vec<usize> {
        let mut ids = self.params.clone();
        ids.extend(self.captured.iter().map(|&(id, _)| id));
        if let Some(id) = self.rng_param_id {
            ids.push(id);
        }
        ids
    }
}

thread_local! {
    static ACTIVE_TRACE: RefCell<Option<ActiveTrace>> = const { RefCell::new(None) };
    static AUTOCAST_DTYPE: RefCell<Option<Dtype>> = const { RefCell::new(None) };
    static ACTIVE_PRECISION: RefCell<Precision> = const { RefCell::new(Precision::Default) };
}

/// Return the currently active matmul/conv [`Precision`] policy.
pub fn active_precision() -> Precision {
    ACTIVE_PRECISION.with(|cell| *cell.borrow())
}

/// Set the thread-local default [`Precision`] for matmul, `einsum`, and convolutions
/// (e.g. `set_default_precision(Precision::Highest)` to disable TF32 rounding).
pub fn set_default_precision(precision: Precision) {
    ACTIVE_PRECISION.with(|cell| {
        *cell.borrow_mut() = precision;
    });
}

struct PrecisionGuard {
    prev: Precision,
}

impl Drop for PrecisionGuard {
    fn drop(&mut self) {
        ACTIVE_PRECISION.with(|cell| {
            *cell.borrow_mut() = self.prev;
        });
    }
}

/// Run a closure under an explicit matmul/conv [`Precision`] policy (`Default`, `High`, or `Highest`).
///
/// Propagates into both forward and backward passes (and JVP) for `matmul`, `einsum`, and convolutions.
pub fn with_precision<R>(precision: Precision, f: impl FnOnce() -> R) -> R {
    let prev = ACTIVE_PRECISION.with(|cell| {
        let old = *cell.borrow();
        *cell.borrow_mut() = precision;
        old
    });
    let _guard = PrecisionGuard { prev };
    f()
}

/// Return the currently active mixed-precision autocast dtype (`Some(Dtype::BF16)` or `Some(Dtype::F16)`), if any.
pub fn active_autocast() -> Option<Dtype> {
    AUTOCAST_DTYPE.with(|cell| *cell.borrow())
}

struct AutocastGuard {
    prev: Option<Dtype>,
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        AUTOCAST_DTYPE.with(|cell| {
            *cell.borrow_mut() = self.prev;
        });
    }
}

/// Run a closure under a mixed-precision autocast policy (`Dtype::BF16` or `Dtype::F16`).
///
/// Compute-heavy ops (`matmul`, `conv1d`/`conv2d`/`conv3d`, `einsum`) cast `f32` inputs to
/// `dtype` with `f32` accumulation while keeping parameters, reductions, norms, and losses in `f32`.
pub fn with_autocast<R>(dtype: Dtype, f: impl FnOnce() -> R) -> R {
    let prev = AUTOCAST_DTYPE.with(|cell| cell.borrow_mut().replace(dtype));
    let _guard = AutocastGuard { prev };
    f()
}

pub fn is_tracing() -> bool {
    ACTIVE_TRACE.with(|cell| cell.borrow().is_some())
}

struct TraceGuard {
    prev: Option<ActiveTrace>,
}

impl Drop for TraceGuard {
    fn drop(&mut self) {
        ACTIVE_TRACE.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// Push a fresh `ActiveTrace` onto the thread-local stack, run `f`, and return both `f`'s
/// result and the completed `ActiveTrace`. Always restores any previous trace even on panic.
pub fn with_new_trace<R>(f: impl FnOnce() -> R) -> (R, ActiveTrace) {
    let prev = ACTIVE_TRACE.with(|cell| cell.borrow_mut().replace(ActiveTrace::new()));
    let mut guard = TraceGuard { prev };
    let out = f();
    let trace = ACTIVE_TRACE
        .with(|cell| cell.borrow_mut().take())
        .expect("active trace missing");
    ACTIVE_TRACE.with(|cell| {
        *cell.borrow_mut() = guard.prev.take();
    });
    (out, trace)
}

/// Access the currently active trace mutably.
pub fn with_active_trace<R>(f: impl FnOnce(&mut ActiveTrace) -> R) -> Option<R> {
    ACTIVE_TRACE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        borrow.as_mut().map(f)
    })
}

/// Execute an op either inside the active trace or eagerly on the PJRT device.
pub fn trace_or_eager(
    engine_hint: Option<&Engine>,
    f: impl FnOnce(&mut ActiveTrace) -> Result<BVal>,
) -> Tensor {
    if is_tracing() {
        return with_active_trace(|tr| match f(tr) {
            Ok(bval) => tr.wrap(bval),
            Err(err) => {
                tr.record_error(err.clone());
                let dummy = tr.dummy();
                tr.wrap(dummy)
            }
        })
        .unwrap();
    }

    let engine = match engine_hint {
        Some(e) => e.clone(),
        None => match crate::runtime::default_engine() {
            Ok(e) => e,
            Err(e) => return Tensor::from_error(e),
        },
    };

    let (res, trace) = with_new_trace(|| with_active_trace(f).unwrap());
    let bval = match res {
        Ok(b) => b,
        Err(e) => return Tensor::from_error(e),
    };
    if let Some(e) = trace.error {
        return Tensor::from_error(e);
    }

    let uses_rng = trace.rng_param_id.is_some();
    let param_ids = trace.all_param_ids();
    let out_val: Val = bval.val.clone();
    let mut out_vals = vec![out_val.clone()];
    if uses_rng {
        if let Some(rng_out) = trace.rng_current.clone() {
            out_vals.push(rng_out);
        }
    }
    let mlir = build_module(&trace.graph.nodes, &param_ids, &out_vals);
    let exec = match engine.compile(&mlir) {
        Ok(e) => e,
        Err(e) => return Tensor::from_error(e),
    };

    let mut owned_rng: Option<crate::backend::pjrt::Buffer> = None;
    for (_, c) in &trace.captured {
        if c.engine != engine {
            return Tensor::from_error(Error::msg(
                "cannot mix tensors from different PJRT Engine instances",
            ));
        }
    }
    if uses_rng {
        match crate::rng::take_rng_device_buffer(&engine) {
            Ok(buf) => owned_rng = Some(buf),
            Err(e) => return Tensor::from_error(e),
        }
    }
    let mut buf_refs: Vec<&crate::backend::pjrt::Buffer> =
        Vec::with_capacity(trace.captured.len() + usize::from(uses_rng));
    for (_, c) in &trace.captured {
        buf_refs.push(&c.buffer);
    }
    if let Some(ref rng_buf) = owned_rng {
        buf_refs.push(rng_buf);
    }

    let mut outputs = match engine.run_buffer_refs(&exec, &buf_refs) {
        Ok(o) => o,
        Err(e) => return Tensor::from_error(e),
    };
    if uses_rng {
        if let Some(next_rng_buf) = outputs.pop() {
            crate::rng::store_rng_device_buffer(engine.clone(), next_rng_buf);
        }
    }
    let buf = outputs.remove(0);
    Tensor::from_device_buffer(engine, buf, out_val.shape, out_val.dtype)
}

/// Find an `Engine` from a slice of tensors (returning the first error if any tensor is an Error).
pub fn find_engine(tensors: &[&Tensor]) -> Result<Option<Engine>> {
    let mut engine: Option<Engine> = None;
    for t in tensors {
        match &t.inner {
            TensorInner::Error(e) => return Err(e.clone()),
            TensorInner::Concrete(c) => {
                if let Some(ref existing) = engine {
                    if existing != &c.engine {
                        return Err(Error::msg(
                            "cannot combine tensors from different PJRT Engine instances",
                        ));
                    }
                } else {
                    engine = Some(c.engine.clone());
                }
            }
            TensorInner::Traced(_) | TensorInner::Abstract { .. } => {}
        }
    }
    Ok(engine)
}
