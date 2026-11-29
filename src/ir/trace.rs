use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::ir::emit::build_module_for_target;
use crate::ir::graph::{BVal, Dtype, Graph, OpKind, Precision, Val};
use crate::runtime::Engine;
use crate::tensor::{ConcreteTensor, LazyHandle, LazySlot, Tensor, TensorInner, TracedTensor};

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
    pub is_lazy: bool,
    pub graph: Graph,
    pub params: Vec<usize>,
    pub(crate) captured: Vec<(usize, ConcreteTensor)>,
    captured_by_ptr: HashMap<usize, usize>,
    pub(crate) scalar_args: Vec<(usize, f64, Dtype)>,
    pub grad_depth: usize,
    pub region_depth: usize,
    pub vmap_prefix: Vec<usize>,
    pub rng_param_id: Option<usize>,
    pub rng_current: Option<Val>,
    pub loop_rng_stack: Vec<LoopRngFrame>,
    pub collective: Option<CollectiveContext>,
    pub debug_prints: Vec<(String, Val)>,
    pub error: Option<Error>,
}

impl ActiveTrace {
    pub fn new() -> Self {
        Self::with_lazy_flag(false)
    }

    pub fn new_lazy() -> Self {
        Self::with_lazy_flag(true)
    }

    fn with_lazy_flag(is_lazy: bool) -> Self {
        Self {
            trace_id: NEXT_TRACE_ID.fetch_add(1, Ordering::Relaxed),
            is_lazy,
            graph: Graph::new(),
            params: Vec::new(),
            captured: Vec::new(),
            captured_by_ptr: HashMap::new(),
            scalar_args: Vec::new(),
            grad_depth: 0,
            region_depth: 0,
            vmap_prefix: Vec::new(),
            rng_param_id: None,
            rng_current: None,
            loop_rng_stack: Vec::new(),
            collective: None,
            debug_prints: Vec::new(),
            error: None,
        }
    }

    /// Emit a scalar value in the graph. Inside lazy eager mode, non-trivial scalars are passed
    /// as dynamic scalar `Input` parameters so varying `f64` values (such as a learning-rate
    /// schedule) reuse the exact same compiled XLA executable with zero recompilations.
    pub fn scalar_or_const(&mut self, value: f64, dtype: Dtype) -> Val {
        if self.is_lazy
            && matches!(
                dtype,
                Dtype::F32 | Dtype::F64 | Dtype::I32 | Dtype::I64 | Dtype::U32
            )
            && !matches!(value, 0.0 | 1.0 | -1.0)
        {
            let val = self.graph.emit(OpKind::Input, vec![], vec![], dtype);
            self.scalar_args.push((val.id, value, dtype));
            val
        } else {
            self.graph.constant(value, dtype)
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
            TensorInner::Lazy(h) => {
                // Fast path: if this lazy tensor belongs to the SAME pending lazy graph we are
                // currently extending, reuse its SSA node directly with zero flush!
                let pending_same = match &*h.slot.borrow() {
                    LazySlot::Pending { graph_id, val } if *graph_id == self.trace_id => {
                        Some(val.clone())
                    }
                    _ => None,
                };
                if let Some(val) = pending_same {
                    return Ok(BVal { val, bdims: 0 });
                }
                if matches!(&*h.slot.borrow(), LazySlot::Pending { .. }) {
                    flush_lazy_graph();
                }
                let c = match &*h.slot.borrow() {
                    LazySlot::Realized(c) => c.clone(),
                    LazySlot::Failed(e) => return Err(e.clone()),
                    LazySlot::Pending { .. } => {
                        return Err(Error::msg("lazy tensor was not realized after graph flush"));
                    }
                };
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
                self.captured.push((val.id, c));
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
        ids.extend(self.scalar_args.iter().map(|&(id, _, _)| id));
        if let Some(id) = self.rng_param_id {
            ids.push(id);
        }
        ids
    }
}

const DEFAULT_LAZY_MAX_NODES: usize = 128;

fn lazy_max_nodes() -> usize {
    std::env::var("JACOBI_LAZY_MAX_NODES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|n| n.max(1))
        .unwrap_or(DEFAULT_LAZY_MAX_NODES)
}

fn upload_scalar_arg(
    engine: &Engine,
    value: f64,
    dtype: Dtype,
) -> Result<crate::backend::pjrt::Buffer> {
    use crate::runtime::HostTensor;
    let host = match dtype {
        Dtype::F32 => HostTensor::scalar_f32(value as f32),
        Dtype::F64 => HostTensor::scalar_f64(value),
        Dtype::I32 => HostTensor::scalar_i32(value as i32),
        Dtype::I64 => HostTensor::scalar_i64(value as i64),
        Dtype::U32 => HostTensor::scalar_u32(value as u32),
        other => {
            return Err(Error::msg(format!(
                "unsupported dynamic lazy scalar dtype {}",
                other
            )));
        }
    };
    engine.upload(&host)
}

struct LazyGraph {
    engine: Engine,
    trace: ActiveTrace,
    handles: Vec<(
        &'static std::panic::Location<'static>,
        Weak<RefCell<LazySlot>>,
    )>,
}

thread_local! {
    static ACTIVE_TRACE: RefCell<Option<ActiveTrace>> = const { RefCell::new(None) };
    static LAZY_STATE: RefCell<Option<LazyGraph>> = const { RefCell::new(None) };
    static LAZY_FLUSH_COUNT: Cell<u64> = const { Cell::new(0) };
    static AUTOCAST_DTYPE: RefCell<Option<Dtype>> = const { RefCell::new(None) };
    static ACTIVE_PRECISION: RefCell<Precision> = const { RefCell::new(Precision::Default) };
    static DEBUG_NANS: RefCell<bool> = const { RefCell::new(false) };
    static DEBUG_PRINT_CAPTURE: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Return how many fused lazy-eager XLA flushes have occurred on the current thread.
pub fn lazy_flush_count() -> u64 {
    LAZY_FLUSH_COUNT.with(|c| c.get())
}

/// Flush any pending lazy-eager operations on the current thread into one fused XLA execution.
///
/// Called automatically whenever tensor values are read (`.item()`, `.to_host()`, `.save()`,
/// `debug_print`), passed into `jit`/`pmap`/`shard_map`, or when the pending graph reaches
/// `128` ops. Calling `sync()` manually is optional and useful for benchmarking boundaries.
pub fn flush_lazy_graph() {
    let Some(lazy) = LAZY_STATE.with(|cell| cell.borrow_mut().take()) else {
        return;
    };

    let engine = lazy.engine;
    let trace = lazy.trace;
    let mut live_slots: Vec<(Rc<RefCell<LazySlot>>, Val)> = Vec::new();
    let mut batch_locs: Vec<String> = Vec::new();
    for (loc, weak) in lazy.handles {
        if let Some(rc) = weak.upgrade() {
            let pending_val = match &*rc.borrow() {
                LazySlot::Pending { graph_id, val } if *graph_id == trace.trace_id => {
                    Some(val.clone())
                }
                _ => None,
            };
            if let Some(val) = pending_val {
                let tag = format!("{}:{}", loc.file(), loc.line());
                if batch_locs.len() < 4 && !batch_locs.contains(&tag) {
                    batch_locs.push(tag);
                }
                live_slots.push((rc, val));
            }
        }
    }

    let uses_rng = trace.rng_param_id.is_some();
    if live_slots.is_empty() && !uses_rng && trace.debug_prints.is_empty() {
        return;
    }

    let locs_summary = batch_locs.join(", ");
    let fail_all = |err: Error| {
        let attributed = if locs_summary.is_empty() {
            err
        } else {
            Error::msg(format!("{} (lazy batch ops: {})", err, locs_summary))
        };
        for (slot, _) in &live_slots {
            *slot.borrow_mut() = LazySlot::Failed(attributed.clone());
        }
    };

    for (_, c) in &trace.captured {
        if c.engine != engine {
            fail_all(Error::msg(
                "cannot mix tensors from different PJRT Engine instances",
            ));
            return;
        }
    }

    let mut out_vals: Vec<Val> = live_slots.iter().map(|(_, v)| v.clone()).collect();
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
    let exec = match engine.compile_ephemeral(&mlir) {
        Ok(e) => e,
        Err(e) => {
            fail_all(e);
            return;
        }
    };

    let mut scalar_bufs: Vec<crate::backend::pjrt::Buffer> =
        Vec::with_capacity(trace.scalar_args.len());
    for &(_, val, dt) in &trace.scalar_args {
        match upload_scalar_arg(&engine, val, dt) {
            Ok(buf) => scalar_bufs.push(buf),
            Err(e) => {
                fail_all(e);
                return;
            }
        }
    }

    let mut owned_rng: Option<crate::backend::pjrt::Buffer> = None;
    if uses_rng {
        match crate::rng::take_rng_device_buffer(&engine) {
            Ok(buf) => owned_rng = Some(buf),
            Err(e) => {
                fail_all(e);
                return;
            }
        }
    }
    let mut buf_refs: Vec<&crate::backend::pjrt::Buffer> =
        Vec::with_capacity(trace.captured.len() + scalar_bufs.len() + usize::from(uses_rng));
    for (_, c) in &trace.captured {
        buf_refs.push(&c.buffer);
    }
    for sb in &scalar_bufs {
        buf_refs.push(sb);
    }
    if let Some(ref rng_buf) = owned_rng {
        buf_refs.push(rng_buf);
    }

    let mut outputs = match engine.run_buffer_refs(&exec, &buf_refs) {
        Ok(o) => o,
        Err(e) => {
            fail_all(e);
            return;
        }
    };
    LAZY_FLUSH_COUNT.with(|c| c.set(c.get() + 1));

    if !debug_meta.is_empty() {
        let split_at = outputs.len().saturating_sub(debug_meta.len());
        let debug_bufs = outputs.split_off(split_at);
        for (buf, (label, dt)) in debug_bufs.iter().zip(&debug_meta) {
            if let Ok(host) = engine.download(buf) {
                emit_debug_host(label, &host, *dt);
            }
        }
    }
    if uses_rng {
        if let Some(next_rng_buf) = outputs.pop() {
            crate::rng::store_rng_device_buffer(engine.clone(), next_rng_buf);
        }
    }

    for ((slot, val), buf) in live_slots.into_iter().zip(outputs) {
        let concrete = ConcreteTensor {
            engine: engine.clone(),
            buffer: Rc::new(buf),
            shape: val.shape,
            dtype: val.dtype,
        };
        if debug_nans_enabled() && concrete.dtype.is_float() {
            let tmp = Tensor {
                inner: TensorInner::Concrete(concrete.clone()),
            };
            if let Err(e) = check_tensor_nans("eager output", &tmp) {
                *slot.borrow_mut() = LazySlot::Failed(e);
                continue;
            }
        }
        *slot.borrow_mut() = LazySlot::Realized(concrete);
    }
}

/// Enable or disable runtime `NaN`/`Inf` checking on all floating-point outputs produced by
/// eager ops, `eval`, `jit`, `pmap`, and `shard_map` (also enabled when `JACOBI_DEBUG_NANS=1`).
pub fn set_debug_nans(enabled: bool) {
    DEBUG_NANS.with(|cell| {
        *cell.borrow_mut() = enabled;
    });
}

/// Return whether `NaN`/`Inf` runtime checking is currently enabled.
pub fn debug_nans_enabled() -> bool {
    DEBUG_NANS.with(|cell| *cell.borrow())
        || std::env::var("JACOBI_DEBUG_NANS").ok().as_deref() == Some("1")
}

struct DebugNansGuard {
    prev: bool,
}

impl Drop for DebugNansGuard {
    fn drop(&mut self) {
        DEBUG_NANS.with(|cell| {
            *cell.borrow_mut() = self.prev;
        });
    }
}

/// Run a closure with runtime `NaN`/`Inf` checking temporarily set to `enabled`.
pub fn with_debug_nans<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let prev = DEBUG_NANS.with(|cell| {
        let old = *cell.borrow();
        *cell.borrow_mut() = enabled;
        old
    });
    let _guard = DebugNansGuard { prev };
    f()
}

/// Check a concrete floating-point tensor for `NaN` or `Inf` when `debug_nans` is enabled.
pub(crate) fn check_tensor_nans(label: &str, tensor: &Tensor) -> Result<()> {
    if !debug_nans_enabled() || !tensor.dtype().is_float() {
        return Ok(());
    }
    let host = tensor.to_host()?;
    let vals = host.to_vec_f64();
    let mut nans = 0usize;
    let mut infs = 0usize;
    for &v in &vals {
        if v.is_nan() {
            nans += 1;
        } else if v.is_infinite() {
            infs += 1;
        }
    }
    if nans > 0 || infs > 0 {
        return Err(Error::msg(format!(
            "debug_nans: detected {} NaN and {} Inf values in {} (shape {:?}, dtype {})",
            nans,
            infs,
            label,
            tensor.shape(),
            tensor.dtype()
        )));
    }
    Ok(())
}

struct DebugCaptureGuard {
    prev: Option<Vec<String>>,
}

impl Drop for DebugCaptureGuard {
    fn drop(&mut self) {
        DEBUG_PRINT_CAPTURE.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// Run a closure while capturing all [`debug_print`] output lines instead of printing to stderr.
pub fn with_debug_print_capture<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    let prev = DEBUG_PRINT_CAPTURE.with(|cell| cell.borrow_mut().replace(Vec::new()));
    let mut guard = DebugCaptureGuard { prev };
    let res = f();
    let lines = DEBUG_PRINT_CAPTURE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    DEBUG_PRINT_CAPTURE.with(|cell| {
        *cell.borrow_mut() = guard.prev.take();
    });
    (res, lines)
}

pub(crate) fn emit_debug_line(line: String) {
    let captured = DEBUG_PRINT_CAPTURE.with(|cell| {
        if let Some(ref mut buf) = *cell.borrow_mut() {
            buf.push(line.clone());
            true
        } else {
            false
        }
    });
    if !captured {
        eprintln!("{}", line);
    }
}

pub(crate) fn emit_debug_host(label: &str, host: &crate::runtime::HostTensor, dtype: Dtype) {
    let vals = host.to_vec_f64();
    let max_show = 16usize;
    let preview = if vals.len() <= max_show {
        format!("{:?}", vals)
    } else {
        format!(
            "[{}, ... ({} elements total)]",
            vals[..max_show]
                .iter()
                .map(|v| format!("{:?}", v))
                .collect::<Vec<_>>()
                .join(", "),
            vals.len()
        )
    };
    emit_debug_line(format!(
        "[jacobi debug] {} shape={:?} dtype={} values={}",
        label,
        host.shape(),
        dtype,
        preview
    ));
}

/// Inspect a tensor's runtime values both eagerly and inside compiled `jit`, `eval`, `grad`,
/// `pmap`, and `shard_map` blocks without breaking compilation or autodiff.
///
/// Inside a trace, the value is tapped as an auxiliary output and printed as soon as the compiled
/// execution finishes.
pub fn debug_print(label: &str, tensor: &Tensor) {
    if is_tracing() {
        let _ = with_active_trace(|tr| {
            if let Ok(bval) = tr.lift(tensor) {
                tr.debug_prints.push((label.to_string(), bval.val));
            }
        });
        return;
    }
    match tensor.to_host() {
        Ok(host) => emit_debug_host(label, &host, tensor.dtype()),
        Err(e) => emit_debug_line(format!("[jacobi debug] {} <error: {}>", label, e)),
    }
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
    if !is_tracing() {
        flush_lazy_graph();
    }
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

/// Execute an op either inside the active trace (`jit`/`grad`/`vmap`) or lazily fused in eager mode.
#[track_caller]
pub fn trace_or_eager(
    engine_hint: Option<&Engine>,
    f: impl FnOnce(&mut ActiveTrace) -> Result<BVal>,
) -> Tensor {
    let loc = std::panic::Location::caller();
    if is_tracing() {
        return with_active_trace(|tr| match f(tr) {
            Ok(bval) => tr.wrap(bval),
            Err(err) => {
                tr.record_error(err.with_location(loc));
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
            Err(e) => return Tensor::from_error(e.with_location(loc)),
        },
    };

    let max_nodes = lazy_max_nodes();

    // If a pending lazy graph belongs to a different Engine or exceeded the batch cap, flush it.
    let need_pre_flush = LAZY_STATE.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|lg| lg.engine != engine || lg.trace.graph.nodes.len() >= max_nodes)
    });
    if need_pre_flush {
        flush_lazy_graph();
    }

    // Take or create the thread-local pending LazyGraph for `engine`.
    let mut lazy = LAZY_STATE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_else(|| LazyGraph {
            engine: engine.clone(),
            trace: ActiveTrace::new_lazy(),
            handles: Vec::new(),
        });

    // Snapshot graph lengths so an error in `f` never corrupts earlier live lazy tensors.
    let prev_nodes = lazy.trace.graph.nodes.len();
    let prev_caps = lazy.trace.captured.len();
    let prev_scalars = lazy.trace.scalar_args.len();
    let prev_debug = lazy.trace.debug_prints.len();
    let prev_rng_param = lazy.trace.rng_param_id;
    let prev_rng_cur = lazy.trace.rng_current.clone();

    // Install `lazy.trace` as `ACTIVE_TRACE` so nested helper ops fuse directly into it.
    let prev_active = ACTIVE_TRACE.with(|cell| cell.borrow_mut().replace(lazy.trace));
    let mut guard = TraceGuard { prev: prev_active };
    let res = with_active_trace(f).unwrap();
    let mut trace = ACTIVE_TRACE
        .with(|cell| cell.borrow_mut().take())
        .expect("lazy trace missing");
    ACTIVE_TRACE.with(|cell| {
        *cell.borrow_mut() = guard.prev.take();
    });

    let (bval_opt, err_opt) = match res {
        Ok(b) => match trace.error.take() {
            Some(err) => (None, Some(err)),
            None => (Some(b), None),
        },
        Err(e) => (None, Some(trace.error.take().unwrap_or(e))),
    };
    if let Some(err) = err_opt {
        // Roll back any partial nodes/captures/scalars emitted by the failing op.
        trace.graph.nodes.truncate(prev_nodes);
        if trace.captured.len() > prev_caps {
            for (_, c) in trace.captured.drain(prev_caps..) {
                let key = Rc::as_ptr(&c.buffer) as usize;
                trace.captured_by_ptr.remove(&key);
            }
        }
        trace.scalar_args.truncate(prev_scalars);
        trace.debug_prints.truncate(prev_debug);
        trace.rng_param_id = prev_rng_param;
        trace.rng_current = prev_rng_cur;
        // Clear CSE intern table for safety after truncating nodes.
        trace.graph.interned = vec![HashMap::new()];
        lazy.trace = trace;
        LAZY_STATE.with(|cell| {
            *cell.borrow_mut() = Some(lazy);
        });
        return Tensor::from_error(err.with_location(loc));
    }

    let bval = bval_opt.unwrap();
    let out_val = bval.val;
    let shape = out_val.shape.clone();
    let dtype = out_val.dtype;
    let graph_id = trace.trace_id;
    let slot = Rc::new(RefCell::new(LazySlot::Pending {
        graph_id,
        val: out_val,
    }));
    lazy.handles.push((loc, Rc::downgrade(&slot)));
    let should_flush_now = debug_nans_enabled() || trace.graph.nodes.len() >= max_nodes;
    lazy.trace = trace;
    LAZY_STATE.with(|cell| {
        *cell.borrow_mut() = Some(lazy);
    });

    let tensor = Tensor {
        inner: TensorInner::Lazy(LazyHandle {
            engine,
            shape,
            dtype,
            slot,
        }),
    };
    if should_flush_now {
        flush_lazy_graph();
        if let Err(e) = tensor.check() {
            return Tensor::from_error(e.with_location(loc));
        }
    }
    tensor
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
            TensorInner::Lazy(h) => {
                if let LazySlot::Failed(e) = &*h.slot.borrow() {
                    return Err(e.clone());
                }
                if let Some(ref existing) = engine {
                    if existing != &h.engine {
                        return Err(Error::msg(
                            "cannot combine tensors from different PJRT Engine instances",
                        ));
                    }
                } else {
                    engine = Some(h.engine.clone());
                }
            }
            TensorInner::Traced(_) | TensorInner::Abstract { .. } => {}
        }
    }
    Ok(engine)
}
