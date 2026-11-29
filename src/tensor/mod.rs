mod einsum;
mod indexing;
mod linalg;
mod ops;
mod shape;
mod vision;

pub use einsum::{einsum, einsum_in};

use std::cell::RefCell;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;

use crate::backend::pjrt::Buffer;
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, OpKind, Val, per_shape};
use crate::ir::trace::{
    find_engine, flush_lazy_graph, is_tracing, trace_or_eager, with_active_trace,
};
use crate::runtime::{Engine, HostTensor};

#[derive(Clone)]
pub(crate) struct ConcreteTensor {
    pub engine: Engine,
    pub buffer: Rc<Buffer>,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

#[derive(Clone)]
pub(crate) struct TracedTensor {
    pub trace_id: u64,
    pub bval: BVal,
}

pub(crate) enum LazySlot {
    Pending { graph_id: u64, val: Val },
    Realized(ConcreteTensor),
    Failed(Error),
}

#[derive(Clone)]
pub(crate) struct LazyHandle {
    pub engine: Engine,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub slot: Rc<RefCell<LazySlot>>,
}

#[derive(Clone)]
pub(crate) enum TensorInner {
    Concrete(ConcreteTensor),
    Lazy(LazyHandle),
    Traced(TracedTensor),
    Abstract { shape: Vec<usize>, dtype: Dtype },
    Error(Error),
}

/// Core multi-dimensional array type.
///
/// A `Tensor` is either a concrete device-resident PJRT buffer or a symbolic traced value
/// inside a `jit`, `grad`, `vmap`, or loop scope. All math operations work identically in
/// both modes.
#[derive(Clone)]
pub struct Tensor {
    pub(crate) inner: TensorInner,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.inner {
            TensorInner::Concrete(c) => f
                .debug_struct("Tensor::Concrete")
                .field("shape", &c.shape)
                .field("dtype", &c.dtype)
                .field("backend", &c.engine.backend_name())
                .finish(),
            TensorInner::Lazy(h) => f
                .debug_struct("Tensor::Lazy")
                .field("shape", &h.shape)
                .field("dtype", &h.dtype)
                .field("backend", &h.engine.backend_name())
                .finish(),
            TensorInner::Traced(t) => f
                .debug_struct("Tensor::Traced")
                .field("shape", &per_shape(&t.bval))
                .field("bdims", &t.bval.bdims)
                .field("dtype", &t.bval.val.dtype)
                .field("id", &t.bval.val.id)
                .finish(),
            TensorInner::Abstract { shape, dtype } => f
                .debug_struct("Tensor::Abstract")
                .field("shape", shape)
                .field("dtype", dtype)
                .finish(),
            TensorInner::Error(e) => f.debug_tuple("Tensor::Error").field(e).finish(),
        }
    }
}

impl Tensor {
    /// Create a zero-allocation abstract shape/dtype placeholder for ahead-of-time compilation
    /// ([`crate::JitFn::compile_for`]) or shape-only tracing ([`crate::eval_shape`]).
    pub fn spec(shape: &[usize], dtype: Dtype) -> Self {
        Self {
            inner: TensorInner::Abstract {
                shape: shape.to_vec(),
                dtype,
            },
        }
    }
    pub(crate) fn from_error(err: Error) -> Self {
        Self {
            inner: TensorInner::Error(err),
        }
    }

    pub(crate) fn from_device_buffer(
        engine: Engine,
        buffer: Buffer,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> Self {
        Self {
            inner: TensorInner::Concrete(ConcreteTensor {
                engine,
                buffer: Rc::new(buffer),
                shape,
                dtype,
            }),
        }
    }

    pub(crate) fn materialize(&self) -> Result<ConcreteTensor> {
        match &self.inner {
            TensorInner::Concrete(c) => Ok(c.clone()),
            TensorInner::Lazy(h) => {
                if matches!(&*h.slot.borrow(), LazySlot::Pending { .. }) {
                    flush_lazy_graph();
                }
                match &*h.slot.borrow() {
                    LazySlot::Realized(c) => Ok(c.clone()),
                    LazySlot::Failed(e) => Err(e.clone()),
                    LazySlot::Pending { .. } => {
                        Err(Error::msg("lazy tensor was not realized after graph flush"))
                    }
                }
            }
            TensorInner::Traced(_) | TensorInner::Abstract { .. } => {
                Err(Error::msg("cannot materialize a traced or abstract tensor"))
            }
            TensorInner::Error(e) => Err(e.clone()),
        }
    }

    /// Force evaluation of any pending lazy eager operations producing this tensor.
    ///
    /// Reading data (`.item()`, `.to_host()`, `.to_vec_f32()`, `.save()`) flushes automatically,
    /// so calling `.eval()` is optional and mainly useful for explicit benchmarking barriers.
    pub fn eval(&self) -> Result<()> {
        match &self.inner {
            TensorInner::Lazy(_) => {
                let _ = self.materialize()?;
                Ok(())
            }
            TensorInner::Error(e) => Err(e.clone()),
            _ => Ok(()),
        }
    }

    pub(crate) fn share_buffer(&self, engine: &Engine) -> Result<Rc<Buffer>> {
        let c = self.materialize()?;
        if &c.engine != engine {
            return Err(Error::msg("tensor belongs to a different Engine instance"));
        }
        Ok(Rc::clone(&c.buffer))
    }

    /// Return the addressable PJRT device index on which this concrete tensor currently resides.
    pub fn device_index(&self) -> Result<usize> {
        let c = self.materialize()?;
        c.buffer.device_index()
    }

    /// Copy this concrete tensor onto addressable PJRT device `device_idx`.
    pub fn to_device(&self, device_idx: usize) -> Result<Tensor> {
        let c = self.materialize()?;
        let buf = c.engine.copy_to_device(&c.buffer, device_idx)?;
        Ok(Self::from_device_buffer(
            c.engine.clone(),
            buf,
            c.shape,
            c.dtype,
        ))
    }

    pub(crate) fn take_or_duplicate_buffer(self, engine: &Engine) -> Result<Buffer> {
        match self.inner {
            TensorInner::Concrete(c) => {
                if &c.engine != engine {
                    return Err(Error::msg("tensor belongs to a different Engine instance"));
                }
                match Rc::try_unwrap(c.buffer) {
                    Ok(buf) => Ok(buf),
                    Err(shared) => engine.duplicate(&shared),
                }
            }
            TensorInner::Lazy(h) => {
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
                if &c.engine != engine {
                    return Err(Error::msg("tensor belongs to a different Engine instance"));
                }
                // Drop the slot reference if uniquely held so buffer donation still moves zero-copy.
                let buffer_rc = c.buffer;
                drop(h);
                match Rc::try_unwrap(buffer_rc) {
                    Ok(buf) => Ok(buf),
                    Err(shared) => engine.duplicate(&shared),
                }
            }
            TensorInner::Traced(_) | TensorInner::Abstract { .. } => Err(Error::msg(
                "cannot extract device buffer from a traced or abstract tensor",
            )),
            TensorInner::Error(e) => Err(e),
        }
    }

    // ------------------------------------------------------------------
    // Constructors (implicit default backend outside jit, fused IR inside jit)
    // ------------------------------------------------------------------

    pub fn from_host(host: &HostTensor) -> Self {
        if is_tracing() {
            let vals = host.to_vec_f64();
            let shape = host.shape().to_vec();
            let dtype = host.dtype();
            return with_active_trace(|tr| {
                let val = tr
                    .graph
                    .emit(OpKind::DenseConst(vals), vec![], shape, dtype);
                tr.wrap(BVal { val, bdims: 0 })
            })
            .unwrap();
        }
        let engine = match crate::runtime::default_engine() {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        match engine.upload(host) {
            Ok(buf) => Self::from_device_buffer(engine, buf, host.shape().to_vec(), host.dtype()),
            Err(e) => Self::from_error(e),
        }
    }

    /// Upload raw native-endian bytes directly onto the default backend with zero intermediate
    /// heap copy (used by memory-mapped `.safetensors` and `.npy` loaders).
    pub fn from_raw_bytes(bytes: &[u8], shape: &[usize], dtype: Dtype) -> Result<Self> {
        let engine = crate::runtime::default_engine()?;
        let buffer = engine.upload_raw(bytes, shape, dtype)?;
        Ok(Self::from_device_buffer(
            engine,
            buffer,
            shape.to_vec(),
            dtype,
        ))
    }

    pub fn from_f32(data: &[f32], shape: &[usize]) -> Self {
        match HostTensor::from_f32(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_f64(data: &[f64], shape: &[usize]) -> Self {
        match HostTensor::from_f64(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_i8(data: &[i8], shape: &[usize]) -> Self {
        match HostTensor::from_i8(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_i16(data: &[i16], shape: &[usize]) -> Self {
        match HostTensor::from_i16(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_i32(data: &[i32], shape: &[usize]) -> Self {
        match HostTensor::from_i32(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_i64(data: &[i64], shape: &[usize]) -> Self {
        match HostTensor::from_i64(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_u8(data: &[u8], shape: &[usize]) -> Self {
        match HostTensor::from_u8(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_u32(data: &[u32], shape: &[usize]) -> Self {
        match HostTensor::from_u32(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn from_bool(data: &[bool], shape: &[usize]) -> Self {
        match HostTensor::from_bool(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn scalar(value: f64) -> Self {
        Self::from_host(&HostTensor::scalar_f32(value as f32))
    }

    pub fn scalar_f32(value: f32) -> Self {
        Self::from_host(&HostTensor::scalar_f32(value))
    }

    pub fn scalar_f64(value: f64) -> Self {
        Self::from_host(&HostTensor::scalar_f64(value))
    }

    pub fn scalar_i32(value: i32) -> Self {
        Self::from_host(&HostTensor::scalar_i32(value))
    }

    pub fn scalar_i64(value: i64) -> Self {
        Self::from_host(&HostTensor::scalar_i64(value))
    }

    /// Create a constant scalar tensor.
    pub fn constant(value: f64, dtype: Dtype) -> Self {
        trace_or_eager(None, |tr| {
            let val = tr.graph.constant(value, dtype);
            Ok(BVal { val, bdims: 0 })
        })
    }

    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, 0.0, Dtype::F32)
    }

    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, 1.0, Dtype::F32)
    }

    /// Uniform `f32` random tensor in `[0, 1)`. Works eagerly and inside `jit`/`for_loop`/`vmap`.
    pub fn rand(shape: &[usize]) -> Self {
        crate::rng::rand(shape)
    }

    /// Uniform `f32` random tensor in `[lo, hi)`. Works eagerly and inside `jit`/`for_loop`/`vmap`.
    pub fn rand_uniform(shape: &[usize], lo: f32, hi: f32) -> Self {
        crate::rng::rand_uniform(shape, lo, hi)
    }

    /// Standard normal `N(0, 1)` `f32` random tensor. Works eagerly and inside `jit`/`for_loop`/`vmap`.
    pub fn randn(shape: &[usize]) -> Self {
        crate::rng::randn(shape)
    }

    /// Uniform random `i32` integers in `[low, high)`. Works eagerly and inside `jit`/`for_loop`/`vmap`.
    pub fn randint(low: i64, high: i64, shape: &[usize]) -> Self {
        crate::rng::randint(low, high, shape)
    }

    /// Random permutation of `0..n` as `i32` indices. Works eagerly and inside `jit`/`for_loop`/`vmap`.
    pub fn randperm(n: usize) -> Self {
        crate::rng::randperm(n)
    }

    /// Bernoulli `f32` samples (`0.0` or `1.0`) with success probability `p`.
    pub fn bernoulli(p: f64, shape: &[usize]) -> Self {
        crate::rng::bernoulli(p, shape)
    }

    pub fn full(shape: &[usize], value: f64, dtype: Dtype) -> Self {
        let shape = shape.to_vec();
        trace_or_eager(None, |tr| {
            let c = tr.graph.constant(value, dtype);
            let val = if shape.is_empty() {
                c
            } else {
                tr.graph.broadcast(&c, &shape)
            };
            Ok(BVal { val, bdims: 0 })
        })
    }

    pub fn arange(start: f64, stop: f64, step: f64) -> Self {
        trace_or_eager(None, |tr| {
            if step == 0.0 {
                return Err(Error::msg("arange step must be nonzero"));
            }
            let count = ((stop - start) / step).ceil();
            if count <= 0.0 {
                return Err(Error::msg(format!(
                    "arange({}, {}, {}) is empty",
                    start, stop, step
                )));
            }
            let indices = tr
                .graph
                .emit(OpKind::Iota, vec![], vec![count as usize], Dtype::F32);
            let step_c = tr.graph.constant(step, Dtype::F32);
            let scaled = tr.graph.ewise("multiply", indices, step_c)?;
            let start_c = tr.graph.constant(start, Dtype::F32);
            let val = tr.graph.ewise("add", scaled, start_c)?;
            Ok(BVal { val, bdims: 0 })
        })
    }

    pub fn linspace(start: f64, stop: f64, count: usize) -> Self {
        trace_or_eager(None, |tr| {
            if count == 0 {
                return Err(Error::msg("linspace count must be at least 1"));
            }
            let step = if count == 1 {
                0.0
            } else {
                (stop - start) / (count - 1) as f64
            };
            let indices = tr.graph.emit(OpKind::Iota, vec![], vec![count], Dtype::F32);
            let step_c = tr.graph.constant(step, Dtype::F32);
            let scaled = tr.graph.ewise("multiply", indices, step_c)?;
            let start_c = tr.graph.constant(start, Dtype::F32);
            let val = tr.graph.ewise("add", scaled, start_c)?;
            Ok(BVal { val, bdims: 0 })
        })
    }

    pub fn zeros_like(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let val = tr.graph.zeros_like(&b.val);
            Ok(BVal {
                val,
                bdims: b.bdims,
            })
        })
    }

    pub fn ones_like(&self) -> Self {
        self.full_like(1.0)
    }

    /// Create a tensor filled with `value`, matching `self`'s shape and dtype.
    pub fn full_like(&self, value: f64) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let c = tr.graph.constant(value, b.val.dtype);
            let val = if b.val.shape.is_empty() {
                c
            } else {
                tr.graph.broadcast(&c, &b.val.shape)
            };
            Ok(BVal {
                val,
                bdims: b.bdims,
            })
        })
    }

    /// 2D coordinate grids `(xx, yy)` from 1D vectors `x` (length `W`) and `y` (length `H`),
    /// matching NumPy/JAX `meshgrid(x, y, indexing="xy")` with output shapes `[H, W]`.
    pub fn meshgrid(x: &Tensor, y: &Tensor) -> (Self, Self) {
        let xs = x.shape();
        let ys = y.shape();
        if xs.len() != 1 || ys.len() != 1 {
            let err = Error::msg(format!(
                "meshgrid expects 1D tensors, got {:?} and {:?}",
                xs, ys
            ));
            return (Self::from_error(err.clone()), Self::from_error(err));
        }
        let w = xs[0];
        let h = ys[0];
        let xx = x.reshape(&[1, w]).broadcast_to(&[h, w]);
        let yy = y.reshape(&[h, 1]).broadcast_to(&[h, w]);
        (xx, yy)
    }

    // ------------------------------------------------------------------
    // Metadata & Host Materialization
    // ------------------------------------------------------------------

    /// Logical shape of the tensor (inside `vmap`, this is the unmapped per-element shape).
    pub fn shape(&self) -> Vec<usize> {
        match &self.inner {
            TensorInner::Concrete(c) => c.shape.clone(),
            TensorInner::Lazy(h) => h.shape.clone(),
            TensorInner::Traced(t) => per_shape(&t.bval),
            TensorInner::Abstract { shape, .. } => shape.clone(),
            TensorInner::Error(_) => vec![],
        }
    }

    pub fn raw_shape(&self) -> &[usize] {
        match &self.inner {
            TensorInner::Concrete(c) => &c.shape,
            TensorInner::Lazy(h) => &h.shape,
            TensorInner::Traced(t) => &t.bval.val.shape,
            TensorInner::Abstract { shape, .. } => shape,
            TensorInner::Error(_) => &[],
        }
    }

    pub fn bdims(&self) -> usize {
        match &self.inner {
            TensorInner::Traced(t) => t.bval.bdims,
            _ => 0,
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    pub fn len(&self) -> usize {
        self.shape().first().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.shape().contains(&0)
    }

    pub fn dtype(&self) -> Dtype {
        match &self.inner {
            TensorInner::Concrete(c) => c.dtype,
            TensorInner::Lazy(h) => h.dtype,
            TensorInner::Traced(t) => t.bval.val.dtype,
            TensorInner::Abstract { dtype, .. } => *dtype,
            TensorInner::Error(_) => Dtype::F32,
        }
    }

    pub fn engine(&self) -> Option<Engine> {
        match &self.inner {
            TensorInner::Concrete(c) => Some(c.engine.clone()),
            TensorInner::Lazy(h) => Some(h.engine.clone()),
            _ => None,
        }
    }

    pub fn check(&self) -> Result<()> {
        match &self.inner {
            TensorInner::Error(e) => Err(e.clone()),
            TensorInner::Lazy(h) => match &*h.slot.borrow() {
                LazySlot::Failed(e) => Err(e.clone()),
                _ => Ok(()),
            },
            _ => Ok(()),
        }
    }

    pub fn to_host(&self) -> Result<HostTensor> {
        let c = self.materialize()?;
        c.engine.download(&c.buffer)
    }

    /// Download raw native-endian bytes preserving the exact device dtype (`BF16`, `F16`, `FP8`,
    /// `I16`, `I8`, etc.) without upcasting to `f32`.
    pub fn to_raw_bytes(&self) -> Result<Vec<u8>> {
        let c = self.materialize()?;
        Ok(c.engine.download_raw(&c.buffer)?.2)
    }

    /// Export this concrete tensor as a DLPack [`crate::io::dlpack::DlPackCapsule`]
    /// (zero-copy when supported by the active PJRT backend).
    pub fn to_dlpack(&self) -> Result<crate::io::dlpack::DlPackCapsule> {
        crate::io::dlpack::to_dlpack(self)
    }

    /// Import a [`crate::io::dlpack::DlPackCapsule`] into a Jacobi `Tensor`.
    pub fn from_dlpack(capsule: crate::io::dlpack::DlPackCapsule) -> Result<Self> {
        crate::io::dlpack::from_dlpack(capsule)
    }

    /// Import a raw `DLManagedTensor*` from an external runtime (PyTorch, NumPy, JAX, C/C++).
    ///
    /// # Safety
    /// `ptr` must be a valid, owned `DLManagedTensor*` following the DLPack specification.
    pub unsafe fn from_dlpack_ptr(ptr: *mut crate::io::dlpack::DLManagedTensor) -> Result<Self> {
        unsafe { crate::io::dlpack::from_dlpack_ptr(ptr) }
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        Ok(self.to_host()?.to_vec_f32())
    }

    pub fn to_vec_f64(&self) -> Result<Vec<f64>> {
        Ok(self.to_host()?.to_vec_f64())
    }

    /// Download tensor elements as `Vec<i32>`.
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        Ok(self
            .to_host()?
            .to_vec_f64()
            .into_iter()
            .map(|v| v as i32)
            .collect())
    }

    /// Download tensor elements as `Vec<i64>`.
    pub fn to_vec_i64(&self) -> Result<Vec<i64>> {
        Ok(self
            .to_host()?
            .to_vec_f64()
            .into_iter()
            .map(|v| v as i64)
            .collect())
    }

    /// Extract a scalar `i32` value from a 1-element tensor.
    pub fn item_i32(&self) -> Result<i32> {
        Ok(self.item_f64()? as i32)
    }

    /// Extract a scalar `i64` value from a 1-element tensor.
    pub fn item_i64(&self) -> Result<i64> {
        Ok(self.item_f64()? as i64)
    }

    /// Extract a scalar `bool` value from a 1-element tensor.
    pub fn item_bool(&self) -> Result<bool> {
        Ok(self.item_f64()? != 0.0)
    }

    /// Inspect this tensor's runtime values eagerly or inside `jit`/`grad`/`pmap`, returning
    /// `self.clone()` for fluent chaining.
    pub fn debug_print(&self, label: &str) -> Self {
        crate::ir::trace::debug_print(label, self);
        self.clone()
    }

    /// Stop gradients from flowing through this tensor (PyTorch-style `detach()`).
    pub fn detach(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let val = tr.graph.emit(
                OpKind::StopGrad,
                vec![b.val.id],
                b.val.shape.clone(),
                b.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: b.bdims,
            })
        })
    }

    /// Inverted dropout: zeros elements with probability `p` and rescales kept elements by `1 / (1 - p)`.
    pub fn dropout(&self, p: f64) -> Self {
        crate::rng::dropout(self, p)
    }

    /// Sample a categorical index from a 1D logits vector via Gumbel-max.
    pub fn sample(&self) -> Self {
        crate::rng::sample(self)
    }

    /// Sample a categorical index from a 1D logits vector with temperature scaling.
    pub fn sample_temperature(&self, temperature: f64) -> Self {
        if temperature <= 0.0 {
            return self.argmax();
        }
        (self / temperature).sample()
    }

    /// Top-k categorical sampling from a 1D logits vector with temperature scaling.
    pub fn sample_top_k(&self, k: usize, temperature: f64) -> Self {
        crate::rng::sample_top_k(self, k, temperature)
    }

    /// Top-p (nucleus) categorical sampling from a 1D logits vector with temperature scaling.
    pub fn sample_top_p(&self, p: f64, temperature: f64) -> Self {
        crate::rng::sample_top_p(self, p, temperature)
    }

    /// Gather `count` random contiguous windows of length `size` along axis 0.
    pub fn random_windows(&self, count: usize, size: usize) -> Self {
        let n = self.len();
        if size == 0 || size > n {
            return Self::from_error(Error::msg(format!(
                "random_windows size {} out of range for length {}",
                size, n
            )));
        }
        let starts = Self::randint(0, (n - size + 1) as i64, &[count]);
        self.dynamic_slice(&starts, size)
    }

    pub fn numel(&self) -> usize {
        self.shape().iter().product::<usize>().max(1)
    }

    /// Extract a scalar `f32` value (PyTorch-style `.item()`).
    pub fn item(&self) -> Result<f32> {
        self.item_f32()
    }

    pub fn item_f32(&self) -> Result<f32> {
        self.to_host()?.item_f32()
    }

    pub fn item_f64(&self) -> Result<f64> {
        self.to_host()?.item_f64()
    }

    // ------------------------------------------------------------------
    // Casts
    // ------------------------------------------------------------------

    pub fn cast(&self, dtype: Dtype) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let val = tr.graph.convert(&a.val, dtype);
            Ok(BVal {
                val,
                bdims: a.bdims,
            })
        })
    }

    pub fn to_dtype(&self, dtype: Dtype) -> Self {
        self.cast(dtype)
    }
    pub fn to_f32(&self) -> Self {
        self.cast(Dtype::F32)
    }
    pub fn to_f64(&self) -> Self {
        self.cast(Dtype::F64)
    }
    pub fn to_bf16(&self) -> Self {
        self.cast(Dtype::BF16)
    }
    pub fn to_f16(&self) -> Self {
        self.cast(Dtype::F16)
    }
    pub fn to_fp8_e4m3(&self) -> Self {
        self.cast(Dtype::F8E4M3FN)
    }
    pub fn to_fp8_e5m2(&self) -> Self {
        self.cast(Dtype::F8E5M2)
    }
    pub fn to_fp4(&self) -> Self {
        self.cast(Dtype::F4E2M1FN)
    }
    pub fn to_i8(&self) -> Self {
        self.cast(Dtype::I8)
    }
    pub fn to_i16(&self) -> Self {
        self.cast(Dtype::I16)
    }
    pub fn to_i32(&self) -> Self {
        self.cast(Dtype::I32)
    }
    pub fn to_i64(&self) -> Self {
        self.cast(Dtype::I64)
    }
    pub fn to_u8(&self) -> Self {
        self.cast(Dtype::U8)
    }
    pub fn to_u32(&self) -> Self {
        self.cast(Dtype::U32)
    }
}

// ------------------------------------------------------------------
// Operator Overloading
// ------------------------------------------------------------------

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: &Tensor) -> Tensor {
                self.$op(rhs)
            }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: Tensor) -> Tensor {
                self.$op(&rhs)
            }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: &Tensor) -> Tensor {
                (&self).$op(rhs)
            }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: Tensor) -> Tensor {
                (&self).$op(&rhs)
            }
        }
    };
}

impl_binop!(Add, add, add);
impl_binop!(Sub, sub, sub);
impl_binop!(Mul, mul, mul);
impl_binop!(Div, div, div);

macro_rules! impl_scalar_binop {
    ($trait:ident, $method:ident, $op_name:expr, $scalar:ty) => {
        impl $trait<$scalar> for &Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: $scalar) -> Tensor {
                self.binop_scalar($op_name, rhs as f64, false)
            }
        }
        impl $trait<$scalar> for Tensor {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: $scalar) -> Tensor {
                self.binop_scalar($op_name, rhs as f64, false)
            }
        }
        impl $trait<&Tensor> for $scalar {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: &Tensor) -> Tensor {
                rhs.binop_scalar($op_name, self as f64, true)
            }
        }
        impl $trait<Tensor> for $scalar {
            type Output = Tensor;
            #[track_caller]
            fn $method(self, rhs: Tensor) -> Tensor {
                rhs.binop_scalar($op_name, self as f64, true)
            }
        }
    };
}

impl_scalar_binop!(Add, add, "add", f64);
impl_scalar_binop!(Sub, sub, "subtract", f64);
impl_scalar_binop!(Mul, mul, "multiply", f64);
impl_scalar_binop!(Div, div, "divide", f64);

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}

impl Tensor {
    /// Render a compact HTML summary of this tensor in Jupyter and VS Code notebooks via `evcxr_jupyter`.
    pub fn evcxr_display(&self) {
        match self.to_host() {
            Ok(host) => {
                let body = format!("{}", host)
                    .replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('>', "&gt;");
                println!(
                    "EVCXR_BEGIN_CONTENT text/html\n<div style=\"font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.45\"><div style=\"font-weight:600;margin-bottom:4px\">Tensor shape={:?} dtype={}</div><pre style=\"margin:0;padding:8px 10px;border-radius:6px;border:1px solid rgba(128,128,128,0.25);overflow-x:auto\">{}</pre></div>\nEVCXR_END_CONTENT",
                    host.shape(),
                    host.dtype(),
                    body
                );
            }
            Err(e) => {
                println!(
                    "EVCXR_BEGIN_CONTENT text/plain\nTensor error: {}\nEVCXR_END_CONTENT",
                    e
                );
            }
        }
    }
}

/// Helper to create a dense constant inside an active trace or upload on default backend.
pub(crate) fn traced_or_concrete_from_f32(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
    Tensor::from_f32(&data, &shape)
}
