//! Core N-dimensional [`Tensor`] type, constructors, host/device transfers, and [`einsum`].
//!
//! Additional operations (elementwise math, reductions, shape/indexing transforms, linear algebra,
//! and vision helpers) are implemented as inherent methods on [`Tensor`].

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

/// An N-dimensional array backed by XLA/PJRT execution.
///
/// A `Tensor` may represent a materialized device buffer, a pending lazy computation,
/// a traced value inside [`jit`](crate::jit)/[`grad`](crate::grad)/[`vmap`](crate::vmap),
/// or an abstract shape/dtype specification created via [`Tensor::spec`].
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
    /// Creates an abstract shape/dtype placeholder for AOT compilation or [`crate::eval_shape`].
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

    /// Forces execution of any pending lazy computation backing this tensor.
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

    /// Returns the addressable device index holding this tensor's buffer.
    pub fn device_index(&self) -> Result<usize> {
        let c = self.materialize()?;
        c.buffer.device_index()
    }

    /// Copies this tensor to device `device_idx` on the same [`Engine`].
    ///
    /// Returns a zero-copy handle when the tensor is already resident on `device_idx`.
    pub fn to_device(&self, device_idx: usize) -> Result<Tensor> {
        let c = self.materialize()?;
        if c.buffer.device_index().ok() == Some(device_idx) {
            return Ok(Self {
                inner: TensorInner::Concrete(c),
            });
        }
        let buf = c.engine.copy_to_device(&c.buffer, device_idx)?;
        Ok(Self::from_device_buffer(
            c.engine.clone(),
            buf,
            c.shape,
            c.dtype,
        ))
    }

    pub(crate) fn take_or_duplicate_buffer(self, engine: &Engine) -> Result<Buffer> {
        Ok(self.take_or_duplicate_buffer_checked(engine, false)?.0)
    }

    pub(crate) fn take_or_duplicate_buffer_checked(
        self,
        engine: &Engine,
        strict: bool,
    ) -> Result<(Buffer, bool)> {
        match self.inner {
            TensorInner::Concrete(c) => {
                if &c.engine != engine {
                    return Err(Error::msg("tensor belongs to a different Engine instance"));
                }
                match Rc::try_unwrap(c.buffer) {
                    Ok(buf) => Ok((buf, false)),
                    Err(shared) => {
                        if strict {
                            return Err(Error::msg(
                                "cannot donate buffer: another Tensor clone still references it",
                            ));
                        }
                        Ok((engine.duplicate(&shared)?, true))
                    }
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

                let buffer_rc = c.buffer;
                drop(h);
                match Rc::try_unwrap(buffer_rc) {
                    Ok(buf) => Ok((buf, false)),
                    Err(shared) => {
                        if strict {
                            return Err(Error::msg(
                                "cannot donate buffer: another Tensor clone still references it",
                            ));
                        }
                        Ok((engine.duplicate(&shared)?, true))
                    }
                }
            }
            TensorInner::Traced(_) | TensorInner::Abstract { .. } => Err(Error::msg(
                "cannot extract device buffer from a traced or abstract tensor",
            )),
            TensorInner::Error(e) => Err(e),
        }
    }

    /// Uploads a [`HostTensor`] to the default engine, on device 0 or the device of
    /// [`crate::runtime::on_device`] (or embeds it as a constant while tracing).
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
        match engine.upload_on_device(host, crate::runtime::upload_device()) {
            Ok(buf) => Self::from_device_buffer(engine, buf, host.shape().to_vec(), host.dtype()),
            Err(e) => Self::from_error(e),
        }
    }

    /// Uploads a [`HostTensor`] directly to `device_idx` on the default engine without bouncing through device 0.
    pub fn from_host_on(host: &HostTensor, device_idx: usize) -> Result<Self> {
        let engine = crate::runtime::default_engine()?;
        let buf = engine.upload_on_device(host, device_idx)?;
        Ok(Self::from_device_buffer(
            engine,
            buf,
            host.shape().to_vec(),
            host.dtype(),
        ))
    }

    /// Moves `host` onto device `device_idx` of the default engine without copying it on the
    /// host or waiting for the transfer (see [`crate::runtime::Engine::upload_owned_on_device`]):
    /// for inputs uploaded while the device is busy, such as a training step's next batches.
    pub fn from_host_owned_on(host: HostTensor, device_idx: usize) -> Result<Self> {
        let engine = crate::runtime::default_engine()?;
        let (shape, dtype) = (host.shape().to_vec(), host.dtype());
        let buf = engine.upload_owned_on_device(host, device_idx)?;
        Ok(Self::from_device_buffer(engine, buf, shape, dtype))
    }

    /// Uploads raw little-endian `bytes` with explicit `shape` and `dtype` to the default engine
    /// (device 0, or the device of [`crate::runtime::on_device`]).
    pub fn from_raw_bytes(bytes: &[u8], shape: &[usize], dtype: Dtype) -> Result<Self> {
        Self::from_raw_bytes_on(bytes, shape, dtype, crate::runtime::upload_device())
    }

    /// Uploads raw little-endian `bytes` with explicit `shape` and `dtype` directly to `device_idx`.
    pub fn from_raw_bytes_on(
        bytes: &[u8],
        shape: &[usize],
        dtype: Dtype,
        device_idx: usize,
    ) -> Result<Self> {
        let engine = crate::runtime::default_engine()?;
        let buffer = engine.upload_raw_on_device(bytes, shape, dtype, device_idx)?;
        Ok(Self::from_device_buffer(
            engine,
            buffer,
            shape.to_vec(),
            dtype,
        ))
    }

    fn check_slice_len(len: usize, shape: &[usize]) -> Result<()> {
        let expected: usize = shape.iter().product();
        if len != expected {
            return Err(Error::msg(format!(
                "data length {} does not match shape {:?} ({} elements)",
                len, shape, expected
            )));
        }
        Ok(())
    }

    fn from_typed_slice_on<T: Copy>(
        data: &[T],
        shape: &[usize],
        dtype: Dtype,
        device_idx: usize,
    ) -> Result<Self> {
        Self::check_slice_len(data.len(), shape)?;
        let bytes = crate::runtime::slice_as_bytes(data);
        Self::from_raw_bytes_on(bytes, shape, dtype, device_idx)
    }

    fn from_typed_slice<T: Copy>(
        data: &[T],
        shape: &[usize],
        dtype: Dtype,
        to_f64: impl Fn(T) -> f64,
    ) -> Self {
        if let Err(e) = Self::check_slice_len(data.len(), shape) {
            return Self::from_error(e);
        }
        if is_tracing() {
            let vals: Vec<f64> = data.iter().map(|&v| to_f64(v)).collect();
            let shape_vec = shape.to_vec();
            return with_active_trace(|tr| {
                let val = tr
                    .graph
                    .emit(OpKind::DenseConst(vals), vec![], shape_vec, dtype);
                tr.wrap(BVal { val, bdims: 0 })
            })
            .unwrap();
        }
        match Self::from_typed_slice_on(data, shape, dtype, crate::runtime::upload_device()) {
            Ok(t) => t,
            Err(e) => Self::from_error(e),
        }
    }

    /// Creates an `f32` tensor from row-major `data` and `shape`.
    pub fn from_f32(data: &[f32], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::F32, |v| v as f64)
    }

    /// Creates an `f32` tensor directly on `device_idx` without copying the host slice.
    pub fn from_f32_on(data: &[f32], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::F32, device_idx)
    }

    /// Creates an `f64` tensor from row-major `data` and `shape`.
    pub fn from_f64(data: &[f64], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::F64, |v| v)
    }

    /// Creates an `f64` tensor directly on `device_idx` without copying the host slice.
    pub fn from_f64_on(data: &[f64], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::F64, device_idx)
    }

    /// Creates an `F16` tensor from raw IEEE-754 half-precision bit patterns (`u16`), on device 0
    /// or the device of [`crate::runtime::on_device`].
    pub fn from_f16(bits: &[u16], shape: &[usize]) -> Result<Self> {
        Self::from_f16_on(bits, shape, crate::runtime::upload_device())
    }

    /// Creates an `F16` tensor directly on `device_idx` from raw `u16` bit patterns.
    pub fn from_f16_on(bits: &[u16], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::check_slice_len(bits.len(), shape)?;
        #[cfg(target_endian = "little")]
        {
            Self::from_raw_bytes_on(
                crate::runtime::slice_as_bytes(bits),
                shape,
                Dtype::F16,
                device_idx,
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut raw = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                raw.extend_from_slice(&b.to_le_bytes());
            }
            Self::from_raw_bytes_on(&raw, shape, Dtype::F16, device_idx)
        }
    }

    /// Creates a `BF16` tensor from raw bfloat16 bit patterns (`u16`), on device 0 or the device
    /// of [`crate::runtime::on_device`].
    pub fn from_bf16(bits: &[u16], shape: &[usize]) -> Result<Self> {
        Self::from_bf16_on(bits, shape, crate::runtime::upload_device())
    }

    /// Creates a `BF16` tensor directly on `device_idx` from raw `u16` bit patterns.
    pub fn from_bf16_on(bits: &[u16], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::check_slice_len(bits.len(), shape)?;
        #[cfg(target_endian = "little")]
        {
            Self::from_raw_bytes_on(
                crate::runtime::slice_as_bytes(bits),
                shape,
                Dtype::BF16,
                device_idx,
            )
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut raw = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                raw.extend_from_slice(&b.to_le_bytes());
            }
            Self::from_raw_bytes_on(&raw, shape, Dtype::BF16, device_idx)
        }
    }

    /// Creates an `i8` tensor from row-major `data` and `shape`.
    pub fn from_i8(data: &[i8], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::I8, |v| v as f64)
    }

    /// Creates an `i8` tensor directly on `device_idx` without copying the host slice.
    pub fn from_i8_on(data: &[i8], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::I8, device_idx)
    }

    /// Creates an `i16` tensor from row-major `data` and `shape`.
    pub fn from_i16(data: &[i16], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::I16, |v| v as f64)
    }

    /// Creates an `i16` tensor directly on `device_idx` without copying the host slice.
    pub fn from_i16_on(data: &[i16], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::I16, device_idx)
    }

    /// Creates an `i32` tensor from row-major `data` and `shape`.
    pub fn from_i32(data: &[i32], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::I32, |v| v as f64)
    }

    /// Creates an `i32` tensor directly on `device_idx` without copying the host slice.
    pub fn from_i32_on(data: &[i32], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::I32, device_idx)
    }

    /// Creates an `i64` tensor from row-major `data` and `shape`.
    pub fn from_i64(data: &[i64], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::I64, |v| v as f64)
    }

    /// Creates an `i64` tensor directly on `device_idx` without copying the host slice.
    pub fn from_i64_on(data: &[i64], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::I64, device_idx)
    }

    /// Creates a `u8` tensor from row-major `data` and `shape`.
    pub fn from_u8(data: &[u8], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::U8, |v| v as f64)
    }

    /// Creates a `u8` tensor directly on `device_idx` without copying the host slice.
    pub fn from_u8_on(data: &[u8], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::U8, device_idx)
    }

    /// Creates a `u32` tensor from row-major `data` and `shape`.
    pub fn from_u32(data: &[u32], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::U32, |v| v as f64)
    }

    /// Creates a `u32` tensor directly on `device_idx` without copying the host slice.
    pub fn from_u32_on(data: &[u32], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::U32, device_idx)
    }

    /// Creates a boolean (`I1`) tensor from row-major `data` and `shape`.
    pub fn from_bool(data: &[bool], shape: &[usize]) -> Self {
        Self::from_typed_slice(data, shape, Dtype::I1, |v| if v { 1.0 } else { 0.0 })
    }

    /// Creates a boolean (`I1`) tensor directly on `device_idx` without copying the host slice.
    pub fn from_bool_on(data: &[bool], shape: &[usize], device_idx: usize) -> Result<Self> {
        Self::from_typed_slice_on(data, shape, Dtype::I1, device_idx)
    }

    /// Creates a 0D `f32` scalar tensor from `value`.
    pub fn scalar(value: f64) -> Self {
        Self::from_f32(&[value as f32], &[])
    }

    /// Creates a 0D `f32` scalar tensor.
    pub fn scalar_f32(value: f32) -> Self {
        Self::from_f32(&[value], &[])
    }

    /// Creates a 0D `f64` scalar tensor.
    pub fn scalar_f64(value: f64) -> Self {
        Self::from_f64(&[value], &[])
    }

    /// Creates a 0D `i32` scalar tensor.
    pub fn scalar_i32(value: i32) -> Self {
        Self::from_i32(&[value], &[])
    }

    /// Creates a 0D `i64` scalar tensor.
    pub fn scalar_i64(value: i64) -> Self {
        Self::from_i64(&[value], &[])
    }

    /// Emits a 0D constant tensor of `dtype` without a host upload.
    pub fn constant(value: f64, dtype: Dtype) -> Self {
        trace_or_eager(None, |tr| {
            let val = tr.graph.constant(value, dtype);
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Creates an `f32` tensor of `shape` filled with `0.0`.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, 0.0, Dtype::F32)
    }

    /// Creates an `f32` tensor of `shape` filled with `1.0`.
    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, 1.0, Dtype::F32)
    }

    /// Creates an `f32` tensor of `shape` sampled uniformly from `[0, 1)`.
    pub fn rand(shape: &[usize]) -> Self {
        crate::rng::rand(shape)
    }

    /// Creates an `f32` tensor of `shape` sampled uniformly from `[lo, hi)`.
    pub fn rand_uniform(shape: &[usize], lo: f32, hi: f32) -> Self {
        crate::rng::rand_uniform(shape, lo, hi)
    }

    /// Creates an `f32` tensor of `shape` sampled from standard normal `N(0, 1)`.
    pub fn randn(shape: &[usize]) -> Self {
        crate::rng::randn(shape)
    }

    /// Creates an `i32` tensor of `shape` sampled uniformly from `[low, high)`.
    pub fn randint(low: i64, high: i64, shape: &[usize]) -> Self {
        crate::rng::randint(low, high, shape)
    }

    /// Creates a random permutation of `0..n` as a 1D `i32` tensor.
    pub fn randperm(n: usize) -> Self {
        crate::rng::randperm(n)
    }

    /// Creates a `{0.0, 1.0}` `f32` tensor of `shape` drawn from `Bernoulli(p)`.
    pub fn bernoulli(p: f64, shape: &[usize]) -> Self {
        crate::rng::bernoulli(p, shape)
    }

    /// Creates a tensor of `shape` and `dtype` filled with `value`.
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

    /// Creates a 1D `f32` sequence starting at `start`, stepping by `step`, up to (excluding) `stop`.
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

    /// Creates a 1D `f32` tensor of `count` evenly spaced points from `start` to `stop` inclusive.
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

    /// Returns a zero-filled tensor matching `self`'s shape and dtype.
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

    /// Returns a ones-filled tensor matching `self`'s shape and dtype.
    pub fn ones_like(&self) -> Self {
        self.full_like(1.0)
    }

    /// Returns a tensor filled with `value` matching `self`'s shape and dtype.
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

    /// Builds 2D coordinate grids `(xx, yy)` of shape `[y.len(), x.len()]` from 1D axes `x` and `y`.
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

    /// Returns the logical shape (excluding any active `vmap` batch prefix).
    pub fn shape(&self) -> Vec<usize> {
        match &self.inner {
            TensorInner::Concrete(c) => c.shape.clone(),
            TensorInner::Lazy(h) => h.shape.clone(),
            TensorInner::Traced(t) => per_shape(&t.bval),
            TensorInner::Abstract { shape, .. } => shape.clone(),
            TensorInner::Error(_) => vec![],
        }
    }

    /// Returns the underlying buffer or IR shape, including any `vmap` batch dimensions.
    pub fn raw_shape(&self) -> &[usize] {
        match &self.inner {
            TensorInner::Concrete(c) => &c.shape,
            TensorInner::Lazy(h) => &h.shape,
            TensorInner::Traced(t) => &t.bval.val.shape,
            TensorInner::Abstract { shape, .. } => shape,
            TensorInner::Error(_) => &[],
        }
    }

    /// Returns the number of active `vmap` batch dimensions on a traced tensor (`0` otherwise).
    pub fn bdims(&self) -> usize {
        match &self.inner {
            TensorInner::Traced(t) => t.bval.bdims,
            _ => 0,
        }
    }

    /// Returns the rank (number of dimensions) of this tensor.
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    /// Returns the size of axis 0, or `0` for scalars.
    pub fn len(&self) -> usize {
        self.shape().first().copied().unwrap_or(0)
    }

    /// Returns `true` if any dimension has length `0`.
    pub fn is_empty(&self) -> bool {
        self.shape().contains(&0)
    }

    /// Returns the element [`Dtype`] of this tensor.
    pub fn dtype(&self) -> Dtype {
        match &self.inner {
            TensorInner::Concrete(c) => c.dtype,
            TensorInner::Lazy(h) => h.dtype,
            TensorInner::Traced(t) => t.bval.val.dtype,
            TensorInner::Abstract { dtype, .. } => *dtype,
            TensorInner::Error(_) => Dtype::F32,
        }
    }

    /// Returns the [`Engine`] owning this tensor if materialized or lazy, or `None` if traced/abstract.
    pub fn engine(&self) -> Option<Engine> {
        match &self.inner {
            TensorInner::Concrete(c) => Some(c.engine.clone()),
            TensorInner::Lazy(h) => Some(h.engine.clone()),
            _ => None,
        }
    }

    /// Returns `Err` if this tensor carries a deferred tracing or execution error.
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

    /// Materializes and downloads this tensor to a [`HostTensor`].
    pub fn to_host(&self) -> Result<HostTensor> {
        let c = self.materialize()?;
        c.engine.download(&c.buffer)
    }

    /// Materializes and downloads the raw little-endian bytes of this tensor.
    pub fn to_raw_bytes(&self) -> Result<Vec<u8>> {
        let c = self.materialize()?;
        Ok(c.engine.download_raw(&c.buffer)?.2)
    }

    /// Exports this tensor as an owned DLPack capsule for zero-copy/interoperable exchange.
    pub fn to_dlpack(&self) -> Result<crate::io::dlpack::DlPackCapsule> {
        crate::io::dlpack::to_dlpack(self)
    }

    /// Imports a tensor from an owned [`crate::io::dlpack::DlPackCapsule`].
    pub fn from_dlpack(capsule: crate::io::dlpack::DlPackCapsule) -> Result<Self> {
        crate::io::dlpack::from_dlpack(capsule)
    }

    /// Imports a tensor from a raw `DLManagedTensor` pointer, taking ownership and invoking
    /// its deleter upon completion.
    ///
    /// # Safety
    ///
    /// `ptr` must be a valid, uniquely owned `DLManagedTensor` pointer whose `dl_tensor`
    /// metadata (`shape`, `strides`, `data`, `byte_offset`, `ndim`, `dtype`) accurately describes
    /// readable host memory, and whose `deleter` (if present) is safe to invoke once on `ptr`.
    pub unsafe fn from_dlpack_ptr(ptr: *mut crate::io::dlpack::DLManagedTensor) -> Result<Self> {
        // SAFETY: Caller upholds all DLManagedTensor ownership and validity invariants.
        unsafe { crate::io::dlpack::from_dlpack_ptr(ptr) }
    }

    /// Downloads elements to a flat host `Vec<f32>`.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        Ok(self.to_host()?.into_vec_f32())
    }

    /// Downloads elements to a flat host `Vec<f64>`.
    pub fn to_vec_f64(&self) -> Result<Vec<f64>> {
        Ok(self.to_host()?.into_vec_f64())
    }

    /// Downloads elements to a flat host `Vec<i32>`.
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        Ok(self.to_host()?.into_vec_i32())
    }

    /// Downloads elements to a flat host `Vec<i64>`.
    pub fn to_vec_i64(&self) -> Result<Vec<i64>> {
        Ok(self.to_host()?.into_vec_i64())
    }

    /// Extracts a single scalar element as `i32`.
    pub fn item_i32(&self) -> Result<i32> {
        Ok(self.item_f64()? as i32)
    }

    /// Extracts a single scalar element as `i64`.
    pub fn item_i64(&self) -> Result<i64> {
        Ok(self.item_f64()? as i64)
    }

    /// Extracts a single scalar element as `bool`.
    pub fn item_bool(&self) -> Result<bool> {
        Ok(self.item_f64()? != 0.0)
    }

    /// Logs this tensor's value with `label` (including from inside JIT traces) and returns a clone.
    pub fn debug_print(&self, label: &str) -> Self {
        crate::ir::trace::debug_print(label, self);
        self.clone()
    }

    /// Inserts a stop-gradient barrier so reverse-mode autodiff treats this value as constant.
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

    /// Passes this value through an XLA optimization barrier (`stablehlo.optimization_barrier`):
    /// the compiler computes and stores it once, and does not fuse, recompute or merge common
    /// subexpressions across it. Gradients pass through unchanged.
    ///
    /// Use it on the saved input of a custom backward pass that recomputes forward values, so the
    /// recomputation is not merged back into the forward pass (which would keep the recomputed
    /// values alive instead), or on a value that several large consumers read, so it is stored
    /// once instead of being recomputed inside each of them.
    pub fn optimization_barrier(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let val = tr.graph.emit(
                OpKind::OptBarrier,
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

    /// [`Tensor::optimization_barrier`] that also takes `after`: the returned value (equal to
    /// `self`) is only available once `after` is computed. In a custom backward pass, fencing the
    /// saved inputs with the incoming cotangent keeps XLA from scheduling the recomputation early
    /// (where its results would stay alive until used) as well as from merging it with the
    /// forward pass. No gradient flows to `after`.
    pub fn optimization_barrier_after(&self, after: &Tensor) -> Self {
        let eng = match find_engine(&[self, after]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let a = tr.lift(after)?;
            let val = tr.graph.emit(
                OpKind::OptBarrier,
                vec![b.val.id, a.val.id],
                b.val.shape.clone(),
                b.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: b.bdims,
            })
        })
    }

    /// Applies inverted dropout with drop probability `p`.
    pub fn dropout(&self, p: f64) -> Self {
        crate::rng::dropout(self, p)
    }

    /// Samples categorical indices along the last axis of logits via Gumbel-max.
    pub fn sample(&self) -> Self {
        crate::rng::sample(self)
    }

    /// Samples categorical indices with `temperature` scaling (greedy `argmax` when `<= 0.0`).
    pub fn sample_temperature(&self, temperature: f64) -> Self {
        if temperature <= 0.0 {
            return self.argmax();
        }
        (self / temperature).sample()
    }

    /// Top-k categorical sampling along the last axis with `temperature` scaling.
    pub fn sample_top_k(&self, k: usize, temperature: f64) -> Self {
        crate::rng::sample_top_k(self, k, temperature)
    }

    /// Nucleus (top-p) categorical sampling along the last axis with `temperature` scaling.
    pub fn sample_top_p(&self, p: f64, temperature: f64) -> Self {
        crate::rng::sample_top_p(self, p, temperature)
    }

    /// Extracts `count` random contiguous windows of length `size` along axis 0.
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

    /// Returns the total number of elements (`1` for 0D scalars).
    pub fn numel(&self) -> usize {
        self.shape().iter().product::<usize>().max(1)
    }

    /// Extracts a single scalar element as `f32`.
    pub fn item(&self) -> Result<f32> {
        self.item_f32()
    }

    /// Extracts a single scalar element as `f32`.
    pub fn item_f32(&self) -> Result<f32> {
        self.to_host()?.item_f32()
    }

    /// Extracts a single scalar element as `f64`.
    pub fn item_f64(&self) -> Result<f64> {
        self.to_host()?.item_f64()
    }

    /// Casts elements to `dtype`.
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

    /// Alias for [`Tensor::cast`].
    pub fn to_dtype(&self, dtype: Dtype) -> Self {
        self.cast(dtype)
    }
    /// Casts elements to `F32`.
    pub fn to_f32(&self) -> Self {
        self.cast(Dtype::F32)
    }
    /// Casts elements to `F64`.
    pub fn to_f64(&self) -> Self {
        self.cast(Dtype::F64)
    }
    /// Casts elements to `BF16`.
    pub fn to_bf16(&self) -> Self {
        self.cast(Dtype::BF16)
    }
    /// Casts elements to `F16`.
    pub fn to_f16(&self) -> Self {
        self.cast(Dtype::F16)
    }
    /// Casts elements to FP8 E4M3FN (`F8E4M3FN`).
    pub fn to_fp8_e4m3(&self) -> Self {
        self.cast(Dtype::F8E4M3FN)
    }
    /// Casts elements to FP8 E5M2 (`F8E5M2`).
    pub fn to_fp8_e5m2(&self) -> Self {
        self.cast(Dtype::F8E5M2)
    }
    /// Casts elements to FP4 E2M1FN (`F4E2M1FN`).
    pub fn to_fp4(&self) -> Self {
        self.cast(Dtype::F4E2M1FN)
    }
    /// Casts elements to `I8`.
    pub fn to_i8(&self) -> Self {
        self.cast(Dtype::I8)
    }
    /// Casts elements to `I16`.
    pub fn to_i16(&self) -> Self {
        self.cast(Dtype::I16)
    }
    /// Casts elements to `I32`.
    pub fn to_i32(&self) -> Self {
        self.cast(Dtype::I32)
    }
    /// Casts elements to `I64`.
    pub fn to_i64(&self) -> Self {
        self.cast(Dtype::I64)
    }
    /// Casts elements to `U8`.
    pub fn to_u8(&self) -> Self {
        self.cast(Dtype::U8)
    }
    /// Casts elements to `U32`.
    pub fn to_u32(&self) -> Self {
        self.cast(Dtype::U32)
    }
}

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
    /// Emits rich HTML display output for Evcxr Jupyter notebooks.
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

pub(crate) fn traced_or_concrete_from_f32(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
    Tensor::from_f32(&data, &shape)
}
