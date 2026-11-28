use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::rc::Rc;

use crate::error::{Error, Result};
use crate::graph::{broadcast_shape, per_shape, BVal, Dtype, OpKind, Val};
use crate::pjrt::Buffer;
use crate::runtime::{Engine, HostTensor};
use crate::trace::{find_engine, is_tracing, trace_or_eager, with_active_trace};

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

#[derive(Clone)]
pub(crate) enum TensorInner {
    Concrete(ConcreteTensor),
    Traced(TracedTensor),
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
            TensorInner::Traced(t) => f
                .debug_struct("Tensor::Traced")
                .field("shape", &per_shape(&t.bval))
                .field("bdims", &t.bval.bdims)
                .field("dtype", &t.bval.val.dtype)
                .field("id", &t.bval.val.id)
                .finish(),
            TensorInner::Error(e) => f.debug_tuple("Tensor::Error").field(e).finish(),
        }
    }
}

impl Tensor {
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

    pub(crate) fn take_or_duplicate_buffer(self, engine: &Engine) -> Result<Buffer> {
        match self.inner {
            TensorInner::Concrete(c) => {
                if &c.engine != engine {
                    return Err(Error::msg(
                        "tensor belongs to a different Engine instance",
                    ));
                }
                match Rc::try_unwrap(c.buffer) {
                    Ok(buf) => Ok(buf),
                    Err(shared) => engine.duplicate(&shared),
                }
            }
            TensorInner::Traced(_) => Err(Error::msg("cannot extract device buffer from a traced tensor")),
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
        Ok(Self::from_device_buffer(engine, buffer, shape.to_vec(), dtype))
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

    pub fn from_u32(data: &[u32], shape: &[usize]) -> Self {
        match HostTensor::from_u32(data.to_vec(), shape.to_vec()) {
            Ok(host) => Self::from_host(&host),
            Err(e) => Self::from_error(e),
        }
    }

    pub fn scalar(value: f32) -> Self {
        Self::from_host(&HostTensor::scalar_f32(value))
    }

    pub fn scalar_f64(value: f64) -> Self {
        Self::from_host(&HostTensor::scalar_f64(value))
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
            let indices = tr.graph.emit(OpKind::Iota, vec![], vec![count as usize], Dtype::F32);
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
            Ok(BVal { val, bdims: b.bdims })
        })
    }

    pub fn ones_like(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let one = tr.graph.constant(1.0, b.val.dtype);
            let val = if b.val.shape.is_empty() {
                one
            } else {
                tr.graph.broadcast(&one, &b.val.shape)
            };
            Ok(BVal { val, bdims: b.bdims })
        })
    }

    // ------------------------------------------------------------------
    // Metadata & Host Materialization
    // ------------------------------------------------------------------

    /// Logical shape of the tensor (inside `vmap`, this is the unmapped per-element shape).
    pub fn shape(&self) -> Vec<usize> {
        match &self.inner {
            TensorInner::Concrete(c) => c.shape.clone(),
            TensorInner::Traced(t) => per_shape(&t.bval),
            TensorInner::Error(_) => vec![],
        }
    }

    pub fn raw_shape(&self) -> &[usize] {
        match &self.inner {
            TensorInner::Concrete(c) => &c.shape,
            TensorInner::Traced(t) => &t.bval.val.shape,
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
            TensorInner::Traced(t) => t.bval.val.dtype,
            TensorInner::Error(_) => Dtype::F32,
        }
    }

    pub fn engine(&self) -> Option<Engine> {
        match &self.inner {
            TensorInner::Concrete(c) => Some(c.engine.clone()),
            _ => None,
        }
    }

    pub fn check(&self) -> Result<()> {
        match &self.inner {
            TensorInner::Error(e) => Err(e.clone()),
            _ => Ok(()),
        }
    }

    pub fn to_host(&self) -> Result<HostTensor> {
        match &self.inner {
            TensorInner::Concrete(c) => c.engine.download(&c.buffer),
            TensorInner::Traced(_) => Err(Error::msg(
                "cannot call to_host() on a traced tensor inside jit/grad/vmap",
            )),
            TensorInner::Error(e) => Err(e.clone()),
        }
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        Ok(self.to_host()?.to_vec_f32())
    }

    pub fn to_vec_f64(&self) -> Result<Vec<f64>> {
        Ok(self.to_host()?.to_vec_f64())
    }

    /// Stop gradients from flowing through this tensor (PyTorch-style `detach()`).
    pub fn detach(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let b = tr.lift(self)?;
            let val = tr
                .graph
                .emit(OpKind::StopGrad, vec![b.val.id], b.val.shape.clone(), b.val.dtype);
            Ok(BVal { val, bdims: b.bdims })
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
    // Elementwise & Scalar Ops
    // ------------------------------------------------------------------

    fn binop(&self, name: &str, other: &Tensor) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bewise(name, a, b)
        })
    }

    fn binop_scalar(&self, name: &str, scalar: f64, swap: bool) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let c = BVal {
                val: tr.graph.constant(scalar, a.val.dtype),
                bdims: 0,
            };
            if swap {
                tr.graph.bewise(name, c, a)
            } else {
                tr.graph.bewise(name, a, c)
            }
        })
    }

    fn unary_op(&self, name: &str) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            Ok(tr.graph.bunary(name, &a))
        })
    }

    pub fn add(&self, other: &Tensor) -> Self { self.binop("add", other) }
    pub fn sub(&self, other: &Tensor) -> Self { self.binop("subtract", other) }
    pub fn mul(&self, other: &Tensor) -> Self { self.binop("multiply", other) }
    pub fn div(&self, other: &Tensor) -> Self { self.binop("divide", other) }
    pub fn pow(&self, other: &Tensor) -> Self { self.binop("power", other) }
    pub fn powf(&self, exp: f64) -> Self { self.binop_scalar("power", exp, false) }
    pub fn maximum(&self, other: &Tensor) -> Self { self.binop("maximum", other) }
    pub fn minimum(&self, other: &Tensor) -> Self { self.binop("minimum", other) }
    pub fn max_scalar(&self, v: f64) -> Self { self.binop_scalar("maximum", v, false) }
    pub fn min_scalar(&self, v: f64) -> Self { self.binop_scalar("minimum", v, false) }

    pub fn clamp(&self, lo: f64, hi: f64) -> Self {
        self.max_scalar(lo).min_scalar(hi)
    }

    pub fn modulo(&self, other: &Tensor) -> Self {
        let q = self.div(other).floor();
        self.sub(&q.mul(other))
    }

    pub fn neg(&self) -> Self { self.unary_op("negate") }
    pub fn abs(&self) -> Self { self.unary_op("abs") }
    pub fn exp(&self) -> Self { self.unary_op("exponential") }
    pub fn log(&self) -> Self { self.unary_op("log") }
    pub fn sqrt(&self) -> Self { self.unary_op("sqrt") }
    pub fn rsqrt(&self) -> Self { self.unary_op("rsqrt") }
    pub fn tanh(&self) -> Self { self.unary_op("tanh") }
    pub fn sin(&self) -> Self { self.unary_op("sine") }
    pub fn cos(&self) -> Self { self.unary_op("cosine") }
    pub fn floor(&self) -> Self { self.unary_op("floor") }
    pub fn ceil(&self) -> Self { self.unary_op("ceil") }
    pub fn round(&self) -> Self { self.unary_op("round_nearest_even") }
    pub fn sigmoid(&self) -> Self { self.unary_op("logistic") }
    pub fn relu(&self) -> Self { self.max_scalar(0.0) }

    pub fn silu(&self) -> Self {
        self * &self.sigmoid()
    }

    pub fn gelu(&self) -> Self {
        // Approximate GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        let k = (2.0_f64 / std::f64::consts::PI).sqrt();
        let x3 = self * self * self;
        let inner = (self + x3 * 0.044715) * k;
        self * (inner.tanh() + 1.0) * 0.5
    }

    // ------------------------------------------------------------------
    // Comparisons & Conditional Select
    // ------------------------------------------------------------------

    fn cmp_op(&self, dir: &str, other: &Tensor) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bcompare(dir, a, b)
        })
    }

    fn cmp_scalar(&self, dir: &str, scalar: f64) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let c = BVal {
                val: tr.graph.constant(scalar, a.val.dtype),
                bdims: 0,
            };
            tr.graph.bcompare(dir, a, c)
        })
    }

    pub fn eq_tensor(&self, other: &Tensor) -> Self { self.cmp_op("EQ", other) }
    pub fn ne_tensor(&self, other: &Tensor) -> Self { self.cmp_op("NE", other) }
    pub fn lt(&self, other: &Tensor) -> Self { self.cmp_op("LT", other) }
    pub fn le(&self, other: &Tensor) -> Self { self.cmp_op("LE", other) }
    pub fn gt(&self, other: &Tensor) -> Self { self.cmp_op("GT", other) }
    pub fn ge(&self, other: &Tensor) -> Self { self.cmp_op("GE", other) }

    pub fn eq_scalar(&self, v: f64) -> Self { self.cmp_scalar("EQ", v) }
    pub fn ne_scalar(&self, v: f64) -> Self { self.cmp_scalar("NE", v) }
    pub fn lt_scalar(&self, v: f64) -> Self { self.cmp_scalar("LT", v) }
    pub fn le_scalar(&self, v: f64) -> Self { self.cmp_scalar("LE", v) }
    pub fn gt_scalar(&self, v: f64) -> Self { self.cmp_scalar("GT", v) }
    pub fn ge_scalar(&self, v: f64) -> Self { self.cmp_scalar("GE", v) }

    pub fn where_select(cond: &Tensor, on_true: &Tensor, on_false: &Tensor) -> Self {
        let eng = match find_engine(&[cond, on_true, on_false]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let c = tr.lift(cond)?;
            if c.val.dtype != Dtype::I1 {
                return Err(Error::msg("where_select condition must be boolean (I1)"));
            }
            let a = tr.lift(on_true)?;
            let b = tr.lift(on_false)?;
            let per_ab = broadcast_shape(&per_shape(&a), &per_shape(&b))?;
            let per = broadcast_shape(&per_ab, &per_shape(&c))?;
            let deepest = [&a, &b, &c].into_iter().max_by_key(|v| v.bdims).unwrap();
            let prefix: Vec<usize> = deepest.val.shape[..deepest.bdims].to_vec();
            let cv = tr.graph.align(&c, &prefix, &per);
            let (a, b) = if a.val.dtype == b.val.dtype {
                (a, b)
            } else if per_shape(&a).is_empty() {
                let av = tr.graph.convert(&a.val, b.val.dtype);
                (BVal { val: av, bdims: a.bdims }, b)
            } else if per_shape(&b).is_empty() {
                let bv = tr.graph.convert(&b.val, a.val.dtype);
                (a, BVal { val: bv, bdims: b.bdims })
            } else {
                return Err(Error::msg(format!(
                    "where_select dtype mismatch: {} vs {}",
                    a.val.dtype, b.val.dtype
                )));
            };
            let av = tr.graph.align(&a, &prefix, &per);
            let bv = tr.graph.align(&b, &prefix, &per);
            let mut shape = prefix.clone();
            shape.extend(&per);
            let dtype = av.dtype;
            let val = tr
                .graph
                .emit(OpKind::Select, vec![cv.id, av.id, bv.id], shape, dtype);
            Ok(BVal {
                val,
                bdims: prefix.len(),
            })
        })
    }

    pub fn where_scalars(&self, on_true: f64, on_false: f64) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let c = tr.lift(self)?;
            if c.val.dtype != Dtype::I1 {
                return Err(Error::msg("where_scalars condition must be boolean (I1)"));
            }
            let t = tr.graph.constant(on_true, Dtype::F32);
            let f = tr.graph.constant(on_false, Dtype::F32);
            let tb = tr.graph.broadcast(&t, &c.val.shape);
            let fb = tr.graph.broadcast(&f, &c.val.shape);
            let val = tr.graph.select(&c.val, &tb, &fb);
            Ok(BVal { val, bdims: c.bdims })
        })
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
            Ok(BVal { val, bdims: a.bdims })
        })
    }

    pub fn to_dtype(&self, dtype: Dtype) -> Self { self.cast(dtype) }
    pub fn to_f32(&self) -> Self { self.cast(Dtype::F32) }
    pub fn to_f64(&self) -> Self { self.cast(Dtype::F64) }
    pub fn to_bf16(&self) -> Self { self.cast(Dtype::BF16) }
    pub fn to_f16(&self) -> Self { self.cast(Dtype::F16) }
    pub fn to_fp8_e4m3(&self) -> Self { self.cast(Dtype::F8E4M3FN) }
    pub fn to_fp8_e5m2(&self) -> Self { self.cast(Dtype::F8E5M2) }
    pub fn to_fp4(&self) -> Self { self.cast(Dtype::F4E2M1FN) }
    pub fn to_i32(&self) -> Self { self.cast(Dtype::I32) }
    pub fn to_i64(&self) -> Self { self.cast(Dtype::I64) }
    pub fn to_u32(&self) -> Self { self.cast(Dtype::U32) }

    // ------------------------------------------------------------------
    // Reductions & Softmax
    // ------------------------------------------------------------------

    fn reduce_op(&self, reducer: &str, init: f64, axes: Option<&[usize]>, mean: bool) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let axes_owned = axes.map(|a| a.to_vec());
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            let per_axes: Vec<usize> = match &axes_owned {
                Some(ax) => {
                    for &a in ax {
                        if a >= per.len() {
                            return Err(Error::msg(format!(
                                "reduction axis {} out of range for shape {:?}",
                                a, per
                            )));
                        }
                    }
                    ax.clone()
                }
                None => (0..per.len()).collect(),
            };
            let full_axes: Vec<usize> = per_axes.iter().map(|a| a + v.bdims).collect();
            let total = tr.graph.reduce(reducer, init, &v.val, &full_axes);
            let total_b = BVal {
                val: total,
                bdims: v.bdims,
            };
            if !mean {
                return Ok(total_b);
            }
            let count: usize = per_axes.iter().map(|&d| per[d]).product::<usize>().max(1);
            let denom = BVal {
                val: tr.graph.constant(count as f64, v.val.dtype),
                bdims: 0,
            };
            tr.graph.bewise("divide", total_b, denom)
        })
    }

    pub fn sum(&self) -> Self { self.reduce_op("add", 0.0, None, false) }
    pub fn sum_axis(&self, axis: usize) -> Self { self.reduce_op("add", 0.0, Some(&[axis]), false) }
    pub fn sum_axes(&self, axes: &[usize]) -> Self { self.reduce_op("add", 0.0, Some(axes), false) }

    pub fn mean(&self) -> Self { self.reduce_op("add", 0.0, None, true) }
    pub fn mean_axis(&self, axis: usize) -> Self { self.reduce_op("add", 0.0, Some(&[axis]), true) }
    pub fn mean_axes(&self, axes: &[usize]) -> Self { self.reduce_op("add", 0.0, Some(axes), true) }

    pub fn max(&self) -> Self { self.reduce_op("maximum", f64::NEG_INFINITY, None, false) }
    pub fn max_axis(&self, axis: usize) -> Self {
        self.reduce_op("maximum", f64::NEG_INFINITY, Some(&[axis]), false)
    }

    pub fn min(&self) -> Self { self.reduce_op("minimum", f64::INFINITY, None, false) }
    pub fn min_axis(&self, axis: usize) -> Self {
        self.reduce_op("minimum", f64::INFINITY, Some(&[axis]), false)
    }

    pub fn var(&self) -> Self {
        let d = self - &self.mean();
        (&d * &d).mean()
    }

    pub fn std(&self) -> Self {
        self.var().sqrt()
    }

    pub fn norm(&self) -> Self {
        (self * self).sum().sqrt()
    }

    pub fn logsumexp(&self) -> Self {
        let m = self.max();
        &m + &(self - &m).exp().sum().log()
    }

    pub fn logsumexp_axis(&self, axis: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "logsumexp axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            let full_axis = v.bdims + axis;
            let shape = v.val.shape.clone();
            let kept: Vec<usize> = (0..shape.len()).filter(|&d| d != full_axis).collect();
            let m = tr
                .graph
                .reduce("maximum", f64::NEG_INFINITY, &v.val, &[full_axis]);
            let mb = tr.graph.broadcast_along(&m, &shape, kept);
            let d = tr.graph.ewise("subtract", v.val.clone(), mb)?;
            let e = tr.graph.unary("exponential", &d);
            let s = tr.graph.reduce_sum(&e, &[full_axis]);
            let ls = tr.graph.unary("log", &s);
            let out = tr.graph.ewise("add", m, ls)?;
            Ok(BVal {
                val: out,
                bdims: v.bdims,
            })
        })
    }

    /// Softmax along the last axis.
    pub fn softmax(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("softmax needs rank >= 1"));
        }
        self.softmax_axis(rank - 1)
    }

    pub fn softmax_axis(&self, axis: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "softmax axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            let full_axis = v.bdims + axis;
            let shape = v.val.shape.clone();
            let kept: Vec<usize> = (0..shape.len()).filter(|&d| d != full_axis).collect();
            let m = tr
                .graph
                .reduce("maximum", f64::NEG_INFINITY, &v.val, &[full_axis]);
            let mb = tr.graph.broadcast_along(&m, &shape, kept.clone());
            let d = tr.graph.ewise("subtract", v.val.clone(), mb)?;
            let e = tr.graph.unary("exponential", &d);
            let s = tr.graph.reduce_sum(&e, &[full_axis]);
            let sb = tr.graph.broadcast_along(&s, &shape, kept);
            let val = tr.graph.ewise("divide", e, sb)?;
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    // ------------------------------------------------------------------
    // Linear Algebra & Shape Manipulation
    // ------------------------------------------------------------------

    pub fn matmul(&self, other: &Tensor) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bmatmul(a, b)
        })
    }

    /// Matrix multiplication with an explicit accumulation / output [`Dtype`]
    /// (e.g. `bf16 x bf16 -> f32`, `f8E4M3FN x f8E4M3FN -> f32`, `f4E2M1FN x f4E2M1FN -> f32`).
    pub fn matmul_in(&self, other: &Tensor, out_dtype: Dtype) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bmatmul_in(a, b, out_dtype)
        })
    }

    pub fn reshape(&self, dims: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let dims = dims.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if dims.iter().product::<usize>() != per.iter().product::<usize>() {
                return Err(Error::msg(format!(
                    "reshape from {:?} to {:?} changes element count",
                    per, dims
                )));
            }
            let mut shape: Vec<usize> = v.val.shape[..v.bdims].to_vec();
            shape.extend(&dims);
            let val = tr.graph.reshape(&v.val, shape);
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn flatten(&self) -> Self {
        let n: usize = self.shape().iter().product();
        self.reshape(&[n])
    }

    pub fn unsqueeze(&self, axis: usize) -> Self {
        let mut s = self.shape();
        if axis > s.len() {
            return Self::from_error(Error::msg(format!(
                "unsqueeze axis {} out of range for shape {:?}",
                axis, s
            )));
        }
        s.insert(axis, 1);
        self.reshape(&s)
    }

    pub fn squeeze(&self, axis: usize) -> Self {
        let mut s = self.shape();
        if axis >= s.len() || s[axis] != 1 {
            return Self::from_error(Error::msg(format!(
                "cannot squeeze axis {} of shape {:?}",
                axis, s
            )));
        }
        s.remove(axis);
        self.reshape(&s)
    }

    pub fn broadcast_to(&self, target: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let target = target.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            let checked = broadcast_shape(&per, &target)?;
            if checked != target {
                return Err(Error::msg(format!(
                    "cannot broadcast shape {:?} to {:?}",
                    per, target
                )));
            }
            let prefix = v.val.shape[..v.bdims].to_vec();
            let val = tr.graph.align(&v, &prefix, &target);
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    /// 2D matrix transpose (swaps the last two axes for higher-rank tensors too if `transpose_last2`,
    /// or requires rank 2 for `transpose`).
    pub fn transpose(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if per.len() != 2 {
                return Err(Error::msg(format!(
                    "transpose expects rank 2, got shape {:?} (use permute for higher ranks)",
                    per
                )));
            }
            let k = v.bdims;
            let mut perm: Vec<usize> = (0..k).collect();
            perm.push(k + 1);
            perm.push(k);
            let mut shape: Vec<usize> = v.val.shape[..k].to_vec();
            shape.push(per[1]);
            shape.push(per[0]);
            let val = tr
                .graph
                .emit(OpKind::Transpose(perm), vec![v.val.id], shape, v.val.dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    pub fn permute(&self, axes: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let axes = axes.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            let mut seen = axes.clone();
            seen.sort();
            if seen != (0..per.len()).collect::<Vec<_>>() {
                return Err(Error::msg(format!(
                    "permute axes {:?} must be a permutation of 0..{}",
                    axes,
                    per.len()
                )));
            }
            let k = v.bdims;
            let mut perm: Vec<usize> = (0..k).collect();
            perm.extend(axes.iter().map(|a| k + a));
            let mut shape: Vec<usize> = v.val.shape[..k].to_vec();
            shape.extend(axes.iter().map(|&a| per[a]));
            let val = tr
                .graph
                .emit(OpKind::Transpose(perm), vec![v.val.id], shape, v.val.dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    pub fn reverse(&self, dims: &[usize]) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let dims = dims.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            for &d in &dims {
                if d >= per.len() {
                    return Err(Error::msg(format!(
                        "reverse axis {} out of range for shape {:?}",
                        d, per
                    )));
                }
            }
            let full_dims: Vec<usize> = dims.iter().map(|&d| v.bdims + d).collect();
            let val = tr.graph.emit(
                OpKind::Reverse(full_dims),
                vec![v.val.id],
                v.val.shape.clone(),
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn pad(&self, pads: &[(i64, i64)], pad_value: f64) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let pads = pads.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if pads.len() != per.len() {
                return Err(Error::msg(format!(
                    "pad expects {} pairs for shape {:?}, got {}",
                    per.len(),
                    per,
                    pads.len()
                )));
            }
            let mut low = vec![0i64; v.bdims];
            let mut high = vec![0i64; v.bdims];
            let interior = vec![0i64; v.val.shape.len()];
            let mut out_shape = v.val.shape[..v.bdims].to_vec();
            for (d, &(lo, hi)) in pads.iter().enumerate() {
                low.push(lo);
                high.push(hi);
                let dim = per[d] as i64 + lo + hi;
                if dim < 0 {
                    return Err(Error::msg(format!(
                        "pad produces negative dimension {} on axis {}",
                        dim, d
                    )));
                }
                out_shape.push(dim as usize);
            }
            let pv = tr.graph.constant(pad_value, v.val.dtype);
            let val = tr.graph.emit(
                OpKind::Pad { low, high, interior },
                vec![v.val.id, pv.id],
                out_shape,
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn concat(tensors: &[&Tensor], axis: usize) -> Self {
        if tensors.is_empty() {
            return Self::from_error(Error::msg("concat expects at least one tensor"));
        }
        let eng = match find_engine(tensors) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let mut parts = Vec::with_capacity(tensors.len());
            for t in tensors {
                parts.push(tr.lift(t)?);
            }
            let dtype = parts[0].val.dtype;
            if parts.iter().any(|p| p.val.dtype != dtype) {
                return Err(Error::msg("concat expects matching dtypes"));
            }
            let first_per = per_shape(&parts[0]);
            if axis >= first_per.len() {
                return Err(Error::msg(format!(
                    "concat axis {} out of range for shape {:?}",
                    axis, first_per
                )));
            }
            for p in &parts[1..] {
                let per = per_shape(p);
                if per.len() != first_per.len() {
                    return Err(Error::msg(format!(
                        "concat rank mismatch: {:?} vs {:?}",
                        first_per, per
                    )));
                }
                for d in 0..per.len() {
                    if d != axis && per[d] != first_per[d] {
                        return Err(Error::msg(format!(
                            "concat shape mismatch on non-concat axis {}: {:?} vs {:?}",
                            d, first_per, per
                        )));
                    }
                }
            }
            let k = parts.iter().map(|p| p.bdims).max().unwrap();
            let prefix: Vec<usize> = parts
                .iter()
                .find(|p| p.bdims == k)
                .map(|p| p.val.shape[..k].to_vec())
                .unwrap();
            let vals: Vec<Val> = parts
                .iter()
                .map(|p| {
                    let per = per_shape(p);
                    tr.graph.align(p, &prefix, &per)
                })
                .collect();
            let mut shape = vals[0].shape.clone();
            shape[k + axis] = vals.iter().map(|v| v.shape[k + axis]).sum();
            let inputs: Vec<usize> = vals.iter().map(|v| v.id).collect();
            let val = tr.graph.emit(OpKind::Concat(k + axis), inputs, shape, dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    pub fn stack(tensors: &[&Tensor], axis: usize) -> Self {
        if tensors.is_empty() {
            return Self::from_error(Error::msg("stack expects at least one tensor"));
        }
        let eng = match find_engine(tensors) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let mut parts = Vec::with_capacity(tensors.len());
            for t in tensors {
                parts.push(tr.lift(t)?);
            }
            let dtype = parts[0].val.dtype;
            let first_per = per_shape(&parts[0]);
            if axis > first_per.len() {
                return Err(Error::msg(format!(
                    "stack axis {} out of range for shape {:?}",
                    axis, first_per
                )));
            }
            for p in &parts[1..] {
                if p.val.dtype != dtype {
                    return Err(Error::msg("stack expects matching dtypes"));
                }
                if per_shape(p) != first_per {
                    return Err(Error::msg(format!(
                        "stack expects matching shapes: {:?} vs {:?}",
                        first_per,
                        per_shape(p)
                    )));
                }
            }
            let k = parts.iter().map(|p| p.bdims).max().unwrap();
            let prefix: Vec<usize> = parts
                .iter()
                .find(|p| p.bdims == k)
                .map(|p| p.val.shape[..k].to_vec())
                .unwrap();
            let mut expanded_shape = prefix.clone();
            expanded_shape.extend(&first_per[..axis]);
            expanded_shape.push(1);
            expanded_shape.extend(&first_per[axis..]);

            let vals: Vec<Val> = parts
                .iter()
                .map(|p| {
                    let aligned = tr.graph.align(p, &prefix, &first_per);
                    tr.graph.reshape(&aligned, expanded_shape.clone())
                })
                .collect();
            let mut shape = expanded_shape;
            shape[k + axis] = vals.len();
            let inputs: Vec<usize> = vals.iter().map(|v| v.id).collect();
            let val = tr.graph.emit(OpKind::Concat(k + axis), inputs, shape, dtype);
            Ok(BVal { val, bdims: k })
        })
    }

    /// Static slice along `axis` (`start..end`).
    pub fn slice_axis(&self, axis: usize, start: usize, end: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "slice axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            if start >= end || end > per[axis] {
                return Err(Error::msg(format!(
                    "invalid slice {}..{} for axis {} of size {}",
                    start, end, axis, per[axis]
                )));
            }
            let full_axis = v.bdims + axis;
            let mut shape = v.val.shape.clone();
            shape[full_axis] = end - start;
            let val = tr.graph.emit(
                OpKind::Slice(full_axis, start, end),
                vec![v.val.id],
                shape,
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    /// Dynamic slice along axis 0 with runtime scalar or 1D vector of start indices and static `size`.
    pub fn dynamic_slice(&self, start: &Tensor, size: usize) -> Self {
        let eng = match find_engine(&[self, start]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            if x.bdims != 0 {
                return Err(Error::msg("dynamic_slice inside vmap isn't supported yet"));
            }
            if x.val.shape.is_empty() {
                return Err(Error::msg("dynamic_slice needs rank >= 1"));
            }
            if size == 0 || size > x.val.shape[0] {
                return Err(Error::msg(format!(
                    "dynamic_slice size {} out of range for leading dim {}",
                    size, x.val.shape[0]
                )));
            }
            let st = tr.lift(start)?;
            if st.bdims != 0 || st.val.shape.len() > 1 {
                return Err(Error::msg(
                    "dynamic_slice start must be a scalar or 1D vector of starts",
                ));
            }
            if let [count] = st.val.shape[..] {
                let idx = tr.graph.convert(&st.val, Dtype::I64);
                let mut shape = vec![count, size];
                shape.extend(&x.val.shape[1..]);
                let val = tr
                    .graph
                    .emit(OpKind::Gather(size), vec![x.val.id, idx.id], shape, x.val.dtype);
                return Ok(BVal { val, bdims: 0 });
            }
            let idx = tr.graph.convert(&st.val, Dtype::I64);
            let iota = tr.graph.emit(OpKind::Iota, vec![], vec![size], Dtype::I32);
            let offsets = tr.graph.convert(&iota, Dtype::I64);
            let indices = tr.graph.ewise("add", offsets, idx)?;
            let mut shape = vec![size];
            shape.extend(&x.val.shape[1..]);
            let val = tr
                .graph
                .emit(OpKind::Gather(1), vec![x.val.id, indices.id], shape, x.val.dtype);
            Ok(BVal { val, bdims: 0 })
        })
    }

    // ------------------------------------------------------------------
    // Indexing, Gather, Sort, Argmax, One-Hot, Cumsum
    // ------------------------------------------------------------------

    /// Gather rows along axis 0 using scalar or 1D vector indices. Differentiable.
    pub fn take(&self, indices: &Tensor) -> Self {
        let eng = match find_engine(&[self, indices]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let xper = per_shape(&x);
            if xper.is_empty() {
                return Err(Error::msg("take needs rank >= 1"));
            }
            if x.bdims > 0 || idx.bdims > 0 {
                if xper.len() > 2 {
                    return Err(Error::msg(format!(
                        "take inside vmap expects rank 1 or 2, got {:?}",
                        xper
                    )));
                }
                let oh = one_hot_bval(&mut tr.graph, idx, xper[0])?;
                let ohv = tr.graph.convert(&oh.val, x.val.dtype);
                return tr.graph.bmatmul(
                    BVal {
                        val: ohv,
                        bdims: oh.bdims,
                    },
                    x,
                );
            }
            let iper = per_shape(&idx);
            if iper.len() > 1 {
                return Err(Error::msg(format!(
                    "take indices must be scalar or 1D vector, got {:?}",
                    iper
                )));
            }
            let scalar = iper.is_empty();
            let iv = if scalar {
                tr.graph.reshape(&idx.val, vec![1])
            } else {
                idx.val.clone()
            };
            let iv = tr.graph.convert(&iv, Dtype::I64);
            let mut shape = vec![iv.shape[0]];
            shape.extend(&x.val.shape[1..]);
            let val = tr
                .graph
                .emit(OpKind::Gather(1), vec![x.val.id, iv.id], shape, x.val.dtype);
            let val = if scalar {
                tr.graph.reshape(&val, x.val.shape[1..].to_vec())
            } else {
                val
            };
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Select a single row along axis 0 by static index (supports negative indices like `-1`).
    pub fn index(&self, idx: isize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let per = per_shape(&x);
            if per.is_empty() {
                return Err(Error::msg("index needs rank >= 1"));
            }
            let n = per[0] as isize;
            let resolved = if idx < 0 { n + idx } else { idx };
            if resolved < 0 || resolved >= n {
                return Err(Error::msg(format!(
                    "index {} out of range for length {}",
                    idx, n
                )));
            }
            let r = resolved as usize;
            let full_axis = x.bdims;
            let mut sliced_shape = x.val.shape.clone();
            sliced_shape[full_axis] = 1;
            let sliced = tr.graph.emit(
                OpKind::Slice(full_axis, r, r + 1),
                vec![x.val.id],
                sliced_shape,
                x.val.dtype,
            );
            let mut out_shape = x.val.shape[..x.bdims].to_vec();
            out_shape.extend(&per[1..]);
            let val = tr.graph.reshape(&sliced, out_shape);
            Ok(BVal {
                val,
                bdims: x.bdims,
            })
        })
    }

    pub fn sort(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if per_shape(&v).len() != 1 {
                return Err(Error::msg(format!(
                    "sort expects a 1D vector, got {:?} (use vmap for batches)",
                    per_shape(&v)
                )));
            }
            let val = tr.graph.emit(
                OpKind::Sort {
                    axis: v.bdims,
                    num: 1,
                },
                vec![v.val.id],
                v.val.shape.clone(),
                v.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn argsort(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if per_shape(&v).len() != 1 {
                return Err(Error::msg(format!(
                    "argsort expects a 1D vector, got {:?} (use vmap for batches)",
                    per_shape(&v)
                )));
            }
            let shape = v.val.shape.clone();
            let idx = tr.graph.iota_along(&shape, v.bdims, Dtype::I32);
            let s = tr.graph.emit(
                OpKind::Sort {
                    axis: v.bdims,
                    num: 2,
                },
                vec![v.val.id, idx.id],
                shape.clone(),
                v.val.dtype,
            );
            let val = tr.graph.emit(OpKind::Proj(1), vec![s.id], shape, Dtype::I32);
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    pub fn argmax(&self) -> Self {
        self.arg_extreme(true)
    }

    pub fn argmin(&self) -> Self {
        self.arg_extreme(false)
    }

    fn arg_extreme(&self, largest: bool) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if per.is_empty() {
                return Err(Error::msg("argmax/argmin expects rank >= 1"));
            }
            let n: usize = per.iter().product();
            let mut fshape: Vec<usize> = v.val.shape[..v.bdims].to_vec();
            fshape.push(n);
            let flat = tr.graph.reshape(&v.val, fshape.clone());
            let (reducer, init) = if largest {
                ("maximum", f64::NEG_INFINITY)
            } else {
                ("minimum", f64::INFINITY)
            };
            let ext = tr.graph.reduce(reducer, init, &flat, &[v.bdims]);
            let ext_b = tr
                .graph
                .broadcast_along(&ext, &fshape, (0..v.bdims).collect());
            let mask = tr.graph.compare("EQ", &flat, &ext_b);
            let idx = tr.graph.iota_along(&fshape, v.bdims, Dtype::F32);
            let big = tr.graph.constant(n as f64, Dtype::F32);
            let big_b = tr.graph.broadcast(&big, &fshape);
            let masked = tr.graph.select(&mask, &idx, &big_b);
            let arg = tr.graph.reduce("minimum", f64::INFINITY, &masked, &[v.bdims]);
            let arg = tr.graph.convert(&arg, Dtype::I32);
            Ok(BVal {
                val: arg,
                bdims: v.bdims,
            })
        })
    }

    pub fn one_hot(&self, depth: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            one_hot_bval(&mut tr.graph, v, depth)
        })
    }

    pub fn bincount(&self, bins: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if v.bdims != 0 {
                return Err(Error::msg("bincount inside vmap isn't supported yet"));
            }
            if v.val.shape.len() != 1 {
                return Err(Error::msg("bincount expects a 1D vector"));
            }
            if bins == 0 {
                return Err(Error::msg("bincount needs at least one bin"));
            }
            let n = v.val.shape[0];
            let idx = tr.graph.convert(&v.val, Dtype::I64);
            let zeros = tr.graph.zeros(&[bins], Dtype::F32);
            let one = tr.graph.constant(1.0, Dtype::F32);
            let ones = tr.graph.broadcast(&one, &[n]);
            let val = tr.graph.emit(
                OpKind::Scatter,
                vec![zeros.id, idx.id, ones.id],
                vec![bins],
                Dtype::F32,
            );
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// General N-D gather along `axis` (PyTorch `torch.gather` semantics).
    ///
    /// `indices` must have the same rank as `self` and match `self.shape()` on every axis except `axis`.
    /// Fully differentiable (including higher-order gradients).
    pub fn gather(&self, axis: usize, indices: &Tensor) -> Self {
        let eng = match find_engine(&[self, indices]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let xper = per_shape(&x);
            let iper = per_shape(&idx);
            let rank = xper.len();
            if axis >= rank {
                return Err(Error::msg(format!(
                    "gather axis {} out of range for rank {}",
                    axis, rank
                )));
            }
            if iper.len() != rank {
                return Err(Error::msg(format!(
                    "gather expects indices rank {} to match input rank {}",
                    iper.len(),
                    rank
                )));
            }
            for d in 0..rank {
                if d != axis && iper[d] != xper[d] {
                    return Err(Error::msg(format!(
                        "gather shape mismatch on axis {}: input {} vs indices {}",
                        d, xper[d], iper[d]
                    )));
                }
            }
            let prefix = crate::graph::Graph::batch_prefix(&x, &idx);
            let bdims = prefix.len();
            let xv = tr.graph.align(&x, &prefix, &xper);
            let iv = tr.graph.align(&idx, &prefix, &iper);
            let full_axis = bdims + axis;
            let flat_idx = build_flat_gather_indices(&mut tr.graph, &xv.shape, &iv, full_axis)?;
            let x_numel: usize = xv.shape.iter().product();
            let flat_x = tr.graph.reshape(&xv, vec![x_numel]);
            let gathered = tr.graph.emit(
                OpKind::Gather(1),
                vec![flat_x.id, flat_idx.id],
                vec![flat_idx.shape[0]],
                xv.dtype,
            );
            let out = tr.graph.reshape(&gathered, iv.shape.clone());
            Ok(BVal { val: out, bdims })
        })
    }

    /// General N-D additive scatter along `axis` (PyTorch `Tensor::scatter_add` semantics).
    ///
    /// Adds `updates` into a copy of `self` at positions given by `indices` along `axis`.
    /// Fully differentiable with respect to both `self` and `updates`.
    pub fn scatter_add(&self, axis: usize, indices: &Tensor, updates: &Tensor) -> Self {
        let eng = match find_engine(&[self, indices, updates]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let idx = tr.lift(indices)?;
            let upd = tr.lift(updates)?;
            let xper = per_shape(&x);
            let iper = per_shape(&idx);
            let uper = per_shape(&upd);
            let rank = xper.len();
            if axis >= rank {
                return Err(Error::msg(format!(
                    "scatter_add axis {} out of range for rank {}",
                    axis, rank
                )));
            }
            if iper != uper || iper.len() != rank {
                return Err(Error::msg(format!(
                    "scatter_add expects indices {:?} and updates {:?} to match rank {}",
                    iper, uper, rank
                )));
            }
            for d in 0..rank {
                if d != axis && iper[d] != xper[d] {
                    return Err(Error::msg(format!(
                        "scatter_add shape mismatch on axis {}: input {} vs indices {}",
                        d, xper[d], iper[d]
                    )));
                }
            }
            let p1 = crate::graph::Graph::batch_prefix(&x, &idx);
            let prefix = if upd.bdims > p1.len() {
                upd.val.shape[..upd.bdims].to_vec()
            } else {
                p1
            };
            let bdims = prefix.len();
            let xv = tr.graph.align(&x, &prefix, &xper);
            let iv = tr.graph.align(&idx, &prefix, &iper);
            let uv = tr.graph.align(&upd, &prefix, &uper);
            let full_axis = bdims + axis;
            let flat_idx = build_flat_gather_indices(&mut tr.graph, &xv.shape, &iv, full_axis)?;
            let x_numel: usize = xv.shape.iter().product();
            let u_numel: usize = uv.shape.iter().product();
            let flat_x = tr.graph.reshape(&xv, vec![x_numel]);
            let flat_u = tr.graph.reshape(&uv, vec![u_numel]);
            let scattered = tr.graph.emit(
                OpKind::Scatter,
                vec![flat_x.id, flat_idx.id, flat_u.id],
                vec![x_numel],
                xv.dtype,
            );
            let out = tr.graph.reshape(&scattered, xv.shape.clone());
            Ok(BVal { val: out, bdims })
        })
    }

    /// Evaluate Einstein summation notation over one or more tensors.
    pub fn einsum(subscripts: &str, operands: &[&Tensor]) -> Self {
        crate::einsum::einsum(subscripts, operands)
    }

    /// Log-depth work-efficient Blelloch parallel prefix sum (`O(n)` work, `O(log n)` depth)
    /// along the last axis (or the single axis for 1D vectors). Differentiable and `vmap`-safe.
    pub fn cumsum(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("cumsum requires rank >= 1"));
        }
        self.cumsum_axis(rank - 1)
    }

    /// Log-depth work-efficient Blelloch parallel prefix sum along `axis`.
    pub fn cumsum_axis(&self, axis: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "cumsum_axis {} out of range for shape {:?}",
                    axis, per
                )));
            }
            let full_axis = v.bdims + axis;
            let val = blelloch_scan(&mut tr.graph, &v.val, full_axis)?;
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    // ------------------------------------------------------------------
    // Vision & Sequences: 1D/2D/3D/Grouped Convolutions, Pooling, Resize, Crop
    // ------------------------------------------------------------------

    /// 1D convolution on `[L, C]` or `[B, L, C]` with kernel `[KL, C_in, C_out]`.
    pub fn conv1d(&self, kernel: &Tensor, stride: usize, pad: (i64, i64)) -> Self {
        self.conv_nd(kernel, &[stride], &[pad], 1)
    }

    /// Grouped or depthwise 1D convolution (`kernel`: `[KL, C_in / groups, C_out]`).
    pub fn conv1d_grouped(
        &self,
        kernel: &Tensor,
        stride: usize,
        pad: (i64, i64),
        groups: usize,
    ) -> Self {
        self.conv_nd(kernel, &[stride], &[pad], groups)
    }

    /// 2D convolution on `[H, W, C]` (or batched `[B, H, W, C]` directly or via `vmap`).
    /// Kernel shape `[KH, KW, C_in, C_out]`.
    pub fn conv2d(&self, kernel: &Tensor, stride: [usize; 2], pad: [(i64, i64); 2]) -> Self {
        self.conv_nd(kernel, &stride, &pad, 1)
    }

    /// Grouped or depthwise 2D convolution (`kernel`: `[KH, KW, C_in / groups, C_out]`).
    pub fn conv2d_grouped(
        &self,
        kernel: &Tensor,
        stride: [usize; 2],
        pad: [(i64, i64); 2],
        groups: usize,
    ) -> Self {
        self.conv_nd(kernel, &stride, &pad, groups)
    }

    /// 3D convolution on `[D, H, W, C]` or `[B, D, H, W, C]` with kernel `[KD, KH, KW, C_in, C_out]`.
    pub fn conv3d(&self, kernel: &Tensor, stride: [usize; 3], pad: [(i64, i64); 3]) -> Self {
        self.conv_nd(kernel, &stride, &pad, 1)
    }

    /// Grouped or depthwise 3D convolution (`kernel`: `[KD, KH, KW, C_in / groups, C_out]`).
    pub fn conv3d_grouped(
        &self,
        kernel: &Tensor,
        stride: [usize; 3],
        pad: [(i64, i64); 3],
        groups: usize,
    ) -> Self {
        self.conv_nd(kernel, &stride, &pad, groups)
    }

    fn conv_nd(
        &self,
        kernel: &Tensor,
        stride: &[usize],
        pad: &[(i64, i64)],
        groups: usize,
    ) -> Self {
        let eng = match find_engine(&[self, kernel]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let d = stride.len();
            let x = tr.lift(self)?;
            let k = tr.lift(kernel)?;
            if groups == 0 {
                return Err(Error::msg("conv groups must be positive"));
            }
            if stride.iter().any(|&s| s == 0) {
                return Err(Error::msg("conv stride must be positive"));
            }
            if k.bdims != 0 || k.val.shape.len() != d + 2 {
                return Err(Error::msg(format!(
                    "conv{}d kernel must have rank {}, got {:?}",
                    d,
                    d + 2,
                    k.val.shape
                )));
            }
            let per = per_shape(&x);
            let (has_explicit_batch, b, spatial_in, ci) = if x.bdims == 0 && per.len() == d + 1 {
                (false, 1, per[..d].to_vec(), per[d])
            } else if x.bdims == 0 && per.len() == d + 2 {
                (true, per[0], per[1..=d].to_vec(), per[d + 1])
            } else if x.bdims == 1 && per.len() == d + 1 {
                (true, x.val.shape[0], per[..d].to_vec(), per[d])
            } else {
                return Err(Error::msg(format!(
                    "conv{}d expects rank {} or {}, got {:?} (bdims={})",
                    d,
                    d + 1,
                    d + 2,
                    per,
                    x.bdims
                )));
            };

            let kci = k.val.shape[d];
            let co = k.val.shape[d + 1];
            if ci % groups != 0 || co % groups != 0 || ci / groups != kci {
                return Err(Error::msg(format!(
                    "conv{}d channel mismatch: input has {}, kernel expects {} (groups={}, out={})",
                    d, ci, kci, groups, co
                )));
            }

            let mut spatial_out = Vec::with_capacity(d);
            for i in 0..d {
                let num = spatial_in[i] as i64 + pad[i].0 + pad[i].1 - k.val.shape[i] as i64;
                if num < 0 {
                    return Err(Error::msg(format!(
                        "conv{}d kernel dim {} ({}) exceeds padded input ({})",
                        d, i, k.val.shape[i], spatial_in[i]
                    )));
                }
                spatial_out.push((num as usize) / stride[i] + 1);
            }

            let x4 = if has_explicit_batch {
                x.val.clone()
            } else {
                let mut lifted_shape = vec![1];
                lifted_shape.extend_from_slice(&spatial_in);
                lifted_shape.push(ci);
                tr.graph.reshape(&x.val, lifted_shape)
            };

            // Honor active mixed-precision autocast policy (cast f32 inputs to bf16/f16 with f32 accumulation).
            let (lhs_val, rhs_val, out_dtype) = if x4.dtype == Dtype::F32 && k.val.dtype == Dtype::F32
            {
                if let Some(low) = crate::trace::active_autocast() {
                    if matches!(low, Dtype::BF16 | Dtype::F16) {
                        (
                            tr.graph.convert(&x4, low),
                            tr.graph.convert(&k.val, low),
                            Dtype::F32,
                        )
                    } else {
                        (x4, k.val.clone(), Dtype::F32)
                    }
                } else {
                    (x4, k.val.clone(), Dtype::F32)
                }
            } else {
                (x4, k.val.clone(), x.val.dtype)
            };

            let op = OpKind::Conv {
                stride: stride.to_vec(),
                pad: pad.to_vec(),
                lhs_dilation: vec![1; d],
                rhs_dilation: vec![1; d],
                feature_group_count: groups,
            };
            let mut batch_out_shape = vec![b];
            batch_out_shape.extend_from_slice(&spatial_out);
            batch_out_shape.push(co);
            let val = tr
                .graph
                .emit(op, vec![lhs_val.id, rhs_val.id], batch_out_shape, out_dtype);
            if has_explicit_batch {
                Ok(BVal {
                    val,
                    bdims: x.bdims,
                })
            } else {
                let mut unbatched = spatial_out;
                unbatched.push(co);
                let val = tr.graph.reshape(&val, unbatched);
                Ok(BVal { val, bdims: 0 })
            }
        })
    }

    pub fn max_pool2d(&self, window: [usize; 2], stride: [usize; 2], pad: [(i64, i64); 2]) -> Self {
        self.pool2d("maximum", f64::NEG_INFINITY, window, stride, pad, false)
    }

    pub fn avg_pool2d(&self, window: [usize; 2], stride: [usize; 2], pad: [(i64, i64); 2]) -> Self {
        self.pool2d("add", 0.0, window, stride, pad, true)
    }

    fn pool2d(
        &self,
        reducer: &str,
        init_val: f64,
        window: [usize; 2],
        stride: [usize; 2],
        pad: [(i64, i64); 2],
        average: bool,
    ) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let per = per_shape(&x);
            let (has_batch, b, h, w, c) = match (x.bdims, per.as_slice()) {
                (0, &[h, w, c]) => (false, 1, h, w, c),
                (0, &[b, h, w, c]) => (true, b, h, w, c),
                (1, &[h, w, c]) => (true, x.val.shape[0], h, w, c),
                _ => {
                    return Err(Error::msg(format!(
                        "pool2d expects [h, w, c] or [b, h, w, c], got {:?}",
                        per
                    )))
                }
            };
            let oh = ((h as i64 + pad[0].0 + pad[0].1 - window[0] as i64) / stride[0] as i64 + 1)
                as usize;
            let ow = ((w as i64 + pad[1].0 + pad[1].1 - window[1] as i64) / stride[1] as i64 + 1)
                as usize;
            let x4 = if has_batch {
                x.val.clone()
            } else {
                tr.graph.reshape(&x.val, vec![1, h, w, c])
            };
            let init = tr.graph.constant(init_val, x.val.dtype);
            let pooled = tr.graph.emit(
                OpKind::ReduceWindow {
                    reducer: reducer.to_string(),
                    window: vec![1, window[0], window[1], 1],
                    stride: vec![1, stride[0], stride[1], 1],
                    pad: vec![(0, 0), pad[0], pad[1], (0, 0)],
                },
                vec![x4.id, init.id],
                vec![b, oh, ow, c],
                x.val.dtype,
            );
            let pooled = if average {
                let area = tr
                    .graph
                    .constant((window[0] * window[1]) as f64, x.val.dtype);
                tr.graph.ewise("divide", pooled, area)?
            } else {
                pooled
            };
            let out = if has_batch {
                pooled
            } else {
                tr.graph.reshape(&pooled, vec![oh, ow, c])
            };
            Ok(BVal {
                val: out,
                bdims: x.bdims,
            })
        })
    }

    /// Differentiable bilinear image resize on `[h, w]` or `[h, w, c]`.
    pub fn resize_bilinear(&self, out_h: usize, out_w: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if v.bdims != 0 {
                return Err(Error::msg("resize_bilinear inside vmap isn't supported yet"));
            }
            if out_h == 0 || out_w == 0 {
                return Err(Error::msg("resize dimensions must be positive"));
            }
            let shape = v.val.shape.clone();
            let (ih, iw, c) = match shape.as_slice() {
                &[h, w] => (h, w, 1),
                &[h, w, c] => (h, w, c),
                _ => {
                    return Err(Error::msg(format!(
                        "resize_bilinear expects [h, w] or [h, w, c], got {:?}",
                        shape
                    )))
                }
            };
            let dtype = v.val.dtype;
            let rw = interp_matrix(&mut tr.graph, out_h, ih, dtype);
            let cw = interp_matrix(&mut tr.graph, out_w, iw, dtype);
            let x0 = tr.graph.reshape(&v.val, vec![ih, iw * c]);
            let a = tr.graph.dot(&rw, &x0, vec![], vec![], vec![1], vec![0]);
            let a2 = tr.graph.reshape(&a, vec![out_h, iw, c]);
            let a3 = tr.graph.emit(
                OpKind::Transpose(vec![1, 0, 2]),
                vec![a2.id],
                vec![iw, out_h, c],
                dtype,
            );
            let a4 = tr.graph.reshape(&a3, vec![iw, out_h * c]);
            let b = tr.graph.dot(&cw, &a4, vec![], vec![], vec![1], vec![0]);
            let b2 = tr.graph.reshape(&b, vec![out_w, out_h, c]);
            let b3 = tr.graph.emit(
                OpKind::Transpose(vec![1, 0, 2]),
                vec![b2.id],
                vec![out_h, out_w, c],
                dtype,
            );
            let out = if shape.len() == 3 {
                b3
            } else {
                tr.graph.reshape(&b3, vec![out_h, out_w])
            };
            Ok(BVal { val: out, bdims: 0 })
        })
    }

    /// Crop an image tensor `[h, w]` or `[h, w, c]`.
    pub fn crop(&self, top: usize, left: usize, h: usize, w: usize) -> Self {
        self.slice_axis(0, top, top + h).slice_axis(1, left, left + w)
    }
}

fn build_flat_gather_indices(
    graph: &mut crate::graph::Graph,
    x_shape: &[usize],
    indices: &Val,
    axis: usize,
) -> Result<Val> {
    let rank = x_shape.len();
    let idx_shape = &indices.shape;
    let mut strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * x_shape[d + 1];
    }
    let mut acc: Option<Val> = None;
    for d in 0..rank {
        let coord = if d == axis {
            graph.convert(indices, Dtype::I64)
        } else {
            graph.iota_along(idx_shape, d, Dtype::I64)
        };
        let term = if strides[d] == 1 {
            coord
        } else {
            let st = graph.constant(strides[d] as f64, Dtype::I64);
            graph.ewise("multiply", coord, st)?
        };
        acc = Some(match acc {
            Some(prev) => graph.ewise("add", prev, term)?,
            None => term,
        });
    }
    let flat_n: usize = idx_shape.iter().product();
    Ok(graph.reshape(&acc.unwrap(), vec![flat_n]))
}

/// Work-efficient recursive Blelloch parallel prefix scan (`O(n)` work, `O(log n)` depth)
/// supporting arbitrary sequence length `n` (even or odd) and arbitrary rank/axis.
fn blelloch_scan(graph: &mut crate::graph::Graph, x: &Val, axis: usize) -> Result<Val> {
    let n = x.shape[axis];
    if n <= 1 {
        return Ok(x.clone());
    }
    let m = n / 2;
    let even_len = m * 2;
    let x_even_part = if even_len < n {
        let mut s = x.shape.clone();
        s[axis] = even_len;
        graph.emit(OpKind::Slice(axis, 0, even_len), vec![x.id], s, x.dtype)
    } else {
        x.clone()
    };

    // Reshape [..., 2*m, ...] -> [..., m, 2, ...]
    let mut paired_shape = Vec::with_capacity(x.shape.len() + 1);
    paired_shape.extend_from_slice(&x.shape[..axis]);
    paired_shape.push(m);
    paired_shape.push(2);
    paired_shape.extend_from_slice(&x.shape[axis + 1..]);
    let paired = graph.reshape(&x_even_part, paired_shape.clone());

    let mut half_shape = x.shape.clone();
    half_shape[axis] = m;
    let mut half_u_shape = paired_shape.clone();
    half_u_shape[axis + 1] = 1;

    let even_u = graph.emit(
        OpKind::Slice(axis + 1, 0, 1),
        vec![paired.id],
        half_u_shape.clone(),
        x.dtype,
    );
    let odd_u = graph.emit(
        OpKind::Slice(axis + 1, 1, 2),
        vec![paired.id],
        half_u_shape.clone(),
        x.dtype,
    );
    let even = graph.reshape(&even_u, half_shape.clone());
    let odd = graph.reshape(&odd_u, half_shape.clone());

    let pair_sums = graph.ewise("add", even.clone(), odd)?;
    let scanned_pairs = blelloch_scan(graph, &pair_sums, axis)?;

    let new_even = if m > 1 {
        let mut z_shape = x.shape.clone();
        z_shape[axis] = 1;
        let zero_head = graph.zeros(&z_shape, x.dtype);
        let mut pref_shape = x.shape.clone();
        pref_shape[axis] = m - 1;
        let prev_pairs = graph.emit(
            OpKind::Slice(axis, 0, m - 1),
            vec![scanned_pairs.id],
            pref_shape,
            x.dtype,
        );
        let shifted = graph.emit(
            OpKind::Concat(axis),
            vec![zero_head.id, prev_pairs.id],
            half_shape.clone(),
            x.dtype,
        );
        graph.ewise("add", even, shifted)?
    } else {
        even
    };

    let ne_u = graph.reshape(&new_even, half_u_shape.clone());
    let no_u = graph.reshape(&scanned_pairs, half_u_shape);
    let merged = graph.emit(
        OpKind::Concat(axis + 1),
        vec![ne_u.id, no_u.id],
        paired_shape,
        x.dtype,
    );
    let mut even_out_shape = x.shape.clone();
    even_out_shape[axis] = even_len;
    let interleaved = graph.reshape(&merged, even_out_shape);

    if even_len == n {
        Ok(interleaved)
    } else {
        let mut one_shape = x.shape.clone();
        one_shape[axis] = 1;
        let last_in = graph.emit(
            OpKind::Slice(axis, n - 1, n),
            vec![x.id],
            one_shape.clone(),
            x.dtype,
        );
        let last_pref = graph.emit(
            OpKind::Slice(axis, m - 1, m),
            vec![scanned_pairs.id],
            one_shape,
            x.dtype,
        );
        let last_out = graph.ewise("add", last_in, last_pref)?;
        Ok(graph.emit(
            OpKind::Concat(axis),
            vec![interleaved.id, last_out.id],
            x.shape.clone(),
            x.dtype,
        ))
    }
}

fn one_hot_bval(graph: &mut crate::graph::Graph, v: BVal, depth: usize) -> Result<BVal> {
    let per = per_shape(&v);
    if per.len() > 1 {
        return Err(Error::msg(format!(
            "one_hot expects a scalar or 1D vector, got shape {:?}",
            per
        )));
    }
    if depth == 0 {
        return Err(Error::msg("one_hot depth must be positive"));
    }
    let vi = graph.convert(&v.val, Dtype::I32);
    let mut shape = v.val.shape.clone();
    shape.push(depth);
    let vb = graph.broadcast_along(&vi, &shape, (0..vi.shape.len()).collect());
    let ib = graph.iota_along(&shape, shape.len() - 1, Dtype::I32);
    let mask = graph.compare("EQ", &vb, &ib);
    let one = graph.constant(1.0, Dtype::F32);
    let one_b = graph.broadcast(&one, &shape);
    let zero_b = graph.zeros(&shape, Dtype::F32);
    let val = graph.select(&mask, &one_b, &zero_b);
    Ok(BVal {
        val,
        bdims: v.bdims,
    })
}

fn interp_matrix(graph: &mut crate::graph::Graph, out_n: usize, in_n: usize, dtype: Dtype) -> Val {
    let mut vals = vec![0.0f64; out_n * in_n];
    for i in 0..out_n {
        let src = ((i as f64 + 0.5) * in_n as f64 / out_n as f64 - 0.5).max(0.0);
        let i0 = (src.floor() as usize).min(in_n - 1);
        let i1 = (i0 + 1).min(in_n - 1);
        let f = src - i0 as f64;
        vals[i * in_n + i0] += 1.0 - f;
        vals[i * in_n + i1] += f;
    }
    graph.emit(OpKind::DenseConst(vals), vec![], vec![out_n, in_n], dtype)
}

// ------------------------------------------------------------------
// Operator Overloading
// ------------------------------------------------------------------

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $op:ident) => {
        impl $trait<&Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor { self.$op(rhs) }
        }
        impl $trait<Tensor> for &Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor { self.$op(&rhs) }
        }
        impl $trait<&Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor { (&self).$op(rhs) }
        }
        impl $trait<Tensor> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: Tensor) -> Tensor { (&self).$op(&rhs) }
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
            fn $method(self, rhs: $scalar) -> Tensor {
                self.binop_scalar($op_name, rhs as f64, false)
            }
        }
        impl $trait<$scalar> for Tensor {
            type Output = Tensor;
            fn $method(self, rhs: $scalar) -> Tensor {
                self.binop_scalar($op_name, rhs as f64, false)
            }
        }
        impl $trait<&Tensor> for $scalar {
            type Output = Tensor;
            fn $method(self, rhs: &Tensor) -> Tensor {
                rhs.binop_scalar($op_name, self as f64, true)
            }
        }
        impl $trait<Tensor> for $scalar {
            type Output = Tensor;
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
    fn neg(self) -> Tensor { self.neg() }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor { (&self).neg() }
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
