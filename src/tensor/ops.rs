use super::Tensor;
use crate::error::Error;
use crate::ir::graph::{BVal, Dtype, OpKind, broadcast_shape, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};

impl Tensor {
    // ------------------------------------------------------------------
    // Elementwise & Scalar Ops
    // ------------------------------------------------------------------

    #[track_caller]
    fn binop(&self, name: &str, other: &Tensor) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bewise(name, a, b)
        })
    }

    #[track_caller]
    pub(super) fn binop_scalar(&self, name: &str, scalar: f64, swap: bool) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let c = BVal {
                val: tr.scalar_or_const(scalar, a.val.dtype),
                bdims: 0,
            };
            if swap {
                tr.graph.bewise(name, c, a)
            } else {
                tr.graph.bewise(name, a, c)
            }
        })
    }

    #[track_caller]
    fn unary_op(&self, name: &str) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            Ok(tr.graph.bunary(name, &a))
        })
    }

    #[track_caller]
    pub fn add(&self, other: &Tensor) -> Self {
        self.binop("add", other)
    }
    #[track_caller]
    pub fn sub(&self, other: &Tensor) -> Self {
        self.binop("subtract", other)
    }
    #[track_caller]
    pub fn mul(&self, other: &Tensor) -> Self {
        self.binop("multiply", other)
    }
    #[track_caller]
    pub fn div(&self, other: &Tensor) -> Self {
        self.binop("divide", other)
    }
    #[track_caller]
    pub fn pow(&self, other: &Tensor) -> Self {
        self.binop("power", other)
    }
    pub fn powf(&self, exp: f64) -> Self {
        self.binop_scalar("power", exp, false)
    }
    pub fn maximum(&self, other: &Tensor) -> Self {
        self.binop("maximum", other)
    }
    pub fn minimum(&self, other: &Tensor) -> Self {
        self.binop("minimum", other)
    }
    pub fn max_scalar(&self, v: f64) -> Self {
        self.binop_scalar("maximum", v, false)
    }
    pub fn min_scalar(&self, v: f64) -> Self {
        self.binop_scalar("minimum", v, false)
    }

    pub fn clamp(&self, lo: f64, hi: f64) -> Self {
        self.max_scalar(lo).min_scalar(hi)
    }

    pub fn modulo(&self, other: &Tensor) -> Self {
        let q = self.div(other).floor();
        self.sub(&q.mul(other))
    }

    pub fn neg(&self) -> Self {
        self.unary_op("negate")
    }
    pub fn abs(&self) -> Self {
        self.unary_op("abs")
    }
    pub fn exp(&self) -> Self {
        self.unary_op("exponential")
    }
    /// Numerically accurate `exp(x) - 1` for small `x`.
    pub fn expm1(&self) -> Self {
        self.unary_op("exponential_minus_one")
    }
    pub fn log(&self) -> Self {
        self.unary_op("log")
    }
    /// Numerically accurate `log(1 + x)` for small `x`.
    pub fn log1p(&self) -> Self {
        self.unary_op("log_plus_one")
    }
    /// Gauss error function `erf(x)`.
    pub fn erf(&self) -> Self {
        self.unary_op("erf")
    }
    /// Elementwise two-argument arctangent `atan2(self, other)` (i.e. `atan2(y, x)`).
    pub fn atan2(&self, other: &Tensor) -> Self {
        self.binop("atan2", other)
    }
    pub fn sqrt(&self) -> Self {
        self.unary_op("sqrt")
    }
    pub fn rsqrt(&self) -> Self {
        self.unary_op("rsqrt")
    }
    pub fn tanh(&self) -> Self {
        self.unary_op("tanh")
    }
    pub fn sin(&self) -> Self {
        self.unary_op("sine")
    }
    pub fn cos(&self) -> Self {
        self.unary_op("cosine")
    }
    pub fn floor(&self) -> Self {
        self.unary_op("floor")
    }
    pub fn ceil(&self) -> Self {
        self.unary_op("ceil")
    }
    pub fn round(&self) -> Self {
        self.unary_op("round_nearest_even")
    }
    pub fn sigmoid(&self) -> Self {
        self.unary_op("logistic")
    }
    pub fn relu(&self) -> Self {
        self.max_scalar(0.0)
    }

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

    /// Exact GELU using `erf`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    pub fn gelu_exact(&self) -> Self {
        self * ((self * std::f64::consts::FRAC_1_SQRT_2).erf() + 1.0) * 0.5
    }

    /// Numerically stable softplus: `log(1 + exp(x))` with NaN-free gradients everywhere.
    pub fn softplus(&self) -> Self {
        let pos = self.ge_scalar(0.0);
        let zeros = self.zeros_like();
        let safe_neg = Tensor::where_select(&pos, &-self, &zeros);
        let safe_pos = Tensor::where_select(&pos, &zeros, self);
        let pos_branch = self + (safe_neg.exp() + 1.0).log();
        let neg_branch = (safe_pos.exp() + 1.0).log();
        Tensor::where_select(&pos, &pos_branch, &neg_branch)
    }

    /// Numerically stable log-sigmoid: `log(sigmoid(x)) = -softplus(-x)`.
    pub fn log_sigmoid(&self) -> Self {
        -(-self).softplus()
    }

    /// Leaky ReLU: `x` when `x >= 0`, else `negative_slope * x`.
    pub fn leaky_relu(&self, negative_slope: f64) -> Self {
        Tensor::where_select(&self.ge_scalar(0.0), self, &(self * negative_slope))
    }

    /// Exponential Linear Unit (ELU): `x` when `x >= 0`, else `alpha * (exp(x) - 1)`.
    pub fn elu(&self, alpha: f64) -> Self {
        let pos = self.ge_scalar(0.0);
        let safe_neg = Tensor::where_select(&pos, &self.zeros_like(), self);
        let neg_branch = (safe_neg.exp() - 1.0) * alpha;
        Tensor::where_select(&pos, self, &neg_branch)
    }

    /// Mish activation: `x * tanh(softplus(x))`.
    pub fn mish(&self) -> Self {
        self * &self.softplus().tanh()
    }

    /// Elementwise IEEE 754 NaN test returning boolean (`I1`) tensor.
    pub fn is_nan(&self) -> Self {
        if !self.dtype().is_float() {
            return Tensor::full(&self.shape(), 0.0, Dtype::I1);
        }
        self.ne_tensor(self)
    }

    /// Elementwise infinity (`+inf` or `-inf`) test returning boolean (`I1`) tensor.
    pub fn is_inf(&self) -> Self {
        if !self.dtype().is_float() {
            return Tensor::full(&self.shape(), 0.0, Dtype::I1);
        }
        self.abs().eq_scalar(f64::INFINITY)
    }

    /// Elementwise finiteness test (neither NaN nor infinite) returning boolean (`I1`) tensor.
    pub fn is_finite(&self) -> Self {
        if !self.dtype().is_float() {
            return Tensor::full(&self.shape(), 1.0, Dtype::I1);
        }
        self.abs().lt_scalar(f64::INFINITY)
    }

    /// Replace elements where `mask` (`I1`) is `true` with scalar `value`.
    pub fn masked_fill(&self, mask: &Tensor, value: f64) -> Self {
        let fill = Tensor::constant(value, self.dtype());
        Tensor::where_select(mask, &fill, self)
    }

    fn as_bool(&self) -> Self {
        if self.dtype() == Dtype::I1 {
            self.clone()
        } else {
            self.ne_scalar(0.0)
        }
    }

    /// Elementwise logical AND on boolean (`I1`) tensors (non-boolean inputs are compared `!= 0`).
    pub fn logical_and(&self, other: &Tensor) -> Self {
        self.as_bool().binop("and", &other.as_bool())
    }

    /// Elementwise logical OR on boolean (`I1`) tensors (non-boolean inputs are compared `!= 0`).
    pub fn logical_or(&self, other: &Tensor) -> Self {
        self.as_bool().binop("or", &other.as_bool())
    }

    /// Elementwise logical XOR on boolean (`I1`) tensors (non-boolean inputs are compared `!= 0`).
    pub fn logical_xor(&self, other: &Tensor) -> Self {
        self.as_bool().binop("xor", &other.as_bool())
    }

    /// Elementwise logical NOT on boolean (`I1`) tensors (non-boolean inputs are compared `!= 0`).
    pub fn logical_not(&self) -> Self {
        self.as_bool().unary_op("not")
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

    #[track_caller]
    fn cmp_scalar(&self, dir: &str, scalar: f64) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let c = BVal {
                val: tr.scalar_or_const(scalar, a.val.dtype),
                bdims: 0,
            };
            tr.graph.bcompare(dir, a, c)
        })
    }

    pub fn eq_tensor(&self, other: &Tensor) -> Self {
        self.cmp_op("EQ", other)
    }
    pub fn ne_tensor(&self, other: &Tensor) -> Self {
        self.cmp_op("NE", other)
    }
    pub fn lt(&self, other: &Tensor) -> Self {
        self.cmp_op("LT", other)
    }
    pub fn le(&self, other: &Tensor) -> Self {
        self.cmp_op("LE", other)
    }
    pub fn gt(&self, other: &Tensor) -> Self {
        self.cmp_op("GT", other)
    }
    pub fn ge(&self, other: &Tensor) -> Self {
        self.cmp_op("GE", other)
    }

    pub fn eq_scalar(&self, v: f64) -> Self {
        self.cmp_scalar("EQ", v)
    }
    pub fn ne_scalar(&self, v: f64) -> Self {
        self.cmp_scalar("NE", v)
    }
    pub fn lt_scalar(&self, v: f64) -> Self {
        self.cmp_scalar("LT", v)
    }
    pub fn le_scalar(&self, v: f64) -> Self {
        self.cmp_scalar("LE", v)
    }
    pub fn gt_scalar(&self, v: f64) -> Self {
        self.cmp_scalar("GT", v)
    }
    pub fn ge_scalar(&self, v: f64) -> Self {
        self.cmp_scalar("GE", v)
    }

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
                (
                    BVal {
                        val: av,
                        bdims: a.bdims,
                    },
                    b,
                )
            } else if per_shape(&b).is_empty() {
                let bv = tr.graph.convert(&b.val, a.val.dtype);
                (
                    a,
                    BVal {
                        val: bv,
                        bdims: b.bdims,
                    },
                )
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
            Ok(BVal {
                val,
                bdims: c.bdims,
            })
        })
    }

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

    pub fn sum(&self) -> Self {
        self.reduce_op("add", 0.0, None, false)
    }
    pub fn sum_axis(&self, axis: usize) -> Self {
        self.reduce_op("add", 0.0, Some(&[axis]), false)
    }
    pub fn sum_axes(&self, axes: &[usize]) -> Self {
        self.reduce_op("add", 0.0, Some(axes), false)
    }

    pub fn mean(&self) -> Self {
        self.reduce_op("add", 0.0, None, true)
    }
    pub fn mean_axis(&self, axis: usize) -> Self {
        self.reduce_op("add", 0.0, Some(&[axis]), true)
    }
    pub fn mean_axes(&self, axes: &[usize]) -> Self {
        self.reduce_op("add", 0.0, Some(axes), true)
    }

    pub fn max(&self) -> Self {
        self.reduce_op("maximum", f64::NEG_INFINITY, None, false)
    }
    pub fn max_axis(&self, axis: usize) -> Self {
        self.reduce_op("maximum", f64::NEG_INFINITY, Some(&[axis]), false)
    }

    pub fn min(&self) -> Self {
        self.reduce_op("minimum", f64::INFINITY, None, false)
    }
    pub fn min_axis(&self, axis: usize) -> Self {
        self.reduce_op("minimum", f64::INFINITY, Some(&[axis]), false)
    }

    /// Product of all elements. Differentiable (including when zeros are present).
    pub fn prod(&self) -> Self {
        self.reduce_op("multiply", 1.0, None, false)
    }

    /// Product of elements along `axis`.
    pub fn prod_axis(&self, axis: usize) -> Self {
        self.reduce_op("multiply", 1.0, Some(&[axis]), false)
    }

    /// Product of elements across `axes`.
    pub fn prod_axes(&self, axes: &[usize]) -> Self {
        self.reduce_op("multiply", 1.0, Some(axes), false)
    }

    fn bool_reduce(&self, reducer: &str, init: f64, axes: Option<&[usize]>) -> Self {
        if self.dtype() == Dtype::I1 {
            self.reduce_op(reducer, init, axes, false)
        } else {
            self.ne_scalar(0.0).reduce_op(reducer, init, axes, false)
        }
    }

    /// Logical AND reduction over all elements (returns scalar `I1`).
    pub fn all(&self) -> Self {
        self.bool_reduce("and", 1.0, None)
    }

    /// Logical AND reduction along `axis`.
    pub fn all_axis(&self, axis: usize) -> Self {
        self.bool_reduce("and", 1.0, Some(&[axis]))
    }

    /// Logical OR reduction over all elements (returns scalar `I1`).
    pub fn any(&self) -> Self {
        self.bool_reduce("or", 0.0, None)
    }

    /// Logical OR reduction along `axis`.
    pub fn any_axis(&self, axis: usize) -> Self {
        self.bool_reduce("or", 0.0, Some(&[axis]))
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

    /// Log-softmax along the last axis.
    pub fn log_softmax(&self) -> Self {
        let rank = self.ndim();
        if rank == 0 {
            return Self::from_error(Error::msg("log_softmax needs rank >= 1"));
        }
        self.log_softmax_axis(rank - 1)
    }

    /// Log-softmax along `axis`.
    pub fn log_softmax_axis(&self, axis: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            let per = per_shape(&v);
            if axis >= per.len() {
                return Err(Error::msg(format!(
                    "log_softmax axis {} out of range for shape {:?}",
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
            let ls = tr.graph.unary("log", &s);
            let lsb = tr.graph.broadcast_along(&ls, &shape, kept);
            let val = tr.graph.ewise("subtract", d, lsb)?;
            Ok(BVal {
                val,
                bdims: v.bdims,
            })
        })
    }

    // ------------------------------------------------------------------
    // Linear Algebra & Shape Manipulation
    // ------------------------------------------------------------------

    #[track_caller]
    pub fn matmul(&self, other: &Tensor) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bmatmul(a, b)
        })
    }

    /// Matrix multiplication with an explicit accumulation / output [`Dtype`]
    /// (e.g. `bf16 x bf16 -> f32`, `f8E4M3FN x f8E4M3FN -> f32`, `f4E2M1FN x f4E2M1FN -> f32`).
    #[track_caller]
    pub fn matmul_in(&self, other: &Tensor, out_dtype: Dtype) -> Self {
        let eng = match find_engine(&[self, other]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e.with_location(std::panic::Location::caller())),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let b = tr.lift(other)?;
            tr.graph.bmatmul_in(a, b, out_dtype)
        })
    }
}
