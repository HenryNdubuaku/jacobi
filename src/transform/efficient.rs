//! Memory-efficient low-rank gradient factorization ([`EfficientGrad`], [`FactoredTensor`]).
//!
//! Projects 2D+ parameter gradients into a low-rank orthonormal subspace via randomized/warm-started
//! power iteration, dramatically shrinking gradient and optimizer-state memory.

use std::marker::PhantomData;

use jacobi_macros::module;

use super::{eval, value_and_grad};
use crate::ir::graph::Dtype;
use crate::ir::trace::is_tracing;
use crate::module::{Module, leaves, unflatten};
use crate::tensor::Tensor;

/// Configuration controlling low-rank gradient factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EfficientGradConfig {
    /// Target low-rank projection dimension `r`.
    pub rank: usize,

    /// Number of subspace power iterations per factorization step (default `1`).
    pub power_iters: usize,

    /// Minimum trailing matrix side length required before a leaf is factorized.
    pub min_dim: usize,
}

impl EfficientGradConfig {
    /// Creates a config with target `rank`, `power_iters = 1`, and `min_dim = 2 * rank`.
    pub fn new(rank: usize) -> Self {
        Self {
            rank,
            power_iters: 1,
            min_dim: rank.saturating_mul(2),
        }
    }

    /// Sets the number of power iterations used to refine the projection basis.
    pub fn power_iters(mut self, iters: usize) -> Self {
        self.power_iters = iters;
        self
    }

    /// Sets the minimum matrix dimension threshold for low-rank factorization.
    pub fn min_dim(mut self, min_dim: usize) -> Self {
        self.min_dim = min_dim;
        self
    }
}

/// Either a dense gradient tensor (`right == None`) or a low-rank product `left @ right`.
#[module]
#[derive(Debug, Clone)]
pub struct FactoredTensor {
    /// Dense tensor when unfactored, or left factor `[..., M, r]` when factored.
    pub left: Tensor,

    /// Optional right factor `[..., r, N]` when stored in low-rank form.
    pub right: Option<Tensor>,

    /// Indicates whether the orthonormal basis sits in `right` (`true`) or `left` (`false`).
    pub basis_on_right: bool,
}

impl FactoredTensor {
    /// Wraps a full-rank dense tensor without factorization.
    pub fn dense(t: Tensor) -> Self {
        Self {
            left: t,
            right: None,
            basis_on_right: false,
        }
    }

    /// Returns `true` if this tensor is stored as a low-rank pair `(left, right)`.
    pub fn is_low_rank(&self) -> bool {
        self.right.is_some()
    }

    /// Returns the logical dense shape represented by this tensor.
    pub fn shape(&self) -> Vec<usize> {
        match &self.right {
            None => self.left.shape(),
            Some(r) => {
                let mut s = self.left.shape();
                let nd = s.len();
                s[nd - 1] = r.shape()[nd - 1];
                s
            }
        }
    }

    /// Returns the factorization rank `r`, or `None` if stored densely.
    pub fn rank(&self) -> Option<usize> {
        self.right.as_ref().map(|r| r.shape()[r.ndim() - 2])
    }

    /// Materializes the dense tensor (`left @ right` when factored).
    pub fn to_dense(&self) -> Tensor {
        match &self.right {
            None => self.left.clone(),
            Some(r) => self.left.matmul(r),
        }
    }

    /// Returns the current storage footprint in bytes.
    pub fn byte_size(&self) -> usize {
        let l = self.left.numel() * self.left.dtype().byte_size();
        let r = self
            .right
            .as_ref()
            .map_or(0, |t| t.numel() * t.dtype().byte_size());
        l + r
    }

    /// Returns the byte size of the equivalent unfactored dense tensor.
    pub fn dense_byte_size(&self) -> usize {
        let numel: usize = self.shape().iter().product::<usize>().max(1);
        numel * self.left.dtype().byte_size()
    }

    /// Scales the represented tensor by `factor` without materializing the dense product.
    pub fn scale(&self, factor: f64) -> Self {
        match &self.right {
            None => Self::dense(&self.left * factor),
            Some(r) => {
                if self.basis_on_right {
                    Self {
                        left: &self.left * factor,
                        right: Some(r.clone()),
                        basis_on_right: true,
                    }
                } else {
                    Self {
                        left: self.left.clone(),
                        right: Some(r * factor),
                        basis_on_right: false,
                    }
                }
            }
        }
    }
}

/// Low-rank factored gradients corresponding leaf-for-leaf to a [`Module`] `M`.
#[module]
#[derive(Debug, Clone)]
pub struct EfficientGrad<M> {
    /// Factored or dense gradient leaves matching `M`'s traversal order.
    pub leaves: Vec<FactoredTensor>,
    /// Configured target factorization rank.
    pub rank: usize,
    _marker: PhantomData<M>,
}

impl<M: Module> EfficientGrad<M> {
    /// Constructs an `EfficientGrad` from precomputed factored `leaves` and target `rank`.
    pub fn from_leaves(leaves: Vec<FactoredTensor>, rank: usize) -> Self {
        Self {
            leaves,
            rank,
            _marker: PhantomData,
        }
    }

    /// Expands all leaves to dense tensors and unflattens them into `M`'s structure.
    pub fn to_dense(&self, template: &M) -> M {
        let dense: Vec<Tensor> = self.leaves.iter().map(FactoredTensor::to_dense).collect();
        unflatten(template, &dense).expect("efficient_grad template structure match")
    }

    /// Returns total factored storage size in bytes across all leaves.
    pub fn memory_bytes(&self) -> usize {
        self.leaves.iter().map(FactoredTensor::byte_size).sum()
    }

    /// Returns the equivalent unfactored dense gradient size in bytes.
    pub fn dense_memory_bytes(&self) -> usize {
        self.leaves
            .iter()
            .map(FactoredTensor::dense_byte_size)
            .sum()
    }

    /// Returns `dense_memory_bytes / memory_bytes`.
    pub fn compression_ratio(&self) -> f64 {
        let eff = self.memory_bytes().max(1) as f64;
        self.dense_memory_bytes() as f64 / eff
    }

    /// Scales every factored leaf by `factor`.
    pub fn scale(&self, factor: f64) -> Self {
        Self {
            leaves: self.leaves.iter().map(|l| l.scale(factor)).collect(),
            rank: self.rank,
            _marker: PhantomData,
        }
    }

    /// Accumulates `other` into `self` by projecting `other` onto `self`'s orthonormal basis
    /// (for low-rank gradient accumulation without expanding to dense).
    pub fn add_in_subspace(&self, other: &Self) -> Self {
        let leaves = self
            .leaves
            .iter()
            .zip(&other.leaves)
            .map(|(a, b)| match (&a.right, &b.right) {
                (None, None) => FactoredTensor::dense(&a.left + &b.left),
                (Some(ar), Some(br)) if a.basis_on_right == b.basis_on_right => {
                    if !a.basis_on_right {
                        let c = transpose_last2(&a.left).matmul(&b.left);
                        FactoredTensor {
                            left: a.left.clone(),
                            right: Some(ar + c.matmul(br)),
                            basis_on_right: false,
                        }
                    } else {
                        let c = br.matmul(&transpose_last2(ar));
                        FactoredTensor {
                            left: &a.left + b.left.matmul(&c),
                            right: Some(ar.clone()),
                            basis_on_right: true,
                        }
                    }
                }
                _ => FactoredTensor::dense(a.to_dense() + b.to_dense()),
            })
            .collect();
        Self {
            leaves,
            rank: self.rank,
            _marker: PhantomData,
        }
    }
}

pub(crate) fn transpose_last2(t: &Tensor) -> Tensor {
    let nd = t.ndim();
    if nd <= 2 {
        t.transpose()
    } else {
        let mut perm: Vec<usize> = (0..nd).collect();
        perm.swap(nd - 2, nd - 1);
        t.permute(&perm)
    }
}

pub(crate) fn append_dims(batch: &[usize], m: usize, n: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(batch.len() + 2);
    out.extend_from_slice(batch);
    out.push(m);
    out.push(n);
    out
}

pub(crate) fn efficient_sketch_basis(rows: usize, cols: usize, dtype: Dtype) -> Tensor {
    let raw = deterministic_sketch(rows, cols, dtype);
    orthonormalize_columns(&raw)
}

pub(crate) fn efficient_sketch_basis_batched(
    batch: &[usize],
    rows: usize,
    cols: usize,
    dtype: Dtype,
) -> Tensor {
    let q = efficient_sketch_basis(rows, cols, dtype);
    if batch.is_empty() {
        q
    } else {
        let ones = vec![1usize; batch.len()];
        q.reshape(&append_dims(&ones, rows, cols))
            .broadcast_to(&append_dims(batch, rows, cols))
    }
}

pub(crate) fn deterministic_sketch(rows: usize, cols: usize, dtype: Dtype) -> Tensor {
    let i = Tensor::arange(0.0, rows as f64, 1.0).reshape(&[rows, 1]);
    let j = Tensor::arange(0.0, cols as f64, 1.0).reshape(&[1, cols]);
    let scale = (2.0 / (rows.max(1) as f64)).sqrt();
    let freq = std::f64::consts::PI / (rows.max(1) as f64);
    let angle = (i + 0.5).matmul(&(j + 1.0)) * freq;
    let s = angle.cos() * scale;
    if dtype == Dtype::F32 {
        s
    } else {
        s.cast(dtype)
    }
}

pub(crate) fn orthonormalize_columns(y: &Tensor) -> Tensor {
    let orig_dtype = y.dtype();
    let y32 = if orig_dtype == Dtype::F32 {
        y.clone()
    } else {
        y.cast(Dtype::F32)
    };
    let shape = y32.shape();
    let nd = shape.len();
    let norm = if nd <= 2 {
        (&y32 * &y32).sum().sqrt() + 1e-7
    } else {
        let batch = &shape[..nd - 2];
        (&y32 * &y32)
            .sum_axes(&[nd - 2, nd - 1])
            .reshape(&append_dims(batch, 1, 1))
            .sqrt()
            + 1e-7
    };
    let mut x = &y32 / norm;

    const A: f64 = 3.4445;
    const B: f64 = -4.7750;
    const C: f64 = 2.0315;
    for _ in 0..3 {
        let gram = transpose_last2(&x).matmul(&x);
        let gram2 = gram.matmul(&gram);
        x = &x * A + x.matmul(&(&gram * B + &gram2 * C));
    }

    for _ in 0..3 {
        let gram = transpose_last2(&x).matmul(&x);
        x = &x * 1.5 - x.matmul(&gram) * 0.5;
    }
    if orig_dtype == Dtype::F32 {
        x
    } else {
        x.cast(orig_dtype)
    }
}

pub(crate) fn state_dtype(param_dtype: Dtype) -> Dtype {
    if param_dtype.is_fp8_or_fp4() {
        Dtype::BF16
    } else {
        param_dtype
    }
}

pub(crate) fn should_factorize(shape: &[usize], dtype: Dtype, cfg: EfficientGradConfig) -> bool {
    if shape.len() < 2 || !dtype.is_float() || cfg.rank == 0 {
        return false;
    }
    let nd = shape.len();
    let (m, n) = (shape[nd - 2], shape[nd - 1]);
    let min_side = m.min(n);
    min_side >= cfg.min_dim.max(cfg.rank + 1) && (m + n) * cfg.rank < m * n
}

fn pmean_over_axes(t: &Tensor, axes: &[&str]) -> Tensor {
    let mut cur = t.clone();
    for &ax in axes {
        cur = crate::transform::pmean_axis(&cur, ax);
    }
    cur
}

pub(crate) fn factorize_grad_tensor(
    g: &Tensor,
    cfg: EfficientGradConfig,
    warm_basis: Option<&Tensor>,
) -> FactoredTensor {
    factorize_grad_tensor_axes(g, cfg, warm_basis, &[])
}

fn decode_grad_slice(gl: Tensor, work_dt: Dtype) -> Tensor {
    if gl.dtype() == Dtype::F8E5M2 {
        gl.cast(work_dt) * crate::ir::grad::FP8_GRAD_INV_SCALE
    } else if gl.dtype() == work_dt {
        gl
    } else {
        gl.cast(work_dt)
    }
}

pub(crate) fn factorize_grad_tensor_axes(
    g: &Tensor,
    cfg: EfficientGradConfig,
    warm_basis: Option<&Tensor>,
    sync_axes: &[&str],
) -> FactoredTensor {
    let shape = g.shape();
    if !should_factorize(&shape, g.dtype(), cfg) {
        let gd = decode_grad_slice(g.clone(), state_dtype(g.dtype()));
        return FactoredTensor::dense(pmean_over_axes(&gd, sync_axes));
    }
    let work_dt = state_dtype(g.dtype());
    let nd = shape.len();
    let batch = &shape[..nd - 2];
    let (m, n) = (shape[nd - 2], shape[nd - 1]);
    let r = cfg.rank;
    let basis_on_right = m > n;
    let small = m.min(n);
    let large = m.max(n);

    if nd >= 3 && g.numel() >= 67_108_864 {
        let l_dim0 = shape[0];
        let y_shape = append_dims(batch, small, r);
        let y_init = Tensor::full(&y_shape, 0.0, work_dt);
        let g_ref1 = g.clone();
        let wb_opt = warm_basis.cloned();
        let mut y = crate::transform::for_loop(l_dim0, y_init, move |idx, y_acc| {
            let gl = g_ref1.dynamic_slice(&idx, 1);
            let gl_w = decode_grad_slice(gl, work_dt);
            let mat_l = if basis_on_right {
                transpose_last2(&gl_w)
            } else {
                gl_w
            };
            let mut y_l = if let Some(ref q_prev) = wb_opt {
                let qp_l = q_prev.dynamic_slice(&idx, 1);
                let q_small = if basis_on_right {
                    transpose_last2(&qp_l)
                } else {
                    qp_l
                };
                let z = transpose_last2(&mat_l).matmul(&q_small);
                mat_l.matmul(&z)
            } else {
                let omega2d = deterministic_sketch(large, r, work_dt);
                let mut slice_batch = vec![1usize];
                slice_batch.extend_from_slice(&batch[1..]);
                let ones = vec![1usize; slice_batch.len()];
                let omega = omega2d
                    .reshape(&append_dims(&ones, large, r))
                    .broadcast_to(&append_dims(&slice_batch, large, r));
                let mut y0 = mat_l.matmul(&omega);
                for _ in 0..cfg.power_iters {
                    let z = transpose_last2(&mat_l).matmul(&y0);
                    y0 = mat_l.matmul(&z);
                }
                y0
            };
            if wb_opt.is_some() && cfg.power_iters > 1 {
                for _ in 1..cfg.power_iters {
                    let z = transpose_last2(&mat_l).matmul(&y_l);
                    y_l = mat_l.matmul(&z);
                }
            }
            y_acc.dynamic_update_slice_axis(&y_l, 0, &idx)
        });
        if !sync_axes.is_empty() {
            y = pmean_over_axes(&y, sync_axes);
        }
        let q = orthonormalize_columns(&y);
        let proj_shape = append_dims(batch, r, large);
        let proj_init = Tensor::full(&proj_shape, 0.0, work_dt);
        let g_ref2 = g.clone();
        let q_ref = q.clone();
        let mut proj = crate::transform::for_loop(l_dim0, proj_init, move |idx, p_acc| {
            let gl = g_ref2.dynamic_slice(&idx, 1);
            let gl_w = decode_grad_slice(gl, work_dt);
            let mat_l = if basis_on_right {
                transpose_last2(&gl_w)
            } else {
                gl_w
            };
            let q_l = q_ref.dynamic_slice(&idx, 1);
            let proj_l = transpose_last2(&q_l).matmul(&mat_l);
            p_acc.dynamic_update_slice_axis(&proj_l, 0, &idx)
        });
        if !sync_axes.is_empty() {
            proj = pmean_over_axes(&proj, sync_axes);
        }
        return if basis_on_right {
            FactoredTensor {
                left: transpose_last2(&proj),
                right: Some(transpose_last2(&q)),
                basis_on_right: true,
            }
        } else {
            FactoredTensor {
                left: q,
                right: Some(proj),
                basis_on_right: false,
            }
        };
    }

    let g_work = decode_grad_slice(g.clone(), work_dt);
    let g = &g_work;

    let mat = if basis_on_right {
        transpose_last2(g)
    } else {
        g.clone()
    };

    let mut y = if let Some(q_prev) = warm_basis {
        let q_small = if basis_on_right {
            transpose_last2(q_prev)
        } else {
            q_prev.clone()
        };
        let q_small = if q_small.dtype() != mat.dtype() {
            q_small.cast(mat.dtype())
        } else {
            q_small
        };
        let z = transpose_last2(&mat).matmul(&q_small);
        mat.matmul(&z)
    } else {
        let omega2d = deterministic_sketch(large, r, g.dtype());
        let omega = if batch.is_empty() {
            omega2d
        } else {
            let ones = vec![1usize; batch.len()];
            omega2d
                .reshape(&append_dims(&ones, large, r))
                .broadcast_to(&append_dims(batch, large, r))
        };
        let mut y0 = mat.matmul(&omega);
        for _ in 0..cfg.power_iters {
            let z = transpose_last2(&mat).matmul(&y0);
            y0 = mat.matmul(&z);
        }
        y0
    };

    if warm_basis.is_some() && cfg.power_iters > 1 {
        for _ in 1..cfg.power_iters {
            let z = transpose_last2(&mat).matmul(&y);
            y = mat.matmul(&z);
        }
    }

    if !sync_axes.is_empty() {
        y = pmean_over_axes(&y, sync_axes);
    }
    let q = orthonormalize_columns(&y);

    let mut proj = transpose_last2(&q).matmul(&mat);
    if !sync_axes.is_empty() {
        proj = pmean_over_axes(&proj, sync_axes);
    }

    if basis_on_right {
        FactoredTensor {
            left: transpose_last2(&proj),
            right: Some(transpose_last2(&q)),
            basis_on_right: true,
        }
    } else {
        FactoredTensor {
            left: q,
            right: Some(proj),
            basis_on_right: false,
        }
    }
}

/// Evaluates `f(params)` and returns `(loss, factored_grads)` using rank-`rank` factorization.
pub fn value_and_efficient_grad<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    rank: usize,
) -> (Tensor, EfficientGrad<P>) {
    value_and_efficient_grad_with(f, params, EfficientGradConfig::new(rank))
}

/// Computes only the rank-`rank` factored gradients of `f` at `params`.
pub fn efficient_grad<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    rank: usize,
) -> EfficientGrad<P> {
    value_and_efficient_grad(f, params, rank).1
}

/// Evaluates `f(params)` and returns `(loss, factored_grads)` configured by `cfg`.
pub fn value_and_efficient_grad_with<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    cfg: EfficientGradConfig,
) -> (Tensor, EfficientGrad<P>) {
    let run = || {
        let (loss, dense_grads) =
            crate::ir::grad::with_deferred_fp8_grad_unscale(|| value_and_grad(&f, params));
        let factored: Vec<FactoredTensor> = leaves(&dense_grads)
            .iter()
            .map(|g| factorize_grad_tensor(g, cfg, None))
            .collect();
        (loss, EfficientGrad::from_leaves(factored, cfg.rank))
    };
    if !is_tracing() {
        match eval(run) {
            Ok(pair) => pair,
            Err(e) => {
                let err_leaves: Vec<FactoredTensor> = leaves(params)
                    .iter()
                    .map(|_| FactoredTensor::dense(Tensor::from_error(e.clone())))
                    .collect();
                (
                    Tensor::from_error(e),
                    EfficientGrad::from_leaves(err_leaves, cfg.rank),
                )
            }
        }
    } else {
        run()
    }
}

/// Computes only the factored gradients of `f` at `params` configured by `cfg`.
pub fn efficient_grad_with<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    cfg: EfficientGradConfig,
) -> EfficientGrad<P> {
    value_and_efficient_grad_with(f, params, cfg).1
}

/// Evaluates `f(params)` and factorizes gradients warm-started from previous orthonormal `bases`.
pub fn value_and_efficient_grad_warm<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    bases: &[Option<Tensor>],
    cfg: EfficientGradConfig,
) -> (Tensor, EfficientGrad<P>) {
    value_and_efficient_grad_warm_axes(f, params, bases, cfg, &[], &[])
}

pub(crate) fn value_and_efficient_grad_warm_axes<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    bases: &[Option<Tensor>],
    cfg: EfficientGradConfig,
    loss_axes: &[&str],
    leaf_axes: &[Vec<&str>],
) -> (Tensor, EfficientGrad<P>) {
    let run = || {
        let (mut loss, dense_grads) =
            crate::ir::grad::with_deferred_fp8_grad_unscale(|| value_and_grad(&f, params));
        loss = pmean_over_axes(&loss, loss_axes);
        let factored: Vec<FactoredTensor> = leaves(&dense_grads)
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let wb = bases.get(i).and_then(|o| o.as_ref());
                let axes = leaf_axes.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
                factorize_grad_tensor_axes(g, cfg, wb, axes)
            })
            .collect();
        (loss, EfficientGrad::from_leaves(factored, cfg.rank))
    };
    if !is_tracing() {
        match eval(run) {
            Ok(pair) => pair,
            Err(e) => {
                let err_leaves: Vec<FactoredTensor> = leaves(params)
                    .iter()
                    .map(|_| FactoredTensor::dense(Tensor::from_error(e.clone())))
                    .collect();
                (
                    Tensor::from_error(e),
                    EfficientGrad::from_leaves(err_leaves, cfg.rank),
                )
            }
        }
    } else {
        run()
    }
}

pub(crate) fn project_grad_tensor_axes(
    g: &Tensor,
    cfg: EfficientGradConfig,
    q_prev: Option<&Tensor>,
    sync_axes: &[&str],
) -> FactoredTensor {
    let shape = g.shape();
    if !should_factorize(&shape, g.dtype(), cfg) {
        let gd = decode_grad_slice(g.clone(), state_dtype(g.dtype()));
        return FactoredTensor::dense(pmean_over_axes(&gd, sync_axes));
    }
    let Some(basis) = q_prev else {
        return factorize_grad_tensor_axes(g, cfg, None, sync_axes);
    };
    let work_dt = state_dtype(g.dtype());
    let basis_w = if basis.dtype() != work_dt {
        basis.cast(work_dt)
    } else {
        basis.clone()
    };
    let nd = shape.len();
    let (m, n) = (shape[nd - 2], shape[nd - 1]);
    let basis_on_right = m > n;
    let stream_axis0 = nd >= 3 && g.numel() >= 67_108_864;
    if basis_on_right {
        let mut left = if stream_axis0 {
            let l_dim0 = shape[0];
            let r_dim = basis_w.shape()[nd - 2];
            let mut out_shape = shape.clone();
            out_shape[nd - 1] = r_dim;
            let init = Tensor::full(&out_shape, 0.0, work_dt);
            let g_ref = g.clone();
            let b_ref = basis_w.clone();
            crate::transform::for_loop(l_dim0, init, move |idx, acc| {
                let gl = g_ref.dynamic_slice(&idx, 1);
                let gl_w = decode_grad_slice(gl, work_dt);
                let bl = b_ref.dynamic_slice(&idx, 1);
                let proj_l = gl_w.matmul(&transpose_last2(&bl));
                acc.dynamic_update_slice_axis(&proj_l, 0, &idx)
            })
        } else {
            let g_work = decode_grad_slice(g.clone(), work_dt);
            g_work.matmul(&transpose_last2(&basis_w))
        };
        if !sync_axes.is_empty() {
            left = pmean_over_axes(&left, sync_axes);
        }
        FactoredTensor {
            left,
            right: Some(basis_w),
            basis_on_right: true,
        }
    } else {
        let mut right = if stream_axis0 {
            let l_dim0 = shape[0];
            let r_dim = basis_w.shape()[nd - 1];
            let mut out_shape = shape.clone();
            out_shape[nd - 2] = r_dim;
            let init = Tensor::full(&out_shape, 0.0, work_dt);
            let g_ref = g.clone();
            let b_ref = basis_w.clone();
            crate::transform::for_loop(l_dim0, init, move |idx, acc| {
                let gl = g_ref.dynamic_slice(&idx, 1);
                let gl_w = decode_grad_slice(gl, work_dt);
                let bl = b_ref.dynamic_slice(&idx, 1);
                let proj_l = transpose_last2(&bl).matmul(&gl_w);
                acc.dynamic_update_slice_axis(&proj_l, 0, &idx)
            })
        } else {
            let g_work = decode_grad_slice(g.clone(), work_dt);
            transpose_last2(&basis_w).matmul(&g_work)
        };
        if !sync_axes.is_empty() {
            right = pmean_over_axes(&right, sync_axes);
        }
        FactoredTensor {
            left: basis_w,
            right: Some(right),
            basis_on_right: false,
        }
    }
}

pub(crate) fn value_and_efficient_grad_periodic_axes<P: Module>(
    f: impl Fn(P) -> Tensor,
    params: &P,
    bases: &[Option<Tensor>],
    should_refresh: &Tensor,
    cfg: EfficientGradConfig,
    loss_axes: &[&str],
    leaf_axes: &[Vec<&str>],
) -> (Tensor, EfficientGrad<P>) {
    let run = || {
        let (mut loss, dense_grads) =
            crate::ir::grad::with_deferred_fp8_grad_unscale(|| value_and_grad(&f, params));
        loss = pmean_over_axes(&loss, loss_axes);
        let d_leaves = leaves(&dense_grads);

        let factored_leaves: Vec<FactoredTensor> = d_leaves
            .into_iter()
            .enumerate()
            .map(|(i, g)| {
                let wb = bases.get(i).and_then(|o| o.as_ref());
                let axes = leaf_axes.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
                if !should_factorize(&g.shape(), g.dtype(), cfg) {
                    let dt = state_dtype(g.dtype());
                    let gd = decode_grad_slice(g, dt);
                    return FactoredTensor::dense(pmean_over_axes(&gd, axes));
                }
                match wb {
                    Some(basis) => crate::transform::cond(
                        should_refresh,
                        &(g, basis.clone()),
                        |(g_in, b_in)| factorize_grad_tensor_axes(&g_in, cfg, Some(&b_in), axes),
                        |(g_in, b_in)| project_grad_tensor_axes(&g_in, cfg, Some(&b_in), axes),
                    ),
                    None => factorize_grad_tensor_axes(&g, cfg, None, axes),
                }
            })
            .collect();
        (loss, EfficientGrad::from_leaves(factored_leaves, cfg.rank))
    };
    if !is_tracing() {
        match eval(run) {
            Ok(pair) => pair,
            Err(e) => {
                let err_leaves: Vec<FactoredTensor> = leaves(params)
                    .iter()
                    .map(|_| FactoredTensor::dense(Tensor::from_error(e.clone())))
                    .collect();
                (
                    Tensor::from_error(e),
                    EfficientGrad::from_leaves(err_leaves, cfg.rank),
                )
            }
        }
    } else {
        run()
    }
}
