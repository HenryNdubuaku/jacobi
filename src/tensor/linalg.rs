use super::Tensor;
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, FftKind, OpKind, per_shape};
use crate::ir::trace::{find_engine, is_tracing, trace_or_eager, with_active_trace};

impl Tensor {
    // ------------------------------------------------------------------
    // Linear Algebra: Cholesky, Triangular Solve, General Linear Solve
    // ------------------------------------------------------------------

    /// Lower-triangular Cholesky decomposition `L` such that `L @ L^T = self`
    /// for symmetric positive-definite matrices `[..., N, N]`.
    /// Fully differentiable and `vmap`-safe.
    pub fn cholesky(&self) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let raw = trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let per = per_shape(&a);
            if per.len() < 2 || per[per.len() - 2] != per[per.len() - 1] {
                return Err(Error::msg(format!(
                    "cholesky requires square [..., N, N] matrices, got {:?}",
                    per
                )));
            }
            if !a.val.dtype.is_float() {
                return Err(Error::msg(format!(
                    "cholesky requires a floating-point tensor, got {}",
                    a.val.dtype
                )));
            }
            let val = tr.graph.emit(
                OpKind::Cholesky { lower: true },
                vec![a.val.id],
                a.val.shape.clone(),
                a.val.dtype,
            );
            Ok(BVal {
                val,
                bdims: a.bdims,
            })
        });
        raw.tril(0)
    }

    /// Solve the triangular linear system `op(self) @ X = b`, where `self` is lower-triangular
    /// (`lower = true`) or upper-triangular (`lower = false`), and `op(A) = A^T` if `transpose_a`.
    ///
    /// Supports `[..., N, N]` with RHS `b` of shape `[..., N]` or `[..., N, K]`.
    /// Fully differentiable and `vmap`-safe.
    pub fn triangular_solve(&self, b: &Tensor, lower: bool, transpose_a: bool) -> Self {
        let a_shape = self.shape();
        let b_shape = b.shape();
        if a_shape.len() < 2 || a_shape[a_shape.len() - 2] != a_shape[a_shape.len() - 1] {
            return Self::from_error(Error::msg(format!(
                "triangular_solve expects square [..., N, N] matrix, got {:?}",
                a_shape
            )));
        }
        let squeezed_rhs = b_shape.len() + 1 == a_shape.len();
        let b_2d = if squeezed_rhs {
            b.unsqueeze(b_shape.len())
        } else {
            b.clone()
        };
        let eng = match find_engine(&[self, &b_2d]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        let out = trace_or_eager(eng.as_ref(), |tr| {
            let a = tr.lift(self)?;
            let bv = tr.lift(&b_2d)?;
            let pa = per_shape(&a);
            let pb = per_shape(&bv);
            if pa.len() != pb.len() || pa.len() < 2 {
                return Err(Error::msg(format!(
                    "triangular_solve rank mismatch: A {:?} vs B {:?}",
                    pa, pb
                )));
            }
            let n = pa[pa.len() - 1];
            if pb[pb.len() - 2] != n {
                return Err(Error::msg(format!(
                    "triangular_solve dimension mismatch: A {:?} vs B {:?}",
                    pa, pb
                )));
            }
            if pa[..pa.len() - 2] != pb[..pb.len() - 2] {
                return Err(Error::msg(format!(
                    "triangular_solve batch mismatch: A {:?} vs B {:?}",
                    pa, pb
                )));
            }
            let prefix = crate::ir::graph::Graph::batch_prefix(&a, &bv);
            let av = tr.graph.align(&a, &prefix, &pa);
            let b_aligned = tr.graph.align(&bv, &prefix, &pb);
            let val = tr.graph.emit(
                OpKind::TriangularSolve {
                    left_side: true,
                    lower,
                    transpose_a,
                    unit_diagonal: false,
                },
                vec![av.id, b_aligned.id],
                b_aligned.shape.clone(),
                b_aligned.dtype,
            );
            Ok(BVal {
                val,
                bdims: prefix.len(),
            })
        });
        if squeezed_rhs {
            out.squeeze(b_shape.len())
        } else {
            out
        }
    }

    /// Solve `A @ X = b` given a Cholesky factor `self = L` (`L @ L^T = A`).
    pub fn cholesky_solve(&self, b: &Tensor) -> Self {
        let y = self.triangular_solve(b, true, false);
        self.triangular_solve(&y, true, true)
    }

    /// Solve a general linear system `self @ X = b` for square invertible `[..., N, N]` matrices
    /// and RHS `b` of shape `[..., N]` or `[..., N, K]` via Householder QR factorization.
    ///
    /// Numerically stable for arbitrary (including non-symmetric and indefinite) matrices,
    /// fully differentiable, and `vmap`-safe.
    pub fn solve(&self, b: &Tensor) -> Self {
        let a_shape = self.shape();
        let b_shape = b.shape();
        if a_shape.len() < 2 || a_shape[a_shape.len() - 2] != a_shape[a_shape.len() - 1] {
            return Self::from_error(Error::msg(format!(
                "solve expects square [..., N, N] matrix, got {:?}",
                a_shape
            )));
        }
        let rank = a_shape.len();
        let n = a_shape[rank - 1];
        let squeezed_rhs = b_shape.len() + 1 == rank;
        let b_2d = if squeezed_rhs {
            b.unsqueeze(b_shape.len())
        } else {
            b.clone()
        };
        let b2_shape = b_2d.shape();
        if b2_shape.len() != rank
            || b2_shape[rank - 2] != n
            || b2_shape[..rank - 2] != a_shape[..rank - 2]
        {
            return Self::from_error(Error::msg(format!(
                "solve shape mismatch: A {:?} vs B {:?}",
                a_shape, b_shape
            )));
        }
        let k_cols = b2_shape[rank - 1];
        let total_cols = n + k_cols;
        let row_axis = rank - 2;
        let col_axis = rank - 1;

        // Augment [A | B] -> [..., N, N + K] and apply N - 1 Householder reflectors.
        let mut m = Tensor::concat(&[self, &b_2d], col_axis);
        for k in 0..n.saturating_sub(1) {
            let sub = m
                .slice_axis(row_axis, k, n)
                .slice_axis(col_axis, k, total_cols);
            let x = sub.slice_axis(col_axis, 0, 1); // [..., n - k, 1]
            let norm_x = (&x * &x)
                .sum_axis(row_axis)
                .unsqueeze(row_axis)
                .max_scalar(1e-30)
                .sqrt();
            let x0 = x.slice_axis(row_axis, 0, 1); // [..., 1, 1]
            let sign_neg = x0.ge_scalar(0.0);
            let alpha = Tensor::where_select(&sign_neg, &-&norm_x, &norm_x);

            // Build Householder vector v = x with v[0] = x0 - alpha
            let v0 = &x0 - &alpha;
            let v = if n - k > 1 {
                let tail = x.slice_axis(row_axis, 1, n - k);
                Tensor::concat(&[&v0, &tail], row_axis)
            } else {
                v0
            };
            let v_norm2 = (&v * &v).sum_axis(row_axis).unsqueeze(row_axis);
            let nonzero = v_norm2.gt_scalar(1e-30);
            let safe_v2 = v_norm2.max_scalar(1e-30);
            let beta = Tensor::where_select(
                &nonzero,
                &(Tensor::constant(2.0, m.dtype()) / safe_v2),
                &v_norm2.zeros_like(),
            );
            // Reflector update: sub' = sub - beta * v @ (v^T @ sub)
            let mut vt_perm: Vec<usize> = (0..rank).collect();
            vt_perm.swap(row_axis, col_axis);
            let vt = v.permute(&vt_perm); // [..., 1, n - k]
            let vt_sub = vt.matmul(&sub); // [..., 1, total_cols - k]
            let upd = sub - v.matmul(&vt_sub) * beta;

            // Stitch updated bottom-right submatrix back into m
            let right_part = if k > 0 {
                let top_right = m
                    .slice_axis(row_axis, 0, k)
                    .slice_axis(col_axis, k, total_cols);
                Tensor::concat(&[&top_right, &upd], row_axis)
            } else {
                upd
            };
            m = if k > 0 {
                let left_part = m.slice_axis(col_axis, 0, k);
                Tensor::concat(&[&left_part, &right_part], col_axis)
            } else {
                right_part
            };
        }

        let r = m.slice_axis(col_axis, 0, n);
        let qtb = m.slice_axis(col_axis, n, total_cols);
        let sol = r.triangular_solve(&qtb, false, false);
        if squeezed_rhs {
            sol.squeeze(b_shape.len())
        } else {
            sol
        }
    }

    // ------------------------------------------------------------------
    // Fast Fourier Transforms (1D along last axis, real/imag Tensor pairs)
    // ------------------------------------------------------------------

    /// 1D real-to-complex FFT along the last axis (`[..., N] -> ([..., N/2+1], [..., N/2+1])`).
    /// Returns `(real, imag)`. Fully differentiable and `vmap`-safe.
    pub fn rfft(&self) -> (Self, Self) {
        if let Err(e) = find_engine(&[self]) {
            return (Self::from_error(e.clone()), Self::from_error(e));
        }
        if is_tracing() {
            return with_active_trace(|tr| match rfft_in_trace(tr, self) {
                Ok((re, im)) => (tr.wrap(re), tr.wrap(im)),
                Err(err) => {
                    tr.record_error(err);
                    let d1 = tr.dummy();
                    let d2 = tr.dummy();
                    (tr.wrap(d1), tr.wrap(d2))
                }
            })
            .unwrap();
        }
        match crate::transform::eval(|| self.rfft()) {
            Ok(pair) => pair,
            Err(e) => (Self::from_error(e.clone()), Self::from_error(e)),
        }
    }

    /// 1D complex-to-real inverse FFT along the last axis producing a real tensor of length `n`.
    /// Expects `(real, imag)` of shape `[..., n/2 + 1]`. Fully differentiable and `vmap`-safe.
    pub fn irfft(real: &Tensor, imag: &Tensor, n: usize) -> Self {
        let eng = match find_engine(&[real, imag]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let re = tr.lift(real)?;
            let im = tr.lift(imag)?;
            let pre = per_shape(&re);
            let pim = per_shape(&im);
            if pre != pim || pre.is_empty() {
                return Err(Error::msg(format!(
                    "irfft expects matching non-scalar real/imag shapes, got {:?} vs {:?}",
                    pre, pim
                )));
            }
            if n == 0 || pre[pre.len() - 1] != n / 2 + 1 {
                return Err(Error::msg(format!(
                    "irfft length {} requires last dim {}, got {}",
                    n,
                    n / 2 + 1,
                    pre[pre.len() - 1]
                )));
            }
            if re.val.dtype != im.val.dtype || !re.val.dtype.is_float() {
                return Err(Error::msg(format!(
                    "irfft requires matching float dtypes, got {} vs {}",
                    re.val.dtype, im.val.dtype
                )));
            }
            let prefix = crate::ir::graph::Graph::batch_prefix(&re, &im);
            let rev = tr.graph.align(&re, &prefix, &pre);
            let imv = tr.graph.align(&im, &prefix, &pim);
            let mut out_shape = rev.shape.clone();
            *out_shape.last_mut().unwrap() = n;
            let val = tr.graph.emit(
                OpKind::Fft {
                    kind: FftKind::Irfft,
                    length: n,
                },
                vec![rev.id, imv.id],
                out_shape,
                rev.dtype,
            );
            Ok(BVal {
                val,
                bdims: prefix.len(),
            })
        })
    }

    /// 1D complex-to-complex FFT along the last axis (`([..., N], [..., N]) -> ([..., N], [..., N])`).
    /// Fully differentiable and `vmap`-safe.
    pub fn fft(real: &Tensor, imag: &Tensor) -> (Self, Self) {
        complex_fft_pair(real, imag, FftKind::Fft)
    }

    /// 1D complex-to-complex inverse FFT along the last axis (`([..., N], [..., N]) -> ([..., N], [..., N])`).
    /// Fully differentiable and `vmap`-safe.
    pub fn ifft(real: &Tensor, imag: &Tensor) -> (Self, Self) {
        complex_fft_pair(real, imag, FftKind::Ifft)
    }
}

fn rfft_in_trace(tr: &mut crate::ir::trace::ActiveTrace, x: &Tensor) -> Result<(BVal, BVal)> {
    let v = tr.lift(x)?;
    let per = per_shape(&v);
    if per.is_empty() {
        return Err(Error::msg("rfft expects rank >= 1"));
    }
    if !v.val.dtype.is_float() {
        return Err(Error::msg(format!(
            "rfft requires floating-point tensor, got {}",
            v.val.dtype
        )));
    }
    let n = *per.last().unwrap();
    if n == 0 {
        return Err(Error::msg("rfft requires non-empty last axis"));
    }
    let mut out_shape = v.val.shape.clone();
    *out_shape.last_mut().unwrap() = n / 2 + 1;
    let f = tr.graph.emit(
        OpKind::Fft {
            kind: FftKind::Rfft,
            length: n,
        },
        vec![v.val.id],
        out_shape.clone(),
        v.val.dtype,
    );
    let re = tr
        .graph
        .emit(OpKind::Proj(0), vec![f.id], out_shape.clone(), v.val.dtype);
    let im = tr
        .graph
        .emit(OpKind::Proj(1), vec![f.id], out_shape, v.val.dtype);
    Ok((
        BVal {
            val: re,
            bdims: v.bdims,
        },
        BVal {
            val: im,
            bdims: v.bdims,
        },
    ))
}

fn complex_fft_pair(real: &Tensor, imag: &Tensor, kind: FftKind) -> (Tensor, Tensor) {
    if let Err(e) = find_engine(&[real, imag]) {
        return (Tensor::from_error(e.clone()), Tensor::from_error(e));
    }
    if is_tracing() {
        return with_active_trace(|tr| match complex_fft_in_trace(tr, real, imag, kind) {
            Ok((re, im)) => (tr.wrap(re), tr.wrap(im)),
            Err(err) => {
                tr.record_error(err);
                let d1 = tr.dummy();
                let d2 = tr.dummy();
                (tr.wrap(d1), tr.wrap(d2))
            }
        })
        .unwrap();
    }
    match crate::transform::eval(|| complex_fft_pair(real, imag, kind)) {
        Ok(pair) => pair,
        Err(e) => (Tensor::from_error(e.clone()), Tensor::from_error(e)),
    }
}

fn complex_fft_in_trace(
    tr: &mut crate::ir::trace::ActiveTrace,
    real: &Tensor,
    imag: &Tensor,
    kind: FftKind,
) -> Result<(BVal, BVal)> {
    let re = tr.lift(real)?;
    let im = tr.lift(imag)?;
    let pre = per_shape(&re);
    let pim = per_shape(&im);
    if pre != pim || pre.is_empty() {
        return Err(Error::msg(format!(
            "fft/ifft expects matching non-scalar real/imag shapes, got {:?} vs {:?}",
            pre, pim
        )));
    }
    if re.val.dtype != im.val.dtype || !re.val.dtype.is_float() {
        return Err(Error::msg(format!(
            "fft/ifft requires matching float dtypes, got {} vs {}",
            re.val.dtype, im.val.dtype
        )));
    }
    let n = *pre.last().unwrap();
    if n == 0 {
        return Err(Error::msg("fft/ifft requires non-empty last axis"));
    }
    let prefix = crate::ir::graph::Graph::batch_prefix(&re, &im);
    let rev = tr.graph.align(&re, &prefix, &pre);
    let imv = tr.graph.align(&im, &prefix, &pim);
    let shape = rev.shape.clone();
    let f = tr.graph.emit(
        OpKind::Fft { kind, length: n },
        vec![rev.id, imv.id],
        shape.clone(),
        rev.dtype,
    );
    let out_re = tr
        .graph
        .emit(OpKind::Proj(0), vec![f.id], shape.clone(), rev.dtype);
    let out_im = tr.graph.emit(OpKind::Proj(1), vec![f.id], shape, rev.dtype);
    Ok((
        BVal {
            val: out_re,
            bdims: prefix.len(),
        },
        BVal {
            val: out_im,
            bdims: prefix.len(),
        },
    ))
}
