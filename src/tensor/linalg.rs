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

    /// Matrix inverse `A^{-1}` for square invertible `[..., N, N]` matrices via Householder QR.
    /// Fully differentiable and `vmap`-safe.
    pub fn inv(&self) -> Self {
        let shape = self.shape();
        if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
            return Self::from_error(Error::msg(format!(
                "inv expects square [..., N, N] matrix, got {:?}",
                shape
            )));
        }
        let n = shape[shape.len() - 1];
        let eye = Tensor::eye(n).cast(self.dtype());
        let rhs = if shape.len() == 2 {
            eye
        } else {
            eye.broadcast_to(&shape)
        };
        self.solve(&rhs)
    }

    /// Reduced Householder QR decomposition `(Q, R)` for `[..., M, N]` (`M >= N`),
    /// where `Q` has shape `[..., M, N]` with orthonormal columns and `R` has shape
    /// `[..., N, N]` upper-triangular such that `Q @ R = self`.
    /// Fully differentiable and `vmap`-safe.
    pub fn qr(&self) -> (Self, Self) {
        let shape = self.shape();
        if shape.len() < 2 {
            let err = Error::msg(format!("qr expects rank >= 2, got {:?}", shape));
            return (Self::from_error(err.clone()), Self::from_error(err));
        }
        let rank = shape.len();
        let m_rows = shape[rank - 2];
        let n_cols = shape[rank - 1];
        if m_rows < n_cols {
            let err = Error::msg(format!(
                "qr expects M >= N (tall or square), got {:?}",
                shape
            ));
            return (Self::from_error(err.clone()), Self::from_error(err));
        }
        let row_axis = rank - 2;
        let col_axis = rank - 1;
        let dtype = self.dtype();
        let mut r = self.clone();
        let eye_m = Tensor::eye(m_rows).cast(dtype);
        let mut q_shape = shape[..rank - 2].to_vec();
        q_shape.push(m_rows);
        q_shape.push(m_rows);
        let mut q = if rank == 2 {
            eye_m
        } else {
            eye_m.broadcast_to(&q_shape)
        };
        let steps = n_cols.min(m_rows.saturating_sub(1));
        for k in 0..steps {
            let sub = r
                .slice_axis(row_axis, k, m_rows)
                .slice_axis(col_axis, k, n_cols);
            let x = sub.slice_axis(col_axis, 0, 1); // [..., m - k, 1]
            let norm_x = (&x * &x)
                .sum_axis(row_axis)
                .unsqueeze(row_axis)
                .max_scalar(1e-30)
                .sqrt();
            let x0 = x.slice_axis(row_axis, 0, 1);
            let sign_neg = x0.ge_scalar(0.0);
            let alpha = Tensor::where_select(&sign_neg, &-&norm_x, &norm_x);
            let v0 = &x0 - &alpha;
            let v = if m_rows - k > 1 {
                let tail = x.slice_axis(row_axis, 1, m_rows - k);
                Tensor::concat(&[&v0, &tail], row_axis)
            } else {
                v0
            };
            let v_norm2 = (&v * &v).sum_axis(row_axis).unsqueeze(row_axis);
            let nonzero = v_norm2.gt_scalar(1e-30);
            let safe_v2 = v_norm2.max_scalar(1e-30);
            let beta = Tensor::where_select(
                &nonzero,
                &(Tensor::constant(2.0, dtype) / safe_v2),
                &v_norm2.zeros_like(),
            );
            let mut vt_perm: Vec<usize> = (0..rank).collect();
            vt_perm.swap(row_axis, col_axis);
            let vt = v.permute(&vt_perm); // [..., 1, m - k]
            let vt_sub = vt.matmul(&sub);
            let upd = sub - v.matmul(&vt_sub) * &beta;
            let right_part = if k > 0 {
                let top_right = r
                    .slice_axis(row_axis, 0, k)
                    .slice_axis(col_axis, k, n_cols);
                Tensor::concat(&[&top_right, &upd], row_axis)
            } else {
                upd
            };
            r = if k > 0 {
                let left_part = r.slice_axis(col_axis, 0, k);
                Tensor::concat(&[&left_part, &right_part], col_axis)
            } else {
                right_part
            };

            // Accumulate Q <- Q @ H_k = Q[:, k:] - (Q[:, k:] @ v) @ (beta * v^T)
            let q_right = q.slice_axis(col_axis, k, m_rows);
            let qv = q_right.matmul(&v); // [..., m, 1]
            let q_upd = q_right - (qv * &beta).matmul(&vt);
            q = if k > 0 {
                let q_left = q.slice_axis(col_axis, 0, k);
                Tensor::concat(&[&q_left, &q_upd], col_axis)
            } else {
                q_upd
            };
        }
        let q_thin = q.slice_axis(col_axis, 0, n_cols);
        let r_thin = r.slice_axis(row_axis, 0, n_cols).triu(0);
        (q_thin, r_thin)
    }

    /// Determinant of a square `[..., N, N]` matrix via Householder QR.
    /// Fully differentiable and `vmap`-safe.
    pub fn det(&self) -> Self {
        let shape = self.shape();
        if shape.len() < 2 || shape[shape.len() - 2] != shape[shape.len() - 1] {
            return Self::from_error(Error::msg(format!(
                "det expects square [..., N, N] matrix, got {:?}",
                shape
            )));
        }
        let rank = shape.len();
        let n = shape[rank - 1];
        if n == 0 {
            return Tensor::constant(1.0, self.dtype());
        }
        let row_axis = rank - 2;
        let col_axis = rank - 1;
        let dtype = self.dtype();
        let mut r = self.clone();
        let batch_shape = &shape[..rank - 2];
        let mut sign = Tensor::full(batch_shape, 1.0, dtype);
        for k in 0..n.saturating_sub(1) {
            let sub = r
                .slice_axis(row_axis, k, n)
                .slice_axis(col_axis, k, n);
            let x = sub.slice_axis(col_axis, 0, 1);
            let norm_x = (&x * &x)
                .sum_axis(row_axis)
                .unsqueeze(row_axis)
                .max_scalar(1e-30)
                .sqrt();
            let x0 = x.slice_axis(row_axis, 0, 1);
            let sign_neg = x0.ge_scalar(0.0);
            let alpha = Tensor::where_select(&sign_neg, &-&norm_x, &norm_x);
            let v0 = &x0 - &alpha;
            let tail = x.slice_axis(row_axis, 1, n - k);
            let v = Tensor::concat(&[&v0, &tail], row_axis);
            let v_norm2 = (&v * &v).sum_axis(row_axis).unsqueeze(row_axis);
            let nonzero = v_norm2.gt_scalar(1e-30);
            let safe_v2 = v_norm2.max_scalar(1e-30);
            let beta = Tensor::where_select(
                &nonzero,
                &(Tensor::constant(2.0, dtype) / safe_v2),
                &v_norm2.zeros_like(),
            );
            // Each active Householder reflection flips determinant sign by -1.
            let step_sign = nonzero
                .squeeze(col_axis)
                .squeeze(row_axis)
                .where_scalars(-1.0, 1.0)
                .cast(dtype);
            sign = sign * step_sign;

            let mut vt_perm: Vec<usize> = (0..rank).collect();
            vt_perm.swap(row_axis, col_axis);
            let vt = v.permute(&vt_perm);
            let vt_sub = vt.matmul(&sub);
            let upd = sub - v.matmul(&vt_sub) * beta;
            let right_part = if k > 0 {
                let top_right = r.slice_axis(row_axis, 0, k).slice_axis(col_axis, k, n);
                Tensor::concat(&[&top_right, &upd], row_axis)
            } else {
                upd
            };
            r = if k > 0 {
                let left_part = r.slice_axis(col_axis, 0, k);
                Tensor::concat(&[&left_part, &right_part], col_axis)
            } else {
                right_part
            };
        }
        let mut prod = sign;
        for i in 0..n {
            let d_ii = r
                .slice_axis(row_axis, i, i + 1)
                .slice_axis(col_axis, i, i + 1)
                .squeeze(col_axis)
                .squeeze(row_axis);
            prod = prod * d_ii;
        }
        prod
    }

    /// Symmetric eigendecomposition `(eigenvalues, eigenvectors)` of a concrete 2D symmetric `[N, N]`
    /// matrix via cyclic Jacobi rotations (`A = V @ diag(w) @ V^T`), sorted in ascending order.
    /// Returns `(w: [N], V: [N, N])` where column `j` of `V` is the eigenvector for `w[j]`.
    pub fn eigh(&self) -> (Self, Self) {
        let shape = self.shape();
        if shape.len() != 2 || shape[0] != shape[1] {
            let err = Error::msg(format!(
                "eigh expects a square 2D [N, N] matrix, got {:?}",
                shape
            ));
            return (Self::from_error(err.clone()), Self::from_error(err));
        }
        let n = shape[0];
        let dtype = self.dtype();
        let vals = match self.to_vec_f64() {
            Ok(v) => v,
            Err(e) => return (Self::from_error(e.clone()), Self::from_error(e)),
        };
        let (w, v) = jacobi_eigh_f64(&vals, n);
        (
            Tensor::from_f64(&w, &[n]).cast(dtype),
            Tensor::from_f64(&v, &[n, n]).cast(dtype),
        )
    }

    /// Thin singular value decomposition `(U, S, Vt)` of a concrete 2D `[M, N]` matrix
    /// (`A = U @ diag(S) @ Vt`) with singular values sorted descending.
    /// Output shapes: `U: [M, K]`, `S: [K]`, `Vt: [K, N]` where `K = min(M, N)`.
    pub fn svd(&self) -> (Self, Self, Self) {
        let shape = self.shape();
        if shape.len() != 2 {
            let err = Error::msg(format!("svd expects a 2D [M, N] matrix, got {:?}", shape));
            return (
                Self::from_error(err.clone()),
                Self::from_error(err.clone()),
                Self::from_error(err),
            );
        }
        let (m, n) = (shape[0], shape[1]);
        let dtype = self.dtype();
        let vals = match self.to_vec_f64() {
            Ok(v) => v,
            Err(e) => {
                return (
                    Self::from_error(e.clone()),
                    Self::from_error(e.clone()),
                    Self::from_error(e),
                );
            }
        };
        let (u, s, vt) = thin_svd_f64(&vals, m, n);
        let k = m.min(n);
        (
            Tensor::from_f64(&u, &[m, k]).cast(dtype),
            Tensor::from_f64(&s, &[k]).cast(dtype),
            Tensor::from_f64(&vt, &[k, n]).cast(dtype),
        )
    }

    /// Moore-Penrose pseudoinverse `A^+` of a concrete 2D `[M, N]` matrix via thin SVD.
    pub fn pinv(&self) -> Self {
        let (u, s, vt) = self.svd();
        if let Err(e) = s.check() {
            return Self::from_error(e);
        }
        let shape = self.shape();
        let max_dim = shape[0].max(shape[1]) as f64;
        let eps = if self.dtype() == crate::ir::graph::Dtype::F64 {
            f64::EPSILON
        } else {
            f32::EPSILON as f64
        };
        let tol = s.max() * (max_dim * eps * 10.0);
        let mask = s.gt(&tol);
        let safe_s = s.maximum(&tol.max_scalar(1e-30));
        let inv_s = Tensor::where_select(&mask, &(1.0 / safe_s), &s.zeros_like());
        vt.transpose().matmul(&inv_s.diag()).matmul(&u.transpose())
    }

    /// Numerical matrix rank of a concrete 2D `[M, N]` matrix via thin SVD.
    pub fn matrix_rank(&self) -> Result<usize> {
        let (_, s, _) = self.svd();
        let sv = s.to_vec_f64()?;
        let max_s = sv.iter().copied().fold(0.0f64, f64::max);
        let shape = self.shape();
        let tol = max_s * (shape[0].max(shape[1]) as f64) * 1e-6;
        Ok(sv.into_iter().filter(|&v| v > tol).count())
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

/// Cyclic Jacobi eigensolver for a real symmetric `n x n` matrix (row-major).
/// Returns `(eigenvalues_asc, eigenvectors_row_major)` where column `j` is eigenvector `j`.
fn jacobi_eigh_f64(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (vec![], vec![]);
    }
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[i * n + i]
            .partial_cmp(&a[j * n + j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut w = Vec::with_capacity(n);
    let mut v_sorted = vec![0.0; n * n];
    for (col, &orig) in order.iter().enumerate() {
        w.push(a[orig * n + orig]);
        for row in 0..n {
            v_sorted[row * n + col] = v[row * n + orig];
        }
    }
    (w, v_sorted)
}

/// Thin SVD `(U, S, Vt)` via one-sided Jacobi rotations on the smaller dimension.
fn thin_svd_f64(a_in: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m < n {
        // Transpose A (n x m), compute thin SVD (U', S, Vt'), then return (Vt'^T, S, U'^T)
        let mut at = vec![0.0; n * m];
        for i in 0..m {
            for j in 0..n {
                at[j * m + i] = a_in[i * n + j];
            }
        }
        let (ut, s, v) = thin_svd_tall_f64(&at, n, m);
        // ut is [n, m], v is [m, m] (which is V^T of A^T = U^T of A)
        let mut u_out = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                u_out[i * m + j] = v[j * m + i];
            }
        }
        let mut vt_out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                vt_out[i * n + j] = ut[j * m + i];
            }
        }
        (u_out, s, vt_out)
    } else {
        thin_svd_tall_f64(a_in, m, n)
    }
}

/// One-sided Jacobi SVD for `m >= n`: orthogonalizes columns of `B = A @ V` so `B = U @ diag(S)`.
fn thin_svd_tall_f64(a_in: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut b = a_in.to_vec(); // [m, n]
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _ in 0..64 {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for i in 0..m {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                let denom = (alpha * beta).sqrt();
                if denom == 0.0 || gamma.abs() <= 1e-14 * denom {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..m {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = c * bp - s * bq;
                    b[i * n + q] = s * bp + c * bq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut norms: Vec<(usize, f64)> = (0..n)
        .map(|j| {
            let mut s2 = 0.0;
            for i in 0..m {
                let x = b[i * n + j];
                s2 += x * x;
            }
            (j, s2.sqrt())
        })
        .collect();
    norms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut u = vec![0.0; m * n];
    let mut s_out = Vec::with_capacity(n);
    let mut vt = vec![0.0; n * n];
    for (col, &(orig, sigma)) in norms.iter().enumerate() {
        s_out.push(sigma);
        for row in 0..n {
            vt[col * n + row] = v[row * n + orig];
        }
        if sigma > 1e-14 {
            for row in 0..m {
                u[row * n + col] = b[row * n + orig] / sigma;
            }
        } else {
            // Complete an orthonormal column via Gram-Schmidt against previous columns
            for e in 0..m {
                let mut cand = vec![0.0; m];
                cand[e] = 1.0;
                for prev in 0..col {
                    let mut dot = 0.0;
                    for r in 0..m {
                        dot += cand[r] * u[r * n + prev];
                    }
                    for r in 0..m {
                        cand[r] -= dot * u[r * n + prev];
                    }
                }
                let nrm: f64 = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
                if nrm > 1e-8 {
                    for r in 0..m {
                        u[r * n + col] = cand[r] / nrm;
                    }
                    break;
                }
            }
        }
    }
    (u, s_out, vt)
}
