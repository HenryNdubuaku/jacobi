use std::marker::PhantomData;

use jacobi_macros::module;

use crate::module::{Module, leaves, module_map, module_zip_map, named_leaves, unflatten};
use crate::tensor::Tensor;
use crate::transform::{CloneViaLeaves, EfficientGrad, EfficientGradConfig};

/// PyTorch-style SGD optimizer with optional momentum and weight decay.
///
/// Works identically eagerly and inside `jit` / `for_loop`. Changing the learning
/// rate via [`Sgd::set_lr`] updates a scalar device tensor without triggering XLA recompilation.
#[module]
#[derive(Debug)]
pub struct Sgd<M> {
    pub velocity: Option<M>,
    pub lr: Tensor,
    pub momentum: f64,
    pub weight_decay: f64,
}

impl<M: Module> Sgd<M> {
    /// Create a vanilla SGD optimizer (zero extra state buffers).
    pub fn new(_model: &M, lr: f64) -> Self {
        Self {
            velocity: None,
            lr: Tensor::scalar(lr),
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }

    /// Create an SGD optimizer with momentum (allocates velocity buffers matching `model`).
    pub fn with_momentum(model: &M, lr: f64, momentum: f64) -> Self {
        Self {
            velocity: if momentum != 0.0 {
                Some(model.zeros_like())
            } else {
                None
            },
            lr: Tensor::scalar(lr),
            momentum,
            weight_decay: 0.0,
        }
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Update the learning rate (works across `jit` calls without recompilation).
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Apply one SGD update in place to `model` (and internal momentum buffers if enabled).
    pub fn step(&mut self, model: &mut M, grads: &M) {
        let eff_grads = if self.weight_decay != 0.0 {
            module_zip_map(grads, model, |g, p| g + p * self.weight_decay)
                .expect("sgd grads/model structure match")
        } else {
            module_map(grads, |g| g.clone())
        };

        if let Some(ref vel) = self.velocity {
            let next_vel = module_zip_map(vel, &eff_grads, |v, g| v * self.momentum + g)
                .expect("sgd velocity/grads structure match");
            let next_model = module_zip_map(model, &next_vel, |p, v| p - v * &self.lr)
                .expect("sgd model/velocity structure match");
            self.velocity = Some(next_vel);
            *model = next_model;
        } else {
            let next_model = module_zip_map(model, &eff_grads, |p, g| p - g * &self.lr)
                .expect("sgd model/grads structure match");
            *model = next_model;
        }
    }
}

/// PyTorch-style Adam optimizer.
///
/// Works identically eagerly and inside `jit` / `for_loop`. Changing the learning
/// rate via [`Adam::set_lr`] updates a scalar device tensor without triggering XLA recompilation.
#[module]
#[derive(Debug)]
pub struct Adam<M> {
    pub m: M,
    pub v: M,
    pub step: Tensor,
    pub lr: Tensor,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub decay_mask: Option<Vec<bool>>,
}

impl<M: Module> Adam<M> {
    pub fn new(model: &M, lr: f64) -> Self {
        let state_zeros = module_map(model, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::zeros(&t.shape()).to_dtype(dt)
        });
        Self {
            m: state_zeros.clone_via_leaves(),
            v: state_zeros,
            step: Tensor::scalar(0.0),
            lr: Tensor::scalar(lr),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decay_mask: None,
        }
    }

    /// Zero-allocation shape/dtype specification matching [`Adam::new`] for AOT `compile_for`.
    pub fn spec_for(model_spec: &M) -> Self {
        let state_spec = module_map(model_spec, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::spec(&t.shape(), dt)
        });
        Self {
            m: state_spec.clone_via_leaves(),
            v: state_spec,
            step: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            lr: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decay_mask: None,
        }
    }

    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Filter which parameter leaves receive weight decay using `(param_name, tensor) -> bool`.
    pub fn weight_decay_filter(
        mut self,
        model: &M,
        mut pred: impl FnMut(&str, &Tensor) -> bool,
    ) -> Self {
        let mask: Vec<bool> = named_leaves(model)
            .into_iter()
            .map(|(name, t)| pred(&name, &t))
            .collect();
        self.decay_mask = Some(mask);
        self
    }

    /// Apply weight decay only to 2D+ tensors (skipping 1D biases and norm scales).
    pub fn no_decay_1d(self, model: &M) -> Self {
        self.weight_decay_filter(model, |_, t| t.ndim() >= 2)
    }

    /// Update the learning rate (works across `jit` calls without recompilation).
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Apply one Adam/AdamW update in place to `model` and internal moment buffers.
    pub fn step(&mut self, model: &mut M, grads: &M) {
        let next_step = &self.step + 1.0;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let next_m = module_zip_map(&self.m, grads, |m, g| {
            (m.to_f32() * b1 + g.to_f32() * (1.0 - b1)).cast(m.dtype())
        })
        .expect("adam m/grads structure match");
        let next_v = module_zip_map(&self.v, grads, |v, g| {
            let gf = g.to_f32();
            (v.to_f32() * b2 + (&gf * &gf) * (1.0 - b2)).cast(v.dtype())
        })
        .expect("adam v/grads structure match");
        let bc1 = 1.0 - Tensor::constant(b1, self.step.dtype()).pow(&next_step);
        let bc2 = 1.0 - Tensor::constant(b2, self.step.dtype()).pow(&next_step);

        let m_leaves = leaves(&next_m);
        let v_leaves = leaves(&next_v);
        let p_leaves = leaves(model);
        let new_p_leaves: Vec<Tensor> = p_leaves
            .iter()
            .zip(&m_leaves)
            .zip(&v_leaves)
            .enumerate()
            .map(|(i, ((p, mi), vi))| {
                let p_dt = p.dtype();
                let mh = mi.to_f32() / &bc1;
                let vh = vi.to_f32() / &bc2;
                let upd = mh / (vh.sqrt() + self.eps);
                let apply_wd =
                    self.weight_decay != 0.0 && self.decay_mask.as_ref().is_none_or(|mask| mask[i]);
                let p32 = p.to_f32();
                let next_p32 = if apply_wd {
                    &p32 - (upd + &p32 * self.weight_decay) * &self.lr
                } else {
                    &p32 - upd * &self.lr
                };
                if p_dt.is_fp8_or_fp4() {
                    let lim = p_dt.max_finite();
                    next_p32.clamp(-lim, lim).cast(p_dt)
                } else {
                    next_p32.cast(p_dt)
                }
            })
            .collect();
        *model = unflatten(model, &new_p_leaves).expect("adam model unflatten");
        self.m = next_m;
        self.v = next_v;
        self.step = next_step;
    }
}

/// Per-leaf optimizer state for [`EfficientAdamW`].
///
/// For dense leaves (`basis == None`): `m` and `v` match the full parameter shape.
/// For low-rank leaves (`basis == Some(Q)`): `Q` has shape `[small, r]` (or `[r, small]` when
/// `basis_on_right`), `m` has shape `[r, large]` (first moment / mean in subspace), and `v` is
/// either `[r, large]` (subspace second moment via [`EfficientAdamW::subspace_variance`]) or
/// factorized into `v: [r, 1]` and `v_col: Some([1, large])` (default via [`EfficientAdamW::new`]).
#[module]
#[derive(Debug, Clone)]
pub struct EfficientAdamLeaf {
    pub basis: Option<Tensor>,
    pub m: Tensor,
    pub v: Tensor,
    pub v_col: Option<Tensor>,
    pub basis_on_right: bool,
}

impl EfficientAdamLeaf {
    pub fn byte_size(&self) -> usize {
        let b = self
            .basis
            .as_ref()
            .map_or(0, |t| t.numel() * t.dtype().byte_size());
        let m = self.m.numel() * self.m.dtype().byte_size();
        let v = self.v.numel() * self.v.dtype().byte_size();
        let vc = self
            .v_col
            .as_ref()
            .map_or(0, |t| t.numel() * t.dtype().byte_size());
        b + m + v + vc
    }
}

/// Memory-efficient low-rank AdamW optimizer paired with [`crate::efficient_grad`].
///
/// Stores the orthonormal gradient subspace basis `Q`, first moment (mean) `M_r`, and second
/// moment (variance) `V_r` as low-rank matrices for large 2D weights while keeping 1D biases and
/// norm scales exact full-rank. Smoothly rotates momentum into the new subspace via
/// `C = Q_new^T Q_old` whenever the basis evolves. Works eagerly and inside `jit` / `for_loop`.
#[module]
#[derive(Debug)]
pub struct EfficientAdamW<M> {
    pub states: Vec<EfficientAdamLeaf>,
    pub step: Tensor,
    pub lr: Tensor,
    pub rank: usize,
    pub min_dim: usize,
    pub update_proj_gap: usize,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub scale: f64,
    pub factorized_var: bool,
    _marker: PhantomData<M>,
}

impl<M: Module> EfficientAdamW<M> {
    /// Create a low-rank AdamW optimizer with target rank `rank` and learning rate `lr`.
    ///
    /// Uses rank-1 factorized variance in the low-rank subspace (saving ~90-95% of gradient and
    /// optimizer RAM while preserving unrotated column variance across basis rotations) and
    /// refreshes the orthonormal subspace every `10` steps by default.
    pub fn new(model: &M, lr: f64, rank: usize) -> Self {
        Self::with_options(model, lr, rank, rank.saturating_mul(2), true)
    }

    /// Create a variant that stores the full `[r, max(m, n)]` subspace second moment instead of
    /// rank-1 factorized variance.
    pub fn subspace_variance(model: &M, lr: f64, rank: usize) -> Self {
        Self::with_options(model, lr, rank, rank.saturating_mul(2), false)
    }

    /// Zero-allocation shape/dtype specification matching [`EfficientAdamW::new`] for AOT
    /// `compile_for` before allocating weights or optimizer state on device.
    pub fn spec_for(model_spec: &M, lr: f64, rank: usize) -> Self {
        Self::spec_with_options(model_spec, lr, rank, rank.saturating_mul(2), true)
    }

    /// Zero-allocation shape/dtype specification matching [`EfficientAdamW::with_options`].
    pub fn spec_with_options(
        model_spec: &M,
        _lr: f64,
        rank: usize,
        min_dim: usize,
        factorized_var: bool,
    ) -> Self {
        let cfg = EfficientGradConfig::new(rank).min_dim(min_dim);
        let states = leaves(model_spec)
            .into_iter()
            .map(|p| {
                let shape = p.shape();
                let dt = crate::transform::state_dtype(p.dtype());
                if crate::transform::should_factorize(&shape, p.dtype(), cfg) {
                    let nd = shape.len();
                    let batch = &shape[..nd - 2];
                    let (m, n) = (shape[nd - 2], shape[nd - 1]);
                    let basis_on_right = m > n;
                    let (small, large) = (m.min(n), m.max(n));
                    let basis_shape = if basis_on_right {
                        crate::transform::append_dims(batch, rank, small)
                    } else {
                        crate::transform::append_dims(batch, small, rank)
                    };
                    let m_buf =
                        Tensor::spec(&crate::transform::append_dims(batch, rank, large), dt);
                    if factorized_var {
                        EfficientAdamLeaf {
                            basis: Some(Tensor::spec(&basis_shape, dt)),
                            m: m_buf,
                            v: Tensor::spec(&crate::transform::append_dims(batch, rank, 1), dt),
                            v_col: Some(Tensor::spec(
                                &crate::transform::append_dims(batch, 1, large),
                                dt,
                            )),
                            basis_on_right,
                        }
                    } else {
                        EfficientAdamLeaf {
                            basis: Some(Tensor::spec(&basis_shape, dt)),
                            m: m_buf,
                            v: Tensor::spec(&crate::transform::append_dims(batch, rank, large), dt),
                            v_col: None,
                            basis_on_right,
                        }
                    }
                } else {
                    EfficientAdamLeaf {
                        basis: None,
                        m: Tensor::spec(&shape, dt),
                        v: Tensor::spec(&shape, dt),
                        v_col: None,
                        basis_on_right: false,
                    }
                }
            })
            .collect();
        Self {
            states,
            step: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            lr: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            rank,
            min_dim,
            update_proj_gap: 10,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            scale: 1.0,
            factorized_var,
            _marker: PhantomData,
        }
    }

    pub fn with_options(
        model: &M,
        lr: f64,
        rank: usize,
        min_dim: usize,
        factorized_var: bool,
    ) -> Self {
        let cfg = EfficientGradConfig::new(rank).min_dim(min_dim);
        let states = leaves(model)
            .into_iter()
            .map(|p| {
                let shape = p.shape();
                let dt = crate::transform::state_dtype(p.dtype());
                if crate::transform::should_factorize(&shape, p.dtype(), cfg) {
                    let nd = shape.len();
                    let batch = &shape[..nd - 2];
                    let (m, n) = (shape[nd - 2], shape[nd - 1]);
                    let basis_on_right = m > n;
                    let (small, large) = (m.min(n), m.max(n));
                    let q0 =
                        crate::transform::efficient_sketch_basis_batched(batch, small, rank, dt);
                    let basis = if basis_on_right {
                        crate::transform::transpose_last2(&q0)
                    } else {
                        q0
                    };
                    let m_buf = Tensor::zeros(&crate::transform::append_dims(batch, rank, large))
                        .to_dtype(dt);
                    if factorized_var {
                        EfficientAdamLeaf {
                            basis: Some(basis),
                            m: m_buf,
                            v: Tensor::zeros(&crate::transform::append_dims(batch, rank, 1))
                                .to_dtype(dt),
                            v_col: Some(
                                Tensor::zeros(&crate::transform::append_dims(batch, 1, large))
                                    .to_dtype(dt),
                            ),
                            basis_on_right,
                        }
                    } else {
                        EfficientAdamLeaf {
                            basis: Some(basis),
                            m: m_buf,
                            v: Tensor::zeros(&crate::transform::append_dims(batch, rank, large))
                                .to_dtype(dt),
                            v_col: None,
                            basis_on_right,
                        }
                    }
                } else {
                    EfficientAdamLeaf {
                        basis: None,
                        m: Tensor::zeros(&shape).to_dtype(dt),
                        v: Tensor::zeros(&shape).to_dtype(dt),
                        v_col: None,
                        basis_on_right: false,
                    }
                }
            })
            .collect();
        Self {
            states,
            step: Tensor::scalar(0.0),
            lr: Tensor::scalar(lr),
            rank,
            min_dim,
            update_proj_gap: 10,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            scale: 1.0,
            factorized_var,
            _marker: PhantomData,
        }
    }

    /// How often (in steps) to refresh the orthonormal subspace basis via power iteration and
    /// Newton-Schulz orthogonalization (default `10`; `1` refreshes every step).
    pub fn update_proj_gap(mut self, gap: usize) -> Self {
        self.update_proj_gap = gap.max(1);
        self
    }

    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Subspace update scaling factor (default `1.0`; GaLore often uses `0.25..1.0`).
    pub fn scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Update learning rate without triggering XLA recompilation.
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Borrow the current orthonormal bases for warm-started [`crate::transform::value_and_efficient_grad_warm`].
    pub fn bases(&self) -> Vec<Option<Tensor>> {
        self.states.iter().map(|s| s.basis.clone()).collect()
    }

    /// Compute warm-started `(loss, EfficientGrad<M>)` using this optimizer's current subspace
    /// bases. On steps divisible by `update_proj_gap`, refreshes each orthonormal basis via one
    /// subspace power iteration and Newton-Schulz orthogonalization; on intermediate steps,
    /// projects directly onto the current basis in a single low-rank matmul (`Q^T @ G`).
    pub fn value_and_grad(&self, f: impl Fn(M) -> Tensor, model: &M) -> (Tensor, EfficientGrad<M>) {
        self.value_and_grad_inner(f, model, &[], &[])
    }

    /// Data-parallel counterpart to [`Self::value_and_grad`] that averages the loss and
    /// synchronizes gradients across mesh axis `dp_axis` directly in compressed low-rank space
    /// (>95% less inter-node communication volume than dense BF16 gradient all-reduce).
    pub fn value_and_grad_dp(
        &self,
        f: impl Fn(M) -> Tensor,
        model: &M,
        dp_axis: &str,
    ) -> (Tensor, EfficientGrad<M>) {
        let n_leaves = leaves(model).len();
        let leaf_axes = vec![vec![dp_axis]; n_leaves];
        self.value_and_grad_inner(f, model, &[dp_axis], &leaf_axes)
    }

    /// Hybrid DP/EP counterpart to [`Self::value_and_grad`] where each parameter leaf selects
    /// which mesh axes to average its compressed low-rank gradient across (for example, syncing
    /// replicated attention/norm weights across `["ep", "dp"]` while syncing EP-sharded expert
    /// weights only across `["dp"]`).
    pub fn value_and_grad_hybrid(
        &self,
        f: impl Fn(M) -> Tensor,
        model: &M,
        loss_axes: &[&str],
        leaf_axes_fn: impl Fn(&str) -> Vec<&'static str>,
    ) -> (Tensor, EfficientGrad<M>) {
        let leaf_axes: Vec<Vec<&str>> = named_leaves(model)
            .iter()
            .map(|(name, _)| leaf_axes_fn(name))
            .collect();
        self.value_and_grad_inner(f, model, loss_axes, &leaf_axes)
    }

    fn value_and_grad_inner(
        &self,
        f: impl Fn(M) -> Tensor,
        model: &M,
        loss_axes: &[&str],
        leaf_axes: &[Vec<&str>],
    ) -> (Tensor, EfficientGrad<M>) {
        let bases = self.bases();
        let cfg = EfficientGradConfig::new(self.rank).min_dim(self.min_dim);
        if self.update_proj_gap <= 1 {
            return crate::transform::value_and_efficient_grad_warm_axes(
                f, model, &bases, cfg, loss_axes, leaf_axes,
            );
        }
        let gap = self.update_proj_gap as f64;
        let q_step = (&self.step / gap).floor();
        let rem = &self.step - q_step * gap;
        let should_refresh = rem.lt(&Tensor::scalar(0.5));
        crate::transform::value_and_efficient_grad_periodic_axes(
            f,
            model,
            &bases,
            &should_refresh,
            cfg,
            loss_axes,
            leaf_axes,
        )
    }

    /// Exact device memory in bytes held by this optimizer's moment & basis buffers.
    pub fn state_bytes(&self) -> usize {
        self.states.iter().map(EfficientAdamLeaf::byte_size).sum()
    }

    /// Bytes that standard full-rank `AdamW` moments (`m` + `v`) would require for `model`.
    pub fn dense_adamw_bytes(model: &M) -> usize {
        leaves(model)
            .iter()
            .map(|t| 2 * t.numel() * t.dtype().byte_size())
            .sum()
    }

    /// Memory compression ratio vs full-rank `AdamW` (`dense_adamw_bytes / state_bytes`).
    pub fn compression_ratio(&self, model: &M) -> f64 {
        Self::dense_adamw_bytes(model) as f64 / self.state_bytes().max(1) as f64
    }

    /// Apply one low-rank AdamW update in place to `model` and internal moment/basis buffers.
    pub fn step(&mut self, model: &mut M, grads: &EfficientGrad<M>) {
        let next_step = &self.step + 1.0;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - Tensor::constant(b1, self.step.dtype()).pow(&next_step);
        let bc2 = 1.0 - Tensor::constant(b2, self.step.dtype()).pow(&next_step);

        let p_leaves = leaves(model);
        let mut new_params = Vec::with_capacity(p_leaves.len());
        let mut new_states = Vec::with_capacity(self.states.len());

        for ((p, st), g) in p_leaves.iter().zip(&self.states).zip(&grads.leaves) {
            let p_dt = p.dtype();
            let st_dt = st.m.dtype();
            match (&st.basis, &g.right) {
                (Some(q_old), Some(g_right)) => {
                    // Canonicalize to `q: [...batch, small, r]` and `r_grad: [...batch, r, large]`.
                    let (q_new, r_grad, q_old_canon) = if g.basis_on_right {
                        (
                            crate::transform::transpose_last2(g_right),
                            crate::transform::transpose_last2(&g.left),
                            crate::transform::transpose_last2(q_old),
                        )
                    } else {
                        (g.left.clone(), g_right.clone(), q_old.clone())
                    };
                    let r_shape = r_grad.shape();
                    let nd = r_shape.len();
                    let batch = &r_shape[..nd - 2];
                    let r_dim = r_shape[nd - 2];
                    let l_dim = r_shape[nd - 1];
                    let r_axis = nd - 2;
                    let l_axis = nd - 1;

                    // Orthogonal subspace rotation C = Q_new^T @ Q_old: [...batch, r, r].
                    let rot = crate::transform::transpose_last2(&q_new).matmul(&q_old_canon);
                    let m_rot = rot.matmul(&st.m);
                    let next_m_f = &m_rot.to_f32() * b1 + &r_grad.to_f32() * (1.0 - b1);

                    let (next_v_f, next_v_col_f, upd_sub_f) = if let Some(ref v_col_old) = st.v_col
                    {
                        // Ultra-low-RAM rank-1 factorized variance: v [...batch, r, 1], v_col [...batch, 1, large].
                        let rg32 = r_grad.to_f32();
                        let g2 = &rg32 * &rg32;
                        let r_mean = g2
                            .mean_axes(&[l_axis])
                            .reshape(&crate::transform::append_dims(batch, r_dim, 1));
                        let c_mean = g2
                            .mean_axes(&[r_axis])
                            .reshape(&crate::transform::append_dims(batch, 1, l_dim));
                        let rot32 = rot.to_f32();
                        let rot2 = &rot32 * &rot32;
                        let row_norm = rot2
                            .sum_axes(&[l_axis])
                            .reshape(&crate::transform::append_dims(batch, r_dim, 1))
                            + 1e-6;
                        let w_rot = &rot2 / &row_norm;
                        let v_row_rot = w_rot.matmul(&st.v.to_f32());
                        let next_vr = &v_row_rot * b2 + &r_mean * (1.0 - b2);
                        let next_vc = v_col_old.to_f32() * b2 + &c_mean * (1.0 - b2);
                        let vr_hat = &next_vr / &bc2;
                        let vc_hat = &next_vc / &bc2;
                        let denom = if batch.is_empty() {
                            vr_hat.mean() + self.eps
                        } else {
                            vr_hat
                                .mean_axes(&[r_axis, l_axis])
                                .reshape(&crate::transform::append_dims(batch, 1, 1))
                                + self.eps
                        };
                        let v_est = vr_hat.matmul(&vc_hat) / denom;
                        let mh = &next_m_f / &bc1;
                        let upd = mh / (v_est.sqrt() + self.eps);
                        (next_vr, Some(next_vc), upd)
                    } else {
                        // Subspace variance V_r: [...batch, r, large] with row-normalized rotation.
                        let rot32 = rot.to_f32();
                        let rot2 = &rot32 * &rot32;
                        let row_norm = rot2
                            .sum_axes(&[l_axis])
                            .reshape(&crate::transform::append_dims(batch, r_dim, 1))
                            + 1e-6;
                        let w_rot = &rot2 / &row_norm;
                        let v_rot = w_rot.matmul(&st.v.to_f32());
                        let rg32 = r_grad.to_f32();
                        let next_v = &v_rot * b2 + (&rg32 * &rg32) * (1.0 - b2);
                        let mh = &next_m_f / &bc1;
                        let vh = &next_v / &bc2;
                        let upd = mh / (vh.sqrt() + self.eps);
                        (next_v, None, upd)
                    };

                    // Project adaptive update back to weight space: Q_new @ upd_sub (or transposed).
                    // For large stacked layer tensors (e.g. `[L, E, M, N]` MoE experts), stream
                    // layer-by-layer over axis 0 via `for_loop` so the full `[L, ...]` dense
                    // update is never materialized in HBM (`L`x smaller peak optimizer workspace).
                    let upd_sub = upd_sub_f.cast(st_dt);
                    let next_p = if p.ndim() >= 3 && p.numel() >= 67_108_864 {
                        let l_dim0 = p.shape()[0];
                        let basis_on_right = g.basis_on_right;
                        let scale = self.scale;
                        let wd = self.weight_decay;
                        let lr = self.lr.clone();
                        let q_src = if basis_on_right {
                            g_right.clone()
                        } else {
                            q_new.clone()
                        };
                        crate::transform::for_loop(l_dim0, p.clone(), move |idx, p_acc| {
                            let p_l = p_acc.dynamic_slice(&idx, 1);
                            let u_l = upd_sub.dynamic_slice(&idx, 1);
                            let q_l = q_src.dynamic_slice(&idx, 1);
                            let full_upd_l = if basis_on_right {
                                crate::transform::transpose_last2(&u_l).matmul(&q_l)
                            } else {
                                q_l.matmul(&u_l)
                            };
                            let scaled_l = if (scale - 1.0).abs() > 1e-12 {
                                full_upd_l.to_f32() * scale
                            } else {
                                full_upd_l.to_f32()
                            };
                            let p32 = p_l.to_f32();
                            let next_p32 = if wd != 0.0 {
                                &p32 - (&scaled_l + &p32 * wd) * &lr
                            } else {
                                &p32 - &scaled_l * &lr
                            };
                            let next_p_l = if p_dt.is_fp8_or_fp4() {
                                let lim = p_dt.max_finite();
                                next_p32.clamp(-lim, lim).cast(p_dt)
                            } else {
                                next_p32.cast(p_dt)
                            };
                            p_acc.dynamic_update_slice_axis(&next_p_l, 0, &idx)
                        })
                    } else {
                        let full_upd = if g.basis_on_right {
                            crate::transform::transpose_last2(&upd_sub).matmul(g_right)
                        } else {
                            q_new.matmul(&upd_sub)
                        };
                        let scaled_upd = if (self.scale - 1.0).abs() > 1e-12 {
                            full_upd.to_f32() * self.scale
                        } else {
                            full_upd.to_f32()
                        };
                        let p32 = p.to_f32();
                        let next_p32 = if self.weight_decay != 0.0 {
                            &p32 - (&scaled_upd + &p32 * self.weight_decay) * &self.lr
                        } else {
                            &p32 - &scaled_upd * &self.lr
                        };
                        if p_dt.is_fp8_or_fp4() {
                            let lim = p_dt.max_finite();
                            next_p32.clamp(-lim, lim).cast(p_dt)
                        } else {
                            next_p32.cast(p_dt)
                        }
                    };
                    let stored_basis = if g.basis_on_right {
                        g_right.cast(st_dt)
                    } else {
                        q_new.cast(st_dt)
                    };
                    new_params.push(next_p);
                    new_states.push(EfficientAdamLeaf {
                        basis: Some(stored_basis),
                        m: next_m_f.cast(st_dt),
                        v: next_v_f.cast(st_dt),
                        v_col: next_v_col_f.map(|t| t.cast(st_dt)),
                        basis_on_right: g.basis_on_right,
                    });
                }
                _ => {
                    // Exact full-rank AdamW for 1D biases, norm scales, or unfactored leaves.
                    let gd = g.to_dense().to_f32();
                    let next_m = st.m.to_f32() * b1 + &gd * (1.0 - b1);
                    let next_v = st.v.to_f32() * b2 + (&gd * &gd) * (1.0 - b2);
                    let mh = &next_m / &bc1;
                    let vh = &next_v / &bc2;
                    let upd = mh / (vh.sqrt() + self.eps);
                    let apply_wd = self.weight_decay != 0.0 && p.ndim() >= 2;
                    let p32 = p.to_f32();
                    let next_p32 = if apply_wd {
                        &p32 - (upd + &p32 * self.weight_decay) * &self.lr
                    } else {
                        &p32 - upd * &self.lr
                    };
                    let next_p = if p_dt.is_fp8_or_fp4() {
                        let lim = p_dt.max_finite();
                        next_p32.clamp(-lim, lim).cast(p_dt)
                    } else {
                        next_p32.cast(p_dt)
                    };
                    new_params.push(next_p);
                    new_states.push(EfficientAdamLeaf {
                        basis: None,
                        m: next_m.cast(st_dt),
                        v: next_v.cast(st_dt),
                        v_col: None,
                        basis_on_right: false,
                    });
                }
            }
        }

        *model = unflatten(model, &new_params).expect("efficient_adamw model unflatten");
        self.states = new_states;
        self.step = next_step;
    }
}

/// PyTorch-style AdamW optimizer (Adam with decoupled weight decay, defaulting to `0.01`).
#[module]
#[derive(Debug)]
pub struct AdamW<M> {
    inner: Adam<M>,
}

impl<M: Module> AdamW<M> {
    pub fn new(model: &M, lr: f64) -> Self {
        Self {
            inner: Adam::new(model, lr).weight_decay(0.01),
        }
    }

    /// Zero-allocation shape/dtype specification matching [`AdamW::new`] for AOT `compile_for`.
    pub fn spec_for(model_spec: &M) -> Self {
        Self {
            inner: Adam::spec_for(model_spec).weight_decay(0.01),
        }
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.inner = self.inner.weight_decay(weight_decay);
        self
    }

    /// Filter which parameter leaves receive weight decay using `(param_name, tensor) -> bool`.
    pub fn weight_decay_filter(
        mut self,
        model: &M,
        pred: impl FnMut(&str, &Tensor) -> bool,
    ) -> Self {
        self.inner = self.inner.weight_decay_filter(model, pred);
        self
    }

    /// Apply weight decay only to 2D+ tensors (skipping 1D biases and norm scales).
    pub fn no_decay_1d(mut self, model: &M) -> Self {
        self.inner = self.inner.no_decay_1d(model);
        self
    }

    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.inner = self.inner.betas(beta1, beta2);
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.inner = self.inner.eps(eps);
        self
    }

    /// Update the learning rate (works across `jit` calls without recompilation).
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr);
    }

    pub fn step(&mut self, model: &mut M, grads: &M) {
        self.inner.step(model, grads);
    }
}

/// PyTorch-style RMSprop optimizer with optional momentum and weight decay.
///
/// Works identically eagerly and inside `jit` / `for_loop`.
#[module]
#[derive(Debug)]
pub struct RMSprop<M> {
    pub sq_avg: M,
    pub momentum_buf: Option<M>,
    pub lr: Tensor,
    pub alpha: f64,
    pub eps: f64,
    pub momentum: f64,
    pub weight_decay: f64,
}

impl<M: Module> RMSprop<M> {
    pub fn new(model: &M, lr: f64) -> Self {
        Self {
            sq_avg: model.zeros_like(),
            momentum_buf: None,
            lr: Tensor::scalar(lr),
            alpha: 0.99,
            eps: 1e-8,
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }

    pub fn with_momentum(model: &M, lr: f64, momentum: f64) -> Self {
        Self {
            sq_avg: model.zeros_like(),
            momentum_buf: if momentum != 0.0 {
                Some(model.zeros_like())
            } else {
                None
            },
            lr: Tensor::scalar(lr),
            alpha: 0.99,
            eps: 1e-8,
            momentum,
            weight_decay: 0.0,
        }
    }

    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    pub fn step(&mut self, model: &mut M, grads: &M) {
        let eff_grads = if self.weight_decay != 0.0 {
            module_zip_map(grads, model, |g, p| g + p * self.weight_decay)
                .expect("rmsprop grads/model structure match")
        } else {
            module_map(grads, |g| g.clone())
        };
        let a = self.alpha;
        let next_sq = module_zip_map(&self.sq_avg, &eff_grads, |v, g| v * a + (g * g) * (1.0 - a))
            .expect("rmsprop sq_avg/grads structure match");
        let scaled = module_zip_map(&eff_grads, &next_sq, |g, v| g / (v.sqrt() + self.eps))
            .expect("rmsprop scaled grads match");

        if let Some(ref buf) = self.momentum_buf {
            let next_buf = module_zip_map(buf, &scaled, |b, s| b * self.momentum + s)
                .expect("rmsprop momentum buffer match");
            *model = module_zip_map(model, &next_buf, |p, b| p - b * &self.lr)
                .expect("rmsprop model update");
            self.momentum_buf = Some(next_buf);
        } else {
            *model = module_zip_map(model, &scaled, |p, s| p - s * &self.lr)
                .expect("rmsprop model update");
        }
        self.sq_avg = next_sq;
    }
}

/// Quintic Newton-Schulz orthogonalization (Keller Jordan's coefficients) for 2D matrices.
fn newton_schulz5(g: &Tensor, steps: usize) -> Tensor {
    const A: f64 = 3.4445;
    const B: f64 = -4.7750;
    const C: f64 = 2.0315;

    let shape = g.shape();
    let (rows, cols) = (shape[0], shape[1]);
    let transposed = rows > cols;
    let mut x = if transposed { g.transpose() } else { g.clone() };
    x = &x / (x.norm() + 1e-7);
    for _ in 0..steps {
        let a = x.matmul(&x.transpose());
        let b = &a * B + a.matmul(&a) * C;
        x = &x * A + b.matmul(&x);
    }
    if transposed { x.transpose() } else { x }
}

/// Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).
///
/// Applies Newton-Schulz orthogonalization to 2D+ parameter tensors (and standard Nesterov/momentum
/// updates to 1D biases and norm weights). Works eagerly and inside `jit` / `for_loop`.
#[module]
#[derive(Debug)]
pub struct Muon<M> {
    pub buf: M,
    pub lr: Tensor,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub weight_decay: f64,
}

impl<M: Module> Muon<M> {
    pub fn new(model: &M, lr: f64) -> Self {
        Self {
            buf: model.zeros_like(),
            lr: Tensor::scalar(lr),
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 0.0,
        }
    }

    pub fn momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }

    pub fn nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    pub fn ns_steps(mut self, steps: usize) -> Self {
        self.ns_steps = steps;
        self
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    pub fn step(&mut self, model: &mut M, grads: &M) {
        let m = self.momentum;
        let next_buf = module_zip_map(&self.buf, grads, |b, g| b * m + g)
            .expect("muon buf/grads structure match");
        let p_leaves = leaves(model);
        let g_leaves = leaves(grads);
        let b_leaves = leaves(&next_buf);
        let new_p_leaves: Vec<Tensor> = p_leaves
            .iter()
            .zip(&g_leaves)
            .zip(&b_leaves)
            .map(|((p, g), b)| {
                let raw_upd = if self.nesterov { g + b * m } else { b.clone() };
                let shape = raw_upd.shape();
                let upd = if shape.len() == 2 {
                    let scale = ((shape[0] as f64) / (shape[1].max(1) as f64))
                        .max(1.0)
                        .sqrt();
                    newton_schulz5(&raw_upd, self.ns_steps) * scale
                } else if shape.len() > 2 {
                    let rows = shape[0];
                    let cols: usize = shape[1..].iter().product();
                    let scale = ((rows as f64) / (cols.max(1) as f64)).max(1.0).sqrt();
                    let ortho = newton_schulz5(&raw_upd.reshape(&[rows, cols]), self.ns_steps);
                    ortho.reshape(&shape) * scale
                } else {
                    raw_upd
                };
                if self.weight_decay != 0.0 {
                    p * (1.0 - &self.lr * self.weight_decay) - upd * &self.lr
                } else {
                    p - upd * &self.lr
                }
            })
            .collect();
        *model = unflatten(model, &new_p_leaves).expect("muon model unflatten");
        self.buf = next_buf;
    }
}

/// Exponential Moving Average (EMA) tracker over any [`Module`].
///
/// Works eagerly and inside `jit` / `for_loop`.
#[module]
#[derive(Debug)]
pub struct Ema<M> {
    pub shadow: M,
    pub decay: f64,
}

impl<M: Module> Ema<M> {
    /// Initialize shadow weights from `model` with decay factor in `[0, 1)` (e.g. `0.999`).
    pub fn new(model: &M, decay: f64) -> Self {
        Self {
            shadow: module_map(model, |t| t.clone()),
            decay,
        }
    }

    /// Update shadow weights: `shadow = decay * shadow + (1 - decay) * model`.
    pub fn step(&mut self, model: &M) {
        let d = self.decay;
        self.shadow = module_zip_map(&self.shadow, model, |s, p| s * d + p * (1.0 - d))
            .expect("ema shadow/model structure match");
    }

    /// Borrow the EMA shadow parameters for evaluation or inference.
    pub fn params(&self) -> &M {
        &self.shadow
    }

    /// Copy the EMA shadow parameters into `model`.
    pub fn copy_to(&self, model: &mut M) {
        *model = module_map(&self.shadow, |t| t.clone());
    }
}

/// L2 norm across all tensor leaves of a [`Module`].
pub fn global_norm<M: Module>(m: &M) -> Tensor {
    let ls = leaves(m);
    let mut iter = ls.iter();
    let Some(first) = iter.next() else {
        return Tensor::constant(0.0, crate::ir::graph::Dtype::F32);
    };
    let mut sum_sq = (first * first).sum();
    for leaf in iter {
        sum_sq = sum_sq + (leaf * leaf).sum();
    }
    sum_sq.sqrt()
}

/// Clip gradients in place by global L2 norm (PyTorch-style `clip_grad_norm_`).
pub fn clip_grad_norm<M: Module>(grads: &mut M, max_norm: f64) {
    let norm = global_norm(grads);
    let scale = (max_norm / (norm + 1e-6)).min_scalar(1.0);
    *grads = module_map(grads, |g| g * &scale);
}

/// Clip gradients in place elementwise to `[lo, hi]` (PyTorch-style `clip_grad_value_`).
pub fn clip_grad_value<M: Module>(grads: &mut M, lo: f64, hi: f64) {
    *grads = module_map(grads, |g| g.clamp(lo, hi));
}

/// Linear learning rate warmup from `lr / warmup_steps` up to `lr`.
pub fn linear_warmup(lr: f64, step: usize, warmup_steps: usize) -> f64 {
    if warmup_steps == 0 || step >= warmup_steps {
        lr
    } else {
        lr * ((step + 1) as f64 / warmup_steps as f64)
    }
}

/// Step-wise multiplicative learning rate decay: `lr * gamma^(step / step_size)`.
pub fn step_decay(lr: f64, step: usize, step_size: usize, gamma: f64) -> f64 {
    let k = step / step_size.max(1);
    lr * gamma.powi(k as i32)
}

/// One-cycle cosine learning rate schedule (Smith & Topin).
///
/// Ramps from `max_lr / 25` to `max_lr` over the first `pct_start` fraction of `total_steps`,
/// then anneals down to `max_lr / 250_000`.
pub fn one_cycle(max_lr: f64, step: usize, total_steps: usize, pct_start: f64) -> f64 {
    let total = total_steps.max(1);
    let clamped = step.min(total);
    let pct = pct_start.clamp(0.01, 0.99);
    let up_steps = ((total as f64) * pct).round().max(1.0) as usize;
    let initial_lr = max_lr / 25.0;
    let final_lr = initial_lr / 1e4;
    if clamped < up_steps {
        let t = clamped as f64 / up_steps as f64;
        let cos = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
        initial_lr + (max_lr - initial_lr) * cos
    } else {
        let down_steps = total.saturating_sub(up_steps).max(1);
        let t = ((clamped - up_steps) as f64 / down_steps as f64).min(1.0);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
        final_lr + (max_lr - final_lr) * cos
    }
}

/// Cosine learning rate decay schedule.
pub fn cosine_decay(lr: f64, step: usize, total_steps: usize) -> f64 {
    let t = (step.min(total_steps) as f64) / (total_steps.max(1) as f64);
    lr * 0.5 * (1.0 + (std::f64::consts::PI * t).cos())
}

/// Linear warmup followed by cosine decay.
pub fn warmup_cosine(lr: f64, step: usize, warmup_steps: usize, total_steps: usize) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        lr * ((step + 1) as f64 / warmup_steps as f64)
    } else {
        cosine_decay(
            lr,
            step.saturating_sub(warmup_steps),
            total_steps.saturating_sub(warmup_steps).max(1),
        )
    }
}

/// Warmup-Stable-Decay (WSD) learning rate schedule.
///
/// Linearly warms up over `warmup_steps`, holds steady at `lr` until `total_steps - decay_steps`,
/// then decays linearly down to `min_lr` over the final `decay_steps`.
pub fn wsd_schedule(
    lr: f64,
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
    decay_steps: usize,
    min_lr: f64,
) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        return lr * ((step + 1) as f64 / warmup_steps as f64);
    }
    let decay_start = total_steps.saturating_sub(decay_steps).max(warmup_steps);
    if step < decay_start || decay_steps == 0 {
        return lr;
    }
    let t = ((step - decay_start) as f64 / decay_steps as f64).min(1.0);
    lr + (min_lr - lr) * t
}
