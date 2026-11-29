use std::marker::PhantomData;

use jacobi_macros::module;

use super::{Fp8UpdateMode, finalize_param_update, init_master_leaf, spec_master_leaf};
use crate::module::{Module, leaves, named_leaves, unflatten};
use crate::tensor::Tensor;
use crate::transform::{EfficientGrad, EfficientGradConfig};

/// Per-parameter optimizer state for [`EfficientAdamW`], storing either a low-rank projected
/// subspace state or dense moments for small/non-matrix leaves.
#[module]
#[derive(Debug, Clone)]
pub struct EfficientAdamLeaf {
    pub basis: Option<Tensor>,
    pub m: Tensor,
    pub v: Tensor,
    pub v_col: Option<Tensor>,
    pub master: Option<Tensor>,
    pub basis_on_right: bool,
}

impl EfficientAdamLeaf {
    pub fn byte_size(&self) -> usize {
        self.moment_byte_size()
            + self
                .master
                .as_ref()
                .map_or(0, |t| t.numel() * t.dtype().byte_size())
    }

    /// Bytes occupied by optimizer moments and subspace basis (excluding FP8/FP4 master weights).
    pub fn moment_byte_size(&self) -> usize {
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

/// Memory-efficient low-rank AdamW optimizer that projects matrix gradients and optimizer states
/// into a periodically refreshed rank-`r` subspace with optional Adafactor-style factorized variance
/// and configurable FP8/FP4 master weights or unbiased stochastic rounding.
#[module]
#[derive(Debug)]
pub struct EfficientAdamW<M> {
    pub states: Vec<EfficientAdamLeaf>,
    pub step: Tensor,
    pub lr: Tensor,
    pub rank: usize,
    pub min_dim: usize,
    pub update_proj_gap: usize,
    pub power_iters: usize,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub scale: f64,
    pub factorized_var: bool,
    pub fp8_mode: Fp8UpdateMode,
    _marker: PhantomData<M>,
}

impl<M: Module> EfficientAdamW<M> {
    pub fn new(model: &M, lr: f64, rank: usize) -> Self {
        Self::with_options(model, lr, rank, rank.saturating_mul(2), true)
    }

    /// Construct `EfficientAdamW` with an explicit FP8/FP4 weight-update strategy.
    pub fn with_fp8_mode(model: &M, lr: f64, rank: usize, fp8_mode: Fp8UpdateMode) -> Self {
        Self::with_options_and_fp8_mode(model, lr, rank, rank.saturating_mul(2), true, fp8_mode)
    }

    pub fn subspace_variance(model: &M, lr: f64, rank: usize) -> Self {
        Self::with_options(model, lr, rank, rank.saturating_mul(2), false)
    }

    pub fn spec_for(model_spec: &M, lr: f64, rank: usize) -> Self {
        Self::spec_with_options(model_spec, lr, rank, rank.saturating_mul(2), true)
    }

    /// Construct an abstract `EfficientAdamW` spec with an explicit FP8/FP4 weight-update strategy.
    pub fn spec_for_with_fp8_mode(
        model_spec: &M,
        lr: f64,
        rank: usize,
        fp8_mode: Fp8UpdateMode,
    ) -> Self {
        Self::spec_with_options_and_fp8_mode(
            model_spec,
            lr,
            rank,
            rank.saturating_mul(2),
            true,
            fp8_mode,
        )
    }

    pub fn spec_with_options(
        model_spec: &M,
        lr: f64,
        rank: usize,
        min_dim: usize,
        factorized_var: bool,
    ) -> Self {
        Self::spec_with_options_and_fp8_mode(
            model_spec,
            lr,
            rank,
            min_dim,
            factorized_var,
            Fp8UpdateMode::default(),
        )
    }

    pub fn spec_with_options_and_fp8_mode(
        model_spec: &M,
        _lr: f64,
        rank: usize,
        min_dim: usize,
        factorized_var: bool,
        fp8_mode: Fp8UpdateMode,
    ) -> Self {
        let cfg = EfficientGradConfig::new(rank).min_dim(min_dim);
        let states = leaves(model_spec)
            .into_iter()
            .map(|p| {
                let shape = p.shape();
                let dt = crate::transform::state_dtype(p.dtype());
                let master = spec_master_leaf(&p, fp8_mode);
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
                            master,
                            basis_on_right,
                        }
                    } else {
                        EfficientAdamLeaf {
                            basis: Some(Tensor::spec(&basis_shape, dt)),
                            m: m_buf,
                            v: Tensor::spec(&crate::transform::append_dims(batch, rank, large), dt),
                            v_col: None,
                            master,
                            basis_on_right,
                        }
                    }
                } else {
                    EfficientAdamLeaf {
                        basis: None,
                        m: Tensor::spec(&shape, dt),
                        v: Tensor::spec(&shape, dt),
                        v_col: None,
                        master,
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
            power_iters: 1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            scale: 1.0,
            factorized_var,
            fp8_mode,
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
        Self::with_options_and_fp8_mode(
            model,
            lr,
            rank,
            min_dim,
            factorized_var,
            Fp8UpdateMode::default(),
        )
    }

    pub fn with_options_and_fp8_mode(
        model: &M,
        lr: f64,
        rank: usize,
        min_dim: usize,
        factorized_var: bool,
        fp8_mode: Fp8UpdateMode,
    ) -> Self {
        let cfg = EfficientGradConfig::new(rank).min_dim(min_dim);
        let states = leaves(model)
            .into_iter()
            .map(|p| {
                let shape = p.shape();
                let dt = crate::transform::state_dtype(p.dtype());
                let master = init_master_leaf(&p, fp8_mode);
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
                            master,
                            basis_on_right,
                        }
                    } else {
                        EfficientAdamLeaf {
                            basis: Some(basis),
                            m: m_buf,
                            v: Tensor::zeros(&crate::transform::append_dims(batch, rank, large))
                                .to_dtype(dt),
                            v_col: None,
                            master,
                            basis_on_right,
                        }
                    }
                } else {
                    EfficientAdamLeaf {
                        basis: None,
                        m: Tensor::zeros(&shape).to_dtype(dt),
                        v: Tensor::zeros(&shape).to_dtype(dt),
                        v_col: None,
                        master,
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
            power_iters: 1,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            scale: 1.0,
            factorized_var,
            fp8_mode,
            _marker: PhantomData,
        }
    }

    pub fn update_proj_gap(mut self, gap: usize) -> Self {
        self.update_proj_gap = gap.max(1);
        self
    }

    /// Number of randomized subspace power iterations during each basis refresh (default `1`).
    pub fn power_iters(mut self, iters: usize) -> Self {
        self.power_iters = iters.max(1);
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

    pub fn scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Replace the learning-rate scalar tensor directly (for sharded per-device optimizers).
    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
    }

    pub fn bases(&self) -> Vec<Option<Tensor>> {
        self.states.iter().map(|s| s.basis.clone()).collect()
    }

    pub fn value_and_grad(&self, f: impl Fn(M) -> Tensor, model: &M) -> (Tensor, EfficientGrad<M>) {
        self.value_and_grad_inner(f, model, &[], &[])
    }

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
        let cfg = EfficientGradConfig::new(self.rank)
            .min_dim(self.min_dim)
            .power_iters(self.power_iters);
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

    /// Total optimizer state bytes (moments, subspace bases, and any FP8/FP4 master weights).
    pub fn state_bytes(&self) -> usize {
        self.states.iter().map(EfficientAdamLeaf::byte_size).sum()
    }

    /// Optimizer moment and subspace basis bytes only (excluding any FP8/FP4 master weights).
    pub fn moment_state_bytes(&self) -> usize {
        self.states
            .iter()
            .map(EfficientAdamLeaf::moment_byte_size)
            .sum()
    }

    /// Equivalent dense `AdamW` total state bytes (moments + matching FP8/FP4 master weights).
    pub fn dense_adamw_bytes_for_mode(model: &M, fp8_mode: Fp8UpdateMode) -> usize {
        leaves(model)
            .iter()
            .map(|t| {
                let st_dt = crate::transform::state_dtype(t.dtype());
                let moments = 2 * t.numel() * st_dt.byte_size();
                let master = if t.dtype().is_fp8_or_fp4() {
                    t.numel() * fp8_mode.master_bytes_per_param()
                } else {
                    0
                };
                moments + master
            })
            .sum()
    }

    /// Equivalent dense `AdamW` moment-only bytes (using `state_dtype` per leaf).
    pub fn dense_adamw_bytes(model: &M) -> usize {
        Self::dense_adamw_bytes_for_mode(model, Fp8UpdateMode::StochasticRounding)
    }

    /// Apples-to-apples total state compression ratio against dense `AdamW` using the same `fp8_mode`.
    pub fn compression_ratio(&self, model: &M) -> f64 {
        Self::dense_adamw_bytes_for_mode(model, self.fp8_mode) as f64
            / self.state_bytes().max(1) as f64
    }

    /// Moment-only compression ratio against dense `AdamW` moments (excluding master weights).
    pub fn moment_compression_ratio(&self, model: &M) -> f64 {
        Self::dense_adamw_bytes(model) as f64 / self.moment_state_bytes().max(1) as f64
    }

    pub fn step(&mut self, model: &mut M, grads: &EfficientGrad<M>) {
        let next_step = &self.step + 1.0;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - Tensor::constant(b1, self.step.dtype()).pow(&next_step);
        let bc2 = 1.0 - Tensor::constant(b2, self.step.dtype()).pow(&next_step);
        let periodic_refresh = if self.update_proj_gap > 1 {
            let gap = self.update_proj_gap as f64;
            let q_step = (&self.step / gap).floor();
            let rem = &self.step - q_step * gap;
            Some(rem.lt(&Tensor::scalar(0.5)))
        } else {
            None
        };

        let p_leaves = leaves(model);
        let mut new_params = Vec::with_capacity(p_leaves.len());
        let mut new_states = Vec::with_capacity(self.states.len());

        for ((p, st), g) in p_leaves.iter().zip(&self.states).zip(&grads.leaves) {
            let p_dt = p.dtype();
            let st_dt = st.m.dtype();
            match (&st.basis, &g.right) {
                (Some(q_old), Some(g_right)) => {
                    let g_left_st = if g.left.dtype() != st_dt {
                        g.left.cast(st_dt)
                    } else {
                        g.left.clone()
                    };
                    let g_right_st = if g_right.dtype() != st_dt {
                        g_right.cast(st_dt)
                    } else {
                        g_right.clone()
                    };
                    let (q_new, r_grad, q_old_canon) = if g.basis_on_right {
                        (
                            crate::transform::transpose_last2(&g_right_st),
                            crate::transform::transpose_last2(&g_left_st),
                            crate::transform::transpose_last2(q_old),
                        )
                    } else {
                        (g_left_st, g_right_st.clone(), q_old.clone())
                    };
                    let r_shape = r_grad.shape();
                    let nd = r_shape.len();
                    let batch = &r_shape[..nd - 2];
                    let r_dim = r_shape[nd - 2];
                    let l_dim = r_shape[nd - 1];
                    let r_axis = nd - 2;
                    let l_axis = nd - 1;

                    let (m_rot_f, v_rot_f) = match &periodic_refresh {
                        Some(should_refresh) => {
                            let batch_v = batch.to_vec();
                            crate::transform::cond(
                                should_refresh,
                                &(
                                    q_new.clone(),
                                    q_old_canon.clone(),
                                    st.m.clone(),
                                    st.v.clone(),
                                ),
                                move |(qn, qo, m_in, v_in)| {
                                    let rot = crate::transform::transpose_last2(&qn).matmul(&qo);
                                    let m_r = rot.matmul(&m_in).to_f32();
                                    let rot32 = rot.to_f32();
                                    let rot2 = &rot32 * &rot32;
                                    let row_norm = rot2.sum_axes(&[l_axis]).reshape(
                                        &crate::transform::append_dims(&batch_v, r_dim, 1),
                                    ) + 1e-6;
                                    let w_rot = &rot2 / &row_norm;
                                    let v_r = w_rot.matmul(&v_in.to_f32());
                                    (m_r, v_r)
                                },
                                |(_, _, m_in, v_in)| (m_in.to_f32(), v_in.to_f32()),
                            )
                        }
                        None => {
                            let rot =
                                crate::transform::transpose_last2(&q_new).matmul(&q_old_canon);
                            let m_r = rot.matmul(&st.m).to_f32();
                            let rot32 = rot.to_f32();
                            let rot2 = &rot32 * &rot32;
                            let row_norm = rot2
                                .sum_axes(&[l_axis])
                                .reshape(&crate::transform::append_dims(batch, r_dim, 1))
                                + 1e-6;
                            let w_rot = &rot2 / &row_norm;
                            let v_r = w_rot.matmul(&st.v.to_f32());
                            (m_r, v_r)
                        }
                    };
                    let next_m_f = &m_rot_f * b1 + &r_grad.to_f32() * (1.0 - b1);

                    let (next_v_f, next_v_col_f, upd_sub_f) = if let Some(ref v_col_old) = st.v_col
                    {
                        let rg32 = r_grad.to_f32();
                        let g2 = &rg32 * &rg32;
                        let r_mean = g2
                            .mean_axes(&[l_axis])
                            .reshape(&crate::transform::append_dims(batch, r_dim, 1));
                        let c_mean = g2
                            .mean_axes(&[r_axis])
                            .reshape(&crate::transform::append_dims(batch, 1, l_dim));
                        let next_vr = &v_rot_f * b2 + &r_mean * (1.0 - b2);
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
                        let rg32 = r_grad.to_f32();
                        let next_v = &v_rot_f * b2 + (&rg32 * &rg32) * (1.0 - b2);
                        let mh = &next_m_f / &bc1;
                        let vh = &next_v / &bc2;
                        let upd = mh / (vh.sqrt() + self.eps);
                        (next_v, None, upd)
                    };

                    let upd_sub = upd_sub_f.cast(st_dt);
                    let (next_p, next_master) = if p.ndim() >= 3 && p.numel() >= 67_108_864 {
                        let l_dim0 = p.shape()[0];
                        let basis_on_right = g.basis_on_right;
                        let scale = self.scale;
                        let wd = self.weight_decay;
                        let lr = self.lr.clone();
                        let q_src = if basis_on_right {
                            g_right_st.clone()
                        } else {
                            q_new.clone()
                        };
                        let fp8_mode = self.fp8_mode;
                        if let Some(ref mw) = st.master {
                            let mw_dt = mw.dtype();
                            let (p_out, m_out) = crate::transform::for_loop(
                                l_dim0,
                                (p.clone(), mw.clone()),
                                move |idx, (p_acc, m_acc)| {
                                    let m_l = m_acc.dynamic_slice(&idx, 1).to_f32();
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
                                    let next_m_l = if wd != 0.0 {
                                        &m_l - (&scaled_l + &m_l * wd) * &lr
                                    } else {
                                        &m_l - &scaled_l * &lr
                                    };
                                    let lim = p_dt.max_finite();
                                    let clamped = next_m_l.clamp(-lim, lim);
                                    let next_p_l = clamped.cast(p_dt);
                                    (
                                        p_acc.dynamic_update_slice_axis(&next_p_l, 0, &idx),
                                        m_acc.dynamic_update_slice_axis(
                                            &clamped.cast(mw_dt),
                                            0,
                                            &idx,
                                        ),
                                    )
                                },
                            );
                            (p_out, Some(m_out))
                        } else {
                            let p_out =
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
                                    let (next_p_l, _) =
                                        finalize_param_update(next_p32, p_dt, fp8_mode, false);
                                    p_acc.dynamic_update_slice_axis(&next_p_l, 0, &idx)
                                });
                            (p_out, None)
                        }
                    } else {
                        let full_upd = if g.basis_on_right {
                            crate::transform::transpose_last2(&upd_sub).matmul(&g_right_st)
                        } else {
                            q_new.matmul(&upd_sub)
                        };
                        let scaled_upd = if (self.scale - 1.0).abs() > 1e-12 {
                            full_upd.to_f32() * self.scale
                        } else {
                            full_upd.to_f32()
                        };
                        let p32 = match st.master {
                            Some(ref mw) => mw.to_f32(),
                            None => p.to_f32(),
                        };
                        let next_p32 = if self.weight_decay != 0.0 {
                            &p32 - (&scaled_upd + &p32 * self.weight_decay) * &self.lr
                        } else {
                            &p32 - &scaled_upd * &self.lr
                        };
                        finalize_param_update(next_p32, p_dt, self.fp8_mode, st.master.is_some())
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
                        master: next_master,
                        basis_on_right: g.basis_on_right,
                    });
                }
                _ => {
                    let gd = g.to_dense().to_f32();
                    let next_m = st.m.to_f32() * b1 + &gd * (1.0 - b1);
                    let next_v = st.v.to_f32() * b2 + (&gd * &gd) * (1.0 - b2);
                    let mh = &next_m / &bc1;
                    let vh = &next_v / &bc2;
                    let upd = mh / (vh.sqrt() + self.eps);
                    let apply_wd = self.weight_decay != 0.0 && p.ndim() >= 2;
                    let p32 = match st.master {
                        Some(ref mw) => mw.to_f32(),
                        None => p.to_f32(),
                    };
                    let next_p32 = if apply_wd {
                        &p32 - (upd + &p32 * self.weight_decay) * &self.lr
                    } else {
                        &p32 - upd * &self.lr
                    };
                    let (next_p, next_master) =
                        finalize_param_update(next_p32, p_dt, self.fp8_mode, st.master.is_some());
                    new_params.push(next_p);
                    new_states.push(EfficientAdamLeaf {
                        basis: None,
                        m: next_m.cast(st_dt),
                        v: next_v.cast(st_dt),
                        v_col: None,
                        master: next_master,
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
