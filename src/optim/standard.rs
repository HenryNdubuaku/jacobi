//! Standard stateful optimizers ([`Sgd`], [`Adam`], [`AdamW`], [`RMSprop`]) and [`Ema`].

use jacobi_macros::module;

use super::{Fp8UpdateMode, finalize_param_update, init_master_leaf, spec_master_leaf};
use crate::module::{Module, leaves, module_map, module_zip_map, named_leaves, unflatten};
use crate::tensor::Tensor;
use crate::transform::CloneViaLeaves;

/// Stochastic Gradient Descent optimizer with optional momentum, L2 weight decay, and FP8 master weights or stochastic rounding.
#[module]
#[derive(Debug)]
pub struct Sgd<M> {
    pub velocity: Option<M>,
    pub master: Vec<Option<Tensor>>,
    pub lr: Tensor,
    pub momentum: f64,
    pub weight_decay: f64,
    pub fp8_mode: Fp8UpdateMode,
}

impl<M: Module> Sgd<M> {
    /// Creates an SGD optimizer with learning rate `lr` and no momentum.
    pub fn new(model: &M, lr: f64) -> Self {
        Self::with_fp8_mode(model, lr, 0.0, Fp8UpdateMode::default())
    }

    /// Creates an SGD optimizer with learning rate `lr` and momentum factor `momentum`.
    pub fn with_momentum(model: &M, lr: f64, momentum: f64) -> Self {
        Self::with_fp8_mode(model, lr, momentum, Fp8UpdateMode::default())
    }

    /// Construct SGD with an explicit FP8/FP4 weight-update strategy.
    pub fn with_fp8_mode(model: &M, lr: f64, momentum: f64, fp8_mode: Fp8UpdateMode) -> Self {
        let velocity = if momentum != 0.0 {
            Some(module_map(model, |t| {
                let dt = crate::transform::state_dtype(t.dtype());
                Tensor::zeros(&t.shape()).to_dtype(dt)
            }))
        } else {
            None
        };
        let master = leaves(model)
            .into_iter()
            .map(|t| init_master_leaf(&t, fp8_mode))
            .collect();
        Self {
            velocity,
            master,
            lr: Tensor::scalar(lr),
            momentum,
            weight_decay: 0.0,
            fp8_mode,
        }
    }

    /// Build an abstract `Sgd` specification for AOT compilation via `compile_for`.
    pub fn spec_for(model_spec: &M, momentum: f64, fp8_mode: Fp8UpdateMode) -> Self {
        let velocity = if momentum != 0.0 {
            Some(module_map(model_spec, |t| {
                let dt = crate::transform::state_dtype(t.dtype());
                Tensor::spec(&t.shape(), dt)
            }))
        } else {
            None
        };
        let master = leaves(model_spec)
            .into_iter()
            .map(|t| spec_master_leaf(&t, fp8_mode))
            .collect();
        Self {
            velocity,
            master,
            lr: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            momentum,
            weight_decay: 0.0,
            fp8_mode,
        }
    }

    /// Sets L2 weight decay coefficient.
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Updates the scalar learning rate from a host `f64`.
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Updates the learning rate from a scalar device [`Tensor`].
    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
    }

    /// Applies one SGD update to `model` using `grads`.
    pub fn step(&mut self, model: &mut M, grads: &M) {
        let p_leaves = leaves(model);
        let g_leaves = leaves(grads);
        let vel_leaves = self.velocity.as_ref().map(leaves);
        let mut next_vel_leaves = vel_leaves.as_ref().map(|v| Vec::with_capacity(v.len()));
        let mut next_master = Vec::with_capacity(p_leaves.len());
        let mut new_p_leaves = Vec::with_capacity(p_leaves.len());

        for (i, (p, g)) in p_leaves.iter().zip(&g_leaves).enumerate() {
            let p_dt = p.dtype();
            let master_in = self.master.get(i).and_then(|opt| opt.as_ref());
            let p32 = match master_in {
                Some(mw) => mw.to_f32(),
                None => p.to_f32(),
            };
            let g32 = if self.weight_decay != 0.0 {
                g.to_f32() + &p32 * self.weight_decay
            } else {
                g.to_f32()
            };
            let upd = if let Some(ref v_all) = vel_leaves {
                let v_dt = v_all[i].dtype();
                let next_v = v_all[i].to_f32() * self.momentum + g32;
                next_vel_leaves.as_mut().unwrap().push(next_v.cast(v_dt));
                next_v
            } else {
                g32
            };
            let next_p32 = &p32 - upd * &self.lr;
            let (next_p, next_m) =
                finalize_param_update(next_p32, p_dt, self.fp8_mode, master_in.is_some());
            new_p_leaves.push(next_p);
            next_master.push(next_m);
        }

        if let (Some(vel_ref), Some(nv)) = (&self.velocity, next_vel_leaves) {
            self.velocity = Some(unflatten(vel_ref, &nv).expect("sgd velocity unflatten"));
        }
        *model = unflatten(model, &new_p_leaves).expect("sgd model unflatten");
        self.master = next_master;
    }
}

/// Adaptive Moment Estimation (Adam) optimizer with bias-corrected first and second moments
/// and configurable FP8/FP4 master weights or stochastic rounding.
#[module]
#[derive(Debug)]
pub struct Adam<M> {
    pub m: M,
    pub v: M,
    pub master: Vec<Option<Tensor>>,
    pub step: Tensor,
    pub lr: Tensor,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub decay_mask: Option<Vec<bool>>,
    pub fp8_mode: Fp8UpdateMode,
}

impl<M: Module> Adam<M> {
    /// Creates an Adam optimizer with default `betas = (0.9, 0.999)` and `eps = 1e-8`.
    pub fn new(model: &M, lr: f64) -> Self {
        Self::with_fp8_mode(model, lr, Fp8UpdateMode::default())
    }

    /// Construct Adam with an explicit FP8/FP4 weight-update strategy.
    pub fn with_fp8_mode(model: &M, lr: f64, fp8_mode: Fp8UpdateMode) -> Self {
        let state_zeros = module_map(model, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::zeros(&t.shape()).to_dtype(dt)
        });
        let master = leaves(model)
            .into_iter()
            .map(|t| init_master_leaf(&t, fp8_mode))
            .collect();
        Self {
            m: state_zeros.clone_via_leaves(),
            v: state_zeros,
            master,
            step: Tensor::scalar(0.0),
            lr: Tensor::scalar(lr),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decay_mask: None,
            fp8_mode,
        }
    }

    /// Builds an abstract `Adam` specification for AOT compilation via `compile_for`.
    pub fn spec_for(model_spec: &M) -> Self {
        Self::spec_for_with_fp8_mode(model_spec, Fp8UpdateMode::default())
    }

    /// Construct an abstract `Adam` specification for AOT compilation with an explicit FP8/FP4 strategy.
    pub fn spec_for_with_fp8_mode(model_spec: &M, fp8_mode: Fp8UpdateMode) -> Self {
        let state_spec = module_map(model_spec, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::spec(&t.shape(), dt)
        });
        let master = leaves(model_spec)
            .into_iter()
            .map(|t| spec_master_leaf(&t, fp8_mode))
            .collect();
        Self {
            m: state_spec.clone_via_leaves(),
            v: state_spec,
            master,
            step: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            lr: Tensor::spec(&[], crate::ir::graph::Dtype::F32),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decay_mask: None,
            fp8_mode,
        }
    }

    /// Sets the exponential decay rates `(beta1, beta2)` for the first and second moments.
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    /// Sets the denominator stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Sets the decoupled weight decay coefficient.
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Restricts weight decay to leaves where `pred(name, tensor)` returns `true`.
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

    /// Disables weight decay on 0D/1D leaves (such as biases and norm gains).
    pub fn no_decay_1d(self, model: &M) -> Self {
        self.weight_decay_filter(model, |_, t| t.ndim() >= 2)
    }

    /// Updates the scalar learning rate from a host `f64`.
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Updates the learning rate from a scalar device [`Tensor`].
    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
    }

    /// Applies one Adam update to `model` using `grads`.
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
        let mut next_master = Vec::with_capacity(p_leaves.len());
        let mut new_p_leaves = Vec::with_capacity(p_leaves.len());
        for (i, ((p, mi), vi)) in p_leaves.iter().zip(&m_leaves).zip(&v_leaves).enumerate() {
            let p_dt = p.dtype();
            let mh = mi.to_f32() / &bc1;
            let vh = vi.to_f32() / &bc2;
            let upd = mh / (vh.sqrt() + self.eps);
            let apply_wd =
                self.weight_decay != 0.0 && self.decay_mask.as_ref().is_none_or(|mask| mask[i]);
            let master_in = self.master.get(i).and_then(|opt| opt.as_ref());
            let p32 = match master_in {
                Some(mw) => mw.to_f32(),
                None => p.to_f32(),
            };
            let next_p32 = if apply_wd {
                &p32 - (upd + &p32 * self.weight_decay) * &self.lr
            } else {
                &p32 - upd * &self.lr
            };
            let (next_p, next_m) =
                finalize_param_update(next_p32, p_dt, self.fp8_mode, master_in.is_some());
            new_p_leaves.push(next_p);
            next_master.push(next_m);
        }
        *model = unflatten(model, &new_p_leaves).expect("adam model unflatten");
        self.m = next_m;
        self.v = next_v;
        self.master = next_master;
        self.step = next_step;
    }
}

/// Adam optimizer with decoupled weight decay (default `0.01`) and configurable FP8/FP4 update mode.
#[module]
#[derive(Debug)]
pub struct AdamW<M> {
    inner: Adam<M>,
}

impl<M: Module> AdamW<M> {
    /// Creates an `AdamW` optimizer with learning rate `lr` and default weight decay `0.01`.
    pub fn new(model: &M, lr: f64) -> Self {
        Self {
            inner: Adam::new(model, lr).weight_decay(0.01),
        }
    }

    /// Construct `AdamW` with an explicit FP8/FP4 weight-update strategy.
    pub fn with_fp8_mode(model: &M, lr: f64, fp8_mode: Fp8UpdateMode) -> Self {
        Self {
            inner: Adam::with_fp8_mode(model, lr, fp8_mode).weight_decay(0.01),
        }
    }

    /// Builds an abstract `AdamW` specification for AOT compilation via `compile_for`.
    pub fn spec_for(model_spec: &M) -> Self {
        Self {
            inner: Adam::spec_for(model_spec).weight_decay(0.01),
        }
    }

    /// Construct an abstract `AdamW` specification with an explicit FP8/FP4 weight-update strategy.
    pub fn spec_for_with_fp8_mode(model_spec: &M, fp8_mode: Fp8UpdateMode) -> Self {
        Self {
            inner: Adam::spec_for_with_fp8_mode(model_spec, fp8_mode).weight_decay(0.01),
        }
    }

    /// Sets the decoupled weight decay coefficient.
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.inner = self.inner.weight_decay(weight_decay);
        self
    }

    /// Restricts weight decay to leaves where `pred(name, tensor)` returns `true`.
    pub fn weight_decay_filter(
        mut self,
        model: &M,
        pred: impl FnMut(&str, &Tensor) -> bool,
    ) -> Self {
        self.inner = self.inner.weight_decay_filter(model, pred);
        self
    }

    /// Disables weight decay on 0D/1D leaves (such as biases and norm gains).
    pub fn no_decay_1d(mut self, model: &M) -> Self {
        self.inner = self.inner.no_decay_1d(model);
        self
    }

    /// Sets the exponential decay rates `(beta1, beta2)`.
    pub fn betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.inner = self.inner.betas(beta1, beta2);
        self
    }

    /// Sets the denominator stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.inner = self.inner.eps(eps);
        self
    }

    /// Updates the scalar learning rate from a host `f64`.
    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr);
    }

    /// Updates the learning rate from a scalar device [`Tensor`].
    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.inner.set_lr_tensor(lr);
    }

    /// Applies one AdamW update to `model` using `grads`.
    pub fn step(&mut self, model: &mut M, grads: &M) {
        self.inner.step(model, grads);
    }
}

/// RMSprop optimizer tracking an exponential moving average of squared gradients, with optional
/// momentum, L2 weight decay, and FP8/FP4 master weights or stochastic rounding.
#[module]
#[derive(Debug)]
pub struct RMSprop<M> {
    pub sq_avg: M,
    pub momentum_buf: Option<M>,
    pub master: Vec<Option<Tensor>>,
    pub lr: Tensor,
    pub alpha: f64,
    pub eps: f64,
    pub momentum: f64,
    pub weight_decay: f64,
    pub fp8_mode: Fp8UpdateMode,
}

impl<M: Module> RMSprop<M> {
    /// Creates an RMSprop optimizer with default `alpha = 0.99`, `eps = 1e-8`, and no momentum.
    pub fn new(model: &M, lr: f64) -> Self {
        Self::with_fp8_mode(model, lr, 0.0, Fp8UpdateMode::default())
    }

    /// Creates an RMSprop optimizer with learning rate `lr` and momentum factor `momentum`.
    pub fn with_momentum(model: &M, lr: f64, momentum: f64) -> Self {
        Self::with_fp8_mode(model, lr, momentum, Fp8UpdateMode::default())
    }

    /// Construct RMSprop with an explicit FP8/FP4 weight-update strategy.
    pub fn with_fp8_mode(model: &M, lr: f64, momentum: f64, fp8_mode: Fp8UpdateMode) -> Self {
        let state_zeros = module_map(model, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::zeros(&t.shape()).to_dtype(dt)
        });
        let momentum_buf = if momentum != 0.0 {
            Some(state_zeros.clone_via_leaves())
        } else {
            None
        };
        let master = leaves(model)
            .into_iter()
            .map(|t| init_master_leaf(&t, fp8_mode))
            .collect();
        Self {
            sq_avg: state_zeros,
            momentum_buf,
            master,
            lr: Tensor::scalar(lr),
            alpha: 0.99,
            eps: 1e-8,
            momentum,
            weight_decay: 0.0,
            fp8_mode,
        }
    }

    /// Sets the squared-gradient smoothing constant `alpha` (default `0.99`).
    pub fn alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Sets the denominator stability epsilon.
    pub fn eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    /// Sets L2 weight decay coefficient.
    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    /// Updates the scalar learning rate from a host `f64`.
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    /// Updates the learning rate from a scalar device [`Tensor`].
    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
    }

    /// Applies one RMSprop update to `model` using `grads`.
    pub fn step(&mut self, model: &mut M, grads: &M) {
        let p_leaves = leaves(model);
        let g_leaves = leaves(grads);
        let sq_leaves = leaves(&self.sq_avg);
        let buf_leaves = self.momentum_buf.as_ref().map(leaves);
        let mut next_sq_leaves = Vec::with_capacity(sq_leaves.len());
        let mut next_buf_leaves = buf_leaves.as_ref().map(|b| Vec::with_capacity(b.len()));
        let mut next_master = Vec::with_capacity(p_leaves.len());
        let mut new_p_leaves = Vec::with_capacity(p_leaves.len());
        let a = self.alpha;

        for (i, ((p, g), sq)) in p_leaves.iter().zip(&g_leaves).zip(&sq_leaves).enumerate() {
            let p_dt = p.dtype();
            let master_in = self.master.get(i).and_then(|opt| opt.as_ref());
            let p32 = match master_in {
                Some(mw) => mw.to_f32(),
                None => p.to_f32(),
            };
            let g32 = if self.weight_decay != 0.0 {
                g.to_f32() + &p32 * self.weight_decay
            } else {
                g.to_f32()
            };
            let next_sq = sq.to_f32() * a + (&g32 * &g32) * (1.0 - a);
            let scaled = g32 / (next_sq.sqrt() + self.eps);
            next_sq_leaves.push(next_sq.cast(sq.dtype()));

            let upd = if let Some(ref b_all) = buf_leaves {
                let b_dt = b_all[i].dtype();
                let next_b = b_all[i].to_f32() * self.momentum + scaled;
                next_buf_leaves.as_mut().unwrap().push(next_b.cast(b_dt));
                next_b
            } else {
                scaled
            };
            let next_p32 = &p32 - upd * &self.lr;
            let (next_p, next_m) =
                finalize_param_update(next_p32, p_dt, self.fp8_mode, master_in.is_some());
            new_p_leaves.push(next_p);
            next_master.push(next_m);
        }

        if let (Some(buf_ref), Some(nb)) = (&self.momentum_buf, next_buf_leaves) {
            self.momentum_buf = Some(unflatten(buf_ref, &nb).expect("rmsprop momentum unflatten"));
        }
        self.sq_avg = unflatten(&self.sq_avg, &next_sq_leaves).expect("rmsprop sq_avg unflatten");
        *model = unflatten(model, &new_p_leaves).expect("rmsprop model unflatten");
        self.master = next_master;
    }
}

/// Exponential Moving Average (EMA) tracker maintaining a smoothed shadow copy of model parameters.
#[module]
#[derive(Debug)]
pub struct Ema<M> {
    pub shadow: M,
    pub decay: f64,
}

impl<M: Module> Ema<M> {
    /// Clones `model` into the initial EMA shadow weights with smoothing factor `decay`.
    pub fn new(model: &M, decay: f64) -> Self {
        Self {
            shadow: module_map(model, |t| t.clone()),
            decay,
        }
    }

    /// Updates shadow weights via `shadow = decay * shadow + (1 - decay) * model`.
    pub fn step(&mut self, model: &M) {
        let d = self.decay;
        self.shadow = module_zip_map(&self.shadow, model, |s, p| s * d + p * (1.0 - d))
            .expect("ema shadow/model structure match");
    }

    /// Returns a reference to the smoothed shadow parameters.
    pub fn params(&self) -> &M {
        &self.shadow
    }

    /// Copies the smoothed shadow parameters into `model`.
    pub fn copy_to(&self, model: &mut M) {
        *model = module_map(&self.shadow, |t| t.clone());
    }
}
