use jacobi_macros::module;

use crate::module::{Module, leaves, module_map, module_zip_map, named_leaves, unflatten};
use crate::tensor::Tensor;
use crate::transform::CloneViaLeaves;

/// Stochastic Gradient Descent optimizer with optional momentum and L2 weight decay.
#[module]
#[derive(Debug)]
pub struct Sgd<M> {
    pub velocity: Option<M>,
    pub lr: Tensor,
    pub momentum: f64,
    pub weight_decay: f64,
}

impl<M: Module> Sgd<M> {
    pub fn new(_model: &M, lr: f64) -> Self {
        Self {
            velocity: None,
            lr: Tensor::scalar(lr),
            momentum: 0.0,
            weight_decay: 0.0,
        }
    }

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

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
    }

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

/// Adaptive Moment Estimation (Adam) optimizer with bias-corrected first and second moments
/// and automatic FP32 master weights for FP8/FP4 parameters.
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
}

impl<M: Module> Adam<M> {
    pub fn new(model: &M, lr: f64) -> Self {
        let state_zeros = module_map(model, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::zeros(&t.shape()).to_dtype(dt)
        });
        let master = leaves(model)
            .into_iter()
            .map(|t| t.dtype().is_fp8_or_fp4().then(|| t.to_f32()))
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
        }
    }

    pub fn spec_for(model_spec: &M) -> Self {
        let state_spec = module_map(model_spec, |t| {
            let dt = crate::transform::state_dtype(t.dtype());
            Tensor::spec(&t.shape(), dt)
        });
        let master = leaves(model_spec)
            .into_iter()
            .map(|t| {
                t.dtype()
                    .is_fp8_or_fp4()
                    .then(|| Tensor::spec(&t.shape(), crate::ir::graph::Dtype::F32))
            })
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

    pub fn no_decay_1d(self, model: &M) -> Self {
        self.weight_decay_filter(model, |_, t| t.ndim() >= 2)
    }

    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr);
    }

    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
    }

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
                Some(mw) => mw.clone(),
                None => p.to_f32(),
            };
            let next_p32 = if apply_wd {
                &p32 - (upd + &p32 * self.weight_decay) * &self.lr
            } else {
                &p32 - upd * &self.lr
            };
            if p_dt.is_fp8_or_fp4() {
                let lim = p_dt.max_finite();
                let clamped = next_p32.clamp(-lim, lim);
                new_p_leaves.push(clamped.cast(p_dt));
                next_master.push(if master_in.is_some() {
                    Some(clamped)
                } else {
                    None
                });
            } else {
                new_p_leaves.push(next_p32.cast(p_dt));
                next_master.push(None);
            }
        }
        *model = unflatten(model, &new_p_leaves).expect("adam model unflatten");
        self.m = next_m;
        self.v = next_v;
        self.master = next_master;
        self.step = next_step;
    }
}

/// Adam optimizer with decoupled weight decay (default `0.01`).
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

    pub fn spec_for(model_spec: &M) -> Self {
        Self {
            inner: Adam::spec_for(model_spec).weight_decay(0.01),
        }
    }

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.inner = self.inner.weight_decay(weight_decay);
        self
    }

    pub fn weight_decay_filter(
        mut self,
        model: &M,
        pred: impl FnMut(&str, &Tensor) -> bool,
    ) -> Self {
        self.inner = self.inner.weight_decay_filter(model, pred);
        self
    }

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

    pub fn set_lr(&mut self, lr: f64) {
        self.inner.set_lr(lr);
    }

    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.inner.set_lr_tensor(lr);
    }

    pub fn step(&mut self, model: &mut M, grads: &M) {
        self.inner.step(model, grads);
    }
}

/// RMSprop optimizer tracking an exponential moving average of squared gradients, with optional
/// momentum and L2 weight decay.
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

    pub fn set_lr_tensor(&mut self, lr: Tensor) {
        self.lr = lr;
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

/// Exponential Moving Average (EMA) tracker maintaining a smoothed shadow copy of model parameters.
#[module]
#[derive(Debug)]
pub struct Ema<M> {
    pub shadow: M,
    pub decay: f64,
}

impl<M: Module> Ema<M> {
    pub fn new(model: &M, decay: f64) -> Self {
        Self {
            shadow: module_map(model, |t| t.clone()),
            decay,
        }
    }

    pub fn step(&mut self, model: &M) {
        let d = self.decay;
        self.shadow = module_zip_map(&self.shadow, model, |s, p| s * d + p * (1.0 - d))
            .expect("ema shadow/model structure match");
    }

    pub fn params(&self) -> &M {
        &self.shadow
    }

    pub fn copy_to(&self, model: &mut M) {
        *model = module_map(&self.shadow, |t| t.clone());
    }
}
