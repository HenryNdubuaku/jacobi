use jacobi_macros::module;

use crate::module::{Module, leaves, module_map, module_zip_map, unflatten};
use crate::tensor::Tensor;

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
            lr: Tensor::scalar(lr as f32),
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
            lr: Tensor::scalar(lr as f32),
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
        self.lr = Tensor::scalar(lr as f32);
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
}

impl<M: Module> Adam<M> {
    pub fn new(model: &M, lr: f64) -> Self {
        Self {
            m: model.zeros_like(),
            v: model.zeros_like(),
            step: Tensor::scalar(0.0),
            lr: Tensor::scalar(lr as f32),
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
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

    /// Update the learning rate (works across `jit` calls without recompilation).
    pub fn set_lr(&mut self, lr: f64) {
        self.lr = Tensor::scalar(lr as f32);
    }

    /// Apply one Adam/AdamW update in place to `model` and internal moment buffers.
    pub fn step(&mut self, model: &mut M, grads: &M) {
        let next_step = &self.step + 1.0;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let next_m = module_zip_map(&self.m, grads, |m, g| m * b1 + g * (1.0 - b1))
            .expect("adam m/grads structure match");
        let next_v = module_zip_map(&self.v, grads, |v, g| v * b2 + (g * g) * (1.0 - b2))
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
            .map(|((p, mi), vi)| {
                let mh = mi / &bc1;
                let vh = vi / &bc2;
                let upd = mh / (vh.sqrt() + self.eps);
                if self.weight_decay != 0.0 {
                    p - (upd + p * self.weight_decay) * &self.lr
                } else {
                    p - upd * &self.lr
                }
            })
            .collect();
        *model = unflatten(model, &new_p_leaves).expect("adam model unflatten");
        self.m = next_m;
        self.v = next_v;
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

    pub fn weight_decay(mut self, weight_decay: f64) -> Self {
        self.inner = self.inner.weight_decay(weight_decay);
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
