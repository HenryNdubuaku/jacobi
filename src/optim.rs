use jacobi_macros::module;

use crate::module::{Module, leaves, module_map, module_zip_map, named_leaves, unflatten};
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
    pub decay_mask: Option<Vec<bool>>,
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
            .enumerate()
            .map(|(i, ((p, mi), vi))| {
                let mh = mi / &bc1;
                let vh = vi / &bc2;
                let upd = mh / (vh.sqrt() + self.eps);
                let apply_wd =
                    self.weight_decay != 0.0 && self.decay_mask.as_ref().is_none_or(|mask| mask[i]);
                if apply_wd {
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
            lr: Tensor::scalar(lr as f32),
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
            lr: Tensor::scalar(lr as f32),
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
        self.lr = Tensor::scalar(lr as f32);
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
            lr: Tensor::scalar(lr as f32),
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
        self.lr = Tensor::scalar(lr as f32);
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
