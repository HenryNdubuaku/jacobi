use jacobi_macros::module;

use crate::module::{Module, leaves, module_zip_map, unflatten};
use crate::tensor::Tensor;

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
