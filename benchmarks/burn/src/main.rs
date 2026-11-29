use std::time::Instant;

use burn::backend::autodiff::Autodiff;
use burn::backend::{NdArray, Wgpu};
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::{Tensor, TensorData};

const N: usize = 2048;
const H: usize = 1024;
const LR: f32 = 1e-3;

fn sin_vec(len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|i| (i as f32).sin() * scale).collect()
}

fn linspace_vec(start: f32, end: f32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| start + (end - start) * (i as f32) / ((n - 1) as f32))
        .collect()
}

fn run_backend<B: AutodiffBackend>(name: &str, device: &B::Device, steps: usize) {
    let x_vec = linspace_vec(-std::f32::consts::PI, std::f32::consts::PI, N);
    let t_vec: Vec<f32> = x_vec.iter().map(|v| v.sin()).collect();
    let x = Tensor::<B, 2>::from_data(TensorData::new(x_vec, [N, 1]), device);
    let t = Tensor::<B, 2>::from_data(TensorData::new(t_vec, [N, 1]), device);

    let init = || {
        let w1 = Tensor::<B, 2>::from_data(TensorData::new(sin_vec(H, 1.0), [1, H]), device)
            .require_grad();
        let b1 = Tensor::<B, 2>::zeros([1, H], device).require_grad();
        let w2 = Tensor::<B, 2>::from_data(TensorData::new(sin_vec(H * H, 0.03), [H, H]), device)
            .require_grad();
        let b2 = Tensor::<B, 2>::zeros([1, H], device).require_grad();
        let w3 = Tensor::<B, 2>::from_data(TensorData::new(sin_vec(H, 0.05), [H, 1]), device)
            .require_grad();
        (w1, b1, w2, b2, w3)
    };

    let eval_loss = |w1: &Tensor<B, 2>,
                     b1: &Tensor<B, 2>,
                     w2: &Tensor<B, 2>,
                     b2: &Tensor<B, 2>,
                     w3: &Tensor<B, 2>| {
        let h1 = (x.clone().matmul(w1.clone()) + b1.clone()).tanh();
        let h2 = (h1.matmul(w2.clone()) + b2.clone()).tanh();
        let diff = h2.matmul(w3.clone()) - t.clone();
        (diff.clone() * diff).mean()
    };

    let train_once = || {
        let (mut w1, mut b1, mut w2, mut b2, mut w3) = init();
        let before: f32 = eval_loss(&w1, &b1, &w2, &b2, &w3).into_scalar().into();
        for _ in 0..steps {
            let loss = eval_loss(&w1, &b1, &w2, &b2, &w3);
            let grads = loss.backward();
            let gw1 = Tensor::<B, 2>::from_inner(w1.grad(&grads).unwrap());
            let gb1 = Tensor::<B, 2>::from_inner(b1.grad(&grads).unwrap());
            let gw2 = Tensor::<B, 2>::from_inner(w2.grad(&grads).unwrap());
            let gb2 = Tensor::<B, 2>::from_inner(b2.grad(&grads).unwrap());
            let gw3 = Tensor::<B, 2>::from_inner(w3.grad(&grads).unwrap());
            w1 = (w1.detach() - gw1 * LR).require_grad();
            b1 = (b1.detach() - gb1 * LR).require_grad();
            w2 = (w2.detach() - gw2 * LR).require_grad();
            b2 = (b2.detach() - gb2 * LR).require_grad();
            w3 = (w3.detach() - gw3 * LR).require_grad();
        }
        let after: f32 = eval_loss(&w1, &b1, &w2, &b2, &w3).into_scalar().into();
        (before, after)
    };

    let (before, after) = train_once();
    let mut times = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let _ = train_once();
        times.push(t0.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[2];
    let t_str = if med < 1.0 {
        format!("{med:.4}s")
    } else {
        format!("{med:.2}s")
    };
    println!("{name}: ok — loss {before:.4} -> {after:.4} (trained in {t_str} median of 5)");
}

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let cpu_dev = Default::default();
    run_backend::<Autodiff<NdArray>>("burn-cpu", &cpu_dev, steps);
    let gpu_dev = Default::default();
    run_backend::<Autodiff<Wgpu>>("burn-wgpu", &gpu_dev, steps);
}
