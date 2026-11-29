use std::time::Instant;

use dfdx::prelude::*;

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

fn run_cpu(steps: usize) {
    let dev = Cpu::default();
    let x_vec = linspace_vec(-std::f32::consts::PI, std::f32::consts::PI, N);
    let t_vec: Vec<f32> = x_vec.iter().map(|v| v.sin()).collect();
    let x: Tensor<Rank2<N, 1>, f32, Cpu> = dev.tensor_from_vec(x_vec, (Const::<N>, Const::<1>));
    let t: Tensor<Rank2<N, 1>, f32, Cpu> = dev.tensor_from_vec(t_vec, (Const::<N>, Const::<1>));

    let train_once = || {
        let mut w1: Tensor<Rank2<1, H>, f32, Cpu> =
            dev.tensor_from_vec(sin_vec(H, 1.0), (Const::<1>, Const::<H>));
        let mut b1: Tensor<Rank1<H>, f32, Cpu> = dev.zeros();
        let mut w2: Tensor<Rank2<H, H>, f32, Cpu> =
            dev.tensor_from_vec(sin_vec(H * H, 0.03), (Const::<H>, Const::<H>));
        let mut b2: Tensor<Rank1<H>, f32, Cpu> = dev.zeros();
        let mut w3: Tensor<Rank2<H, 1>, f32, Cpu> =
            dev.tensor_from_vec(sin_vec(H, 0.05), (Const::<H>, Const::<1>));

        let eval = |w1: &Tensor<Rank2<1, H>, f32, Cpu>,
                    b1: &Tensor<Rank1<H>, f32, Cpu>,
                    w2: &Tensor<Rank2<H, H>, f32, Cpu>,
                    b2: &Tensor<Rank1<H>, f32, Cpu>,
                    w3: &Tensor<Rank2<H, 1>, f32, Cpu>| {
            let h1 = (x.clone().matmul(w1.clone()) + b1.clone().broadcast::<Rank2<N, H>, _>()).tanh();
            let h2 = (h1.matmul(w2.clone()) + b2.clone().broadcast::<Rank2<N, H>, _>()).tanh();
            let d = h2.matmul(w3.clone()) - t.clone();
            d.square().mean().array()
        };

        let before = eval(&w1, &b1, &w2, &b2, &w3);
        let mut grads = dev.alloc_grads();
        for _ in 0..steps {
            let tw1 = w1.traced(grads);
            let h1 = (x.clone().matmul(tw1) + b1.clone().broadcast::<Rank2<N, H>, _>()).tanh();
            let h2 = (h1.matmul(w2.clone()) + b2.clone().broadcast::<Rank2<N, H>, _>()).tanh();
            let d = h2.matmul(w3.clone()) - t.clone();
            let loss = d.square().mean();
            grads = loss.backward();
            w1 = w1 - grads.get(&w1).clone() * LR;
            b1 = b1 - grads.get(&b1).clone() * LR;
            w2 = w2 - grads.get(&w2).clone() * LR;
            b2 = b2 - grads.get(&b2).clone() * LR;
            w3 = w3 - grads.get(&w3).clone() * LR;
        }
        let after = eval(&w1, &b1, &w2, &b2, &w3);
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
    println!("dfdx-cpu: ok — loss {before:.4} -> {after:.4} (trained in {t_str} median of 5)");
}

fn main() {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    run_cpu(steps);
}
