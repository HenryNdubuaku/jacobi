use std::time::Instant;

use jacobi::prelude::*;
use jacobi::runtime::installed_accelerator;

#[module]
struct BenchNet {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    w3: Tensor,
}

impl BenchNet {
    fn init(hidden: usize) -> Self {
        let w1 = Tensor::arange(0.0, hidden as f64, 1.0)
            .sin()
            .reshape(&[1, hidden]);
        let b1 = Tensor::zeros(&[hidden]);
        let w2 = Tensor::arange(0.0, (hidden * hidden) as f64, 1.0)
            .sin()
            .reshape(&[hidden, hidden])
            * 0.03;
        let b2 = Tensor::zeros(&[hidden]);
        let w3 = Tensor::arange(0.0, hidden as f64, 1.0)
            .sin()
            .reshape(&[hidden, 1])
            * 0.05;
        Self { w1, b1, w2, b2, w3 }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h1 = (x.matmul(&self.w1) + &self.b1).tanh();
        let h2 = (h1.matmul(&self.w2) + &self.b2).tanh();
        h2.matmul(&self.w3)
    }

    fn loss(&self, x: &Tensor, t: &Tensor) -> Tensor {
        nn::mse(&self.forward(x), t)
    }
}

fn main() -> Result<()> {
    let steps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    println!(
        "{} full-batch steps of a 1-1024-1024-1 tanh net on 2048 points of sin(x), f32",
        steps
    );

    let mut backends = vec![Backend::Cpu];
    if let Ok(path) = std::env::var("PJRT_PLUGIN_PATH") {
        if !path.is_empty() && std::path::Path::new(&path).exists() {
            backends.push(Backend::PluginPath(std::path::PathBuf::from(path)));
        }
    } else if let Some(accel) = installed_accelerator() {
        backends.push(match accel {
            "cuda" => Backend::Cuda,
            "metal" => Backend::Metal,
            "tpu" => Backend::Tpu,
            "rocm" => Backend::Rocm,
            "oneapi" => Backend::OneApi,
            _ => Backend::Cpu,
        });
    }

    let mut cpu_seconds = 0.0f64;
    for backend in backends {
        let attempt = || -> Result<(f32, f32, f64, f64)> {
            use_backend(backend.clone())?;
            let train_fn = jit(move |(): ()| {
                let inputs = Tensor::linspace(-std::f64::consts::PI, std::f64::consts::PI, 2048)
                    .reshape(&[2048, 1]);
                let targets = inputs.sin();
                let net = BenchNet::init(1024);
                let before = net.loss(&inputs, &targets);
                let trained = for_loop(steps, net, |_step, m| {
                    let g = grad(|p| p.loss(&inputs, &targets), &m);
                    m.update(&g, 0.001)
                });
                let after = trained.loss(&inputs, &targets);
                (before, after)
            });

            let t0 = Instant::now();
            let _ = train_fn.mlir(&())?;
            let compiled = t0.elapsed().as_secs_f64();

            let (before_t, after_t) = train_fn.call(())?;
            let before = before_t.item_f32()?;
            let after = after_t.item_f32()?;
            if !after.is_finite() || after >= before {
                return Err(Error::msg(format!(
                    "{}: training failed (loss {} -> {})",
                    backend.name(),
                    before,
                    after
                )));
            }

            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                let t = Instant::now();
                let (_b, a) = train_fn.call(())?;
                let _ = a.item_f32()?;
                times.push(t.elapsed().as_secs_f64());
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            Ok((before, after, compiled, times[2]))
        };

        let mut outcome = attempt();
        if outcome.is_err() && backend == Backend::Metal {
            for _ in 0..2 {
                outcome = attempt();
                if outcome.is_ok() {
                    break;
                }
            }
        }
        let (before, after, compiled, median) = outcome?;
        let speedup = if backend == Backend::Cpu {
            cpu_seconds = median;
            String::new()
        } else {
            format!(", {:.1}x the cpu", cpu_seconds / median)
        };
        let time_str = if median < 1.0 {
            format!("{:.4}s", median)
        } else {
            format!("{:.2}s", median)
        };
        println!(
            "{}: ok, loss {:.4} -> {:.4} (compiled in {:.2}s, trained in {} median of 5{})",
            backend.name(),
            before,
            after,
            compiled,
            time_str,
            speedup
        );
    }
    Ok(())
}
