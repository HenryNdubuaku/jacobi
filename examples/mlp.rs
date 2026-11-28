use jacobi::prelude::*;

#[module]
struct Mlp {
    l1: Linear,
    l2: Linear,
}

impl Mlp {
    fn new(hidden: usize) -> Self {
        Self {
            l1: Linear::new(1, hidden),
            l2: Linear::new(hidden, 1),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.l2.forward(&self.l1.forward(x).tanh())
    }

    fn loss(&self, x: &Tensor, targets: &Tensor) -> Tensor {
        nn::mse_loss(&self.forward(x), targets)
    }
}

fn main() -> Result<()> {
    println!("running MLP example on {}", backend_name()?);
    manual_seed(42);

    let n = 4096;
    let batch_size = 64;
    let batches = n / batch_size;

    let inputs = Tensor::linspace(-std::f64::consts::PI, std::f64::consts::PI, n).reshape(&[n, 1]);
    let targets = inputs.sin();

    let mut model = Mlp::new(128);
    let mut opt = Sgd::new(&model, 0.03);

    // Entire epoch (shuffle + minibatch loop + grad + SGD step) compiles to one fused XLA op.
    let train_epoch = jit(move |(mut model, mut opt): (Mlp, Sgd<Mlp>)| {
        let perm = Tensor::randperm(n);
        let xs = inputs.take(&perm);
        let ts = targets.take(&perm);

        (model, opt) = for_loop(batches, (model, opt), |step, (mut m, mut o)| {
            let start = step * (batch_size as f64);
            let x = xs.dynamic_slice(&start, batch_size);
            let t = ts.dynamic_slice(&start, batch_size);
            let grads = grad(|p| p.loss(&x, &t), &m);
            o.step(&mut m, &grads);
            (m, o)
        });

        let epoch_loss = model.loss(&inputs, &targets);
        (model, opt, epoch_loss)
    });

    for epoch in 0..20 {
        let loss;
        (model, opt, loss) = train_epoch.call((model, opt))?;
        if epoch % 4 == 0 || epoch == 19 {
            println!("epoch {:2}: loss = {:.6}", epoch, loss.item()?);
        }
    }

    // Save & reload weights via safetensors
    let st_path = std::env::temp_dir().join("jacobi_mlp.safetensors");
    model.save(&st_path)?;
    let reloaded = model.load(&st_path)?;

    let eval_x = Tensor::linspace(-std::f64::consts::PI, std::f64::consts::PI, 9).reshape(&[9, 1]);
    let preds = eval(|| reloaded.forward(&eval_x))?;
    println!("eval predictions:\n{}", preds.to_host()?);

    // Export standalone StableHLO MLIR
    let mlir_path = std::env::temp_dir().join("jacobi_mlp.mlir");
    reloaded.export(&eval_x, |m, x| m.forward(&x), &mlir_path)?;
    println!("exported StableHLO to {}", mlir_path.display());

    Ok(())
}
