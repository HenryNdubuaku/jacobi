use jacobi::prelude::*;

#[module]
struct TinyCnn {
    c1: Conv2d,
    c2: Conv2d,
    head: Linear,
}

impl TinyCnn {
    fn new(classes: usize) -> Self {
        Self {
            c1: Conv2d::new(1, 8, 3).stride(2),
            c2: Conv2d::new(8, 16, 3).stride(2),
            head: Linear::new(16, classes),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.c1.forward(x).relu();
        let h = self.c2.forward(&h).relu();
        let pooled = h.mean_axes(&[1, 2]);
        self.head.forward(&pooled)
    }

    fn loss(&self, images: &Tensor, labels: &Tensor) -> Tensor {
        nn::cross_entropy(&self.forward(images), labels)
    }
}

fn main() -> Result<()> {
    println!("running CNN example on {}", backend_name()?);
    manual_seed(7);

    let mut imgs = Vec::new();
    let mut labs = Vec::new();
    for i in 0..32usize {
        let class = i % 2;
        labs.push(class as i32);
        for r in 0..8 {
            for c in 0..8 {
                let on = if class == 0 {
                    r == (i % 6) + 1
                } else {
                    c == (i % 6) + 1
                };
                imgs.push(if on { 1.0f32 } else { 0.0f32 });
            }
        }
    }
    let x = Tensor::from_f32(&imgs, &[32, 8, 8, 1]);
    let y = Tensor::from_i32(&labs, &[32]);

    let mut model = TinyCnn::new(2);
    let mut opt = AdamW::new(&model, 1e-2).weight_decay(1e-4);

    let train_step = jit(move |(mut model, mut opt): (TinyCnn, AdamW<TinyCnn>)| {
        let (loss, grads) = value_and_grad(|m| m.loss(&x, &y), &model);
        opt.step(&mut model, &grads);
        (model, opt, loss)
    });

    for step in 0..40 {
        let loss;
        (model, opt, loss) = train_step.call((model, opt))?;
        if step % 10 == 0 || step == 39 {
            println!("step {:2}: loss = {:.4}", step, loss.item()?);
        }
    }

    let st_path = std::env::temp_dir().join("jacobi_cnn.safetensors");
    model.save(&st_path)?;
    let _reloaded = model.load(&st_path)?;
    println!("saved safetensors to {}", st_path.display());
    Ok(())
}
