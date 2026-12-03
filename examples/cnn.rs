use std::sync::Arc;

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

    let mut samples: Vec<(Vec<f32>, i32)> = Vec::with_capacity(32);
    for i in 0..32usize {
        let class = i % 2;
        let mut img = Vec::with_capacity(64);
        for r in 0..8 {
            for c in 0..8 {
                let on = if class == 0 {
                    r == (i % 6) + 1
                } else {
                    c == (i % 6) + 1
                };
                img.push(if on { 1.0f32 } else { 0.0f32 });
            }
        }
        samples.push((img, class as i32));
    }

    let loader = DataLoader::new(Arc::new(samples), 8, |batch| {
        let b = batch.len();
        let mut imgs = Vec::with_capacity(b * 64);
        let mut labs = Vec::with_capacity(b);
        for (img, lab) in batch {
            imgs.extend_from_slice(&img);
            labs.push(lab);
        }
        (
            HostTensor::from_f32(imgs, vec![b, 8, 8, 1]).unwrap(),
            HostTensor::from_i32(labs, vec![b]).unwrap(),
        )
    })
    .shuffle(true)
    .drop_last(true)
    .num_workers(2)
    .prefetch(2)
    .seed(7);

    let mut model = TinyCnn::new(2);
    let mut opt = AdamW::new(&model, 1e-2).weight_decay(1e-4);

    let train_step = jit(
        |(mut model, mut opt, x, y): (TinyCnn, AdamW<TinyCnn>, Tensor, Tensor)| {
            let (loss, grads) = value_and_grad(|m| m.loss(&x, &y), &model);
            opt.step(&mut model, &grads);
            (model, opt, loss)
        },
    );

    for epoch in 0..10 {
        let mut last_loss = 0.0f32;
        for (hx, hy) in loader.iter_epoch(epoch) {
            let x = Tensor::from_host(&hx);
            let y = Tensor::from_host(&hy);
            let loss;
            (model, opt, loss) = train_step.call((model, opt, x, y))?;
            last_loss = loss.item()?;
        }
        if epoch % 3 == 0 || epoch == 9 {
            println!("epoch {:2}: loss = {:.4}", epoch, last_loss);
        }
    }

    let st_path = std::env::temp_dir().join("jacobi_cnn.safetensors");
    model.save(&st_path)?;
    let _reloaded = model.load(&st_path)?;
    println!("saved safetensors to {}", st_path.display());
    Ok(())
}
