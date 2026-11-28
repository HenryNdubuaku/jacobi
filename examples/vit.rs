use jacobi::prelude::*;

#[module]
struct TransformerBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
    head_dim: usize,
}

impl TransformerBlock {
    fn new(dim: usize, heads: usize) -> Self {
        Self {
            norm1: LayerNorm::new(dim),
            qkv: Linear::new(dim, 3 * dim),
            proj: Linear::new(dim, dim),
            norm2: LayerNorm::new(dim),
            fc1: Linear::new(dim, 4 * dim),
            fc2: Linear::new(4 * dim, dim),
            heads,
            head_dim: dim / heads,
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let s = x.shape();
        let (b, t, dim) = (s[0], s[1], s[2]);
        let h = self.norm1.forward(x);
        let qkv = self
            .qkv
            .forward(&h)
            .reshape(&[b, t, 3, self.heads, self.head_dim])
            .permute(&[2, 0, 3, 1, 4]);
        let attn =
            nn::scaled_dot_product_attention(&qkv.index(0), &qkv.index(1), &qkv.index(2), None)
                .permute(&[0, 2, 1, 3])
                .reshape(&[b, t, dim]);
        let x = x + self.proj.forward(&attn);
        let mlp = self
            .fc2
            .forward(&self.fc1.forward(&self.norm2.forward(&x)).gelu());
        x + mlp
    }
}

#[module]
struct TinyViT {
    patch_proj: Linear,
    cls_token: Tensor,
    pos_emb: Tensor,
    block: TransformerBlock,
    norm: LayerNorm,
    head: Linear,
    patch: usize,
}

impl TinyViT {
    fn new(img_size: usize, patch: usize, dim: usize, heads: usize, classes: usize) -> Self {
        let n_patches = (img_size / patch) * (img_size / patch);
        Self {
            patch_proj: Linear::new(patch * patch, dim),
            cls_token: Tensor::randn(&[1, 1, dim]) * 0.02,
            pos_emb: Tensor::randn(&[1, n_patches + 1, dim]) * 0.02,
            block: TransformerBlock::new(dim, heads),
            norm: LayerNorm::new(dim),
            head: Linear::new(dim, classes),
            patch,
        }
    }

    fn forward(&self, images: &Tensor) -> Tensor {
        let s = images.shape();
        let (b, h, w) = (s[0], s[1], s[2]);
        let p = self.patch;
        let (gh, gw) = (h / p, w / p);
        let patches = images
            .reshape(&[b, gh, p, gw, p])
            .permute(&[0, 1, 3, 2, 4])
            .reshape(&[b, gh * gw, p * p]);
        let tokens = self.patch_proj.forward(&patches);
        let cls = self.cls_token.broadcast_to(&[b, 1, tokens.shape()[2]]);
        let x = Tensor::concat(&[&cls, &tokens], 1) + &self.pos_emb;
        let x = self.block.forward(&x);
        let cls_out = self.norm.forward(&x.slice_axis(1, 0, 1).squeeze(1));
        self.head.forward(&cls_out)
    }
}

fn main() -> Result<()> {
    println!("running ViT example on {}", backend_name()?);
    manual_seed(11);

    let mut model = TinyViT::new(8, 4, 32, 4, 2);
    let mut opt = Adam::new(&model, 1e-2);

    let mut data = Vec::new();
    let mut labels = Vec::new();
    for i in 0..16usize {
        let cls = i % 2;
        labels.push(cls as i32);
        for r in 0..8 {
            for c in 0..8 {
                let v = if (cls == 0 && r < 4) || (cls == 1 && c < 4) {
                    1.0
                } else {
                    0.0
                };
                data.push(v);
            }
        }
    }
    let x = Tensor::from_f32(&data, &[16, 8, 8]);
    let y = Tensor::from_i32(&labels, &[16]);

    let train_step = jit(move |(mut model, mut opt): (TinyViT, Adam<TinyViT>)| {
        let (loss, grads) = value_and_grad(|m| nn::cross_entropy(&m.forward(&x), &y), &model);
        opt.step(&mut model, &grads);
        (model, opt, loss)
    });

    for step in 0..30 {
        let loss;
        (model, opt, loss) = train_step.call((model, opt))?;
        if step % 10 == 0 || step == 29 {
            println!("step {:2}: loss = {:.4}", step, loss.item()?);
        }
    }

    let st_path = std::env::temp_dir().join("jacobi_vit.safetensors");
    model.save(&st_path)?;
    let _reloaded = model.load(&st_path)?;
    println!("saved safetensors to {}", st_path.display());
    Ok(())
}
