use jacobi::io;
use jacobi::prelude::*;

#[module]
struct Block {
    attn_norm: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    mlp_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
    head_dim: usize,
}

impl Block {
    fn new(dim: usize, heads: usize) -> Self {
        Self {
            attn_norm: LayerNorm::new(dim),
            q_proj: Linear::new(dim, dim),
            k_proj: Linear::new(dim, dim),
            v_proj: Linear::new(dim, dim),
            out_proj: Linear::new(dim, dim),
            mlp_norm: LayerNorm::new(dim),
            fc1: Linear::new(dim, 4 * dim),
            fc2: Linear::new(4 * dim, dim),
            heads,
            head_dim: dim / heads,
        }
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> Tensor {
        let s = x.shape();
        let (b, t, dim) = (s[0], s[1], s[2]);
        let h = self.attn_norm.forward(x);
        let q = self
            .q_proj
            .forward(&h)
            .reshape(&[b, t, self.heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let k = self
            .k_proj
            .forward(&h)
            .reshape(&[b, t, self.heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(&h)
            .reshape(&[b, t, self.heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let attn = nn::scaled_dot_product_attention(&q, &k, &v, Some(mask))
            .permute(&[0, 2, 1, 3])
            .reshape(&[b, t, dim]);
        let x = x + self.out_proj.forward(&attn);
        let mlp = self
            .fc2
            .forward(&self.fc1.forward(&self.mlp_norm.forward(&x)).relu());
        x + mlp
    }
}

#[module]
struct Gpt {
    tok_emb: Embedding,
    pos_emb: Embedding,
    blocks: Vec<Block>,
    final_norm: LayerNorm,
    head: Linear,
    block_size: usize,
}

impl Gpt {
    fn new(vocab: usize, block_size: usize, dim: usize, heads: usize, layers: usize) -> Self {
        let blocks = (0..layers).map(|_| Block::new(dim, heads)).collect();
        Self {
            tok_emb: Embedding::new(vocab, dim),
            pos_emb: Embedding::new(block_size, dim),
            blocks,
            final_norm: LayerNorm::new(dim),
            head: Linear::new(dim, vocab),
            block_size,
        }
    }

    fn forward(&self, ids: &Tensor) -> Tensor {
        let s = ids.shape();
        let (b, t) = (s[0], s[1]);
        let dim = self.tok_emb.w.shape()[1];
        let flat_tok = self
            .tok_emb
            .forward(&ids.reshape(&[b * t]))
            .reshape(&[b, t, dim]);
        let pos = self.pos_emb.forward(&Tensor::arange(0.0, t as f64, 1.0));
        let mut x = flat_tok + pos;
        let mask = nn::causal_mask(t);
        for block in &self.blocks {
            x = block.forward(&x, &mask);
        }
        self.head.forward(&self.final_norm.forward(&x))
    }

    fn loss(&self, ids: &Tensor, targets: &Tensor) -> Tensor {
        nn::cross_entropy(&self.forward(ids), targets)
    }
}

fn main() -> Result<()> {
    println!("running GPT example on {}", backend_name()?);
    manual_seed(99);

    let block_size = 32;
    let batch_size = 8;

    let sample_text = "To be, or not to be, that is the question:\n\
        Whether 'tis nobler in the mind to suffer\n\
        The slings and arrows of outrageous fortune,\n\
        Or to take arms against a sea of troubles,\n\
        And by opposing end them.\n"
        .repeat(8);
    let bytes: Vec<i32> = sample_text.bytes().map(|b| b as i32).collect();
    let data_len = bytes.len();
    let data = Tensor::from_i32(&bytes, &[data_len]);

    let mut model = Gpt::new(256, block_size, 64, 4, 2);
    let mut opt = Adam::new(&model, 3e-3);

    // No manual RNG key plumbing. Tensor::randint advances PRNG automatically inside for_loop + jit.
    let train_data = data.clone();
    let train_chunk = jit(move |(mut model, mut opt): (Gpt, Adam<Gpt>)| {
        (model, opt) = for_loop(20, (model, opt), |_step, (mut m, mut o)| {
            let starts = Tensor::randint(0, (data_len - block_size - 1) as i64, &[batch_size]);
            let bx = train_data.dynamic_slice(&starts, block_size);
            let by = train_data.dynamic_slice(&(&starts + 1.0), block_size);
            let grads = grad(|p| p.loss(&bx, &by), &m);
            o.step(&mut m, &grads);
            (m, o)
        });
        let eval_x = train_data
            .slice_axis(0, 0, batch_size * block_size)
            .reshape(&[batch_size, block_size]);
        let eval_y = train_data
            .slice_axis(0, 1, batch_size * block_size + 1)
            .reshape(&[batch_size, block_size]);
        let loss = model.loss(&eval_x, &eval_y);
        (model, opt, loss)
    });

    for round in 0..5 {
        let loss;
        (model, opt, loss) = train_chunk.call((model, opt))?;
        println!("round {}: loss = {:.4}", round, loss.item()?);
    }

    // Save and reload weights via safetensors before generation
    let st_path = std::env::temp_dir().join("jacobi_gpt.safetensors");
    model.save(&st_path)?;
    let reloaded = model.load(&st_path)?;
    println!("saved safetensors to {}", st_path.display());

    // Autoregressive generation compiled to a single XLA loop. logits.sample() advances RNG automatically.
    let prompt = data.slice_axis(0, 0, block_size);
    let generate = jit(|(model, window): (Gpt, Tensor)| {
        let generated = Tensor::zeros(&[64]).to_i32();
        let (_win, generated) = for_loop(64, (window, generated), |step, (win, out)| {
            let logits = model
                .forward(&win.reshape(&[1, block_size]))
                .index(0)
                .index(-1);
            let next_tok = logits.sample();
            let next_win = Tensor::concat(
                &[&win.slice_axis(0, 1, block_size), &next_tok.reshape(&[1])],
                0,
            );
            let mask = step.one_hot(64).to_i32();
            let next_out = out + mask * next_tok;
            (next_win, next_out)
        });
        generated
    });

    let generated = generate.call((reloaded, prompt))?;
    println!("generated:\n{}", io::text::decode_bytes(&generated)?);
    Ok(())
}
