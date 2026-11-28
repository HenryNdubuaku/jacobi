# Mini GPT

Full source in [`examples/gpt.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/gpt.rs). Run it with `cargo run --release --example gpt`.

## What This Shows

- Stacking Transformer blocks with `Vec<Block>` inside `#[module]`
- Using `Embedding`, `LayerNorm`, and `nn::causal_mask`
- Sampling random minibatches inside a compiled `for_loop` with `Tensor::randint`
- Compiling a 64-step autoregressive decoding loop using `logits.sample()`

## Fused Training Chunks

Twenty training steps compile into a single device loop, with implicit RNG automatically advancing across steps.

```rust
let train_chunk = jit(move |(mut model, mut opt): (Gpt, Adam<Gpt>)| {
    (model, opt) = for_loop(20, (model, opt), |_step, (mut m, mut o)| {
        let starts = Tensor::randint(0, (data_len - block_size - 1) as i64, &[batch_size]);
        let bx = train_data.dynamic_slice(&starts, block_size);
        let by = train_data.dynamic_slice(&(&starts + 1.0), block_size);
        let grads = grad(|p| p.loss(&bx, &by), &m);
        o.step(&mut m, &grads);
        (m, o)
    });
    let loss = model.loss(&eval_x, &eval_y);
    (model, opt, loss)
});
```

## Compiled Autoregressive Generation

Sixty-four decoding steps also compile into one XLA loop on device.

```rust
let generate = jit(|(model, window): (Gpt, Tensor)| {
    let generated = Tensor::zeros(&[64]).to_i32();
    let (_win, generated) = for_loop(64, (window, generated), |step, (win, out)| {
        let logits = model.forward(&win.reshape(&[1, block_size])).index(0).index(-1);
        let next_tok = logits.sample();
        let next_win = Tensor::concat(
            &[&win.slice_axis(0, 1, block_size), &next_tok.reshape(&[1])],
            0,
        );
        let next_out = out + step.one_hot(64).to_i32() * next_tok;
        (next_win, next_out)
    });
    generated
});
```
