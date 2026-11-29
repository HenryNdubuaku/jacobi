# Low-Rank Training (`efficient_grad`)

Full source in [`examples/efficient_grad.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/efficient_grad.rs). Run it with `cargo run --release --example efficient_grad`.

## What This Shows

- Training a 4-layer deep MLP (`1-1024-1024-1024-1`) and a 4-layer Transformer language model (`RmsNorm`, SwiGLU, multi-head causal attention) with `EfficientAdamW`
- Comparing full-rank `AdamW` against `EfficientAdamW::new` (Adafactor-style row/column second moment) and `EfficientAdamW::subspace_variance` across ranks `128`, `64`, `32`, and `16`
- Measuring gradient memory, optimizer state memory, total non-weight RAM savings (`86%` to `95%+`), convergence parity, and wall-clock time inside compiled `for_loop` training graphs

## Swapping `AdamW` for `EfficientAdamW`

`EfficientAdamW` keeps the same functional loop structure as `AdamW`. Calling `opt.value_and_grad(...)` projects matrix gradients into a low-rank subspace (`rank`) during reverse-mode differentiation and updates factorized optimizer moments directly in that subspace.

```rust
let opt = EfficientAdamW::new(&model, lr, rank);

let train = jit(move |(m, o): (DeepMlp, EfficientAdamW<DeepMlp>)| {
    for_loop(steps, (m, o), |_, (mut m, mut o)| {
        let (_, g) = o.value_and_grad(|p| loss_fn(&p), &m);
        o.step(&mut m, &g);
        (m, o)
    })
});
```

For multi-GPU and multi-node training, `EfficientAdamW` provides `value_and_grad_dp` and `value_and_grad_hybrid` so inter-node AllReduce transfers only the compact rank-`r` factors instead of full dense gradients.

```rust
let (loss, grads) = opt.value_and_grad_dp(
    |p: MiniTransformer| p.loss(&tokens, &targets),
    &model,
    "dp",
);
opt.step(&mut model, &grads);
```

## Running the Comparison

```sh
cargo run --release --example efficient_grad
JACOBI_BACKEND=cpu cargo run --release --example efficient_grad
```

At production scale, `EfficientAdamW` (rank 32) cuts optimizer state by `98.9%` on `Gemma-4-E4B` (`0.18 GB` vs `16.20 GB`), `97.0%` on `Inkling-2-Mini` (`0.32 GB/GPU` vs `10.79 GB/GPU`), and `98.1%` on `DeepSeek-V4-Flash` (`1.59 GB/GPU` vs `82.69 GB/GPU`), enabling 283B multi-node training on 16x H200 where full AdamW exceeds GPU memory even at batch 1.
