# Diffusion Transformer (Rectified Flow Matching)

Full source in [`examples/diffusion.rs`](https://github.com/HenryNdubuaku/jacobi/blob/main/examples/diffusion.rs). Run it with `cargo run --release --example diffusion`.

## What This Shows

- Patchifying 2D NCHW images with `nn::diffusion::patchify_2d` and reconstructing them via `nn::diffusion::unpatchify_2d`
- 2D axial rotary embeddings (`nn::diffusion::rope_2d`) and bidirectional `nn::flash_attention` (`causal = false`)
- Sinusoidal Fourier timestep embeddings (`nn::diffusion::timestep_embedding`) feeding AdaLN-Zero residual blocks (`nn::diffusion::ada_ln_zero`)
- Rectified flow matching training with SD3/Flux logit-normal timesteps (`logit_normal_timesteps`), linear interpolation (`flow_matching_interpolate`), and velocity MSE loss (`flow_matching_loss`)
- Compiled Euler ODE sampling inside a single XLA `for_loop`

## Core Training Step and ODE Sampler

```rust
let train_step = jit(move |(mut m, mut o, data): (MiniDiT, AdamW<MiniDiT>, Tensor)| {
    let x0 = randn(&data.shape());
    let t = logit_normal_timesteps(batch, 0.0, 1.0);
    let x_t = flow_matching_interpolate(&x0, &data, &t);
    let (loss, grads) = value_and_grad(
        |p: MiniDiT| {
            let v_pred = p.forward_velocity(&x_t, &t, &cfg_t);
            flow_matching_loss(&v_pred, &x0, &data, None)
        },
        &m,
    );
    o.step(&mut m, &grads);
    (m, o, loss)
});

let euler_sample = jit(move |(model, z0): (MiniDiT, Tensor)| {
    let dt_step = 1.0 / sample_steps as f64;
    for_loop(sample_steps, z0, |step_idx, x| {
        let t_vec = (step_idx.to_f32() * dt_step).reshape(&[1]).broadcast_to(&[batch]);
        let v = model.forward_velocity(&x, &t_vec, &cfg_s);
        x + v * dt_step
    })
});
```

## Running

```sh
cargo run --release --example diffusion
JACOBI_BACKEND=cpu cargo run --release --example diffusion
```
