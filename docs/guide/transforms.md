# Transforms

Jacobi compiles plain Rust closures into fused XLA programs. Every transform composes freely with the others.

## Compilation (`jit` and `eval`)

`jit` traces your function once per unique `(shape, dtype)` signature and caches the compiled executable in memory and on disk (`~/.jacobi/cache`).

```rust
let f = jit(|x: Tensor| (&x * 2.0 + 1.0).tanh().sum());
let out = f.call(Tensor::randn(&[1024]))?;
```

For one-off computations, `eval` compiles and runs a closure right away.

```rust
let out = eval(|| model.forward(&x))?;
```

## Autodiff (`grad`, `value_and_grad`, `jacobian`)

Compute gradients with respect to a `Tensor`, a tuple, or any `#[module]` struct.

```rust
let (loss, grads) = value_and_grad(|m| m.loss(&x, &y), &model);
```

Higher-order derivatives work naturally by nesting `grad`.

```rust
let x = Tensor::scalar(2.5);
let d2 = grad(|t| grad(|u| &u * &u * &u, &t), &x); // 15.0
```

Call `x.detach()` anywhere to stop gradients from flowing through a tensor. For 1D vector functions, `jacobian(|x| f(x), &x)` returns the full Jacobian matrix.

## Vectorization (`vmap`)

`vmap` turns a single-example function into a batched one along axis 0 without manual batch bookkeeping.

```rust
// Per-example gradients in two lines
let per_example_grads = vmap(
    |(xi, ti): (Tensor, Tensor)| grad(|w| mse(&w.matmul(&xi), &ti), &weights),
    &(batch_x, batch_y),
);
```

## Compiled Loops (`for_loop` and `while_loop`)

`for_loop` compiles an entire multi-step training or generation loop into a single `stablehlo.while` op on device, avoiding host round-trips between steps.

```rust
let trained = for_loop(100, model, |_step, mut m| {
    let grads = grad(|p| p.loss(&x, &y), &m);
    m.update_in_place(&grads, 0.01);
    m
});
```

Inside `grad`, `for_loop` unrolls automatically so you can differentiate through loop iterations. For condition-driven loops, use `while_loop(init, |state| cond, |state| body)`.
