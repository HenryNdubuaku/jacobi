# Transforms

Jacobi compiles plain Rust closures into fused XLA programs. Every transform composes freely with the others.

## Compilation (`jit`, `call_async`, and `eval`)

`jit` traces your function once per unique `(shape, dtype)` signature and caches the compiled executable in memory and on disk (`~/.jacobi/cache`). Matching uniquely-owned input and output buffers are donated in place via `tf.aliasing_output` automatically (toggle with `.donate(false)`).

```rust
let f = jit(|x: Tensor| (&x * 2.0 + 1.0).tanh().sum());
let out = f.call(Tensor::randn(&[1024]))?;

// Overlap host data loading with async device execution
let pending = f.call_async(Tensor::randn(&[1024]))?;
let out_async = pending.wait()?;
```

Pair `call_async` with `Prefetcher::new(batch_iter, 2)` to load and preprocess the next host batch on a background thread while the accelerator runs the current step.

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

## Compiled Loops (`for_loop`, `scan`, and `while_loop`)

`for_loop` compiles a fixed-count loop into a single `stablehlo.while` op on device, avoiding host round-trips between steps.

```rust
let trained = for_loop(100, model, |_step, mut m| {
    let grads = grad(|p| p.loss(&x, &y), &m);
    m.update_in_place(&grads, 0.01);
    m
});
```

Inside `grad`, `for_loop` uses compiled reverse-mode differentiation with gradient checkpointing. Instead of unrolling the graph, it saves per-step carried states and rematerializes step activations in a reverse `stablehlo.while` loop so compiled graph size stays constant regardless of step count.

For sequence recurrences that consume a leading axis `[T, ...]` and collect per-step outputs `[T, ...]`, use `scan`.

```rust
let (final_h, ys) = scan(&xs, h0, |h, x_t| {
    let next = (h.matmul(&wh) + x_t).tanh();
    (next.clone(), next)
});
```

For condition-driven loops, use `while_loop(init, |state| cond, |state| body)`.
