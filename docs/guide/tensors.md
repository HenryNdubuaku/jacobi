# Tensors and Math

`Tensor` is Jacobi's core array type. Every operation works the same way eagerly and inside `jit`, `grad`, `vmap`, and compiled loops.

## Creating Tensors

```rust
let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
let b = Tensor::zeros(&[2, 2]);
let c = Tensor::ones(&[2, 2]);
let d = Tensor::arange(0.0, 10.0, 1.0);
let e = Tensor::linspace(-1.0, 1.0, 16);
let s = Tensor::scalar(3.5);
```

## Randomness

Call `manual_seed(42)` once and sample anywhere without manual key splitting. Jacobi stores a Threefry PRNG state on device and threads it automatically through `jit`, `for_loop`, `while_loop`, and `vmap`.

```rust
manual_seed(42);

let u = Tensor::rand(&[32, 64]);
let n = Tensor::randn(&[32, 64]);
let idx = Tensor::randint(0, 100, &[8]);
let perm = Tensor::randperm(32);
let dropped = nn::dropout(&n, 0.1);
let token = logits.sample();
```

## Operations Reference

Standard Rust operators (`+`, `-`, `*`, `/`, `-x`) and NumPy/PyTorch broadcasting work out of the box.

| Group | Methods |
| --- | --- |
| **Elementwise** | `pow`, `powf`, `abs`, `exp`, `log`, `sqrt`, `rsqrt`, `sin`, `cos`, `tanh`, `sigmoid`, `relu`, `gelu`, `silu`, `floor`, `ceil`, `round`, `maximum`, `minimum`, `clamp`, `modulo` |
| **Comparisons** | `eq_tensor`, `ne_tensor`, `lt`, `le`, `gt`, `ge`, `*_scalar`, `Tensor::where_select`, `where_scalars` |
| **Reductions** | `sum`, `mean`, `max`, `min`, `var`, `std`, `norm`, `logsumexp`, `softmax` (plus `*_axis` and `*_axes`) |
| **Linear Algebra** | `matmul`, `matmul_in`, `einsum` (1D, 2D, batched N-D, diagonals, traces, ellipsis) |
| **Shapes** | `reshape`, `flatten`, `unsqueeze`, `squeeze`, `broadcast_to`, `transpose`, `permute`, `concat`, `stack`, `slice_axis`, `dynamic_slice`, `pad`, `reverse` |
| **Indexing & Sort** | `take`, `gather`, `scatter_add`, `index` (supports negative indices like `-1`), `sort`, `argsort`, `argmax`, `argmin`, `one_hot`, `bincount`, `cumsum`, `cumsum_axis` |
| **Vision & Sequences** | `conv1d`, `conv1d_grouped`, `conv2d`, `conv2d_grouped`, `conv3d`, `conv3d_grouped`, `max_pool2d`, `avg_pool2d`, `resize_bilinear`, `crop` |
| **Reading & Casting** | `item`, `item_f64`, `to_vec_f32`, `to_vec_f64`, `to_host`, `to_dtype`, `to_f32`, `to_bf16`, `to_f16`, `to_fp8_e4m3`, `to_fp8_e5m2`, `to_fp4`, `to_i32`, `detach`, `shape`, `dtype`, `numel` |

## Error Handling

Errors never panic inside math expressions. They propagate lazily on `Tensor` and return `Err(jacobi::Error)` when you read a result or call a compiled function.
