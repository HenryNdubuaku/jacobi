# Mixed Precision and Quantization

Jacobi supports native XLA and GPU low-precision and integer dtypes including `Dtype::BF16`, `Dtype::F16`, `Dtype::F8E4M3FN`, `Dtype::F8E5M2`, `Dtype::F4E2M1FN`, `Dtype::I8`, `Dtype::I16`, and `Dtype::U8`.

## Autocast (`jit_autocast` and `with_autocast`)

Wrap a compiled training step with `jit_autocast(Dtype::BF16, ...)` (or `.autocast(Dtype::F16)`) to automatically cast `f32` inputs of matrix multiplications, `einsum`, and convolutions to `bf16` or `f16` with `f32` accumulation while keeping model weights, reductions, norms, and losses in `f32`.

```rust
let train_step = jit_autocast(Dtype::BF16, move |(mut m, mut o): (MyNet, AdamW<MyNet>)| {
    let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &y), &m);
    o.step(&mut m, &grads);
    (m, o, loss)
});
```

You can also enable autocast inside any closure with `with_autocast(Dtype::BF16, || ...)`.

## Manual BF16 and FP16 Casting

A common, rock-solid pattern is to keep master weights and optimizer moments in `f32`, cast the model to `bf16` inside the compiled step, and let XLA fuse the entire forward and backward pass.

```rust
let train_step = jit(move |(mut m, mut o): (MyNet, AdamW<MyNet>)| {
    let (loss, grads) = value_and_grad(
        |p| nn::mse_loss(&p.to_bf16().forward(&x.to_bf16()).to_f32(), &y),
        &m,
    );
    o.step(&mut m, &grads);
    (m, o, loss)
});
```

`LayerNorm`, `RmsNorm`, `GroupNorm`, `nn::cross_entropy`, and `nn::scaled_dot_product_attention` automatically run reductions and softmax in `f32` when given low-precision inputs so training stays numerically stable.

## FP8 and FP4 Training

For NVIDIA Hopper and Blackwell GPUs and TPUs (as well as XLA CPU testing), Jacobi trains through FP8 and FP4 matmuls in three ways.

1. **Scaled FP8 matmuls** (`nn::fp8_matmul`, `nn::fp8_linear`) are the default FP8 path. Inputs and weights stay in their own dtypes (typically bf16 activations and `f32` master weights). Each is divided by the power of two that brings its absolute maximum to E4M3's `448` before the cast to `F8E4M3FN`, and the product is scaled back, so small weights (std `0.02` at initialisation) keep their bits instead of landing in E4M3's subnormals. With bf16 inputs on CUDA and TPU all three GEMMs run in FP8, the output gradient in `F8E5M2` with its own per-tensor scale. On a 1B language model this trained to within 0.2% of bf16's loss after 2,000 steps, where unscaled E4M3 casts were 4.5% behind.
2. **Block-scaled matmuls** (`nn::block_scaled_matmul` with a `BlockScaledRecipe`, and `nn::fp4_matmul` / `nn::fp4_linear` for NVFP4) give every block of 16 or 32 elements along the contraction axis its own scale: MXFP8 (E4M3 elements, an E8M0 scale per 32), NVFP4 (E2M1 elements, an E4M3 scale per 16 and an `f32` scale per tensor) and MXFP4 (E2M1 elements, an E8M0 scale per 32). On CUDA they emit XLA's `__op$block_scaled_dot`, which runs on cuDNN's block-scaled GEMM for MXFP8 and NVFP4 on Blackwell; MXFP4 and the other backends dequantize first. `BlockScaledRecipe::nvfp4()` is the NVFP4 pretraining recipe: 16 x 16 weight blocks so the forward and backward see the same weights, a random Hadamard transform on the weight gradient's inputs and stochastically rounded gradients. NVFP4 GEMMs run about 1.5x as fast as FP8 ones on a B200, but the quantization passes, written as ordinary XLA ops, cost about as much as that saves.
3. **FP8-stored weights** (`w.cast(Dtype::F8E4M3FN)`) via `nn::quantized_matmul(&x, &w)` and `nn::quantized_linear` keep weights in 1 byte in HBM. On CUDA and TPU, `x` gets a per-tensor power-of-two scale and the GEMM runs natively in FP8 with dynamic per-tensor FP8 backward GEMMs (`JACOBI_FP8_BWD=0|1` overrides), and large stacked `for_loop` FP8 weight gradients accumulate in scaled `F8E5M2`; CPU and Metal multiply in bf16. A stored weight carries no scale of its own, so store it already scaled near E4M3's range, or keep `f32` or bf16 weights and use `nn::fp8_matmul`. FP4-stored weights (`F4E2M1FN`) have no native GEMM without block scales and are widened to bf16.

```rust
// Scaled FP8 and NVFP4 layers (f32 master weights)
let h = nn::fp8_linear(&self.fc1, &x).relu();
let out_fp4 = nn::fp4_linear(&self.fc2, &h);

// Any block-scaled format and recipe
let y = nn::block_scaled_matmul(&x, &w, &nn::BlockScaledRecipe::plain(nn::BlockFormat::Mxfp8));

// FP8-stored weight matmul (native on CUDA/TPU, BF16 fallback on CPU/Metal)
let y = nn::quantized_matmul(&x_bf16, &w_fp8);
```

You can also control accumulation precision directly on any matrix multiplication or Einstein summation with `matmul_in` and `einsum_in`.

```rust
let c = a.to_fp8_e4m3().matmul_in(&b.to_fp8_e4m3(), Dtype::F32);
let e = einsum_in("bhqd,bhkd->bhqk", &[&q_bf16, &k_bf16], Dtype::F32);
```

## Exact Float32 Precision (`Precision::Highest`)

On NVIDIA Ampere, Hopper, and Blackwell GPUs, XLA defaults to TF32 tensor cores for `f32` matmuls and convolutions. Wrap sensitive blocks in `with_precision(Precision::Highest, || ...)` or call `set_default_precision(Precision::Highest)` to emit StableHLO `HIGHEST` precision across forward and backward passes.

```rust
let out = with_precision(Precision::Highest, || a.matmul(&b));
```

## Integer Dtypes (`I8`, `I16`, and `U8`)

`Dtype::I8`, `Dtype::I16` (16-bit PCM audio), and `Dtype::U8` work end to end across PJRT, StableHLO, `HostTensor`, `.safetensors`, `.npy`, and `.onnx` export. Use `matmul_in(..., Dtype::I32)` or `einsum_in(..., Dtype::I32)` for integer quantized contractions with `i32` accumulation.

```rust
let qa = a.to_i8();
let qb = b.to_i8();
let acc = qa.matmul_in(&qb, Dtype::I32);
```
