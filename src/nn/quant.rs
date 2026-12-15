use super::Linear;
use crate::ir::graph::Dtype;
use crate::tensor::Tensor;

/// Whether the default backend multiplies FP8 operands natively.
fn native_fp8_dot() -> bool {
    matches!(
        crate::runtime::backend_name().ok().as_deref(),
        Some("cuda" | "tpu")
    )
}

/// The power of two (f32 scalar, no gradient) that brings `t`'s absolute maximum to at most
/// `dt`'s largest finite value: the per-tensor scale of Jacobi's FP8 matmuls.
pub(crate) fn pow2_scale(t: &Tensor, dt: Dtype) -> Tensor {
    super::block_scaled::pow2_at_least(&(t.abs().max().to_f32() / dt.max_finite())).detach()
}

/// `t / s` for a power of two `s` from [`pow2_scale`], cast to `dt` with a straight-through
/// gradient. Dividing by a power of two is exact, so bf16 and f32 inputs are scaled in their own
/// dtype; narrower ones (f16, FP8) in f32, whose range holds any such scale.
pub(crate) fn scaled_cast(t: &Tensor, s: &Tensor, dt: Dtype) -> Tensor {
    let t = match t.dtype() {
        Dtype::BF16 | Dtype::F32 => t.clone(),
        _ => t.to_f32(),
    };
    let inv = (Tensor::scalar(1.0) / s).cast(t.dtype());
    ste_clamp_cast(&(&t * &inv), dt)
}

/// `x @ w` (`x` `[..., K]`, `w` `[K, N]`, any float dtypes, typically bf16 activations and f32
/// master weights) with the GEMMs in FP8 E4M3 and one scale per tensor: `x` and `w` are each
/// divided by the power of two that brings their absolute maximum to at most 448 before the
/// cast, and the product is multiplied back, so both use E4M3's range whatever their magnitudes
/// (an unscaled cast of `0.02`-scale weights would land mostly in E4M3's subnormals). Gradients
/// pass straight through the casts. On CUDA and TPU with bf16 `x`, the GEMM writes bf16 and the
/// two backward GEMMs run in FP8 as well (the output gradient in E5M2 with its own per-tensor
/// scale); other `x` dtypes get an f32 product and higher-precision backward GEMMs. Without a
/// native FP8 dot (CPU, Metal) the quantized operands are multiplied in f32. Returns `x`'s dtype
/// (bf16 for FP8 or FP4 `x`).
pub fn fp8_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let e4m3 = Dtype::F8E4M3FN;
    let (sx, sw) = (pow2_scale(x, e4m3), pow2_scale(w, e4m3));
    let (xq, wq) = (scaled_cast(x, &sx, e4m3), scaled_cast(w, &sw, e4m3));
    let out_dt = if x.dtype().is_fp8_or_fp4() {
        Dtype::BF16
    } else {
        x.dtype()
    };
    let gemm_dt = if out_dt == Dtype::BF16 {
        Dtype::BF16
    } else {
        Dtype::F32
    };
    // The scale multiply is left for XLA to fuse into the consumer.
    let y = if native_fp8_dot() {
        xq.matmul_in(&wq, gemm_dt)
    } else {
        // The barriers keep the narrowing and widening casts from being folded into nothing.
        xq.optimization_barrier()
            .to_f32()
            .matmul(&wq.optimization_barrier().to_f32())
    };
    (y.to_f32() * (sx * sw)).to_dtype(out_dt)
}

/// `x @ w` (`x` `[..., K]`, `w` `[K, N]`) in NVFP4 following the NVFP4 pretraining recipe
/// ([`super::BlockScaledRecipe::nvfp4`]): E2M1 elements with one E4M3 scale per 16 elements and
/// one f32 scale per tensor, 16 x 16 weight blocks, a random Hadamard transform on the weight
/// gradient's inputs and stochastically rounded gradients, all three GEMMs quantized (see
/// [`super::block_scaled_matmul`]). Token counts, `K` and `N` that are not multiples of 32 are
/// zero-padded, which changes no product (each is the contraction of one of the three GEMMs, and
/// cuDNN reads FP4 rows in 128-bit pieces). Returns `x`'s dtype (bf16 for FP8 or FP4 `x`).
pub fn fp4_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let (xs, ws) = (x.shape(), w.shape());
    if ws.len() != 2 || xs.is_empty() || *xs.last().unwrap() != ws[0] {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "fp4_matmul expects x [..., K] and w [K, N], got {xs:?} and {ws:?}"
        )));
    }
    let (k, n) = (ws[0], ws[1]);
    let m: usize = xs[..xs.len() - 1].iter().product();
    let up = |d: usize| d.div_ceil(32) * 32;
    let pad = |d: usize| (up(d) - d) as i64;
    let x2 = x.reshape(&[m, k]);
    let x2 = if up(m) != m || up(k) != k {
        x2.pad(&[(0, pad(m)), (0, pad(k))], 0.0)
    } else {
        x2
    };
    let w2 = if up(k) != k || up(n) != n {
        w.pad(&[(0, pad(k)), (0, pad(n))], 0.0)
    } else {
        w.clone()
    };
    let y = super::block_scaled_matmul(&x2, &w2, &super::BlockScaledRecipe::nvfp4());
    let y = if up(m) != m || up(n) != n {
        y.slice_axis(0, 0, m).slice_axis(1, 0, n)
    } else {
        y
    };
    let mut out_shape = xs[..xs.len() - 1].to_vec();
    out_shape.push(n);
    let y = y.reshape(&out_shape);
    if x.dtype() == Dtype::BF16 || x.dtype().is_fp8_or_fp4() {
        y
    } else {
        y.to_dtype(x.dtype())
    }
}

pub fn fp8_linear(linear: &Linear, x: &Tensor) -> Tensor {
    fp8_matmul(x, &linear.w) + &linear.b
}

pub fn fp4_linear(linear: &Linear, x: &Tensor) -> Tensor {
    fp4_matmul(x, &linear.w) + &linear.b
}

pub(crate) fn ste_clamp_cast(x: &Tensor, dt: Dtype) -> Tensor {
    let orig_dt = x.dtype();
    let lim = dt.max_finite();
    crate::transform::custom_vjp(
        x,
        |t| (t.clamp(-lim, lim).cast(dt), ()),
        |(), g| {
            if g.dtype() == orig_dt {
                g
            } else {
                g.cast(orig_dt)
            }
        },
    )
}

/// Whether a dot against weights stored in `w_dt` runs natively: FP8 weights on CUDA and TPU. A
/// plain E2M1 dot has no native kernel (FP4 tensor cores need block scales, see
/// [`super::block_scaled_matmul`]), so FP4-stored weights are widened like on CPU.
fn native_stored_dot(w_dt: Dtype) -> bool {
    matches!(w_dt, Dtype::F8E4M3FN | Dtype::F8E5M2) && native_fp8_dot()
}

/// `dot(x, w)` (a product written in bf16) against weights `w` stored in FP8, natively: `x` is
/// divided by the power of two that brings its absolute maximum to `w`'s range, cast to `w`'s
/// dtype, multiplied (the bf16 product lets the backward GEMMs run in FP8 too) and scaled back.
/// Stored FP8 weights carry no scale of their own: store them already scaled near the format's
/// range, or keep wider weights and use [`fp8_matmul`], which scales both operands.
pub(crate) fn stored_fp8_dot(
    x: &Tensor,
    w: &Tensor,
    dot: impl Fn(&Tensor, &Tensor) -> Tensor,
) -> Tensor {
    let sx = pow2_scale(x, w.dtype());
    let y = dot(&scaled_cast(x, &sx, w.dtype()), w);
    (y.to_f32() * sx).to_bf16()
}

/// `x @ w` for weights `w` `[K, N]` stored in any float dtype. FP8-stored weights run a native FP8
/// GEMM on CUDA and TPU with a per-tensor power-of-two scale on `x` and return bf16; other
/// backends and FP4-stored weights multiply in bf16. Wider weights multiply in their own dtype,
/// `x` cast to it. A stored FP8 weight carries no scale of its own: store it already scaled near
/// the format's range, or keep wider weights and use [`fp8_matmul`], which scales both operands.
pub fn quantized_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let w_dt = w.dtype();
    if !w_dt.is_fp8_or_fp4() {
        if x.dtype() != w_dt {
            return x.cast(w_dt).matmul(w);
        }
        return x.matmul(w);
    }
    if native_stored_dot(w_dt) {
        stored_fp8_dot(x, w, |xq, w| xq.matmul_in(w, Dtype::BF16))
    } else {
        x.to_bf16().matmul(&w.to_bf16())
    }
}

/// `x @ w_out_in^T` for `x` `[..., K]` and weights `w_out_in` `[N, K]` stored in any float dtype,
/// with [`quantized_matmul`]'s dispatch.
pub fn quantized_linear(x: &Tensor, w_out_in: &Tensor) -> Tensor {
    let x_shape = x.shape();
    let w_shape = w_out_in.shape();
    if x_shape.len() < 2 || w_shape.len() != 2 {
        return Tensor::from_error(crate::error::Error::msg(format!(
            "quantized_linear expects x [..., K] and w [N, K], got x={x_shape:?}, w={w_shape:?}"
        )));
    }
    let k = *x_shape.last().unwrap();
    let n = w_shape[0];
    let m: usize = x_shape[..x_shape.len() - 1].iter().product();
    let x2 = if x_shape.len() == 2 {
        x.clone()
    } else {
        x.reshape(&[m, k])
    };
    let w_dt = w_out_in.dtype();
    let out2 = if !w_dt.is_fp8_or_fp4() {
        if x2.dtype() != w_dt {
            crate::tensor::einsum("mk,nk->mn", &[&x2.cast(w_dt), w_out_in])
        } else {
            crate::tensor::einsum("mk,nk->mn", &[&x2, w_out_in])
        }
    } else if native_stored_dot(w_dt) {
        stored_fp8_dot(&x2, w_out_in, |xq, w| {
            crate::tensor::einsum_in("mk,nk->mn", &[xq, w], Dtype::BF16)
        })
    } else {
        crate::tensor::einsum("mk,nk->mn", &[&x2.to_bf16(), &w_out_in.to_bf16()])
    };
    if x_shape.len() == 2 {
        out2
    } else {
        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n);
        out2.reshape(&out_shape)
    }
}
