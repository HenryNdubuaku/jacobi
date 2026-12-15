use super::Linear;
use crate::tensor::Tensor;

pub fn fp8_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    scaled_quant_matmul(x, w, crate::ir::graph::Dtype::F8E4M3FN)
}

pub fn fp4_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let orig_dtype = x.dtype();
    let qdtype = crate::ir::graph::Dtype::F4E2M1FN;
    let max_val = qdtype.max_finite();
    let x32 = if orig_dtype != crate::ir::graph::Dtype::F32 {
        x.to_f32()
    } else {
        x.clone()
    };
    let w32 = if w.dtype() != crate::ir::graph::Dtype::F32 {
        w.to_f32()
    } else {
        w.clone()
    };
    let sx = (x32.abs().max() / max_val).max_scalar(1e-12).detach();
    let sw = (w32.abs().max() / max_val).max_scalar(1e-12).detach();
    let qx = (&x32 / &sx).clamp(-max_val, max_val).to_fp4();
    let qw = (&w32 / &sw).clamp(-max_val, max_val).to_fp4();
    let native_fp4_dot = x
        .engine()
        .or_else(|| crate::runtime::default_engine().ok())
        .map(|e| matches!(e.backend_name(), "cuda" | "tpu"))
        .unwrap_or(false);
    let dot = if native_fp4_dot {
        qx.matmul_in(&qw, crate::ir::graph::Dtype::F32)
    } else {
        qx.to_f32().matmul(&qw.to_f32())
    };
    let out = dot * (&sx * &sw);
    if orig_dtype != crate::ir::graph::Dtype::F32 {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

fn scaled_quant_matmul(x: &Tensor, w: &Tensor, qdtype: crate::ir::graph::Dtype) -> Tensor {
    let orig_dtype = x.dtype();
    let max_val = qdtype.max_finite();
    let x32 = if orig_dtype != crate::ir::graph::Dtype::F32 {
        x.to_f32()
    } else {
        x.clone()
    };
    let w32 = if w.dtype() != crate::ir::graph::Dtype::F32 {
        w.to_f32()
    } else {
        w.clone()
    };
    let sx = (x32.abs().max() / max_val).max_scalar(1e-12).detach();
    let sw = (w32.abs().max() / max_val).max_scalar(1e-12).detach();
    let qx = (&x32 / &sx).clamp(-max_val, max_val).to_dtype(qdtype);
    let qw = (&w32 / &sw).clamp(-max_val, max_val).to_dtype(qdtype);
    let out = qx.matmul_in(&qw, crate::ir::graph::Dtype::F32) * (&sx * &sw);
    if orig_dtype != crate::ir::graph::Dtype::F32 {
        out.to_dtype(orig_dtype)
    } else {
        out
    }
}

pub fn fp8_linear(linear: &Linear, x: &Tensor) -> Tensor {
    fp8_matmul(x, &linear.w) + &linear.b
}

pub fn fp4_linear(linear: &Linear, x: &Tensor) -> Tensor {
    fp4_matmul(x, &linear.w) + &linear.b
}

pub(crate) fn ste_clamp_cast(x: &Tensor, dt: crate::ir::graph::Dtype) -> Tensor {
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

pub fn quantized_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    let w_dt = w.dtype();
    if !w_dt.is_fp8_or_fp4() {
        if x.dtype() != w_dt {
            return x.cast(w_dt).matmul(w);
        }
        return x.matmul(w);
    }
    let native_dot = matches!(
        crate::runtime::backend_name().ok().as_deref(),
        Some("cuda" | "tpu")
    );
    if native_dot {
        ste_clamp_cast(x, w_dt).matmul_in(w, crate::ir::graph::Dtype::BF16)
    } else {
        let x_bf16 = if x.dtype() == crate::ir::graph::Dtype::BF16 {
            x.clone()
        } else {
            x.to_bf16()
        };
        x_bf16.matmul(&w.to_bf16())
    }
}

/// [`quantized_matmul`] with one scale per tensor: `x` (`[..., K]`) and `w` (`[K, N]`, any float
/// dtypes, typically bf16 activations and f32 master weights) are each multiplied by a power of
/// two that brings their absolute maximum to at most 448 before the E4M3 cast, and the product is
/// scaled back, so both use E4M3's range whatever their magnitudes (an unscaled cast of
/// `0.02`-scale weights lands mostly in E4M3's subnormals). Powers of two scale exactly in any
/// dtype, so `x` is scaled in its own dtype and its gradient comes back through the same exact
/// multiply. Gradients pass straight through the casts; on CUDA and TPU the two backward GEMMs run
/// in FP8 too (the output gradient in E5M2 with its own per-tensor scale, as for
/// [`quantized_matmul`]). Returns bf16; the gradients come back in `x`'s and `w`'s dtypes.
pub fn scaled_fp8_matmul(x: &Tensor, w: &Tensor) -> Tensor {
    use crate::ir::graph::Dtype;
    let lim = Dtype::F8E4M3FN.max_finite();
    let scale =
        |t: &Tensor| super::block_scaled::pow2_at_least(&(t.abs().max().to_f32() / lim)).detach();
    let (sx, sw) = (scale(x), scale(w));
    let inv = |s: &Tensor, dt: Dtype| (Tensor::scalar(1.0) / s).cast(dt);
    let xq = ste_clamp_cast(&(x * inv(&sx, x.dtype())), Dtype::F8E4M3FN);
    let wq = ste_clamp_cast(&(w * inv(&sw, w.dtype())), Dtype::F8E4M3FN);
    let native_dot = matches!(
        crate::runtime::backend_name().ok().as_deref(),
        Some("cuda" | "tpu")
    );
    // The GEMM writes bf16 and the scale multiply is left for XLA to fuse into the consumer.
    let y = if native_dot {
        xq.matmul_in(&wq, Dtype::BF16)
    } else {
        xq.to_f32().matmul(&wq.to_f32())
    };
    (y.to_f32() * (sx * sw)).to_bf16()
}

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
    } else {
        let native_dot = matches!(
            crate::runtime::backend_name().ok().as_deref(),
            Some("cuda" | "tpu")
        );
        if native_dot {
            let xq = ste_clamp_cast(&x2, w_dt);
            crate::tensor::einsum_in("mk,nk->mn", &[&xq, w_out_in], crate::ir::graph::Dtype::BF16)
        } else {
            let x_bf16 = if x2.dtype() == crate::ir::graph::Dtype::BF16 {
                x2
            } else {
                x2.to_bf16()
            };
            crate::tensor::einsum("mk,nk->mn", &[&x_bf16, &w_out_in.to_bf16()])
        }
    };
    if x_shape.len() == 2 {
        out2
    } else {
        let mut out_shape = x_shape[..x_shape.len() - 1].to_vec();
        out_shape.push(n);
        out2.reshape(&out_shape)
    }
}
