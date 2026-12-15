//! Block-scaled low-precision matmuls: MXFP8, NVFP4 and MXFP4.
//!
//! A block-scaled tensor stores small elements (FP8 E4M3 or FP4 E2M1) with one scale per block of
//! consecutive elements along the contraction axis, so each block uses its element type's whole
//! range. NVIDIA Blackwell tensor cores multiply such operands natively. On CUDA,
//! [`block_scaled_dot`] emits XLA's `__op$block_scaled_dot` custom call, which XLA lowers to
//! cuDNN's block-scaled GEMM when the GPU and cuDNN support the format (MXFP8 and NVFP4 on
//! Blackwell) and otherwise expands into a dequantize and a dot itself. Every other backend runs
//! the same arithmetic as an explicit dequantize and an f32 matmul.
//!
//! [`block_scaled_matmul`] is a training matmul with a custom backward that quantizes all three
//! GEMMs (forward, input gradient, weight gradient) following [`BlockScaledRecipe`]: optional 2-D
//! weight blocks so the forward and backward see the same quantized weight, an optional 16-point
//! random Hadamard transform on the weight-gradient GEMM's inputs, and optional stochastic
//! rounding of the output gradient (NVIDIA, "Pretraining Large Language Models with NVFP4", 2025).
//!
//! The quantization itself is ordinary XLA ops: per tensor, one pass for the block maxima and one
//! that scales, rounds and casts (the weight gradient's operands are quantized along the token
//! axis, transposed on the way). On a B200 the NVFP4 GEMMs run about 1.5 times as fast as
//! per-tensor FP8 ones, but these passes over the activations and gradients cost about as much
//! as the GEMMs save, so a whole training step runs at roughly bf16's speed.

use crate::error::Error;
use crate::ir::graph::{BVal, Dtype, OpKind};
use crate::ir::trace::{find_engine, trace_or_eager};
use crate::tensor::Tensor;

/// A block-scaled number format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockFormat {
    /// OCP MXFP8: E4M3 elements, one power-of-two (E8M0) scale per 32 elements.
    Mxfp8,
    /// NVFP4: E2M1 elements, one E4M3 scale per 16 elements and one f32 scale per tensor.
    Nvfp4,
    /// OCP MXFP4: E2M1 elements, one power-of-two (E8M0) scale per 32 elements.
    Mxfp4,
}

impl BlockFormat {
    /// Elements per scale.
    pub fn block(self) -> usize {
        match self {
            BlockFormat::Nvfp4 => 16,
            BlockFormat::Mxfp8 | BlockFormat::Mxfp4 => 32,
        }
    }

    /// The element type.
    pub fn element(self) -> Dtype {
        match self {
            BlockFormat::Mxfp8 => Dtype::F8E4M3FN,
            BlockFormat::Nvfp4 | BlockFormat::Mxfp4 => Dtype::F4E2M1FN,
        }
    }

    /// The block scale type.
    pub fn scale(self) -> Dtype {
        match self {
            BlockFormat::Nvfp4 => Dtype::F8E4M3FN,
            BlockFormat::Mxfp8 | BlockFormat::Mxfp4 => Dtype::F8E8M0FNU,
        }
    }

    /// `mxfp8`, `nvfp4` or `mxfp4`.
    pub fn name(self) -> &'static str {
        match self {
            BlockFormat::Mxfp8 => "mxfp8",
            BlockFormat::Nvfp4 => "nvfp4",
            BlockFormat::Mxfp4 => "mxfp4",
        }
    }

    /// The format named `mxfp8`, `nvfp4` or `mxfp4`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "mxfp8" => Some(BlockFormat::Mxfp8),
            "nvfp4" => Some(BlockFormat::Nvfp4),
            "mxfp4" => Some(BlockFormat::Mxfp4),
            _ => None,
        }
    }

    fn max(self) -> f64 {
        self.element().max_finite()
    }
}

/// How a quantized element is rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// Round to nearest, ties to even.
    Nearest,
    /// Round up or down with probability proportional to the distance (unbiased). The draws are a
    /// hash of each element's index and a seed taken from the tensor's absolute maximum, mixed
    /// with `salt`, so two quantizations of one tensor with different salts draw independently.
    Stochastic { salt: u32 },
}

/// What [`block_scaled_matmul`] quantizes and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockScaledRecipe {
    pub format: BlockFormat,
    /// Weight scales over `block x block` tiles instead of `1 x block` rows, so the forward and
    /// the input-gradient GEMMs (which contract the weight along different axes) see the same
    /// quantized weight.
    pub weight_2d: bool,
    /// A 16-point random Hadamard transform (fixed random signs) over the token axis of both
    /// inputs of the weight-gradient GEMM, which spreads outliers across blocks. The transform is
    /// orthogonal, so the product is unchanged before quantization.
    pub hadamard: bool,
    /// Stochastic rounding of the output gradient in both backward GEMMs.
    pub stochastic: bool,
}

impl BlockScaledRecipe {
    /// The NVFP4 pretraining recipe: 16 x 16 weight blocks, the random Hadamard transform on the
    /// weight gradient's inputs, stochastic rounding of gradients, round to nearest elsewhere.
    pub fn nvfp4() -> Self {
        Self {
            format: BlockFormat::Nvfp4,
            weight_2d: true,
            hadamard: true,
            stochastic: true,
        }
    }

    /// MXFP8 for every GEMM: 1 x 32 blocks, E4M3 elements for all tensors, round to nearest.
    pub fn mxfp8() -> Self {
        Self::plain(BlockFormat::Mxfp8)
    }

    /// `format` with 1-D blocks, no transform and round to nearest everywhere.
    pub fn plain(format: BlockFormat) -> Self {
        Self {
            format,
            weight_2d: false,
            hadamard: false,
            stochastic: false,
        }
    }
}

/// A tensor quantized along its last axis.
#[derive(Debug, Clone)]
pub struct BlockQuantized {
    /// Elements, `[..., K]`, in the format's element type.
    pub data: Tensor,
    /// One scale per block of the last axis, `[..., K / block]`, in the format's scale type.
    pub scales: Tensor,
    /// The per-tensor decode scale, an f32 scalar (1 for the MX formats).
    pub decode: Tensor,
}

fn err(msg: String) -> Tensor {
    Tensor::from_error(Error::msg(msg))
}

fn u32_binop(a: &Tensor, b: &Tensor, name: &'static str) -> Tensor {
    let eng = match find_engine(&[a, b]) {
        Ok(e) => e,
        Err(e) => return Tensor::from_error(e),
    };
    trace_or_eager(eng.as_ref(), |tr| {
        let x = tr.lift(a)?;
        let y = tr.lift(b)?;
        tr.graph.bewise(name, x, y)
    })
}

fn u32_const(v: u32) -> Tensor {
    Tensor::from_u32(&[v], &[])
}

/// `0, 1, ..., n - 1` as u32.
fn index_u32(n: usize, like: &Tensor) -> Tensor {
    let eng = match find_engine(&[like]) {
        Ok(e) => e,
        Err(e) => return Tensor::from_error(e),
    };
    trace_or_eager(eng.as_ref(), |tr| {
        let iota = tr.graph.emit(OpKind::Iota, vec![], vec![n], Dtype::I32);
        Ok(BVal {
            val: tr.graph.convert(&iota, Dtype::U32),
            bdims: 0,
        })
    })
}

/// Uniform draws in `(0, 1)` of `shape`: the murmur3 finalizer of each element's flat index
/// (times the golden ratio) plus `seed` (a u32 scalar), its top 24 bits as `(bits + 0.5) / 2^24`.
/// Elementwise, so XLA fuses it into the consumer instead of storing the draws.
fn hashed_uniform(shape: &[usize], seed: &Tensor) -> Tensor {
    let n: usize = shape.iter().product();
    let mul = |a: &Tensor, c: u32| u32_binop(a, &u32_const(c), "multiply");
    let xorshift = |a: &Tensor, s: u32| {
        u32_binop(
            a,
            &u32_binop(a, &u32_const(s), "shift_right_logical"),
            "xor",
        )
    };
    let mut h = u32_binop(&mul(&index_u32(n, seed), 0x9E37_79B1), seed, "add");
    h = xorshift(&h, 16);
    h = mul(&h, 0x85EB_CA6B);
    h = xorshift(&h, 13);
    h = mul(&h, 0xC2B2_AE35);
    h = xorshift(&h, 16);
    let top = u32_binop(&h, &u32_const(8), "shift_right_logical");
    ((top.to_f32() + 0.5) * (1.0 / 16_777_216.0)).reshape(shape)
}

/// A u32 seed that changes with the tensor's absolute maximum `amax` (f32 scalar), mixed with
/// `salt`.
fn seed_from(amax: &Tensor, salt: u32) -> Tensor {
    let l = amax.max_scalar(1e-30).log2() * 4096.0;
    let frac = &l - l.floor();
    let s = (frac * 16_777_215.0).floor().to_u32();
    let s = u32_binop(&s, &u32_const(salt.wrapping_mul(0x2545_F491)), "xor");
    u32_binop(&s, &u32_const(0x9E37_79B9), "multiply")
}

/// The power of two nearest `t` by mantissa (an exact f32 power of two), via E8M0. Kept within
/// 2^-126 (f32's smallest normal, since backends may flush subnormals) and 2^127.
fn nearest_pow2(t: &Tensor) -> Tensor {
    widen(
        &t.clamp(2f64.powi(-126), 2f64.powi(127))
            .cast(Dtype::F8E8M0FNU),
    )
}

/// `t` (a narrow float type) as f32, behind an optimization barrier. With excess precision
/// allowed (XLA's default on GPU), XLA folds a narrowing cast followed by a widening one into
/// nothing, which would drop the rounding this module relies on; the barrier keeps the pair.
fn widen(t: &Tensor) -> Tensor {
    t.optimization_barrier().to_f32()
}

/// The smallest power of two at least `t` (f32, positive), between 2^-126 and 2^127.
pub(crate) fn pow2_at_least(t: &Tensor) -> Tensor {
    let t = t.clamp(2f64.powi(-126), 2f64.powi(127));
    let p = nearest_pow2(&t);
    let p = Tensor::where_select(&p.lt(&t), &(&p * 2.0), &p);
    let half = &p * 0.5;
    Tensor::where_select(
        &half.ge(&t).logical_and(&p.gt_scalar(2f64.powi(-126))),
        &half,
        &p,
    )
}

/// The largest power of two at most `a` (f32, at least 2^-126).
fn pow2_at_most(a: &Tensor) -> Tensor {
    let p = nearest_pow2(a);
    Tensor::where_select(&p.gt(a), &(&p * 0.5), &p)
}

/// `v` (f32) rounded onto `dt`'s grid (E2M1 or E4M3), as f32: clamped to the range, then to
/// nearest (ties to even) or, with `u` (uniform `(0, 1)` of `v`'s shape), stochastically.
fn grid_values(v: &Tensor, dt: Dtype, u: Option<&Tensor>) -> Tensor {
    let lim = dt.max_finite();
    let v = v.clamp(-lim, lim);
    let a = v.abs();
    // The grid spacing at `a` and its inverse (multiplications are cheaper than divisions in
    // these memory-bound passes): E2M1 steps by 0.5 below 2, 1 below 4, 2 up to 6; E4M3 by an
    // eighth of the power of two below `a`, with the subnormal step 2^-9 below 2^-6.
    let (step, inv) = match dt {
        Dtype::F4E2M1FN => {
            let pick = |lo: f64, mid: f64, hi: f64| {
                Tensor::where_select(
                    &a.lt_scalar(2.0),
                    &Tensor::scalar(lo),
                    &Tensor::where_select(
                        &a.lt_scalar(4.0),
                        &Tensor::scalar(mid),
                        &Tensor::scalar(hi),
                    ),
                )
            };
            (pick(0.5, 1.0, 2.0), pick(2.0, 1.0, 0.5))
        }
        Dtype::F8E4M3FN => {
            let step = pow2_at_most(&a.max_scalar(2f64.powi(-6))) * 0.125;
            let inv = Tensor::scalar(1.0) / &step;
            (step, inv)
        }
        other => return err(format!("block-scaled elements cannot be {other}")),
    };
    let t = &a * &inv;
    let r = match u {
        // A tie at a step boundary (1.75, 3.5, 5) rounds to the even multiple, which is the
        // even mantissa too.
        None => t.round() * &step,
        Some(u) => {
            let lo = t.floor();
            let frac = &t - &lo;
            (lo + u.lt(&frac).to_f32()) * &step
        }
    }
    .min_scalar(lim);
    Tensor::where_select(&v.lt_scalar(0.0), &-&r, &r)
}

/// `v` (f32) rounded to `dt`; stochastic rounding draws from `u`.
fn round_to(v: &Tensor, dt: Dtype, u: Option<&Tensor>) -> Tensor {
    match u {
        None => {
            let lim = dt.max_finite();
            v.clamp(-lim, lim).cast(dt)
        }
        Some(_) => grid_values(v, dt, u).cast(dt),
    }
}

/// `g` (f32 values already on `dt`'s grid, `[R, C]`) transposed and cast to `dt`. XLA writes
/// 4-bit outputs of transposing fusions several times slower than 8-bit ones, so E2M1 goes
/// through E4M3 (which holds every E2M1 value exactly): the transpose writes E4M3, and a barrier
/// keeps the following contiguous cast to E2M1 from being folded back into it.
fn store_transposed(g: &Tensor, dt: Dtype) -> Tensor {
    let t = g.transpose();
    if dt == Dtype::F4E2M1FN {
        t.cast(Dtype::F8E4M3FN)
            .optimization_barrier()
            .cast(Dtype::F4E2M1FN)
    } else {
        t.cast(dt)
    }
}

/// Per-block scales from per-block absolute maxima `amax_b` (f32) and the tensor's maximum
/// `amax_t` (f32 scalar): the stored scales (the format's scale type), the same as f32, and the
/// per-tensor decode scale (f32 scalar). A block's elements are `x / (scale * decode)`.
fn scales_for(amax_b: &Tensor, amax_t: &Tensor, format: BlockFormat) -> (Tensor, Tensor, Tensor) {
    match format {
        BlockFormat::Nvfp4 => {
            // Per-tensor: the largest block scale lands on E4M3's maximum.
            let enc = Tensor::where_select(
                &amax_t.gt_scalar(0.0),
                &(Tensor::scalar(6.0 * 448.0) / amax_t.max_scalar(1e-30)),
                &Tensor::scalar(1.0),
            );
            let decode = Tensor::scalar(1.0) / &enc;
            let stored = (amax_b * (1.0 / 6.0) * &enc)
                .clamp(0.0, 448.0)
                .cast(Dtype::F8E4M3FN);
            let f = widen(&stored);
            (stored, f, decode)
        }
        BlockFormat::Mxfp8 | BlockFormat::Mxfp4 => {
            let p = pow2_at_least(&(amax_b * (1.0 / format.max())));
            (p.cast(Dtype::F8E8M0FNU), p, Tensor::scalar(1.0))
        }
    }
}

/// Quantizes `x` along its last axis (whose length must be a multiple of the format's block):
/// per-block scales so each block's largest magnitude lands near the element type's maximum, and
/// for NVFP4 a per-tensor scale so the largest block scale lands on E4M3's maximum.
pub fn block_quantize(x: &Tensor, format: BlockFormat, rounding: Rounding) -> BlockQuantized {
    let shape = x.shape();
    let bs = format.block();
    let Some(&k) = shape.last() else {
        let e = err("block_quantize needs at least one axis".into());
        return BlockQuantized {
            data: e.clone(),
            scales: e.clone(),
            decode: e,
        };
    };
    if k % bs != 0 {
        let e = err(format!(
            "block_quantize: last axis {k} is not a multiple of the {} block {bs}",
            format.name()
        ));
        return BlockQuantized {
            data: e.clone(),
            scales: e.clone(),
            decode: e,
        };
    }
    let r = shape.len();
    let mut blocked = shape[..r - 1].to_vec();
    blocked.extend([k / bs, bs]);
    let xb = x.to_f32().reshape(&blocked);
    let amax_b = xb.abs().max_axis(r);
    let amax_t = tensor_amax(&amax_b);
    let (stored, f, decode) = scales_for(&amax_b, &amax_t, format);
    let v = divide_blocks(&xb, &(&f * &decode).unsqueeze(r));
    let u = match rounding {
        Rounding::Nearest => None,
        Rounding::Stochastic { salt } => Some(hashed_uniform(&blocked, &seed_from(&amax_t, salt))),
    };
    let data = round_to(&v, format.element(), u.as_ref()).reshape(&shape);
    BlockQuantized {
        data,
        scales: stored,
        decode,
    }
}

/// The largest of the block maxima `amax_b`. The barrier keeps XLA from folding the two
/// reductions into a second full pass over the tensor.
fn tensor_amax(amax_b: &Tensor) -> Tensor {
    amax_b.optimization_barrier().max()
}

/// `xb / dec`, or 0 where `dec` is 0 (an all-zero block), as a multiplication by the per-block
/// reciprocal.
fn divide_blocks(xb: &Tensor, dec: &Tensor) -> Tensor {
    let pos = dec.gt_scalar(0.0);
    let safe = Tensor::where_select(&pos, dec, &Tensor::scalar(1.0));
    let inv = Tensor::where_select(&pos, &(Tensor::scalar(1.0) / &safe), &Tensor::scalar(0.0));
    xb * inv
}

/// `x` (`[M, K]`) quantized along its first axis as the operand `x^T` (`[K, M]`, blocks along
/// `M`, which must be a multiple of the block): the same as
/// `block_quantize(&x.transpose(), ..)`, after the random Hadamard transform of every 16 rows of
/// `x` when `hadamard` (`M` then a multiple of 16), but computed in `x`'s layout so XLA fuses the
/// transpose into the quantization.
pub fn block_quantize_transposed(
    x: &Tensor,
    format: BlockFormat,
    rounding: Rounding,
    hadamard: bool,
) -> BlockQuantized {
    let s = x.shape();
    let bs = format.block();
    if s.len() != 2 || s[0] % bs != 0 || (hadamard && s[0] % 16 != 0) {
        let e = err(format!(
            "block_quantize_transposed ({}) expects [M, K] with M a multiple of {bs}{}, got {s:?}",
            format.name(),
            if hadamard { " and 16" } else { "" }
        ));
        return BlockQuantized {
            data: e.clone(),
            scales: e.clone(),
            decode: e,
        };
    }
    let (m, k) = (s[0], s[1]);
    // The transform's output is stored (in bf16 for bf16 inputs) before the quantization reads
    // it: computed inside the transposing quantization, XLA emits it several times slower.
    let xf = if hadamard {
        hadamard_axis(x, 0).optimization_barrier().to_f32()
    } else {
        x.to_f32()
    };
    let blocked = [m / bs, bs, k];
    let xb = xf.reshape(&blocked);
    let amax_b = xb.abs().max_axis(1);
    let amax_t = tensor_amax(&amax_b);
    let (stored, f, decode) = scales_for(&amax_b, &amax_t, format);
    let v = divide_blocks(&xb, &(&f * &decode).unsqueeze(1));
    let el = format.element();
    let data = match rounding {
        Rounding::Nearest if el == Dtype::F8E4M3FN => {
            round_to(&v, el, None).reshape(&[m, k]).transpose()
        }
        Rounding::Nearest => store_transposed(&grid_values(&v, el, None).reshape(&[m, k]), el),
        Rounding::Stochastic { salt } => {
            let u = hashed_uniform(&blocked, &seed_from(&amax_t, salt));
            store_transposed(&grid_values(&v, el, Some(&u)).reshape(&[m, k]), el)
        }
    };
    BlockQuantized {
        data,
        scales: stored.transpose(),
        decode,
    }
}

/// `w` (`[R, C]`) quantized over `block x block` tiles (both axes multiples of the block): the
/// quantized elements as f32 values on the element grid `[R, C]`, the tile scales
/// `[R / block, C / block]` in the scale type, and the per-tensor decode scale.
fn quantize_tiles(w: &Tensor, format: BlockFormat) -> (Tensor, Tensor, Tensor) {
    let s = w.shape();
    let bs = format.block();
    let (r, c) = (s[0], s[1]);
    let wb = w.to_f32().reshape(&[r / bs, bs, c / bs, bs]);
    let amax_b = wb.abs().max_axis(3).max_axis(1);
    let amax_t = tensor_amax(&amax_b);
    let (stored, f, decode) = scales_for(&amax_b, &amax_t, format);
    let v = divide_blocks(&wb, &(&f * &decode).reshape(&[r / bs, 1, c / bs, 1]));
    let grid = grid_values(&v, format.element(), None);
    (grid.reshape(&[r, c]), stored, decode)
}

/// The f32 values a [`BlockQuantized`] stands for.
pub fn block_dequantize(q: &BlockQuantized, format: BlockFormat) -> Tensor {
    let shape = q.data.shape();
    let r = shape.len();
    let scales = widen(&q.scales).repeat_interleave(format.block(), r - 1);
    widen(&q.data) * scales * &q.decode
}

fn native_block_dot(t: &Tensor) -> bool {
    if std::env::var("JACOBI_BLOCK_SCALED_EMULATE").ok().as_deref() == Some("1") {
        return false;
    }
    t.engine()
        .or_else(|| crate::runtime::default_engine().ok())
        .map(|e| e.backend_name() == "cuda")
        .unwrap_or(false)
}

/// `a @ b^T` for `a` quantized as `[M, K]` and `b` as `[N, K]` (both along `K`), returned as
/// `[M, N]` in `out` (f32, bf16 or f16), accumulated in f32. On CUDA this is XLA's
/// `__op$block_scaled_dot` custom call (cuDNN's block-scaled GEMM where the GPU supports the
/// format); elsewhere, or with `JACOBI_BLOCK_SCALED_EMULATE=1`, the dequantized operands' f32
/// matmul.
pub fn block_scaled_dot(
    a: &BlockQuantized,
    b: &BlockQuantized,
    format: BlockFormat,
    out: Dtype,
) -> Tensor {
    let (sa, sb) = (a.data.shape(), b.data.shape());
    if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[1] {
        return err(format!(
            "block_scaled_dot expects a [M, K] and b [N, K], got {sa:?} and {sb:?}"
        ));
    }
    let (m, k, n) = (sa[0], sa[1], sb[0]);
    let decode = &a.decode * &b.decode;
    if !native_block_dot(&a.data) {
        let y = crate::tensor::einsum(
            "mk,nk->mn",
            &[&block_dequantize(a, format), &block_dequantize(b, format)],
        );
        return y.cast(out);
    }
    let kb = k / format.block();
    let out_name = match out {
        Dtype::F32 => "F32",
        Dtype::BF16 => "BF16",
        Dtype::F16 => "F16",
        other => return err(format!("block_scaled_dot cannot return {other}")),
    };
    let config = format!(
        "{{\"scaled_dot_backend_config\": {{\"lhs_batch_dimensions\": [0], \"rhs_batch_dimensions\": [0], \"dequantize_type\": \"{out_name}\"}}}}"
    );
    let lay = vec![2i64, 1, 0];
    let y = crate::ffi::custom_call_with_layouts(
        "__op$block_scaled_dot",
        &[
            &a.data.reshape(&[1, m, k]),
            &b.data.reshape(&[1, n, k]),
            &a.scales.reshape(&[1, m, kb]),
            &b.scales.reshape(&[1, n, kb]),
        ],
        &[(&[1, m, n], out)],
        &config,
        2,
        false,
        Some(vec![lay.clone(), lay.clone(), lay.clone(), lay.clone()]),
        Some(vec![lay]),
    )
    .pop()
    .unwrap_or_else(|| err("block_scaled_dot produced no output".into()))
    .reshape(&[m, n]);
    if format == BlockFormat::Nvfp4 {
        (y.to_f32() * decode).cast(out)
    } else {
        y
    }
}

/// Fixed random signs of the 16-point Hadamard transform (one draw, shared by every call).
const HADAMARD_SIGNS: [f32; 16] = [
    1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0,
];

/// The 16-point random Hadamard transform of every 16 consecutive elements of the last axis (its
/// length a multiple of 16): `H16 diag(signs) / 4`, an orthogonal map. Returns f32.
pub fn random_hadamard_transform(x: &Tensor) -> Tensor {
    let r = x.ndim();
    if r == 0 {
        return err("random_hadamard_transform needs at least one axis".into());
    }
    hadamard_axis(x, r - 1).to_f32()
}

/// [`random_hadamard_transform`] along `axis`, as a 16 x 16 matmul per block accumulated in
/// f32: bf16 in and out for bf16 inputs, else f32.
fn hadamard_axis(x: &Tensor, axis: usize) -> Tensor {
    let shape = x.shape();
    let n = shape[axis];
    if n % 16 != 0 {
        return err(format!(
            "random Hadamard transform: axis {axis} of {shape:?} is not a multiple of 16"
        ));
    }
    let lead = &shape[..axis];
    let tail = &shape[axis + 1..];
    let lead_n: usize = lead.iter().product();
    let tail_n: usize = tail.iter().product();
    let dt = if x.dtype() == Dtype::BF16 {
        Dtype::BF16
    } else {
        Dtype::F32
    };
    let h = hadamard_matrix().cast(dt);
    let xc = x.cast(dt);
    let y = if tail_n == 1 {
        crate::tensor::einsum_in("bi,ji->bj", &[&xc.reshape(&[lead_n * n / 16, 16]), &h], dt)
    } else {
        crate::tensor::einsum_in(
            "ji,bit->bjt",
            &[&h, &xc.reshape(&[lead_n * n / 16, 16, tail_n])],
            dt,
        )
    };
    y.reshape(&shape)
}

/// `H16 diag(signs) / 4` as a `[16, 16]` f32 matrix (`H16[j][i] = (-1)^popcount(i & j)`).
fn hadamard_matrix() -> Tensor {
    let mut v = [0f32; 256];
    for j in 0..16usize {
        for i in 0..16usize {
            let h = if (i & j).count_ones() % 2 == 0 {
                0.25
            } else {
                -0.25
            };
            v[j * 16 + i] = h * HADAMARD_SIGNS[i];
        }
    }
    Tensor::from_f32(&v, &[16, 16])
}

/// The weight `w` (`[K, N]`, f32) as the right operand of the forward GEMM (`[N, K]`, blocks
/// along `K`) and of the input-gradient GEMM (`[K, N]`, blocks along `N`).
fn weight_operands(
    w: &Tensor,
    recipe: &BlockScaledRecipe,
    forward: bool,
    backward: bool,
) -> (Option<BlockQuantized>, Option<BlockQuantized>) {
    let format = recipe.format;
    if recipe.weight_2d {
        let (grid, tiles, decode) = quantize_tiles(w, format);
        let bs = format.block();
        let fwd = forward.then(|| BlockQuantized {
            data: store_transposed(&grid, format.element()),
            scales: tiles.transpose().repeat_interleave(bs, 0),
            decode: decode.clone(),
        });
        let bwd = backward.then(|| BlockQuantized {
            data: grid.cast(format.element()),
            scales: tiles.repeat_interleave(bs, 0),
            decode,
        });
        (fwd, bwd)
    } else {
        let fwd = forward.then(|| block_quantize_transposed(w, format, Rounding::Nearest, false));
        let bwd = backward.then(|| block_quantize(w, format, Rounding::Nearest));
        (fwd, bwd)
    }
}

/// `x @ w` for `x` `[..., K]` and `w` `[K, N]` with all three training GEMMs block-scaled per
/// `recipe`, returning bf16 `[..., N]`. The input gradient comes back in `x`'s dtype and the
/// weight gradient in `w`'s (accumulated in f32). `K` and `N` must be multiples of the format's
/// block, and the token count (the product of `x`'s leading axes) a multiple of the block too
/// (and of 16 with the Hadamard transform). On CUDA, cuDNN's NVFP4 GEMMs also need each of the
/// three to be a multiple of 32 (FP4 rows are read in 128-bit pieces); [`super::fp4_matmul`] pads
/// any shape. The forward keeps only the weight-gradient GEMM's quantized copy of `x` for the
/// backward.
pub fn block_scaled_matmul(x: &Tensor, w: &Tensor, recipe: &BlockScaledRecipe) -> Tensor {
    let xs = x.shape();
    let ws = w.shape();
    let format = recipe.format;
    let bs = format.block();
    if ws.len() != 2 || xs.is_empty() || *xs.last().unwrap() != ws[0] {
        return err(format!(
            "block_scaled_matmul expects x [..., K] and w [K, N], got {xs:?} and {ws:?}"
        ));
    }
    let (k, n) = (ws[0], ws[1]);
    let m: usize = xs[..xs.len() - 1].iter().product();
    if k % bs != 0 || n % bs != 0 || m % bs != 0 || (recipe.hadamard && m % 16 != 0) {
        return err(format!(
            "block_scaled_matmul ({}): tokens {m}, K {k} and N {n} must be multiples of {bs}{}",
            format.name(),
            if recipe.hadamard {
                " and tokens of 16"
            } else {
                ""
            }
        ));
    }
    let mut out_shape = xs[..xs.len() - 1].to_vec();
    out_shape.push(n);
    let (x_dt, w_dt) = (x.dtype(), w.dtype());
    let recipe = *recipe;
    let rounding = move |salt: u32| {
        if recipe.stochastic {
            Rounding::Stochastic { salt }
        } else {
            Rounding::Nearest
        }
    };
    crate::transform::custom_vjp(
        &(x.clone(), w.clone()),
        move |(xi, wi)| {
            let x2 = xi.reshape(&[m, k]);
            let xq = block_quantize(&x2, format, Rounding::Nearest);
            let (wf, _) = weight_operands(&wi.to_f32(), &recipe, true, false);
            let y = block_scaled_dot(&xq, &wf.unwrap(), format, Dtype::BF16).reshape(&out_shape);
            // Through a barrier, so XLA does not merge the two quantizations of `x` into one
            // fusion (which it emits far slower than the two).
            let xc = block_quantize_transposed(
                &x2.optimization_barrier(),
                format,
                Rounding::Nearest,
                recipe.hadamard,
            );
            (y, (xc.data, xc.scales, xc.decode, wi))
        },
        move |(xc_data, xc_scales, xc_decode, wi), g| {
            let g2 = g.reshape(&[m, n]);
            let gq = block_quantize(&g2, format, rounding(1));
            let (_, wb) = weight_operands(&wi.to_f32(), &recipe, false, true);
            let dx = block_scaled_dot(&gq, &wb.unwrap(), format, Dtype::BF16)
                .reshape(&xs)
                .to_dtype(x_dt);
            let gc = block_quantize_transposed(
                &g2.optimization_barrier(),
                format,
                rounding(2),
                recipe.hadamard,
            );
            let xc = BlockQuantized {
                data: xc_data,
                scales: xc_scales,
                decode: xc_decode,
            };
            let dw = block_scaled_dot(&xc, &gc, format, Dtype::F32).to_dtype(w_dt);
            (dx, dw)
        },
    )
}
