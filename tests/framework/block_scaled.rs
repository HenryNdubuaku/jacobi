use crate::init_cpu;
use jacobi::nn::{
    BlockFormat, BlockScaledRecipe, Rounding, block_dequantize, block_quantize,
    block_quantize_transposed, block_scaled_dot, block_scaled_matmul, fp4_matmul, fp8_matmul,
    random_hadamard_transform,
};
use jacobi::prelude::*;

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    let num: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt() as f32
}

/// Normal draws with a few large outliers, like activations.
fn activations(shape: &[usize], seed: u64, scale: f64) -> Tensor {
    manual_seed(seed);
    let n = Tensor::randn(shape);
    let spikes = Tensor::rand(shape).gt_scalar(0.995).to_f32() * 8.0 + 1.0;
    n * spikes * scale
}

#[test]
fn block_quantize_layouts_scales_and_error_bounds() -> Result<()> {
    init_cpu();
    let x = activations(&[64, 128], 3, 0.05);
    let xs = x.to_vec_f32()?;
    // Relative RMS error of one quantized operand.
    for (fmt, bound) in [
        (BlockFormat::Mxfp8, 0.04f32),
        (BlockFormat::Nvfp4, 0.12),
        (BlockFormat::Mxfp4, 0.16),
    ] {
        let q = block_quantize(&x, fmt, Rounding::Nearest);
        assert_eq!(q.data.dtype(), fmt.element());
        assert_eq!(q.scales.dtype(), fmt.scale());
        assert_eq!(q.data.shape(), vec![64, 128]);
        assert_eq!(q.scales.shape(), vec![64, 128 / fmt.block()]);
        let back = block_dequantize(&q, fmt).to_vec_f32()?;
        let e = rel_err(&back, &xs);
        assert!(
            e < bound,
            "{}: relative error {e} above {bound}",
            fmt.name()
        );

        let data = q.data.to_f32().to_vec_f32()?;
        let lim = fmt.element().max_finite() as f32;
        assert!(data.iter().all(|v| v.abs() <= lim));
        let scales = q.scales.to_f32().to_vec_f32()?;
        let bs = fmt.block();
        for (b, &s) in scales.iter().enumerate() {
            let amax = xs[b * bs..(b + 1) * bs]
                .iter()
                .fold(0f32, |m, v| m.max(v.abs()));
            match fmt {
                // A power of two with the block's maximum landing in (max / 2, max].
                BlockFormat::Mxfp8 | BlockFormat::Mxfp4 => {
                    assert_eq!(s.log2().fract(), 0.0, "scale {s} is not a power of two");
                    let top = amax / s;
                    assert!(
                        top <= lim && top > lim / 2.0,
                        "block {b}: amax / scale = {top}"
                    );
                }
                BlockFormat::Nvfp4 => assert!(s > 0.0 && s <= 448.0),
            }
        }
        if fmt == BlockFormat::Nvfp4 {
            // The largest block scale is E4M3's maximum and the tensor scale undoes it.
            let amax_t = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert_eq!(scales.iter().fold(0f32, |m, &v| m.max(v)), 448.0);
            let dec = q.decode.item()? as f32;
            assert!((dec - amax_t / (6.0 * 448.0)).abs() <= 1e-6 * dec);
        } else {
            assert_eq!(q.decode.item()?, 1.0);
        }
    }
    Ok(())
}

#[test]
fn block_quantize_is_exact_on_the_grid_and_keeps_zero_blocks() -> Result<()> {
    init_cpu();
    // Blocks of E2M1 values times a power of two, and one all-zero block: MXFP4 and MXFP8 keep
    // them exactly.
    let grid = [6.0f32, -4.0, 3.0, -2.0, 1.5, -1.0, 0.5, 0.0];
    let mut vals = Vec::new();
    for b in 0..4 {
        for i in 0..32 {
            vals.push(if b == 3 {
                0.0
            } else {
                grid[i % 8] * 2f32.powi(b - 5)
            });
        }
    }
    let x = Tensor::from_f32(&vals, &[1, 128]);
    for fmt in [BlockFormat::Mxfp4, BlockFormat::Mxfp8] {
        let back =
            block_dequantize(&block_quantize(&x, fmt, Rounding::Nearest), fmt).to_vec_f32()?;
        assert_eq!(back, vals, "{}", fmt.name());
    }
    Ok(())
}

#[test]
fn stochastic_rounding_is_unbiased_and_salted() -> Result<()> {
    init_cpu();
    // 1.25 sits at 5 on MXFP4's grid (block scale 1/4), a tie between 4 and 6: round to nearest
    // gives 4 (even), stochastic rounding 4 or 6 with a mean of 5.
    let x = Tensor::full(&[64, 256], 1.25, Dtype::F32);
    let fmt = BlockFormat::Mxfp4;
    let near = block_dequantize(&block_quantize(&x, fmt, Rounding::Nearest), fmt)
        .mean()
        .item()?;
    assert_eq!(near, 1.0);
    let a = block_dequantize(
        &block_quantize(&x, fmt, Rounding::Stochastic { salt: 1 }),
        fmt,
    );
    let b = block_dequantize(
        &block_quantize(&x, fmt, Rounding::Stochastic { salt: 2 }),
        fmt,
    );
    let mean = a.mean().item()?;
    assert!((mean - 1.25).abs() < 0.01, "stochastic mean {mean}");
    let differ = a.ne_tensor(&b).to_f32().mean().item()?;
    assert!(
        differ > 0.3,
        "salts 1 and 2 agree on {} of the draws",
        1.0 - differ
    );

    // Unbiased on a spread of values too, for E2M1 and E4M3 elements.
    let y = activations(&[128, 256], 9, 1.0);
    for fmt in [BlockFormat::Nvfp4, BlockFormat::Mxfp8] {
        let mut acc = Tensor::zeros(&[128, 256]);
        let draws = 64;
        for s in 0..draws {
            acc = acc
                + block_dequantize(
                    &block_quantize(&y, fmt, Rounding::Stochastic { salt: s }),
                    fmt,
                );
        }
        let avg = (acc / draws as f64).to_vec_f32()?;
        let e = rel_err(&avg, &y.to_vec_f32()?);
        let one = rel_err(
            &block_dequantize(
                &block_quantize(&y, fmt, Rounding::Stochastic { salt: 99 }),
                fmt,
            )
            .to_vec_f32()?,
            &y.to_vec_f32()?,
        );
        assert!(
            e < one / 4.0,
            "{}: mean of {draws} draws off by {e}, one draw {one}",
            fmt.name()
        );
    }
    Ok(())
}

#[test]
fn transposed_quantization_matches_quantizing_the_transpose() -> Result<()> {
    init_cpu();
    let x = activations(&[64, 48], 11, 0.3);
    for fmt in [BlockFormat::Mxfp8, BlockFormat::Nvfp4, BlockFormat::Mxfp4] {
        for hadamard in [false, true] {
            let t = if hadamard {
                random_hadamard_transform(&x.transpose())
            } else {
                x.transpose()
            };
            let want = block_quantize(&t, fmt, Rounding::Nearest);
            let got = block_quantize_transposed(&x, fmt, Rounding::Nearest, hadamard);
            assert_eq!(got.data.shape(), vec![48, 64]);
            assert_eq!(got.data.dtype(), fmt.element());
            assert_eq!(got.scales.shape(), vec![48, 64 / fmt.block()]);
            if hadamard {
                // The transform runs as matmuls with the 16 inputs on different axes, so sums
                // may differ in the last bit and flip a rare rounding: compare the values.
                let e = rel_err(
                    &block_dequantize(&got, fmt).to_vec_f32()?,
                    &block_dequantize(&want, fmt).to_vec_f32()?,
                );
                assert!(e < 0.01, "{} hadamard: transposed off by {e}", fmt.name());
                continue;
            }
            let (gd, wd) = (
                got.data.to_f32().to_vec_f32()?,
                want.data.to_f32().to_vec_f32()?,
            );
            assert_eq!(gd, wd, "{}: elements", fmt.name());
            let (gs, ws) = (
                got.scales.to_f32().to_vec_f32()?,
                want.scales.to_f32().to_vec_f32()?,
            );
            assert_eq!(gs, ws, "{}: scales", fmt.name());
            assert_eq!(got.decode.item()?, want.decode.item()?);
        }
        // Stochastic rounding: unbiased around the transpose.
        let draws = 48;
        let mut acc = Tensor::zeros(&[48, 64]);
        for s in 0..draws {
            let q = block_quantize_transposed(&x, fmt, Rounding::Stochastic { salt: s }, false);
            acc = acc + block_dequantize(&q, fmt);
        }
        let avg = (acc / draws as f64).to_vec_f32()?;
        let xt = x.transpose().to_vec_f32()?;
        let one = rel_err(
            &block_dequantize(
                &block_quantize_transposed(&x, fmt, Rounding::Stochastic { salt: 7 }, false),
                fmt,
            )
            .to_vec_f32()?,
            &xt,
        );
        let e = rel_err(&avg, &xt);
        assert!(
            e < one / 3.0,
            "{}: mean of {draws} transposed draws off by {e}, one draw {one}",
            fmt.name()
        );
    }
    Ok(())
}

#[test]
fn random_hadamard_transform_is_orthogonal() -> Result<()> {
    init_cpu();
    manual_seed(4);
    let a = Tensor::randn(&[8, 64]);
    let b = Tensor::randn(&[5, 64]);
    let ra = random_hadamard_transform(&a);
    let rb = random_hadamard_transform(&b);
    assert_eq!(ra.shape(), vec![8, 64]);
    let before = einsum("km,nm->kn", &[&a, &b]).to_vec_f32()?;
    let after = einsum("km,nm->kn", &[&ra, &rb]).to_vec_f32()?;
    assert!(rel_err(&after, &before) < 1e-5);
    // Not the identity: it mixes each block of 16.
    assert!(rel_err(&ra.to_vec_f32()?, &a.to_vec_f32()?) > 0.5);
    // A spike spreads evenly over its block.
    let mut spike = vec![0f32; 32];
    spike[3] = 4.0;
    let r = random_hadamard_transform(&Tensor::from_f32(&spike, &[1, 32])).to_vec_f32()?;
    assert!(r[..16].iter().all(|v| (v.abs() - 1.0).abs() < 1e-6));
    assert!(r[16..].iter().all(|v| *v == 0.0));
    Ok(())
}

#[test]
fn block_scaled_dot_matches_the_f32_product_within_bounds() -> Result<()> {
    init_cpu();
    let a = activations(&[64, 128], 5, 1.0);
    let b = activations(&[96, 128], 6, 0.02);
    let want = einsum("mk,nk->mn", &[&a, &b]).to_vec_f32()?;
    for (fmt, bound) in [
        (BlockFormat::Mxfp8, 0.05f32),
        (BlockFormat::Nvfp4, 0.16),
        (BlockFormat::Mxfp4, 0.22),
    ] {
        let qa = block_quantize(&a, fmt, Rounding::Nearest);
        let qb = block_quantize(&b, fmt, Rounding::Nearest);
        let y = block_scaled_dot(&qa, &qb, fmt, Dtype::F32);
        assert_eq!(y.shape(), vec![64, 96]);
        let e = rel_err(&y.to_vec_f32()?, &want);
        assert!(
            e < bound,
            "{}: relative error {e} above {bound}",
            fmt.name()
        );
        // The dequantized operands' product, exactly.
        let exact = einsum(
            "mk,nk->mn",
            &[&block_dequantize(&qa, fmt), &block_dequantize(&qb, fmt)],
        )
        .to_vec_f32()?;
        assert!(rel_err(&y.to_vec_f32()?, &exact) < 1e-6);
        let yb = block_scaled_dot(&qa, &qb, fmt, Dtype::BF16);
        assert_eq!(yb.dtype(), Dtype::BF16);
    }
    Ok(())
}

/// Values `k / 8` with `|k| <= 8`: every MXFP8 quantization of them is exact.
fn eighths(shape: &[usize], seed: u64) -> Tensor {
    manual_seed(seed);
    (Tensor::rand(shape) * 17.0 - 8.5).round() * 0.125
}

#[test]
fn block_scaled_matmul_mxfp8_is_exact_on_representable_values() -> Result<()> {
    init_cpu();
    let x = eighths(&[2, 32, 64], 1).to_bf16();
    let w = eighths(&[64, 96], 2);
    let c = eighths(&[2, 32, 96], 3);
    let recipe = BlockScaledRecipe::mxfp8();
    let (dx, dw) = grad(
        |(x, w): (Tensor, Tensor)| (block_scaled_matmul(&x, &w, &recipe).to_f32() * &c).sum(),
        &(x.clone(), w.clone()),
    );
    let y = block_scaled_matmul(&x, &w, &recipe);
    assert_eq!(y.dtype(), Dtype::BF16);
    assert_eq!(dx.dtype(), Dtype::BF16);
    assert_eq!(dw.dtype(), Dtype::F32);
    let xf = x.to_f32();
    let want_y = einsum("btk,kn->btn", &[&xf, &w]).to_bf16();
    assert_eq!(y.to_f32().to_vec_f32()?, want_y.to_f32().to_vec_f32()?);
    let want_dx = einsum("btn,kn->btk", &[&c, &w]).to_bf16();
    assert_eq!(dx.to_f32().to_vec_f32()?, want_dx.to_f32().to_vec_f32()?);
    let want_dw = einsum("btk,btn->kn", &[&xf, &c]);
    assert_eq!(dw.to_vec_f32()?, want_dw.to_vec_f32()?);
    Ok(())
}

#[test]
fn block_scaled_matmul_gradients_within_bounds_under_jit() -> Result<()> {
    init_cpu();
    let x = activations(&[2, 64, 128], 7, 1.0).to_bf16();
    let w = activations(&[128, 64], 8, 0.02);
    let c = activations(&[2, 64, 64], 9, 1.0);
    let xf = x.to_f32();
    let want_y = einsum("btk,kn->btn", &[&xf, &w]).to_vec_f32()?;
    let want_dx = einsum("btn,kn->btk", &[&c, &w]).to_vec_f32()?;
    let want_dw = einsum("btk,btn->kn", &[&xf, &c]).to_vec_f32()?;
    // Bounds on the output and on the gradients: stochastic rounding of the gradient doubles its
    // error variance.
    let recipes = [
        (BlockScaledRecipe::mxfp8(), 0.05f32, 0.05f32),
        (BlockScaledRecipe::nvfp4(), 0.2, 0.3),
        (BlockScaledRecipe::plain(BlockFormat::Nvfp4), 0.2, 0.2),
        (BlockScaledRecipe::plain(BlockFormat::Mxfp4), 0.25, 0.25),
    ];
    for (recipe, y_bound, g_bound) in recipes {
        let c2 = c.clone();
        let step = jit(move |(x, w): (Tensor, Tensor)| {
            let (loss, (dx, dw)) = value_and_grad(
                |(x, w): (Tensor, Tensor)| {
                    (block_scaled_matmul(&x, &w, &recipe).to_f32() * &c2).sum()
                },
                &(x.clone(), w.clone()),
            );
            (block_scaled_matmul(&x, &w, &recipe), loss, dx, dw)
        });
        let (y, _loss, dx, dw) = step.call((x.clone(), w.clone()))?;
        let name = format!("{recipe:?}");
        for (what, got, want, bound) in [
            ("y", y.to_f32().to_vec_f32()?, &want_y, y_bound),
            ("dx", dx.to_f32().to_vec_f32()?, &want_dx, g_bound),
            ("dw", dw.to_vec_f32()?, &want_dw, g_bound),
        ] {
            let e = rel_err(&got, want);
            eprintln!("{name}: {what} relative error {e}");
            assert!(e < bound, "{name}: {what} relative error {e} above {bound}");
        }
    }
    Ok(())
}

#[test]
fn two_d_weight_blocks_give_the_backward_the_forward_weight() -> Result<()> {
    init_cpu();
    // With identity inputs the forward returns the quantized weight and the input gradient its
    // transpose; 2-D blocks make the two equal, 1-D blocks do not.
    let (k, n) = (64usize, 96usize);
    let w = activations(&[k, n], 12, 0.02);
    let eye = |d: usize| {
        let mut v = vec![0f32; d * d];
        for i in 0..d {
            v[i * d + i] = 1.0;
        }
        Tensor::from_f32(&v, &[d, d])
    };
    let ik = eye(k).to_bf16();
    let in_ = eye(n);
    for (weight_2d, same) in [(true, true), (false, false)] {
        let recipe = BlockScaledRecipe {
            format: BlockFormat::Nvfp4,
            weight_2d,
            hadamard: false,
            stochastic: false,
        };
        let y = block_scaled_matmul(&ik, &w, &recipe).to_f32();
        let dx = grad(
            |x: Tensor| {
                (block_scaled_matmul(&x, &w, &recipe).to_f32() * &in_.slice_axis(0, 0, k)).sum()
            },
            &ik,
        );
        // dx[i, j] = sum_n I[i, n] W_bwd[j, n] = W_bwd[j, i] (only the first k rows of I_n).
        // y[j, i] = W_fwd[j, i]; dx^T[j, i] = W_bwd[j, i] for i < k.
        let fwd = y.to_vec_f32()?;
        let bwd = dx.to_f32().transpose().to_vec_f32()?;
        let fwd_left: Vec<f32> = (0..k)
            .flat_map(|j| fwd[j * n..j * n + k].to_vec())
            .collect();
        assert_eq!(fwd_left == bwd, same, "weight_2d {weight_2d}");
    }
    Ok(())
}

#[test]
fn e8m0_casts_round_by_mantissa_and_download() -> Result<()> {
    init_cpu();
    let x = Tensor::from_f32(&[0.75, 1.4, 3.0, 6.0, 1e-30], &[5]);
    let e = x.cast(Dtype::F8E8M0FNU);
    assert_eq!(e.dtype(), Dtype::F8E8M0FNU);
    let want = vec![1.0, 1.0, 4.0, 8.0, 2f32.powi(-100)];
    assert_eq!(e.to_f32().to_vec_f32()?, want);
    assert_eq!(e.to_vec_f32()?, want);
    Ok(())
}

#[test]
fn fp8_matmul_scales_into_the_e4m3_range_and_passes_gradients() -> Result<()> {
    init_cpu();
    // Small weights, as at initialisation: an unscaled E4M3 cast loses most of their bits.
    let x = activations(&[32, 64], 21, 1.0);
    let w = activations(&[64, 48], 22, 0.003);
    let want = x.matmul(&w).to_vec_f32()?;
    let y = fp8_matmul(&x, &w);
    assert_eq!(y.dtype(), Dtype::F32);
    let scaled = rel_err(&y.to_vec_f32()?, &want);
    let unscaled = rel_err(
        &x.clamp(-448.0, 448.0)
            .cast(Dtype::F8E4M3FN)
            .to_f32()
            .matmul(&w.cast(Dtype::F8E4M3FN).to_f32())
            .to_vec_f32()?,
        &want,
    );
    assert!(scaled < 0.05, "scaled FP8 error {scaled}");
    assert!(
        scaled < unscaled / 2.0,
        "scaled {scaled} vs unscaled {unscaled}"
    );
    let yb = fp8_matmul(&x.to_bf16(), &w);
    assert_eq!(yb.dtype(), Dtype::BF16);
    assert!(rel_err(&yb.to_f32().to_vec_f32()?, &want) < 0.05);
    // Gradients: straight through the casts, so the product's with the quantized operands.
    let g = activations(&[32, 48], 23, 1.0);
    let gg = g.clone();
    let (_, (dx, dw)) = value_and_grad(
        move |(x, w): (Tensor, Tensor)| (fp8_matmul(&x, &w).to_f32() * &gg).sum(),
        &(x.clone(), w.clone()),
    );
    let want_dx = g.matmul(&w.transpose()).to_vec_f32()?;
    let want_dw = x.transpose().matmul(&g).to_vec_f32()?;
    assert_eq!(dx.dtype(), Dtype::F32);
    let (ex, ew) = (
        rel_err(&dx.to_vec_f32()?, &want_dx),
        rel_err(&dw.to_vec_f32()?, &want_dw),
    );
    assert!(ex < 0.05 && ew < 0.05, "gradient errors {ex} {ew}");
    Ok(())
}

#[test]
fn fp8_backward_scale_of_a_split_output_is_the_whole_gradients() -> Result<()> {
    // With native FP8 (CUDA, TPU) the output gradient of a bf16 FP8 matmul is cast to E5M2 with
    // one scale from its absolute maximum. When the output is split, that maximum is taken part
    // by part; reshaping the output and back hides the split, so the maximum is taken over the
    // whole gradient. Both must give the same gradients, bit for bit. Elsewhere no gradient is
    // scaled and both run the same.
    let x = activations(&[256, 96], 41, 1.0).to_bf16();
    let w = activations(&[96, 320], 42, 0.02);
    let loss = |hide: bool| {
        move |(x, w): (Tensor, Tensor)| {
            let y = fp8_matmul(&x, &w);
            let y = if hide {
                y.reshape(&[256 * 320]).reshape(&[256, 320])
            } else {
                y
            };
            let (a, b, c) = (
                y.slice_axis(1, 0, 64).to_f32(),
                y.slice_axis(1, 64, 192).to_f32(),
                y.slice_axis(1, 192, 320).to_f32(),
            );
            (&a * &a * 9.0).sum() + b.sum() * 0.25 + (c * 0.5).exp().sum()
        }
    };
    let (_, (dx, dw)) = value_and_grad(loss(false), &(x.clone(), w.clone()));
    let (_, (dx_whole, dw_whole)) = value_and_grad(loss(true), &(x, w));
    let bits = |t: &Tensor| -> Result<Vec<u32>> {
        Ok(t.to_vec_f32()?.iter().map(|v| v.to_bits()).collect())
    };
    assert_eq!(bits(&dx)?, bits(&dx_whole)?, "dx");
    assert_eq!(bits(&dw)?, bits(&dw_whole)?, "dw");
    Ok(())
}

#[test]
fn fp4_matmul_is_nvfp4_on_any_shape() -> Result<()> {
    init_cpu();
    // Token count, K and N off the 16-element blocks: zero padding changes no product.
    let x = activations(&[3, 7, 40], 31, 1.0);
    let w = activations(&[40, 24], 32, 0.02);
    let want = x.matmul(&w).to_vec_f32()?;
    let y = fp4_matmul(&x, &w);
    assert_eq!(y.shape(), vec![3, 7, 24]);
    assert_eq!(y.dtype(), Dtype::F32);
    let e = rel_err(&y.to_vec_f32()?, &want);
    assert!(e < 0.2, "NVFP4 error {e}");
    let g = activations(&[3, 7, 24], 33, 1.0);
    let gg = g.clone();
    let (_, (dx, dw)) = value_and_grad(
        move |(x, w): (Tensor, Tensor)| (fp4_matmul(&x, &w) * &gg).sum(),
        &(x.clone(), w.clone()),
    );
    assert_eq!((dx.shape(), dw.shape()), (vec![3, 7, 40], vec![40, 24]));
    let want_dw = x
        .reshape(&[21, 40])
        .transpose()
        .matmul(&g.reshape(&[21, 24]))
        .to_vec_f32()?;
    let want_dx = g.matmul(&w.transpose()).to_vec_f32()?;
    let (ex, ew) = (
        rel_err(&dx.to_vec_f32()?, &want_dx),
        rel_err(&dw.to_vec_f32()?, &want_dw),
    );
    assert!(ex < 0.3 && ew < 0.3, "NVFP4 gradient errors {ex} {ew}");
    Ok(())
}
