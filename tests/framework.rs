use jacobi::prelude::*;

fn init_cpu() {
    use_backend(Backend::Cpu).expect("CPU PJRT plugin required");
}

fn approx_eq(a: f32, b: f32, tol: f32) {
    assert!(
        (a - b).abs() <= tol,
        "expected {} ~= {} (diff {}, tol {})",
        a,
        b,
        (a - b).abs(),
        tol
    );
}

#[test]
fn eager_and_jit_arithmetic_and_broadcasting() -> Result<()> {
    init_cpu();
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3, 1]);
    let b = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[1, 4]);

    let c = &a + &b;
    assert_eq!(c.shape(), vec![3, 4]);
    let vals = c.to_vec_f32()?;
    assert_eq!(vals[0], 11.0);
    assert_eq!(vals[3], 41.0);
    assert_eq!(vals[11], 43.0);

    let f = jit(|x: Tensor| {
        let y = (&x * 2.0 - 1.0).tanh() + x.sigmoid() + x.relu() + x.gelu() + x.silu();
        y.sum()
    });
    let out1 = f.call(Tensor::from_f32(&[-1.0, 0.0, 1.0], &[3]))?.item()?;
    let out2 = f.call(Tensor::from_f32(&[-1.0, 0.0, 1.0], &[3]))?.item()?;
    approx_eq(out1, out2, 1e-6);
    assert!(out1.is_finite());
    Ok(())
}

#[test]
fn autodiff_broadcast_detach_and_higher_order_grad() -> Result<()> {
    init_cpu();
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3, 1]);
    let b = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let (da, db) = grad(
        |(a, b): (Tensor, Tensor)| {
            let p = &a * &b;
            (&p * &p).sum()
        },
        &(a, b),
    );
    let da_v = da.to_vec_f32()?;
    assert_eq!(da.shape(), vec![3, 1]);
    approx_eq(da_v[0], 60.0, 1e-4);
    approx_eq(da_v[1], 120.0, 1e-4);
    approx_eq(da_v[2], 180.0, 1e-4);
    let db_v = db.to_vec_f32()?;
    assert_eq!(db.shape(), vec![1, 4]);
    approx_eq(db_v[0], 28.0, 1e-4);
    approx_eq(db_v[3], 112.0, 1e-4);

    // detach() stops gradients cleanly
    let x = Tensor::scalar(3.0);
    let dg = grad(|t| &t * &t.detach() + &t * 2.0, &x);
    approx_eq(dg.item()?, 5.0, 1e-5); // d/dt(t * 3_const + 2t) = 3 + 2 = 5

    // Higher-order scalar & matmul derivatives
    let x = Tensor::scalar(2.5);
    let d2 = grad(|x| grad(|t| &t * &t * &t, &x), &x);
    approx_eq(d2.item()?, 15.0, 1e-4);

    let mat = Tensor::from_f32(&[2.0, 1.0, 1.0, 3.0], &[2, 2]);
    let v = Tensor::from_f32(&[1.0, 2.0], &[2]);
    let g2 = eval(|| {
        grad(
            |u| {
                let g1 = grad(|w| (w.matmul(&mat).matmul(&w)) * 0.5, &u);
                g1.sum()
            },
            &v,
        )
    })?;
    let g2_v = g2.to_vec_f32()?;
    approx_eq(g2_v[0], 3.0, 1e-4);
    approx_eq(g2_v[1], 4.0, 1e-4);
    Ok(())
}

#[test]
fn jacobian_and_vmap_and_vmap_grad() -> Result<()> {
    init_cpu();
    let x = Tensor::from_f32(&[2.0, 3.0], &[2]);
    let jac = jacobian(
        |v| {
            let x0 = v.index(0);
            let x1 = v.index(1);
            Tensor::stack(&[&(&x0 * &x0), &(&x0 * &x1), &x1.sin()], 0)
        },
        &x,
    );
    assert_eq!(jac.shape(), vec![3, 2]);
    let jv = jac.to_vec_f32()?;
    approx_eq(jv[0], 4.0, 1e-4);
    approx_eq(jv[1], 0.0, 1e-4);
    approx_eq(jv[2], 3.0, 1e-4);
    approx_eq(jv[3], 2.0, 1e-4);
    approx_eq(jv[4], 0.0, 1e-4);
    approx_eq(jv[5], 3.0f32.cos(), 1e-4);

    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let sq = eval(|| vmap(|row| vmap(|el| &el * &el, &row), &a))?;
    assert_eq!(sq.to_vec_f32()?, vec![1.0, 4.0, 9.0, 16.0, 25.0, 36.0]);

    let w = Tensor::from_f32(&[2.0, -1.0], &[2]);
    let xs = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[3, 2]);
    let ts = Tensor::from_f32(&[0.0, 0.0, 0.0], &[3]);
    let per_ex_grads = eval(|| {
        vmap(
            |(xi, ti): (Tensor, Tensor)| {
                grad(
                    |pw| {
                        let d = pw.matmul(&xi) - &ti;
                        &d * &d * 0.5
                    },
                    &w,
                )
            },
            &(xs.clone(), ts.clone()),
        )
    })?;
    assert_eq!(per_ex_grads.shape(), vec![3, 2]);
    let pg = per_ex_grads.to_vec_f32()?;
    approx_eq(pg[0], 2.0, 1e-4);
    approx_eq(pg[1], 0.0, 1e-4);
    approx_eq(pg[2], 0.0, 1e-4);
    approx_eq(pg[3], -1.0, 1e-4);
    approx_eq(pg[4], 1.0, 1e-4);
    approx_eq(pg[5], 1.0, 1e-4);
    Ok(())
}

#[test]
fn loops_for_and_while_and_grad_through_for() -> Result<()> {
    init_cpu();
    let start = Tensor::scalar(1.0);
    let res = eval(|| while_loop(start.clone(), |s| s.lt_scalar(16.0), |s| s * 2.0))?;
    approx_eq(res.item()?, 16.0, 1e-5);

    let zero = Tensor::scalar(0.0);
    let total = eval(|| for_loop(10, zero.clone(), |i, acc| acc + i.to_f32()))?;
    approx_eq(total.item()?, 45.0, 1e-5);

    let x = Tensor::scalar(3.0);
    let dx = grad(|v| for_loop(4, v, |_i, s| s * 2.0), &x);
    approx_eq(dx.item()?, 16.0, 1e-4);
    Ok(())
}

#[test]
fn vision_conv2d_pool_pad_resize_and_grads() -> Result<()> {
    init_cpu();
    manual_seed(5);
    let x = Tensor::randn(&[2, 5, 6, 2]);
    let k = Tensor::randn(&[2, 3, 2, 3]) * 0.5;
    let (dx, dk) = grad(
        |(x, k): (Tensor, Tensor)| x.conv2d(&k, [1, 2], [(1, 0), (1, 1)]).sum(),
        &(x.clone(), k.clone()),
    );
    assert_eq!(dx.shape(), vec![2, 5, 6, 2]);
    assert_eq!(dk.shape(), vec![2, 3, 2, 3]);
    let eps = 1e-3;
    let mut k_plus = k.to_vec_f32()?;
    let mut k_minus = k_plus.clone();
    k_plus[0] += eps;
    k_minus[0] -= eps;
    let fp = x
        .conv2d(
            &Tensor::from_f32(&k_plus, &[2, 3, 2, 3]),
            [1, 2],
            [(1, 0), (1, 1)],
        )
        .sum()
        .item()?;
    let fm = x
        .conv2d(
            &Tensor::from_f32(&k_minus, &[2, 3, 2, 3]),
            [1, 2],
            [(1, 0), (1, 1)],
        )
        .sum()
        .item()?;
    approx_eq(dk.to_vec_f32()?[0], (fp - fm) / (2.0 * eps), 1e-2);

    // PyTorch-order Conv2d(in_ch, out_ch, kernel_size).stride(2)
    let conv = Conv2d::new(2, 4, 3).stride(2);
    let conv_out = conv.forward(&x);
    assert_eq!(conv_out.shape(), vec![2, 3, 3, 4]);

    let img = Tensor::from_f32(
        &[
            1.0, 3.0, 2.0, 4.0, 5.0, 6.0, 8.0, 7.0, 9.0, 1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0,
        ],
        &[1, 4, 4, 1],
    );
    let mp = img.max_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]);
    assert_eq!(mp.to_vec_f32()?, vec![6.0, 8.0, 9.0, 6.0]);
    let dmp = grad(
        |im| im.max_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]).sum(),
        &img,
    );
    approx_eq(dmp.sum().item()?, 4.0, 1e-5);

    let ap = img.avg_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]);
    approx_eq(ap.to_vec_f32()?[0], (1.0 + 3.0 + 5.0 + 6.0) / 4.0, 1e-5);
    let dap = grad(
        |im| im.avg_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]).sum(),
        &img,
    );
    for v in dap.to_vec_f32()? {
        approx_eq(v, 0.25, 1e-5);
    }

    let v = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
    let padded = v.pad(&[(1, 2)], 0.0);
    assert_eq!(padded.to_vec_f32()?, vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0]);
    let dp = grad(|t| (&t.pad(&[(1, 2)], 0.0) * 3.0).sum(), &v);
    assert_eq!(dp.to_vec_f32()?, vec![3.0, 3.0, 3.0]);

    let small = Tensor::from_f32(&[0.0, 1.0, 1.0, 0.0], &[2, 2]);
    let big = small.resize_bilinear(4, 4);
    assert_eq!(big.shape(), vec![4, 4]);
    let dr = grad(|s| s.resize_bilinear(4, 4).sum(), &small);
    assert_eq!(dr.shape(), vec![2, 2]);
    approx_eq(dr.sum().item()?, 16.0, 1e-4);
    Ok(())
}

#[test]
fn implicit_pytorch_rng_across_eager_jit_loops_and_vmap() -> Result<()> {
    init_cpu();

    // Deterministic under manual_seed
    manual_seed(42);
    let a1 = Tensor::rand(&[8]).to_vec_f32()?;
    let b1 = Tensor::randn(&[8]).to_vec_f32()?;
    manual_seed(42);
    let a2 = Tensor::rand(&[8]).to_vec_f32()?;
    let b2 = Tensor::randn(&[8]).to_vec_f32()?;
    assert_eq!(a1, a2);
    assert_eq!(b1, b2);
    assert!(a1.iter().all(|&x| (0.0..1.0).contains(&x)));

    // Consecutive calls to the SAME jit function advance RNG without recompilation
    let draw = jit(|(): ()| Tensor::rand(&[6]));
    manual_seed(123);
    let j1 = draw.call(())?.to_vec_f32()?;
    let j2 = draw.call(())?.to_vec_f32()?;
    assert_ne!(j1, j2);
    manual_seed(123);
    assert_eq!(draw.call(())?.to_vec_f32()?, j1);
    assert_eq!(draw.call(())?.to_vec_f32()?, j2);

    // Random ops inside compiled for_loop produce distinct values on every iteration
    let loop_draws = jit(|(): ()| {
        let init = Tensor::zeros(&[4]);
        for_loop(4, init, |step, acc| {
            let r = Tensor::rand(&[1]).index(0);
            let mask = step.one_hot(4);
            acc + mask * r
        })
    });
    let ld = loop_draws.call(())?.to_vec_f32()?;
    assert_ne!(ld[0], ld[1]);
    assert_ne!(ld[1], ld[2]);
    assert_ne!(ld[2], ld[3]);

    // Random ops inside vmap produce independent draws per batch row
    let batch = Tensor::zeros(&[3, 4]);
    let vdraws = eval(|| vmap(|row| row + Tensor::rand(&[4]), &batch))?.to_vec_f32()?;
    assert_ne!(&vdraws[0..4], &vdraws[4..8]);
    assert_ne!(&vdraws[4..8], &vdraws[8..12]);

    // randint, randperm, dropout, sample
    let ints = Tensor::randint(5, 10, &[32]).to_host()?;
    assert!(ints.as_i32()?.iter().all(|&v| (5..10).contains(&v)));
    let mut perm = Tensor::randperm(6).to_host()?.as_i32()?.to_vec();
    perm.sort();
    assert_eq!(perm, vec![0, 1, 2, 3, 4, 5]);
    let d_out = nn::dropout(&Tensor::ones(&[16]), 0.5);
    assert!(
        d_out
            .to_vec_f32()?
            .iter()
            .all(|&v| v == 0.0 || (v - 2.0).abs() < 1e-5)
    );
    let tok = Tensor::from_f32(&[-100.0, 100.0, -100.0], &[3]).sample();
    assert_eq!(tok.to_host()?.as_i32()?, &[1]);
    Ok(())
}

#[test]
fn indexing_and_sort_algos() -> Result<()> {
    init_cpu();
    let v = Tensor::from_f32(&[3.0, 1.0, 2.0], &[3]);
    assert_eq!(v.sort().to_vec_f32()?, vec![1.0, 2.0, 3.0]);
    assert_eq!(v.argsort().to_host()?.as_i32()?, &[1, 2, 0]);
    assert_eq!(v.argmax().to_host()?.as_i32()?, &[0]);
    assert_eq!(v.argmin().to_host()?.as_i32()?, &[1]);
    assert_eq!(v.cumsum().to_vec_f32()?, vec![3.0, 4.0, 6.0]);

    let weights = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3]);
    let ds = grad(|x| (x.sort() * &weights).sum(), &v);
    assert_eq!(ds.to_vec_f32()?, vec![30.0, 10.0, 20.0]);

    let table = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    let idx = Tensor::from_i32(&[0, 2, 0], &[3]);
    let dt = grad(|t| t.take(&idx).sum(), &table);
    assert_eq!(dt.to_vec_f32()?, vec![2.0, 2.0, 0.0, 0.0, 1.0, 1.0]);
    Ok(())
}

#[test]
fn nn_optim_and_module_macro_training() -> Result<()> {
    init_cpu();
    manual_seed(123);

    #[module]
    struct Net {
        l1: Linear,
        ln: LayerNorm,
        l2: Linear,
        scale: f64,
    }

    impl Net {
        fn forward(&self, x: &Tensor) -> Tensor {
            let h = self.ln.forward(&self.l1.forward(x)).relu();
            self.l2.forward(&h) * self.scale
        }
    }

    let model = Net {
        l1: Linear::new(2, 16),
        ln: LayerNorm::new(16),
        l2: Linear::new(16, 1),
        scale: 1.0,
    };
    assert_eq!(model.num_params(), 2 * 16 + 16 + 16 + 16 + 16 + 1);

    let x = Tensor::from_f32(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2]);
    let y = Tensor::from_f32(&[0.0, 1.0, 1.0, 0.0], &[4, 1]);

    let mut opt = AdamW::new(&model, 0.05).weight_decay(1e-4);
    let before = eval(|| nn::mse_loss(&model.forward(&x), &y))?.item()?;
    let (trained, _opt) = eval(|| {
        for_loop(80, (model.clone(), opt.clone()), |_i, (mut m, mut o)| {
            let mut grads = grad(|p| nn::mse_loss(&p.forward(&x), &y), &m);
            optim::clip_grad_norm(&mut grads, 5.0);
            o.step(&mut m, &grads);
            (m, o)
        })
    })?;
    let after = eval(|| nn::mse_loss(&trained.forward(&x), &y))?.item()?;
    assert!(
        after < before * 0.2,
        "XOR loss should drop sharply: {} -> {}",
        before,
        after
    );

    // Dynamic set_lr works across jit calls without recompilation
    let mut m2 = model;
    opt.set_lr(0.01);
    let step_fn = jit(move |(mut m, mut o): (Net, AdamW<Net>)| {
        let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &y), &m);
        o.step(&mut m, &grads);
        (m, o, loss)
    });
    let l1;
    (m2, opt, l1) = step_fn.call((m2, opt))?;
    opt.set_lr(0.005);
    let l2;
    (_, _, l2) = step_fn.call((m2, opt))?;
    assert!(l1.item()?.is_finite() && l2.item()?.is_finite());
    Ok(())
}

#[test]
fn errors_return_result_without_panicking() -> Result<()> {
    init_cpu();
    let a = Tensor::from_f32(&[1.0, 2.0], &[2]);
    let b = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);

    let bad = &a + &b;
    assert!(bad.to_host().is_err());

    let f = jit(|(x, y): (Tensor, Tensor)| x + y);
    let err = f.call((a, b)).unwrap_err();
    assert!(err.to_string().contains("shape mismatch"));
    Ok(())
}

#[test]
fn low_precision_bf16_f16_fp8_and_fp4_training() -> Result<()> {
    init_cpu();
    manual_seed(77);

    // 1. Direct casts & host decoding for BF16, F16, FP8 (E4M3FN & E5M2), and packed 4-bit FP4 (E2M1FN)
    let base = Tensor::from_f32(&[-2.0, -0.5, 0.0, 0.5, 1.5, 3.0], &[2, 3]);
    let bf16 = base.to_bf16();
    assert_eq!(bf16.dtype(), Dtype::BF16);
    assert_eq!(bf16.to_vec_f32()?, vec![-2.0, -0.5, 0.0, 0.5, 1.5, 3.0]);

    let f16 = base.to_f16();
    assert_eq!(f16.dtype(), Dtype::F16);
    assert_eq!(f16.to_vec_f32()?, vec![-2.0, -0.5, 0.0, 0.5, 1.5, 3.0]);

    let fp8_e4m3 = base.to_fp8_e4m3();
    assert_eq!(fp8_e4m3.dtype(), Dtype::F8E4M3FN);
    assert_eq!(fp8_e4m3.to_vec_f32()?, vec![-2.0, -0.5, 0.0, 0.5, 1.5, 3.0]);

    let fp8_e5m2 = base.to_fp8_e5m2();
    assert_eq!(fp8_e5m2.dtype(), Dtype::F8E5M2);
    assert_eq!(fp8_e5m2.to_vec_f32()?, vec![-2.0, -0.5, 0.0, 0.5, 1.5, 3.0]);

    let fp4 = base.to_fp4();
    assert_eq!(fp4.dtype(), Dtype::F4E2M1FN);
    assert_eq!(fp4.to_vec_f32()?, vec![-2.0, -0.5, 0.0, 0.5, 1.5, 3.0]);

    // 2. BF16 mixed-precision training (FP32 master weights + AdamW, BF16 forward/backward)
    #[module]
    struct TinyMlp {
        l1: Linear,
        ln: LayerNorm,
        l2: Linear,
    }
    impl TinyMlp {
        fn forward(&self, x: &Tensor) -> Tensor {
            self.l2
                .forward(&self.ln.forward(&self.l1.forward(x)).relu())
        }
    }

    let x = Tensor::from_f32(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], &[4, 2]);
    let y = Tensor::from_f32(&[0.0, 1.0, 1.0, 0.0], &[4, 1]);

    let model = TinyMlp {
        l1: Linear::new(2, 16),
        ln: LayerNorm::new(16),
        l2: Linear::new(16, 1),
    };
    let opt = AdamW::new(&model, 0.05).weight_decay(1e-4);
    let bf16_step = jit({
        let x = x.clone();
        let y = y.clone();
        move |(mut m, mut o): (TinyMlp, AdamW<TinyMlp>)| {
            let (loss, grads) = value_and_grad(
                |p| nn::mse_loss(&p.to_bf16().forward(&x.to_bf16()).to_f32(), &y),
                &m,
            );
            o.step(&mut m, &grads);
            (m, o, loss)
        }
    });
    let mlir = bf16_step.mlir(&(model.clone(), opt.clone()))?;
    assert!(mlir.contains("bf16"), "expected bf16 ops in MLIR");
    let (mut m, mut o) = (model.clone(), opt.clone());
    let mut first_loss = 0.0;
    let mut last_loss = 0.0;
    for step in 0..40 {
        let loss;
        (m, o, loss) = bf16_step.call((m, o))?;
        if step == 0 {
            first_loss = loss.item()?;
        }
        last_loss = loss.item()?;
    }
    assert!(
        last_loss < first_loss * 0.25,
        "BF16 mixed-precision loss should drop sharply: {} -> {}",
        first_loss,
        last_loss
    );

    // 3. FP8 (f8E4M3FN) training via dynamically scaled nn::fp8_linear + FP32 master weights
    let fp8_step = jit({
        let x = x.clone();
        let y = y.clone();
        move |(mut m, mut o): (TinyMlp, AdamW<TinyMlp>)| {
            let (loss, grads) = value_and_grad(
                |p| {
                    let h = p.ln.forward(&nn::fp8_linear(&p.l1, &x)).relu();
                    nn::mse_loss(&nn::fp8_linear(&p.l2, &h), &y)
                },
                &m,
            );
            o.step(&mut m, &grads);
            (m, o, loss)
        }
    });
    let fp8_mlir = fp8_step.mlir(&(model.clone(), opt.clone()))?;
    assert!(
        fp8_mlir.contains("f8E4M3FN"),
        "expected f8E4M3FN dot_general in MLIR"
    );
    let (mut m8, mut o8) = (model.clone(), opt.clone());
    let mut fp8_first = 0.0;
    let mut fp8_last = 0.0;
    for step in 0..40 {
        let loss;
        (m8, o8, loss) = fp8_step.call((m8, o8))?;
        if step == 0 {
            fp8_first = loss.item()?;
        }
        fp8_last = loss.item()?;
    }
    assert!(
        fp8_last < fp8_first * 0.25,
        "FP8 training loss should drop sharply: {} -> {}",
        fp8_first,
        fp8_last
    );

    // 4. FP4 (f4E2M1FN) training via dynamically scaled nn::fp4_linear + FP32 master weights
    let fp4_step = jit({
        let x = x.clone();
        let y = y.clone();
        move |(mut m, mut o): (TinyMlp, AdamW<TinyMlp>)| {
            let (loss, grads) = value_and_grad(
                |p| {
                    let h = p.ln.forward(&nn::fp4_linear(&p.l1, &x)).relu();
                    nn::mse_loss(&nn::fp4_linear(&p.l2, &h), &y)
                },
                &m,
            );
            o.step(&mut m, &grads);
            (m, o, loss)
        }
    });
    let fp4_mlir = fp4_step.mlir(&(model.clone(), opt.clone()))?;
    assert!(
        fp4_mlir.contains("f4E2M1FN"),
        "expected f4E2M1FN dot_general in MLIR"
    );
    let (mut m4, mut o4) = (model, opt);
    let mut fp4_first = 0.0;
    let mut fp4_last = 0.0;
    for step in 0..40 {
        let loss;
        (m4, o4, loss) = fp4_step.call((m4, o4))?;
        if step == 0 {
            fp4_first = loss.item()?;
        }
        fp4_last = loss.item()?;
    }
    assert!(
        fp4_last < fp4_first * 0.4,
        "FP4 training loss should drop: {} -> {}",
        fp4_first,
        fp4_last
    );
    Ok(())
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "mismatch at {}: {} vs {} (tol={})",
            i,
            a,
            b,
            tol
        );
    }
}

#[test]
fn buffer_donation_async_dispatch_prefetch_and_autocast() -> Result<()> {
    init_cpu();
    manual_seed(101);

    // 1. PJRT buffer donation (tf.aliasing_output)
    let step_fn = jit(|(w, b): (Tensor, Tensor)| (&w * 0.9 + 1.0, &b + 0.5));
    let w0 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
    let b0 = Tensor::from_f32(&[10.0, 20.0], &[2]);
    let mlir = step_fn.mlir(&(w0.clone(), b0.clone()))?;
    assert!(
        mlir.contains("tf.aliasing_output = 0 : i32")
            && mlir.contains("tf.aliasing_output = 1 : i32"),
        "expected tf.aliasing_output annotations in MLIR:\n{}",
        mlir
    );
    // Keep an external clone of w0 alive to verify take_or_duplicate_buffer keeps clones safe.
    let w0_snapshot = w0.clone();
    let (w1, b1) = step_fn.call((w0, b0))?;
    assert_close(&w1.to_vec_f32()?, &[1.9, 2.8, 3.7], 1e-5);
    assert_close(&b1.to_vec_f32()?, &[10.5, 20.5], 1e-5);
    assert_close(&w0_snapshot.to_vec_f32()?, &[1.0, 2.0, 3.0], 1e-5);

    let no_donate = jit(|x: Tensor| &x + 1.0).donate(false);
    assert!(!no_donate.mlir(&w1)?.contains("tf.aliasing_output"));

    // 2. Async dispatch + host Prefetcher overlapping batch preparation with execution
    let batches =
        (0..4usize).map(|i| HostTensor::from_f32(vec![(i + 1) as f32; 4], vec![4]).unwrap());
    let prefetcher = Prefetcher::new(batches, 2);
    let square = jit(|x: Tensor| &x * &x);
    let mut pending: Option<PendingCall<Tensor>> = None;
    let mut results = Vec::new();
    for host_batch in prefetcher {
        let t = Tensor::from_host(&host_batch);
        if let Some(prev) = pending.take() {
            let out: Tensor = prev.wait()?;
            results.push(out.to_vec_f32()?[0]);
        }
        pending = Some(square.call_async(t)?);
    }
    if let Some(last) = pending {
        let out: Tensor = last.wait()?;
        results.push(out.to_vec_f32()?[0]);
    }
    assert_close(&results, &[1.0, 4.0, 9.0, 16.0], 1e-5);

    // 3. Autocast policy (bf16 matmuls & convs with f32 params, norms, and losses)
    #[module]
    struct AutoNet {
        c1: Conv2d,
        fc: Linear,
    }
    impl AutoNet {
        fn forward(&self, x: &Tensor) -> Tensor {
            let h = self.c1.forward(x).relu().mean_axes(&[1, 2]);
            self.fc.forward(&h)
        }
    }
    let net = AutoNet {
        c1: Conv2d::new(2, 4, 3),
        fc: Linear::new(4, 2),
    };
    let opt = AdamW::new(&net, 1e-2);
    let ax = Tensor::randn(&[4, 6, 6, 2]);
    let ay = Tensor::randn(&[4, 2]);
    let auto_step = jit_autocast(
        Dtype::BF16,
        move |(mut m, mut o): (AutoNet, AdamW<AutoNet>)| {
            let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&ax), &ay), &m);
            o.step(&mut m, &grads);
            (m, o, loss)
        },
    );
    let auto_mlir = auto_step.mlir(&(net.clone(), opt.clone()))?;
    assert!(
        auto_mlir.contains("bf16") && auto_mlir.contains("-> tensor<4x6x6x4xf32>"),
        "expected bf16 conv/matmul with f32 accumulation in autocast MLIR"
    );
    let (mut m, mut o) = (net, opt);
    let (mut l0, mut l1) = (0.0, 0.0);
    for step in 0..10 {
        let loss;
        (m, o, loss) = auto_step.call((m, o))?;
        assert_eq!(m.fc.w.dtype(), Dtype::F32);
        if step == 0 {
            l0 = loss.item()?;
        }
        l1 = loss.item()?;
    }
    assert!(
        l1 < l0,
        "autocast training should decrease loss: {} -> {}",
        l0,
        l1
    );
    Ok(())
}

#[test]
fn blelloch_cumsum_einsum_and_nd_gather_scatter_vjp() -> Result<()> {
    init_cpu();
    manual_seed(77);

    // 1. Log-depth Blelloch cumsum (odd length, long length, 2D axes, and exact VJP)
    let odd = Tensor::from_f32(&(1..=37).map(|i| i as f32).collect::<Vec<_>>(), &[37]);
    let expected_odd: Vec<f32> = (1..=37).map(|i| (i * (i + 1) / 2) as f32).collect();
    assert_close(&odd.cumsum().to_vec_f32()?, &expected_odd, 1e-3);

    let long_n = 1024;
    let ones = Tensor::ones(&[long_n]);
    let cs = ones.cumsum().to_vec_f32()?;
    assert!((cs[0] - 1.0).abs() < 1e-4 && (cs[long_n - 1] - long_n as f32).abs() < 1e-2);

    let mat = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_close(
        &mat.cumsum_axis(0).to_vec_f32()?,
        &[1.0, 2.0, 3.0, 5.0, 7.0, 9.0],
        1e-5,
    );
    assert_close(
        &mat.cumsum_axis(1).to_vec_f32()?,
        &[1.0, 3.0, 6.0, 4.0, 9.0, 15.0],
        1e-5,
    );
    // Gradient of sum(cumsum(x) * w) is reverse suffix sum of w.
    let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let x = Tensor::from_f32(&[0.5, -1.0, 2.0, 3.0, 1.5], &[5]);
    let dx = grad(|t| (&t.cumsum() * &w).sum(), &x);
    assert_close(&dx.to_vec_f32()?, &[15.0, 14.0, 12.0, 9.0, 5.0], 1e-5);

    // 2. Einsum (matmul, batched attention, outer, diagonal, trace, ellipsis, 3-op, VJP)
    let a = Tensor::randn(&[2, 3]);
    let b = Tensor::randn(&[3, 4]);
    let c = Tensor::randn(&[4, 2]);
    assert_close(
        &einsum("ij,jk->ik", &[&a, &b]).to_vec_f32()?,
        &a.matmul(&b).to_vec_f32()?,
        1e-5,
    );
    assert_close(
        &einsum("ij,jk,kl->il", &[&a, &b, &c]).to_vec_f32()?,
        &a.matmul(&b).matmul(&c).to_vec_f32()?,
        1e-4,
    );
    let sq = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]);
    assert_close(
        &einsum("ii->i", &[&sq]).to_vec_f32()?,
        &[1.0, 5.0, 9.0],
        1e-5,
    );
    assert!((einsum("ii->", &[&sq]).item()? - 15.0).abs() < 1e-5);
    let u = Tensor::from_f32(&[1.0, 2.0], &[2]);
    let v = Tensor::from_f32(&[3.0, 4.0, 5.0], &[3]);
    assert_close(
        &einsum("i,j->ij", &[&u, &v]).to_vec_f32()?,
        &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
        1e-5,
    );
    let q = Tensor::randn(&[2, 3, 4, 5]);
    let k = Tensor::randn(&[2, 3, 6, 5]);
    let attn_scores = einsum("...qd,...kd->...qk", &[&q, &k]);
    assert_eq!(attn_scores.shape(), vec![2, 3, 4, 6]);
    let da = grad(|t| einsum("ij,jk->ik", &[&t, &b]).sum(), &a);
    let da_ref = grad(|t| t.matmul(&b).sum(), &a);
    assert_close(&da.to_vec_f32()?, &da_ref.to_vec_f32()?, 1e-4);

    // 3. General N-D gather, scatter_add, and windowed dynamic_slice VJPs
    let src = Tensor::from_f32(
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
        &[2, 2, 3],
    );
    let idx = Tensor::from_i32(&[2, 0, 1, 1, 0, 2, 2, 1], &[2, 2, 2]);
    let g_out = src.gather(2, &idx);
    assert_close(
        &g_out.to_vec_f32()?,
        &[3.0, 1.0, 5.0, 5.0, 7.0, 9.0, 12.0, 11.0],
        1e-5,
    );
    // Gradient through N-D gather (including duplicate index 1 on row [0, 1])
    let dsrc = grad(|t| t.gather(2, &idx).sum(), &src);
    assert_close(
        &dsrc.to_vec_f32()?,
        &[1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        1e-5,
    );
    // Higher-order gradient through gather -> scatter -> gather!
    let d2src = grad(|t| (&t * &t).gather(2, &idx).sum(), &src);
    let d2_ref: Vec<f32> = src
        .to_vec_f32()?
        .iter()
        .zip(dsrc.to_vec_f32()?)
        .map(|(&s, m)| 2.0 * s * m)
        .collect();
    assert_close(&d2src.to_vec_f32()?, &d2_ref, 1e-4);

    // N-D scatter_add VJP w.r.t. both base and updates
    let base = Tensor::zeros(&[2, 3]);
    let sidx = Tensor::from_i32(&[0, 2, 0, 1, 1, 2], &[2, 3]);
    let upd = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let scattered = base.scatter_add(1, &sidx, &upd);
    assert_close(
        &scattered.to_vec_f32()?,
        &[4.0, 0.0, 2.0, 0.0, 9.0, 6.0],
        1e-5,
    );
    let weights = Tensor::from_f32(&[2.0, 3.0, 5.0, 7.0, 11.0, 13.0], &[2, 3]);
    let (dbase, dupd) = grad(
        |(b, u): (Tensor, Tensor)| (&b.scatter_add(1, &sidx, &u) * &weights).sum(),
        &(base, upd),
    );
    assert_close(&dbase.to_vec_f32()?, &weights.to_vec_f32()?, 1e-5);
    assert_close(
        &dupd.to_vec_f32()?,
        &[2.0, 5.0, 2.0, 11.0, 11.0, 13.0],
        1e-5,
    );

    // Windowed Gather VJP (dynamic_slice with vector of starts)
    let seq = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let starts = Tensor::from_i32(&[0, 2], &[2]);
    let dseq = grad(|t| t.dynamic_slice(&starts, 3).sum(), &seq);
    assert_close(&dseq.to_vec_f32()?, &[1.0, 1.0, 2.0, 1.0, 1.0], 1e-5);
    Ok(())
}

#[test]
fn checkpointed_for_loop_vjp_and_scan() -> Result<()> {
    init_cpu();
    manual_seed(55);

    // 1. Checkpointed for_loop VJP compiles to O(1) stablehlo.while (NO unrolling!)
    let grad_loop = jit(|(x, w): (Tensor, Tensor)| {
        grad(
            |(x0, p): (Tensor, Tensor)| {
                let final_s = for_loop(25, x0, |_step, s| (&s * &p + 0.1).tanh());
                final_s.sum()
            },
            &(x, w),
        )
    });
    let x0 = Tensor::from_f32(&[0.2, -0.3, 0.5], &[3]);
    let w = Tensor::from_f32(&[0.8, 0.7, 0.9], &[3]);
    let mlir = grad_loop.mlir(&(x0.clone(), w.clone()))?;
    let while_count = mlir.matches("stablehlo.while(").count();
    assert_eq!(
        while_count, 2,
        "expected exactly 2 stablehlo.while loops (forward + checkpointed reverse, zero unrolling), got {}",
        while_count
    );

    let (dx, dw) = grad_loop.call((x0.clone(), w.clone()))?;
    let dx_v = dx.to_vec_f32()?;
    let dw_v = dw.to_vec_f32()?;
    // Finite-difference reference check
    let eps = 1e-3f32;
    let eval_f = |xv: &[f32], wv: &[f32]| -> Result<f32> {
        let xt = Tensor::from_f32(xv, &[3]);
        let wt = Tensor::from_f32(wv, &[3]);
        eval(|| for_loop(25, xt.clone(), |_k, s| (&s * &wt + 0.1).tanh()).sum())?.item()
    };
    let x_base = x0.to_vec_f32()?;
    let w_base = w.to_vec_f32()?;
    for i in 0..3 {
        let (mut xp, mut xm) = (x_base.clone(), x_base.clone());
        xp[i] += eps;
        xm[i] -= eps;
        let num_dx = (eval_f(&xp, &w_base)? - eval_f(&xm, &w_base)?) / (2.0 * eps);
        assert!(
            (dx_v[i] - num_dx).abs() < 1e-3,
            "dx[{}]: {} vs {}",
            i,
            dx_v[i],
            num_dx
        );

        let (mut wp, mut wm) = (w_base.clone(), w_base.clone());
        wp[i] += eps;
        wm[i] -= eps;
        let num_dw = (eval_f(&x_base, &wp)? - eval_f(&x_base, &wm)?) / (2.0 * eps);
        assert!(
            (dw_v[i] - num_dw).abs() < 1e-3,
            "dw[{}]: {} vs {}",
            i,
            dw_v[i],
            num_dw
        );
    }

    // 2. scan over a sequence [T=6, D=2] with RNN-style recurrence + gradients w.r.t. xs, init, and weight
    let xs = Tensor::from_f32(
        &[
            0.1, 0.2, -0.3, 0.4, 0.5, -0.1, 0.2, 0.3, -0.4, 0.1, 0.6, -0.2,
        ],
        &[6, 2],
    );
    let h0 = Tensor::from_f32(&[0.05, -0.05], &[2]);
    let wh = Tensor::from_f32(&[0.4, -0.2, 0.1, 0.5], &[2, 2]);
    let (h_final, ys) = scan(&xs, h0.clone(), |h, x_t| {
        let next = (h.matmul(&wh) + x_t).tanh();
        (next.clone(), next)
    });
    assert_eq!(h_final.shape(), vec![2]);
    assert_eq!(ys.shape(), vec![6, 2]);
    assert_close(&h_final.to_vec_f32()?, &ys.index(5).to_vec_f32()?, 1e-6);

    let (dxs, dh0, dwh) = grad(
        |(x_seq, h_init, w_mat): (Tensor, Tensor, Tensor)| {
            let (hf, y_seq) = scan(&x_seq, h_init, |h, x_t| {
                let next = (h.matmul(&w_mat) + x_t).tanh();
                (next.clone(), next)
            });
            hf.sum() + (&y_seq * &y_seq).sum()
        },
        &(xs.clone(), h0.clone(), wh.clone()),
    );
    assert_eq!(dxs.shape(), vec![6, 2]);
    assert_eq!(dh0.shape(), vec![2]);
    assert_eq!(dwh.shape(), vec![2, 2]);

    // Check dwh[0] against finite difference
    let mut wh_p = wh.to_vec_f32()?;
    let mut wh_m = wh_p.clone();
    wh_p[0] += eps;
    wh_m[0] -= eps;
    let scan_loss = |wv: &[f32]| -> Result<f32> {
        let wt = Tensor::from_f32(wv, &[2, 2]);
        let (hf, y_seq) = scan(&xs, h0.clone(), |h, x_t| {
            let next = (h.matmul(&wt) + x_t).tanh();
            (next.clone(), next)
        });
        (hf.sum() + (&y_seq * &y_seq).sum()).item()
    };
    let num_dwh0 = (scan_loss(&wh_p)? - scan_loss(&wh_m)?) / (2.0 * eps);
    assert!(
        (dwh.to_vec_f32()?[0] - num_dwh0).abs() < 1e-3,
        "scan dwh[0]: {} vs {}",
        dwh.to_vec_f32()?[0],
        num_dwh0
    );
    Ok(())
}

#[test]
fn conv1d_conv3d_grouped_depthwise_and_batchnorm2d() -> Result<()> {
    init_cpu();
    manual_seed(123);

    let eps = 1e-3f32;

    // 1. Conv1d (standard + grouped + depthwise) forward & VJP finite-diff check
    let x1 = Tensor::randn(&[2, 7, 4]);
    let c1_dw = Conv1d::depthwise(4, 3).stride(2);
    let y1 = c1_dw.forward(&x1);
    assert_eq!(y1.shape(), vec![2, 4, 4]);
    let (dx1, dk1) = grad(
        |(xi, ki): (Tensor, Tensor)| xi.conv1d_grouped(&ki, 2, (1, 1), 4).sum(),
        &(x1.clone(), c1_dw.kernel.clone()),
    );
    let mut k1p = c1_dw.kernel.to_vec_f32()?;
    let mut k1m = k1p.clone();
    k1p[0] += eps;
    k1m[0] -= eps;
    let num_dk1 = (x1
        .conv1d_grouped(&Tensor::from_f32(&k1p, &c1_dw.kernel.shape()), 2, (1, 1), 4)
        .sum()
        .item()?
        - x1.conv1d_grouped(&Tensor::from_f32(&k1m, &c1_dw.kernel.shape()), 2, (1, 1), 4)
            .sum()
            .item()?)
        / (2.0 * eps);
    assert!((dk1.to_vec_f32()?[0] - num_dk1).abs() < 1e-3);
    assert_eq!(dx1.shape(), x1.shape());

    // 2. Grouped Conv2d (groups = 2) forward & VJP finite-diff check (both dx and dk)
    let x2 = Tensor::randn(&[2, 5, 5, 4]);
    let c2_g = Conv2d::grouped(4, 6, 3, 2).stride(2);
    let y2 = c2_g.forward(&x2);
    assert_eq!(y2.shape(), vec![2, 3, 3, 6]);
    let target2 = Tensor::randn(&[2, 3, 3, 6]);
    let (dx2, dk2) = grad(
        |(xi, ki): (Tensor, Tensor)| {
            nn::mse_loss(
                &xi.conv2d_grouped(&ki, [2, 2], [(1, 1), (1, 1)], 2),
                &target2,
            )
        },
        &(x2.clone(), c2_g.kernel.clone()),
    );
    let mut x2p = x2.to_vec_f32()?;
    let mut x2m = x2p.clone();
    x2p[5] += eps;
    x2m[5] -= eps;
    let num_dx2 = (nn::mse_loss(
        &Tensor::from_f32(&x2p, &x2.shape()).conv2d_grouped(
            &c2_g.kernel,
            [2, 2],
            [(1, 1), (1, 1)],
            2,
        ),
        &target2,
    )
    .item()?
        - nn::mse_loss(
            &Tensor::from_f32(&x2m, &x2.shape()).conv2d_grouped(
                &c2_g.kernel,
                [2, 2],
                [(1, 1), (1, 1)],
                2,
            ),
            &target2,
        )
        .item()?)
        / (2.0 * eps);
    assert!(
        (dx2.to_vec_f32()?[5] - num_dx2).abs() < 1e-3,
        "grouped conv2d dx: {} vs {}",
        dx2.to_vec_f32()?[5],
        num_dx2
    );

    let mut k2p = c2_g.kernel.to_vec_f32()?;
    let mut k2m = k2p.clone();
    k2p[3] += eps;
    k2m[3] -= eps;
    let num_dk2 = (nn::mse_loss(
        &x2.conv2d_grouped(
            &Tensor::from_f32(&k2p, &c2_g.kernel.shape()),
            [2, 2],
            [(1, 1), (1, 1)],
            2,
        ),
        &target2,
    )
    .item()?
        - nn::mse_loss(
            &x2.conv2d_grouped(
                &Tensor::from_f32(&k2m, &c2_g.kernel.shape()),
                [2, 2],
                [(1, 1), (1, 1)],
                2,
            ),
            &target2,
        )
        .item()?)
        / (2.0 * eps);
    assert!(
        (dk2.to_vec_f32()?[3] - num_dk2).abs() < 1e-3,
        "grouped conv2d dk: {} vs {}",
        dk2.to_vec_f32()?[3],
        num_dk2
    );

    // 3. Conv3d (grouped = 2) forward & VJP finite-diff check
    let x3 = Tensor::randn(&[1, 4, 4, 4, 4]);
    let c3 = Conv3d::grouped(4, 4, 3, 2);
    let y3 = c3.forward(&x3);
    assert_eq!(y3.shape(), vec![1, 4, 4, 4, 4]);
    let (dx3, dk3) = grad(
        |(xi, ki): (Tensor, Tensor)| {
            xi.conv3d_grouped(&ki, [1, 1, 1], [(1, 1), (1, 1), (1, 1)], 2)
                .sum()
        },
        &(x3.clone(), c3.kernel.clone()),
    );
    assert_eq!(dx3.shape(), x3.shape());
    assert_eq!(dk3.shape(), c3.kernel.shape());
    let mut k3p = c3.kernel.to_vec_f32()?;
    let mut k3m = k3p.clone();
    k3p[0] += eps;
    k3m[0] -= eps;
    let num_dk3 = (x3
        .conv3d_grouped(
            &Tensor::from_f32(&k3p, &c3.kernel.shape()),
            [1, 1, 1],
            [(1, 1), (1, 1), (1, 1)],
            2,
        )
        .sum()
        .item()?
        - x3.conv3d_grouped(
            &Tensor::from_f32(&k3m, &c3.kernel.shape()),
            [1, 1, 1],
            [(1, 1), (1, 1), (1, 1)],
            2,
        )
        .sum()
        .item()?)
        / (2.0 * eps);
    assert!((dk3.to_vec_f32()?[0] - num_dk3).abs() < 1e-3);

    // 4. BatchNorm2d functional running-stat updates, eval mode, and gradients
    let mut bn = BatchNorm2d::new(3).momentum(0.5);
    let bx = Tensor::randn(&[4, 4, 4, 3]) * 2.0 + 3.0;
    let (by, stats) = bn.forward_train(&bx);
    assert_eq!(by.shape(), vec![4, 4, 4, 3]);
    // Normalized training output has ~0 mean and ~1 variance per channel
    let ch_mean = by.mean_axes(&[0, 1, 2]).to_vec_f32()?;
    let ch_var = (&by * &by).mean_axes(&[0, 1, 2]).to_vec_f32()?;
    for c in 0..3 {
        assert!(ch_mean[c].abs() < 1e-4, "bn mean[{}] = {}", c, ch_mean[c]);
        assert!(
            (ch_var[c] - 1.0).abs() < 1e-3,
            "bn var[{}] = {}",
            c,
            ch_var[c]
        );
    }
    bn.apply_stats(stats);
    let rm = bn.running_mean.to_vec_f32()?;
    assert!(
        rm.iter().all(|&v| v > 1.0),
        "running mean should move toward ~3.0: {:?}",
        rm
    );

    // Gradients flow into weight/bias/x while running stats stay zero-grad
    let bn_grads = grad(|b: BatchNorm2d| b.forward(&bx, true).powf(2.0).sum(), &bn);
    assert_close(&bn_grads.running_mean.to_vec_f32()?, &[0.0, 0.0, 0.0], 1e-6);
    assert_close(&bn_grads.running_var.to_vec_f32()?, &[0.0, 0.0, 0.0], 1e-6);
    assert!(bn_grads.weight.to_vec_f32()?.iter().all(|&v| v.abs() > 1.0));

    let eval_out = bn.forward_eval(&bx);
    assert_eq!(eval_out.shape(), vec![4, 4, 4, 3]);
    Ok(())
}

#[test]
fn activations_and_losses() -> Result<()> {
    init_cpu();

    // Activations including 0.0 and large magnitudes (NaN-free forward & backward)
    let x = Tensor::from_f32(&[-50.0, -2.0, 0.0, 2.0, 50.0], &[5]);

    let sp = nn::softplus(&x);
    let sp_v = sp.to_vec_f32()?;
    assert!(sp_v[0].abs() < 1e-6);
    assert!((sp_v[2] - 2.0_f32.ln()).abs() < 1e-5);
    assert!((sp_v[4] - 50.0).abs() < 1e-4);
    let dsp = grad(|t: Tensor| nn::softplus(&t).sum(), &x).to_vec_f32()?;
    assert!(dsp.iter().all(|v| v.is_finite()));
    assert!((dsp[2] - 0.5).abs() < 1e-5);
    assert!((dsp[4] - 1.0).abs() < 1e-5);

    let ls = nn::log_sigmoid(&x).to_vec_f32()?;
    assert!((ls[0] - (-50.0)).abs() < 1e-4);
    assert!((ls[2] - (-2.0_f32.ln())).abs() < 1e-5);
    assert!(ls[4].abs() < 1e-6);
    let dls = grad(|t: Tensor| nn::log_sigmoid(&t).sum(), &x).to_vec_f32()?;
    assert!(dls.iter().all(|v| v.is_finite()));
    assert!((dls[0] - 1.0).abs() < 1e-5);
    assert!((dls[2] - 0.5).abs() < 1e-5);

    let lrelu = nn::leaky_relu(&x, 0.1).to_vec_f32()?;
    assert_close(&lrelu, &[-5.0, -0.2, 0.0, 2.0, 50.0], 1e-5);

    let elu_v = nn::elu(&x, 1.0).to_vec_f32()?;
    assert!((elu_v[1] - ((-2.0_f32).exp() - 1.0)).abs() < 1e-5);
    assert!((elu_v[3] - 2.0).abs() < 1e-5);
    let delu = grad(|t: Tensor| nn::elu(&t, 1.0).sum(), &x).to_vec_f32()?;
    assert!(delu.iter().all(|v| v.is_finite()));

    let mish_v = nn::mish(&Tensor::from_f32(&[-1.0, 0.0, 1.0], &[3])).to_vec_f32()?;
    let expected_mish: Vec<f32> = [-1.0_f32, 0.0, 1.0]
        .iter()
        .map(|&v| v * (1.0 + v.exp()).ln().tanh())
        .collect();
    assert_close(&mish_v, &expected_mish, 1e-5);

    let gate = Tensor::from_f32(&[0.5, -1.0], &[2]);
    let up = Tensor::from_f32(&[2.0, 3.0], &[2]);
    let sg = nn::swiglu(&gate, &up).to_vec_f32()?;
    let expected_sg = [
        0.5 * (1.0 / (1.0 + (-0.5_f32).exp())) * 2.0,
        -(1.0 / (1.0 + (1.0_f32).exp())) * 3.0,
    ];
    assert_close(&sg, &expected_sg, 1e-5);

    // log_softmax vs log(softmax)
    let logits2d = Tensor::from_f32(&[1.0, 2.0, 3.0, -1.0, 0.0, 1.0], &[2, 3]);
    let lsm = nn::log_softmax(&logits2d);
    assert_close(&lsm.exp().sum_axis(1).to_vec_f32()?, &[1.0, 1.0], 1e-5);

    // Losses: BCE, L1, Smooth L1, Huber, KL div, cosine similarity
    let bce_logits = Tensor::from_f32(&[-20.0, 0.0, 20.0], &[3]);
    let bce_targets = Tensor::from_f32(&[0.0, 1.0, 1.0], &[3]);
    let bce = nn::bce_with_logits(&bce_logits, &bce_targets).item()?;
    assert!((bce - 2.0_f32.ln() / 3.0).abs() < 1e-5);
    let dbce = grad(
        |l: Tensor| nn::bce_with_logits(&l, &bce_targets),
        &bce_logits,
    )
    .to_vec_f32()?;
    assert_close(&dbce, &[0.0, -0.5 / 3.0, 0.0], 1e-5);

    let pred = Tensor::from_f32(&[0.0, 0.5, 3.0], &[3]);
    let targ = Tensor::from_f32(&[0.0, 0.0, 0.0], &[3]);
    assert!((nn::l1_loss(&pred, &targ).item()? - 3.5 / 3.0).abs() < 1e-5);
    let sl1 = nn::smooth_l1_loss(&pred, &targ, 1.0).item()?;
    assert!((sl1 - (0.0 + 0.125 + 2.5) / 3.0).abs() < 1e-5);
    let hub = nn::huber_loss(&pred, &targ, 1.0).item()?;
    assert!((hub - (0.0 + 0.125 + 2.5) / 3.0).abs() < 1e-5);

    let p = Tensor::from_f32(&[0.2, 0.5, 0.3, 0.0, 1.0, 0.0], &[2, 3]);
    let q_log = Tensor::from_f32(&[0.25, 0.5, 0.25, 0.1, 0.8, 0.1], &[2, 3]).log();
    let kl = nn::kl_div(&q_log, &p).item()?;
    let expected_kl = (0.2 * (0.2_f32 / 0.25).ln()
        + 0.5 * 0.0
        + 0.3 * (0.3_f32 / 0.25).ln()
        + 1.0 * (1.0_f32 / 0.8).ln())
        / 2.0;
    assert!((kl - expected_kl).abs() < 1e-5);

    let a = Tensor::from_f32(&[1.0, 0.0, 0.0, 3.0, 4.0, 0.0], &[2, 3]);
    let b = Tensor::from_f32(&[1.0, 0.0, 0.0, -3.0, -4.0, 0.0], &[2, 3]);
    assert_close(
        &nn::cosine_similarity(&a, &b, 1, 1e-8).to_vec_f32()?,
        &[1.0, -1.0],
        1e-5,
    );

    // cross_entropy_with_options: ignore_index + label_smoothing + gradient
    let ce_logits = Tensor::from_f32(&[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 10.0, -10.0, -10.0], &[3, 3]);
    let ce_targets = Tensor::from_i32(&[0, 1, -100], &[3]);
    let ce_ign = nn::cross_entropy_with_options(&ce_logits, &ce_targets, 0.0, Some(-100)).item()?;
    let ce_ref = nn::cross_entropy(
        &ce_logits.slice_axis(0, 0, 2),
        &Tensor::from_i32(&[0, 1], &[2]),
    )
    .item()?;
    assert!((ce_ign - ce_ref).abs() < 1e-5);

    let ce_smooth =
        nn::cross_entropy_with_options(&ce_logits, &ce_targets, 0.1, Some(-100)).item()?;
    assert!(ce_smooth > ce_ign);
    let dce = grad(
        |l: Tensor| nn::cross_entropy_with_options(&l, &ce_targets, 0.1, Some(-100)),
        &ce_logits,
    )
    .to_vec_f32()?;
    // Ignored row (index 2) must receive zero gradient.
    assert_close(&dce[6..9], &[0.0, 0.0, 0.0], 1e-6);
    Ok(())
}

#[test]
fn everyday_tensor_helpers() -> Result<()> {
    init_cpu();

    // eye, triu, tril, diag
    let eye = Tensor::eye(3);
    assert_close(
        &eye.to_vec_f32()?,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        1e-6,
    );
    let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3]);
    assert_close(
        &m.triu(0).to_vec_f32()?,
        &[1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 0.0, 0.0, 9.0],
        1e-6,
    );
    assert_close(
        &m.triu(1).to_vec_f32()?,
        &[0.0, 2.0, 3.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0],
        1e-6,
    );
    assert_close(
        &m.tril(0).to_vec_f32()?,
        &[1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0],
        1e-6,
    );
    assert_close(&m.diag().to_vec_f32()?, &[1.0, 5.0, 9.0], 1e-6);
    assert_close(
        &Tensor::from_f32(&[2.0, 4.0], &[2]).diag().to_vec_f32()?,
        &[2.0, 0.0, 0.0, 4.0],
        1e-6,
    );

    // chunk, split, repeat, roll, masked_fill
    let v = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let chunks = v.chunk(2, 0);
    assert_eq!(chunks.len(), 2);
    assert_close(&chunks[0].to_vec_f32()?, &[1.0, 2.0, 3.0], 1e-6);
    assert_close(&chunks[1].to_vec_f32()?, &[4.0, 5.0], 1e-6);

    let splits = v.split(&[1, 3, 1], 0);
    assert_eq!(splits.len(), 3);
    assert_close(&splits[1].to_vec_f32()?, &[2.0, 3.0, 4.0], 1e-6);

    let rep = Tensor::from_f32(&[1.0, 2.0], &[1, 2]).repeat(&[2, 3]);
    assert_eq!(rep.shape(), vec![2, 6]);
    assert_close(
        &rep.to_vec_f32()?,
        &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        1e-6,
    );

    assert_close(
        &v.roll(2, 0).to_vec_f32()?,
        &[4.0, 5.0, 1.0, 2.0, 3.0],
        1e-6,
    );
    assert_close(
        &v.roll(-1, 0).to_vec_f32()?,
        &[2.0, 3.0, 4.0, 5.0, 1.0],
        1e-6,
    );

    let mf = v.masked_fill(&v.gt_scalar(3.0), -1.0);
    assert_close(&mf.to_vec_f32()?, &[1.0, 2.0, 3.0, -1.0, -1.0], 1e-6);

    // all, any
    let b = Tensor::from_f32(&[1.0, 2.0, 0.0, 4.0], &[2, 2]).gt_scalar(0.0);
    assert_eq!(b.all().to_vec_f32()?, vec![0.0]);
    assert_eq!(b.any().to_vec_f32()?, vec![1.0]);
    assert_eq!(b.all_axis(1).to_vec_f32()?, vec![1.0, 0.0]);
    assert_eq!(b.any_axis(1).to_vec_f32()?, vec![1.0, 1.0]);

    // prod & cumprod (including VJP with zero element!)
    let p_in = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[4]);
    assert!((p_in.prod().item()? - 120.0).abs() < 1e-4);
    assert_close(
        &p_in.cumprod().to_vec_f32()?,
        &[2.0, 6.0, 24.0, 120.0],
        1e-4,
    );
    let dp = grad(|t: Tensor| t.prod(), &p_in).to_vec_f32()?;
    assert_close(&dp, &[60.0, 40.0, 30.0, 24.0], 1e-4);

    let p_zero = Tensor::from_f32(&[2.0, 0.0, 5.0], &[3]);
    let dp_zero = grad(|t: Tensor| t.prod(), &p_zero).to_vec_f32()?;
    assert_close(&dp_zero, &[0.0, 10.0, 0.0], 1e-5);

    let cp_odd = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    assert_close(
        &cp_odd.cumprod().to_vec_f32()?,
        &[1.0, 2.0, 6.0, 24.0, 120.0],
        1e-4,
    );

    // is_nan, is_inf, is_finite
    let special = Tensor::from_f32(
        &[1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0],
        &[5],
    );
    assert_eq!(
        special.is_nan().to_vec_f32()?,
        vec![0.0, 1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        special.is_inf().to_vec_f32()?,
        vec![0.0, 0.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(
        special.is_finite().to_vec_f32()?,
        vec![1.0, 0.0, 0.0, 0.0, 1.0]
    );
    Ok(())
}

#[test]
fn schedules_ema_rmsprop_and_muon() -> Result<()> {
    init_cpu();
    manual_seed(7);

    // Schedules
    assert!((optim::linear_warmup(1.0, 0, 4) - 0.25).abs() < 1e-9);
    assert!((optim::linear_warmup(1.0, 3, 4) - 1.0).abs() < 1e-9);
    assert!((optim::linear_warmup(1.0, 10, 4) - 1.0).abs() < 1e-9);
    assert!((optim::step_decay(1.0, 0, 5, 0.5) - 1.0).abs() < 1e-9);
    assert!((optim::step_decay(1.0, 5, 5, 0.5) - 0.5).abs() < 1e-9);
    assert!((optim::step_decay(1.0, 10, 5, 0.5) - 0.25).abs() < 1e-9);
    let oc_start = optim::one_cycle(0.1, 0, 100, 0.3);
    let oc_peak = optim::one_cycle(0.1, 30, 100, 0.3);
    let oc_end = optim::one_cycle(0.1, 100, 100, 0.3);
    assert!(oc_start < 0.01 && (oc_peak - 0.1).abs() < 1e-6 && oc_end < oc_start);

    // EMA
    let mut w = Tensor::from_f32(&[0.0, 0.0], &[2]);
    let mut ema = Ema::new(&w, 0.9);
    w = Tensor::from_f32(&[10.0, 20.0], &[2]);
    ema.step(&w);
    assert_close(&ema.params().to_vec_f32()?, &[1.0, 2.0], 1e-5);
    ema.copy_to(&mut w);
    assert_close(&w.to_vec_f32()?, &[1.0, 2.0], 1e-5);

    // RMSprop converges on a solvable linear target inside jit
    let x = Tensor::randn(&[16, 4]);
    let true_w = Tensor::from_f32(&[1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.5, -0.25], &[4, 2]);
    let y = x.matmul(&true_w);
    let mut lin = Linear::new(4, 2);
    let mut rms = RMSprop::new(&lin, 0.05);
    let loss0 = nn::mse(&lin.forward(&x), &y).item()?;
    let step_rms = jit(
        |(mut m, mut opt, xi, yi): (Linear, RMSprop<Linear>, Tensor, Tensor)| {
            let g = grad(|model: Linear| nn::mse(&model.forward(&xi), &yi), &m);
            opt.step(&mut m, &g);
            (m, opt)
        },
    );
    for _ in 0..40 {
        (lin, rms) = step_rms.call((lin, rms, x.clone(), y.clone()))?;
    }
    let loss1 = nn::mse(&lin.forward(&x), &y).item()?;
    assert!(
        loss1 < loss0 * 0.1,
        "RMSprop did not converge: {} -> {}",
        loss0,
        loss1
    );

    // Muon converges on Linear (2D w + 1D b) inside jit
    let mut lin2 = Linear::new(4, 2);
    let mut muon = Muon::new(&lin2, 0.05).weight_decay(0.01);
    let mloss0 = nn::mse(&lin2.forward(&x), &y).item()?;
    let step_muon = jit(
        |(mut m, mut opt, xi, yi): (Linear, Muon<Linear>, Tensor, Tensor)| {
            let g = grad(|model: Linear| nn::mse(&model.forward(&xi), &yi), &m);
            opt.step(&mut m, &g);
            (m, opt)
        },
    );
    for _ in 0..40 {
        (lin2, muon) = step_muon.call((lin2, muon, x.clone(), y.clone()))?;
    }
    let mloss1 = nn::mse(&lin2.forward(&x), &y).item()?;
    assert!(
        mloss1 < mloss0 * 0.1,
        "Muon did not converge: {} -> {}",
        mloss0,
        mloss1
    );
    Ok(())
}

#[test]
fn initializers_and_sampling() -> Result<()> {
    init_cpu();
    manual_seed(99);

    // Kaiming initializers
    let kn = kaiming_normal(&[64, 32]);
    assert_eq!(kn.shape(), vec![64, 32]);
    let expected_std = (2.0_f32 / 64.0).sqrt();
    let emp_std = kn.std().item()?;
    assert!(
        (emp_std - expected_std).abs() < 0.06,
        "kaiming std {}",
        emp_std
    );

    let ku = kaiming_uniform(&[3, 3, 16, 32]);
    assert_eq!(ku.shape(), vec![3, 3, 16, 32]);
    let limit = (6.0_f32 / (3.0 * 3.0 * 16.0)).sqrt();
    assert!(ku.abs().max().item()? <= limit + 1e-5);

    // Bernoulli
    let bern = bernoulli(0.3, &[4000]);
    let bvals = bern.to_vec_f32()?;
    assert!(bvals.iter().all(|&v| v == 0.0 || v == 1.0));
    let mean = bern.mean().item()?;
    assert!((mean - 0.3).abs() < 0.04, "bernoulli mean {}", mean);

    // Truncated normal strictly within [lo, hi] and near-zero mean
    let tn = truncated_normal(&[2000], -1.5, 1.5);
    let tvals = tn.to_vec_f32()?;
    assert!(
        tvals
            .iter()
            .all(|&v| v.is_finite() && (-1.5..=1.5).contains(&v))
    );
    assert!(tn.mean().item()?.abs() < 0.1);
    assert!(tn.std().item()? > 0.5);

    // sample_top_k: only top-2 indices (indices 2 and 4) can ever be drawn
    let logits = Tensor::from_f32(&[-10.0, -5.0, 4.0, -8.0, 5.0, -2.0], &[6]);
    let draw_topk = jit(|l: Tensor| l.sample_top_k(2, 1.0));
    for _ in 0..20 {
        let idx = draw_topk.call(logits.clone())?.item()? as i32;
        assert!(
            idx == 2 || idx == 4,
            "top_k(2) drew unexpected index {}",
            idx
        );
    }

    // sample_top_p: with sharp logits, nucleus p=0.9 only includes index 4 (prob ~0.73) and index 2 (prob ~0.27)
    let draw_topp = jit(|l: Tensor| l.sample_top_p(0.9, 1.0));
    for _ in 0..20 {
        let idx = draw_topp.call(logits.clone())?.item()? as i32;
        assert!(
            idx == 2 || idx == 4,
            "top_p(0.9) drew unexpected index {}",
            idx
        );
    }
    Ok(())
}

#[test]
fn eval_shape_and_ravel_module() -> Result<()> {
    init_cpu();
    manual_seed(11);

    #[module]
    struct TinyNet {
        fc1: Linear,
        fc2: Linear,
    }
    let net = TinyNet {
        fc1: Linear::new(4, 8),
        fc2: Linear::new(8, 3),
    };
    let x = Tensor::zeros(&[5, 4]);

    // eval_shape traces without compiling or allocating outputs
    let specs = eval_shape(&x, |inp| {
        let h = net.fc1.forward(&inp).gelu();
        (net.fc2.forward(&h), h)
    })?;
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].shape, vec![5, 3]);
    assert_eq!(specs[0].dtype, Dtype::F32);
    assert_eq!(specs[1].shape, vec![5, 8]);

    // ravel_module roundtrip & differentiability
    let (flat, unravel) = ravel_module(&net);
    assert_eq!(flat.shape(), vec![net.num_params()]);
    assert_eq!(unravel.len(), net.num_params());

    let restored = unravel.unravel(&flat)?;
    let out_orig = net.fc2.forward(&net.fc1.forward(&x).relu()).to_vec_f32()?;
    let out_rest = restored
        .fc2
        .forward(&restored.fc1.forward(&x).relu())
        .to_vec_f32()?;
    assert_close(&out_orig, &out_rest, 1e-6);

    // Gradient wrt flat parameter vector matches structured module gradients
    let x_rand = Tensor::randn(&[3, 4]);
    let g_flat = grad(
        |theta: Tensor| {
            let m = unravel.unravel(&theta).unwrap();
            m.fc2
                .forward(&m.fc1.forward(&x_rand).relu())
                .powf(2.0)
                .sum()
        },
        &flat,
    );
    let g_struct = grad(
        |m: TinyNet| {
            m.fc2
                .forward(&m.fc1.forward(&x_rand).relu())
                .powf(2.0)
                .sum()
        },
        &net,
    );
    let (g_struct_flat, _) = ravel_module(&g_struct);
    assert_close(&g_flat.to_vec_f32()?, &g_struct_flat.to_vec_f32()?, 1e-4);
    Ok(())
}

#[test]
fn rope_groupnorm_gqa_kvcache_and_dataloader() -> Result<()> {
    init_cpu();
    manual_seed(42);

    // 1. GroupNorm (channels-last NHWC)
    let gn = GroupNorm::new(2, 6);
    let gx = Tensor::randn(&[2, 4, 4, 6]) * 3.0 + 5.0;
    let gy = gn.forward(&gx);
    assert_eq!(gy.shape(), vec![2, 4, 4, 6]);
    // Each group has ~0 mean and ~1 variance per sample
    let grouped = gy.reshape(&[2, 16, 2, 3]);
    let gmean = grouped.mean_axes(&[1, 3]).to_vec_f32()?;
    let gvar = (&grouped * &grouped).mean_axes(&[1, 3]).to_vec_f32()?;
    assert!(gmean.iter().all(|v| v.abs() < 1e-4));
    assert!(gvar.iter().all(|v| (v - 1.0).abs() < 1e-3));

    // 2. RoPE norm preservation & offset consistency
    let rope = RoPE::new(8, 16);
    let q = Tensor::randn(&[2, 4, 6, 8]);
    let q_rot = rope.apply(&q, 0);
    assert_eq!(q_rot.shape(), vec![2, 4, 6, 8]);
    // Rotation preserves L2 norm of every vector
    let norm_before = (&q * &q).sum_axis(3).to_vec_f32()?;
    let norm_after = (&q_rot * &q_rot).sum_axis(3).to_vec_f32()?;
    assert_close(&norm_before, &norm_after, 1e-4);
    // Offset slice matches full-sequence slice
    let q_tail = rope.apply(&q.slice_axis(2, 3, 6), 3);
    assert_close(
        &q_rot.slice_axis(2, 3, 6).to_vec_f32()?,
        &q_tail.to_vec_f32()?,
        1e-5,
    );

    // 3. MultiheadAttention (GQA: 4 Q heads, 2 KV heads, head_dim = 4) with RoPE + KvCache parity!
    let mha = MultiheadAttention::gqa(16, 4, 2);
    let mha_rope = RoPE::new(4, 16);
    let seq = Tensor::randn(&[2, 5, 16]);
    let causal = nn::causal_mask(5);
    let full_out = mha.forward_with_rope(&seq, &mha_rope, 0, Some(&causal));
    assert_eq!(full_out.shape(), vec![2, 5, 16]);

    // Prefill 3 tokens, then decode 2 tokens one-by-one using KvCache -> must match full causal pass!
    let mut cache = KvCache::new(2, 2, 16, 4);
    let prefill = seq.slice_axis(1, 0, 3);
    let prefill_mask = nn::causal_mask(3);
    let out_0_3 =
        mha.forward_with_cache(&prefill, Some(&mha_rope), &mut cache, Some(&prefill_mask));
    let tok3 = seq.slice_axis(1, 3, 4);
    let out_3 = mha.forward_with_cache(&tok3, Some(&mha_rope), &mut cache, None);
    let tok4 = seq.slice_axis(1, 4, 5);
    let out_4 = mha.forward_with_cache(&tok4, Some(&mha_rope), &mut cache, None);
    let cached_out = Tensor::concat(&[&out_0_3, &out_3, &out_4], 1);
    assert_eq!(cache.len, 5);
    assert_close(&full_out.to_vec_f32()?, &cached_out.to_vec_f32()?, 1e-4);

    // 4. Dataset + DataLoader with deterministic per-epoch shuffling and drop_last
    let data = std::sync::Arc::new((0usize..10).collect::<Vec<_>>());
    let loader = DataLoader::new(data, 3, |batch: Vec<usize>| batch)
        .shuffle(true)
        .drop_last(true)
        .seed(123)
        .prefetch(2);
    assert_eq!(loader.num_batches(), 3);
    let ep0_a: Vec<Vec<usize>> = loader.iter_epoch(0).collect();
    let ep0_b: Vec<Vec<usize>> = loader.iter_epoch(0).collect();
    let ep1: Vec<Vec<usize>> = loader.iter_epoch(1).collect();
    assert_eq!(ep0_a, ep0_b);
    assert_ne!(ep0_a, ep1);
    assert!(ep0_a.iter().all(|b| b.len() == 3));
    Ok(())
}

#[test]
fn special_math_erf_expm1_log1p_atan2() -> Result<()> {
    init_cpu();

    let x = Tensor::from_f32(&[-1.0, 0.0, 1.0, 2.0], &[4]);
    let erf_v = x.erf().to_vec_f32()?;
    assert_close(&erf_v, &[-0.8427008, 0.0, 0.8427008, 0.9953223], 1e-5);
    let derf = grad(|t: Tensor| t.erf().sum(), &x).to_vec_f32()?;
    let expected_derf: Vec<f32> = [-1.0_f32, 0.0, 1.0, 2.0]
        .iter()
        .map(|&v| (std::f64::consts::FRAC_2_SQRT_PI * (-(v as f64) * (v as f64)).exp()) as f32)
        .collect();
    assert_close(&derf, &expected_derf, 1e-5);

    // Exact GELU via erf agrees closely with approximate GELU
    assert_close(&x.gelu_exact().to_vec_f32()?, &x.gelu().to_vec_f32()?, 1e-3);

    // expm1 & log1p accuracy on small inputs + gradients
    let small = Tensor::from_f32(&[-0.5, 1e-6, 0.5], &[3]);
    let em1 = small.expm1().to_vec_f32()?;
    assert!((em1[1] - 1e-6).abs() < 1e-11);
    let dem1 = grad(|t: Tensor| t.expm1().sum(), &small).to_vec_f32()?;
    assert_close(&dem1, &[(-0.5_f32).exp(), 1.0, (0.5_f32).exp()], 1e-5);

    let l1p = small.log1p().to_vec_f32()?;
    assert!((l1p[1] - 1e-6).abs() < 1e-11);
    let dl1p = grad(|t: Tensor| t.log1p().sum(), &small).to_vec_f32()?;
    assert_close(&dl1p, &[2.0, 1.0, 1.0 / 1.5], 1e-5);

    // atan2 forward and VJP
    let y = Tensor::from_f32(&[1.0, 1.0, -1.0], &[3]);
    let xv = Tensor::from_f32(&[1.0, -1.0, 1.0], &[3]);
    let ang = y.atan2(&xv).to_vec_f32()?;
    let pi4 = std::f32::consts::FRAC_PI_4;
    assert_close(&ang, &[pi4, 3.0 * pi4, -pi4], 1e-5);
    let (dy, dx) = grad(|(yi, xi): (Tensor, Tensor)| yi.atan2(&xi).sum(), &(y, xv));
    assert_close(&dy.to_vec_f32()?, &[0.5, -0.5, 0.5], 1e-5);
    assert_close(&dx.to_vec_f32()?, &[-0.5, -0.5, 0.5], 1e-5);
    Ok(())
}

#[test]
fn top_k_values_indices_vjp_and_vmap() -> Result<()> {
    init_cpu();

    // 1D top_k + VJP
    let x1 = Tensor::from_f32(&[3.0, 1.0, 9.0, 5.0, 2.0], &[5]);
    let (vals1, idx1) = x1.top_k(2);
    assert_close(&vals1.to_vec_f32()?, &[9.0, 5.0], 1e-6);
    assert_eq!(idx1.to_vec_f32()?, vec![2.0, 3.0]);
    let g1 = grad(
        |t: Tensor| {
            let (v, _) = t.top_k(2);
            (v * Tensor::from_f32(&[10.0, 2.0], &[2])).sum()
        },
        &x1,
    );
    assert_close(&g1.to_vec_f32()?, &[0.0, 0.0, 10.0, 2.0, 0.0], 1e-6);

    // 2D batched top_k + VJP (MoE-style routing across batch)
    let x2 = Tensor::from_f32(&[1.0, 4.0, 2.0, 3.0, 8.0, 5.0, 9.0, 6.0], &[2, 4]);
    let (vals2, idx2) = x2.top_k(2);
    assert_close(&vals2.to_vec_f32()?, &[4.0, 3.0, 9.0, 8.0], 1e-6);
    assert_eq!(idx2.to_vec_f32()?, vec![1.0, 3.0, 2.0, 0.0]);
    let w2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let g2 = grad(
        |t: Tensor| {
            let (v, _) = t.top_k(2);
            (&v * &w2).sum()
        },
        &x2,
    );
    assert_close(
        &g2.to_vec_f32()?,
        &[0.0, 1.0, 0.0, 2.0, 4.0, 0.0, 3.0, 0.0],
        1e-6,
    );

    // top_k_axis along axis 0
    let (v0, i0) = x2.top_k_axis(1, 0);
    assert_eq!(v0.shape(), vec![1, 4]);
    assert_close(&v0.to_vec_f32()?, &[8.0, 5.0, 9.0, 6.0], 1e-6);
    assert_eq!(i0.to_vec_f32()?, vec![1.0, 1.0, 1.0, 1.0]);

    // vmap(top_k)
    let (vv, vi) = vmap(|row: Tensor| row.top_k(2), &x2);
    assert_close(&vv.to_vec_f32()?, &[4.0, 3.0, 9.0, 8.0], 1e-6);
    assert_eq!(vi.to_vec_f32()?, vec![1.0, 3.0, 2.0, 0.0]);
    Ok(())
}

#[test]
fn int8_and_uint8_dtypes_and_quantized_matmul() -> Result<()> {
    init_cpu();

    // Direct I8 and U8 host <-> device roundtrips
    let a = Tensor::from_i8(&[-128, -5, 0, 12, 127], &[5]);
    assert_eq!(a.dtype(), Dtype::I8);
    assert_eq!(a.to_host()?.as_i8()?, &[-128, -5, 0, 12, 127]);

    let px = Tensor::from_u8(&[0, 64, 128, 255], &[2, 2]);
    assert_eq!(px.dtype(), Dtype::U8);
    assert_eq!(px.to_host()?.as_u8()?, &[0, 64, 128, 255]);
    assert_close(
        &px.to_f32().div(&Tensor::scalar(255.0)).to_vec_f32()?,
        &[0.0, 64.0 / 255.0, 128.0 / 255.0, 1.0],
        1e-5,
    );

    // INT8 quantized matmul accumulating in I32
    let qa = Tensor::from_i8(&[1, 2, -3, 4], &[2, 2]);
    let qb = Tensor::from_i8(&[5, -1, 2, 3], &[2, 2]);
    let acc = qa.matmul_in(&qb, Dtype::I32);
    assert_eq!(acc.dtype(), Dtype::I32);
    assert_eq!(acc.to_host()?.as_i32()?, &[9, 5, -7, 15]);

    // Roundtrip cast F32 -> I8 -> F32
    let f = Tensor::from_f32(&[-10.0, 3.0, 42.0], &[3]);
    assert_eq!(f.to_i8().to_host()?.as_i8()?, &[-10, 3, 42]);

    // .safetensors and .npy roundtrip with I8 / U8
    let tmp = std::env::temp_dir().join(format!("jacobi_i8_u8_{}", std::process::id()));
    std::fs::create_dir_all(&tmp)?;
    let st_path = tmp.join("q.safetensors");
    let mut map = std::collections::BTreeMap::new();
    map.insert("w_i8".to_string(), qa.clone());
    map.insert("img_u8".to_string(), px.clone());
    jacobi::io::safetensors::save(&map, &st_path)?;
    let loaded = jacobi::io::safetensors::load_map(&st_path)?;
    assert_eq!(loaded["w_i8"].dtype(), Dtype::I8);
    assert_eq!(loaded["w_i8"].to_host()?.as_i8()?, &[1, 2, -3, 4]);
    assert_eq!(loaded["img_u8"].dtype(), Dtype::U8);
    assert_eq!(loaded["img_u8"].to_host()?.as_u8()?, &[0, 64, 128, 255]);

    let npy_path = tmp.join("u8.npy");
    jacobi::io::npy::save_npy(&px, &npy_path)?;
    let npy_loaded = jacobi::io::npy::load_npy(&npy_path)?;
    assert_eq!(npy_loaded.dtype(), Dtype::U8);
    assert_eq!(npy_loaded.to_host()?.as_u8()?, &[0, 64, 128, 255]);
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}

#[test]
fn transposed_convs_and_extra_pooling() -> Result<()> {
    init_cpu();
    manual_seed(77);
    let eps = 1e-3f32;

    // 1. ConvTranspose1d forward + VJP finite-diff check (stride=2, pad=1, output_pad=1)
    let x1 = Tensor::randn(&[2, 4, 3]);
    let ct1 = ConvTranspose1d::new(3, 5, 3)
        .stride(2)
        .padding(1)
        .output_padding(1);
    let y1 = ct1.forward(&x1);
    assert_eq!(y1.shape(), vec![2, 8, 5]);
    let target1 = Tensor::randn(&[2, 8, 5]);
    let (dx1, dk1) = grad(
        |(xi, ki): (Tensor, Tensor)| nn::mse(&xi.conv_transpose1d(&ki, 2, (1, 1), 1), &target1),
        &(x1.clone(), ct1.kernel.clone()),
    );
    let mut x1p = x1.to_vec_f32()?;
    let mut x1m = x1p.clone();
    x1p[4] += eps;
    x1m[4] -= eps;
    let num_dx1 = (nn::mse(
        &Tensor::from_f32(&x1p, &x1.shape()).conv_transpose1d(&ct1.kernel, 2, (1, 1), 1),
        &target1,
    )
    .item()?
        - nn::mse(
            &Tensor::from_f32(&x1m, &x1.shape()).conv_transpose1d(&ct1.kernel, 2, (1, 1), 1),
            &target1,
        )
        .item()?)
        / (2.0 * eps);
    assert!((dx1.to_vec_f32()?[4] - num_dx1).abs() < 1e-3);

    let mut k1p = ct1.kernel.to_vec_f32()?;
    let mut k1m = k1p.clone();
    k1p[2] += eps;
    k1m[2] -= eps;
    let num_dk1 = (nn::mse(
        &x1.conv_transpose1d(&Tensor::from_f32(&k1p, &ct1.kernel.shape()), 2, (1, 1), 1),
        &target1,
    )
    .item()?
        - nn::mse(
            &x1.conv_transpose1d(&Tensor::from_f32(&k1m, &ct1.kernel.shape()), 2, (1, 1), 1),
            &target1,
        )
        .item()?)
        / (2.0 * eps);
    assert!((dk1.to_vec_f32()?[2] - num_dk1).abs() < 1e-3);

    // 2. ConvTranspose2d forward + VJP finite-diff check (stride=2, pad=1, output_pad=1 -> exact 2x upsample)
    let x2 = Tensor::randn(&[1, 3, 3, 2]);
    let ct2 = ConvTranspose2d::new(2, 4, 3)
        .stride(2)
        .padding(1)
        .output_padding(1);
    let y2 = ct2.forward(&x2);
    assert_eq!(y2.shape(), vec![1, 6, 6, 4]);
    let target2 = Tensor::randn(&[1, 6, 6, 4]);
    let (dx2, dk2) = grad(
        |(xi, ki): (Tensor, Tensor)| {
            nn::mse(
                &xi.conv_transpose2d(&ki, [2, 2], [(1, 1), (1, 1)], [1, 1]),
                &target2,
            )
        },
        &(x2.clone(), ct2.kernel.clone()),
    );
    let mut k2p = ct2.kernel.to_vec_f32()?;
    let mut k2m = k2p.clone();
    k2p[0] += eps;
    k2m[0] -= eps;
    let num_dk2 = (nn::mse(
        &x2.conv_transpose2d(
            &Tensor::from_f32(&k2p, &ct2.kernel.shape()),
            [2, 2],
            [(1, 1), (1, 1)],
            [1, 1],
        ),
        &target2,
    )
    .item()?
        - nn::mse(
            &x2.conv_transpose2d(
                &Tensor::from_f32(&k2m, &ct2.kernel.shape()),
                [2, 2],
                [(1, 1), (1, 1)],
                [1, 1],
            ),
            &target2,
        )
        .item()?)
        / (2.0 * eps);
    assert!((dk2.to_vec_f32()?[0] - num_dk2).abs() < 1e-3);
    assert_eq!(dx2.shape(), x2.shape());

    // 3. max_pool1d & avg_pool1d + gradients
    let seq = Tensor::from_f32(&[1.0, 4.0, 2.0, 8.0, 3.0, 5.0], &[1, 6, 1]);
    assert_close(
        &seq.max_pool1d(2, 2, (0, 0)).to_vec_f32()?,
        &[4.0, 8.0, 5.0],
        1e-6,
    );
    assert_close(
        &seq.avg_pool1d(2, 2, (0, 0)).to_vec_f32()?,
        &[2.5, 5.0, 4.0],
        1e-6,
    );
    let g_avg = grad(|t: Tensor| t.avg_pool1d(2, 2, (0, 0)).sum(), &seq).to_vec_f32()?;
    assert_close(&g_avg, &[0.5; 6], 1e-6);

    // 4. adaptive_avg_pool2d (global 1x1, divisible 2x2, and non-divisible 5x5 -> 3x3)
    let img4 = Tensor::randn(&[2, 4, 4, 3]);
    let gap = img4.adaptive_avg_pool2d(1, 1);
    assert_eq!(gap.shape(), vec![2, 1, 1, 3]);
    assert_close(
        &gap.reshape(&[2, 3]).to_vec_f32()?,
        &img4.mean_axes(&[1, 2]).to_vec_f32()?,
        1e-5,
    );
    let img5 = Tensor::from_f32(
        &(1..=25).map(|v| v as f32).collect::<Vec<_>>(),
        &[1, 5, 5, 1],
    );
    let adap3 = img5.adaptive_avg_pool2d(3, 3);
    assert_eq!(adap3.shape(), vec![1, 3, 3, 1]);
    assert!((adap3.to_vec_f32()?[0] - 4.0).abs() < 1e-5); // mean([1,2,6,7]) = 4.0

    // 5. upsample_nearest + gradient
    let small = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2, 1]);
    let up = small.upsample_nearest(4, 4);
    assert_eq!(up.shape(), vec![1, 4, 4, 1]);
    assert_close(
        &up.to_vec_f32()?,
        &[
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
        ],
        1e-6,
    );
    let g_up = grad(|t: Tensor| t.upsample_nearest(4, 4).sum(), &small).to_vec_f32()?;
    assert_close(&g_up, &[4.0, 4.0, 4.0, 4.0], 1e-6);
    Ok(())
}

#[test]
fn linalg_cholesky_triangular_solve_solve_and_fft() -> Result<()> {
    init_cpu();
    let eps = 1e-3f32;

    // 1. Cholesky forward (L @ L^T = A) + VJP finite-diff check on 3x3 SPD matrix
    let a = Tensor::from_f32(&[4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0], &[3, 3]);
    let l = a.cholesky();
    let recon = l.matmul(&l.transpose());
    assert_close(&recon.to_vec_f32()?, &a.to_vec_f32()?, 1e-5);
    // Strict upper triangle must be zero
    assert_close(&l.triu(1).to_vec_f32()?, &[0.0; 9], 1e-6);

    let w_chol = Tensor::from_f32(&[1.0, 0.0, 0.0, 2.0, 3.0, 0.0, -1.0, 0.5, 4.0], &[3, 3]);
    let da = grad(|m: Tensor| (m.cholesky() * &w_chol).sum(), &a).to_vec_f32()?;
    let a_vals = a.to_vec_f32()?;
    // Finite-difference check along symmetric perturbation (i=0, j=1 and i=1, j=0) and diagonal (i=0, j=0)
    let mut ap = a_vals.clone();
    let mut am = a_vals.clone();
    ap[0] += eps;
    am[0] -= eps;
    let num_da00 = ((Tensor::from_f32(&ap, &[3, 3]).cholesky() * &w_chol)
        .sum()
        .item()?
        - (Tensor::from_f32(&am, &[3, 3]).cholesky() * &w_chol)
            .sum()
            .item()?)
        / (2.0 * eps);
    assert!(
        (da[0] - num_da00).abs() < 1e-3,
        "chol dA[0,0]: {} vs {}",
        da[0],
        num_da00
    );

    let mut ap2 = a_vals.clone();
    let mut am2 = a_vals.clone();
    ap2[1] += eps;
    ap2[3] += eps;
    am2[1] -= eps;
    am2[3] -= eps;
    let num_sym01 = ((Tensor::from_f32(&ap2, &[3, 3]).cholesky() * &w_chol)
        .sum()
        .item()?
        - (Tensor::from_f32(&am2, &[3, 3]).cholesky() * &w_chol)
            .sum()
            .item()?)
        / (2.0 * eps);
    assert!(
        ((da[1] + da[3]) - num_sym01).abs() < 1e-3,
        "chol dA sym(0,1): {} vs {}",
        da[1] + da[3],
        num_sym01
    );

    // 2. triangular_solve + cholesky_solve + VJP finite-diff check
    let b = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
    let x_tri = l.triangular_solve(&b, true, false);
    assert_close(&l.matmul(&x_tri).to_vec_f32()?, &b.to_vec_f32()?, 1e-5);
    let x_spd = l.cholesky_solve(&b);
    assert_close(&a.matmul(&x_spd).to_vec_f32()?, &b.to_vec_f32()?, 1e-4);

    let (dl_ts, db_ts) = grad(
        |(li, bi): (Tensor, Tensor)| li.triangular_solve(&bi, true, false).powf(2.0).sum(),
        &(l.clone(), b.clone()),
    );
    let mut bp = b.to_vec_f32()?;
    let mut bm = bp.clone();
    bp[1] += eps;
    bm[1] -= eps;
    let num_db1 = (l
        .triangular_solve(&Tensor::from_f32(&bp, &[3]), true, false)
        .powf(2.0)
        .sum()
        .item()?
        - l.triangular_solve(&Tensor::from_f32(&bm, &[3]), true, false)
            .powf(2.0)
            .sum()
            .item()?)
        / (2.0 * eps);
    assert!((db_ts.to_vec_f32()?[1] - num_db1).abs() < 1e-3);
    assert_close(&dl_ts.triu(1).to_vec_f32()?, &[0.0; 9], 1e-6);

    // 3. General solve on non-symmetric indefinite matrix + VJP
    let a_gen = Tensor::from_f32(&[0.0, 2.0, 1.0, 3.0, -1.0, 2.0, 1.0, 1.0, -3.0], &[3, 3]);
    let b_gen = Tensor::from_f32(&[5.0, 1.0, -2.0], &[3]);
    let x_gen = a_gen.solve(&b_gen);
    assert_close(
        &a_gen.matmul(&x_gen).to_vec_f32()?,
        &b_gen.to_vec_f32()?,
        1e-4,
    );
    let (_, db_gen) = grad(
        |(ai, bi): (Tensor, Tensor)| ai.solve(&bi).sum(),
        &(a_gen.clone(), b_gen.clone()),
    );
    // d/db sum(A^-1 b) = A^-T 1
    let expected_db = a_gen.transpose().solve(&Tensor::ones(&[3]));
    assert_close(&db_gen.to_vec_f32()?, &expected_db.to_vec_f32()?, 1e-4);

    // 4. FFT / IFFT roundtrip & VJP finite-diff check
    let sig_re = Tensor::from_f32(&[1.0, -2.0, 3.5, 0.5, -1.0, 2.0], &[6]);
    let sig_im = Tensor::from_f32(&[0.5, 1.0, -0.5, 2.0, -1.5, 0.25], &[6]);
    let (f_re, f_im) = Tensor::fft(&sig_re, &sig_im);
    let (r_re, r_im) = Tensor::ifft(&f_re, &f_im);
    assert_close(&r_re.to_vec_f32()?, &sig_re.to_vec_f32()?, 1e-5);
    assert_close(&r_im.to_vec_f32()?, &sig_im.to_vec_f32()?, 1e-5);

    let wf_re = Tensor::from_f32(&[1.0, -0.5, 2.0, 0.3, -1.2, 0.7], &[6]);
    let wf_im = Tensor::from_f32(&[-0.4, 1.5, 0.2, -0.8, 0.6, -1.1], &[6]);
    let (df_re, df_im) = grad(
        |(re, im): (Tensor, Tensor)| {
            let (u, v) = Tensor::fft(&re, &im);
            (&u * &wf_re + &v * &wf_im).sum()
        },
        &(sig_re.clone(), sig_im.clone()),
    );
    let mut sre_p = sig_re.to_vec_f32()?;
    let mut sre_m = sre_p.clone();
    sre_p[2] += eps;
    sre_m[2] -= eps;
    let fft_loss = |r: &[f32], i: &[f32]| -> Result<f32> {
        let (u, v) = Tensor::fft(&Tensor::from_f32(r, &[6]), &Tensor::from_f32(i, &[6]));
        (&u * &wf_re + &v * &wf_im).sum().item()
    };
    let num_df_re2 = (fft_loss(&sre_p, &sig_im.to_vec_f32()?)?
        - fft_loss(&sre_m, &sig_im.to_vec_f32()?)?)
        / (2.0 * eps);
    assert!((df_re.to_vec_f32()?[2] - num_df_re2).abs() < 1e-3);
    assert_eq!(df_im.shape(), vec![6]);

    // 5. RFFT / IRFFT roundtrip & VJP for both even (N=6) and odd (N=5) lengths
    for &n in &[6usize, 5usize] {
        let xr = Tensor::from_f32(
            &(0..n).map(|i| (i as f32 * 0.7).sin()).collect::<Vec<_>>(),
            &[n],
        );
        let (rr, ri) = xr.rfft();
        assert_eq!(rr.shape(), vec![n / 2 + 1]);
        let rec = Tensor::irfft(&rr, &ri, n);
        assert_close(&rec.to_vec_f32()?, &xr.to_vec_f32()?, 1e-5);

        let m = n / 2 + 1;
        let wr = Tensor::from_f32(
            &(0..m).map(|i| 1.0 + 0.3 * i as f32).collect::<Vec<_>>(),
            &[m],
        );
        let wi = Tensor::from_f32(
            &(0..m).map(|i| -0.5 + 0.4 * i as f32).collect::<Vec<_>>(),
            &[m],
        );
        let dr = grad(
            |t: Tensor| {
                let (u, v) = t.rfft();
                (&u * &wr + &v * &wi).sum()
            },
            &xr,
        )
        .to_vec_f32()?;
        let mut xrp = xr.to_vec_f32()?;
        let mut xrm = xrp.clone();
        xrp[1] += eps;
        xrm[1] -= eps;
        let rfft_loss = |v: &[f32]| -> Result<f32> {
            let (u, im) = Tensor::from_f32(v, &[n]).rfft();
            (&u * &wr + &im * &wi).sum().item()
        };
        let num_dr1 = (rfft_loss(&xrp)? - rfft_loss(&xrm)?) / (2.0 * eps);
        assert!(
            (dr[1] - num_dr1).abs() < 1e-3,
            "rfft VJP n={}: {} vs {}",
            n,
            dr[1],
            num_dr1
        );

        // IRFFT VJP finite-diff check
        let wg = Tensor::from_f32(
            &(0..n).map(|i| 0.5 - 0.2 * i as f32).collect::<Vec<_>>(),
            &[n],
        );
        let (dir_re, dir_im) = grad(
            |(re, im): (Tensor, Tensor)| (Tensor::irfft(&re, &im, n) * &wg).sum(),
            &(rr.clone(), ri.clone()),
        );
        let mut rip = ri.to_vec_f32()?;
        let mut rim = rip.clone();
        rip[1] += eps;
        rim[1] -= eps;
        let num_dim1 = ((Tensor::irfft(&rr, &Tensor::from_f32(&rip, &[m]), n) * &wg)
            .sum()
            .item()?
            - (Tensor::irfft(&rr, &Tensor::from_f32(&rim, &[m]), n) * &wg)
                .sum()
                .item()?)
            / (2.0 * eps);
        assert!(
            (dir_im.to_vec_f32()?[1] - num_dim1).abs() < 1e-3,
            "irfft im VJP n={}: {} vs {}",
            n,
            dir_im.to_vec_f32()?[1],
            num_dim1
        );
        assert_eq!(dir_re.shape(), vec![m]);
    }
    Ok(())
}

#[test]
fn activation_checkpointing_remat_nested_and_higher_order() -> Result<()> {
    init_cpu();
    manual_seed(55);

    #[module]
    struct Block {
        l1: Linear,
        l2: Linear,
    }
    let b1 = Block {
        l1: Linear::new(4, 8),
        l2: Linear::new(8, 4),
    };
    let b2 = Block {
        l1: Linear::new(4, 8),
        l2: Linear::new(8, 4),
    };
    let x = Tensor::randn(&[3, 4]);

    let run_block = |b: &Block, h: Tensor| &h + b.l2.forward(&b.l1.forward(&h).gelu());

    // 1. Checkpointed gradients match uncheckpointed gradients (including nested checkpointing!)
    let (v_ref, g_ref) = value_and_grad(
        |(m1, m2, xi): (Block, Block, Tensor)| {
            let h1 = run_block(&m1, xi);
            let h2 = run_block(&m2, h1);
            h2.powf(2.0).sum()
        },
        &(b1.clone(), b2.clone(), x.clone()),
    );
    let (v_cp, g_cp) = value_and_grad(
        |(m1, m2, xi): (Block, Block, Tensor)| {
            let h1 = checkpoint(|(m, h)| run_block(&m, h), &(m1, xi));
            let h2 = remat(
                |(m, h)| {
                    let inner = checkpoint(|t: Tensor| m.l1.forward(&t).gelu(), &h);
                    &h + m.l2.forward(&inner)
                },
                &(m2, h1),
            );
            h2.powf(2.0).sum()
        },
        &(b1.clone(), b2.clone(), x.clone()),
    );
    assert!((v_ref.item()? - v_cp.item()?).abs() < 1e-5);
    assert_close(
        &g_ref.0.l1.w.to_vec_f32()?,
        &g_cp.0.l1.w.to_vec_f32()?,
        1e-5,
    );
    assert_close(
        &g_ref.1.l2.w.to_vec_f32()?,
        &g_cp.1.l2.w.to_vec_f32()?,
        1e-5,
    );
    assert_close(&g_ref.2.to_vec_f32()?, &g_cp.2.to_vec_f32()?, 1e-5);

    // 2. Verify emitted MLIR contains stablehlo.optimization_barrier (prevents XLA CSE merging!)
    let compiled = jit(|(m, xi): (Block, Tensor)| {
        grad(
            |(bm, bx): (Block, Tensor)| {
                let h = checkpoint(|(mm, xx)| run_block(&mm, xx), &(bm, bx));
                h.powf(2.0).sum()
            },
            &(m, xi),
        )
    });
    let mlir = compiled.mlir(&(b1.clone(), x.clone()))?;
    assert!(
        mlir.contains("stablehlo.optimization_barrier"),
        "expected optimization_barrier in checkpointed MLIR:\n{}",
        mlir
    );

    // 3. Higher-order derivative through checkpoint
    let s = Tensor::scalar(2.5);
    let d2 = grad(
        |t: Tensor| grad(|u: Tensor| checkpoint(|z: Tensor| &z * &z * &z, &u), &t),
        &s,
    );
    assert!((d2.item()? - 15.0).abs() < 1e-4); // d^2/dx^2 (x^3) = 6x = 15.0
    Ok(())
}

#[test]
fn custom_vjp_ste_residuals_higher_order_and_while_loop() -> Result<()> {
    init_cpu();

    // 1. Straight-through estimator (STE) for round()
    let ste_round = |x: &Tensor| custom_vjp(x, |t| (t.round(), ()), |(), g| g);
    let x = Tensor::from_f32(&[1.2, 2.7, -0.6], &[3]);
    assert_close(&ste_round(&x).to_vec_f32()?, &[1.0, 3.0, -1.0], 1e-6);
    let g_ste = grad(
        |t: Tensor| (ste_round(&t) * Tensor::from_f32(&[2.0, 3.0, 4.0], &[3])).sum(),
        &x,
    );
    assert_close(&g_ste.to_vec_f32()?, &[2.0, 3.0, 4.0], 1e-6);

    // 2. Multi-input custom VJP with saved residuals (e.g. BF16 forward, custom F32 backward) + higher-order grad
    let custom_mul = |(a, b): &(Tensor, Tensor)| {
        custom_vjp(
            &(a.clone(), b.clone()),
            |(ai, bi)| (&ai * &bi, (ai, bi)),
            |(ai, bi), g| (&g * &bi * 2.0, &g * &ai * 3.0),
        )
    };
    let a = Tensor::from_f32(&[2.0, 3.0], &[2]);
    let b = Tensor::from_f32(&[4.0, 5.0], &[2]);
    let (da, db) = grad(
        |pair: (Tensor, Tensor)| custom_mul(&pair).sum(),
        &(a.clone(), b.clone()),
    );
    assert_close(&da.to_vec_f32()?, &[8.0, 10.0], 1e-5);
    assert_close(&db.to_vec_f32()?, &[6.0, 9.0], 1e-5);

    // Second-order derivative through custom_vjp!
    let s = Tensor::scalar(3.0);
    let d2 = grad(
        |t: Tensor| {
            grad(
                |u: Tensor| custom_vjp(&u, |z| (&z * &z, z), |z, g| g * z * 5.0),
                &t,
            )
        },
        &s,
    );
    assert!((d2.item()? - 5.0).abs() < 1e-5);

    // 3. Uncheckpointed while_loop inside custom_vjp forward + backward (like Cactux spelled())
    let x_w = Tensor::scalar(2.0);
    let g_loop = grad(
        |t: Tensor| {
            custom_vjp(
                &t,
                |z| {
                    let res = while_loop(
                        (Tensor::scalar(0.0), z.clone()),
                        |(i, _)| i.lt_scalar(4.0),
                        |(i, acc)| (i + 1.0, acc + &z),
                    )
                    .1;
                    (res, z)
                },
                |_z, g| {
                    while_loop(
                        (Tensor::scalar(0.0), g.clone()),
                        |(i, _)| i.lt_scalar(4.0),
                        |(i, acc)| (i + 1.0, acc + &g),
                    )
                    .1
                },
            )
        },
        &x_w,
    );
    assert!((g_loop.item()? - 5.0).abs() < 1e-5);
    Ok(())
}

#[test]
fn compiled_cond_and_switch_with_vjp_and_vmap() -> Result<()> {
    init_cpu();

    // 1. cond forward + VJP with separate branch parameters (like MoE / layer skipping)
    let w_true = Tensor::from_f32(&[3.0, 4.0], &[2]);
    let w_false = Tensor::from_f32(&[5.0, 6.0], &[2]);
    let x = Tensor::from_f32(&[1.0, 2.0], &[2]);

    let run = jit(|(flag, xi, wt, wf): (Tensor, Tensor, Tensor, Tensor)| {
        let pred = flag.gt_scalar(0.0);
        value_and_grad(
            |(x_in, wt_in, wf_in): (Tensor, Tensor, Tensor)| {
                cond(
                    &pred,
                    &x_in,
                    |t| (&t * &wt_in).sum(),
                    |t| (&t * &wf_in * 2.0).sum(),
                )
            },
            &(xi, wt, wf),
        )
    });

    // True branch taken: out = 1*3 + 2*4 = 11, dx = [3, 4], dwt = [1, 2], dwf = [0, 0]
    let (v_t, (dx_t, dwt_t, dwf_t)) = run.call((
        Tensor::scalar(1.0),
        x.clone(),
        w_true.clone(),
        w_false.clone(),
    ))?;
    assert!((v_t.item()? - 11.0).abs() < 1e-5);
    assert_close(&dx_t.to_vec_f32()?, &[3.0, 4.0], 1e-5);
    assert_close(&dwt_t.to_vec_f32()?, &[1.0, 2.0], 1e-5);
    assert_close(&dwf_t.to_vec_f32()?, &[0.0, 0.0], 1e-6);

    // False branch taken: out = 2*(1*5 + 2*6) = 34, dx = [10, 12], dwt = [0, 0], dwf = [2, 4]
    let (v_f, (dx_f, dwt_f, dwf_f)) = run.call((
        Tensor::scalar(-1.0),
        x.clone(),
        w_true.clone(),
        w_false.clone(),
    ))?;
    assert!((v_f.item()? - 34.0).abs() < 1e-5);
    assert_close(&dx_f.to_vec_f32()?, &[10.0, 12.0], 1e-5);
    assert_close(&dwt_f.to_vec_f32()?, &[0.0, 0.0], 1e-6);
    assert_close(&dwf_f.to_vec_f32()?, &[2.0, 4.0], 1e-5);

    // Verify stablehlo.if in MLIR
    let mlir = run.mlir(&(Tensor::scalar(1.0), x.clone(), w_true, w_false))?;
    assert!(
        mlir.contains("stablehlo.if"),
        "expected stablehlo.if:\n{}",
        mlir
    );

    // 2. 3-way switch (stablehlo.case) forward + VJP
    let sw = jit(|(idx, xi): (Tensor, Tensor)| {
        value_and_grad(
            |t: Tensor| {
                let b0 = |u: Tensor| (&u * &u).sum();
                let b1 = |u: Tensor| (&u * &u * &u).sum();
                let b2 = |u: Tensor| (&u * 10.0).sum();
                switch(&idx, &t, &[&b0, &b1, &b2])
            },
            &xi,
        )
    });
    let s = Tensor::from_f32(&[2.0, 3.0], &[2]);
    let (v0, g0) = sw.call((Tensor::scalar_i64(0), s.clone()))?;
    assert!((v0.item()? - 13.0).abs() < 1e-5);
    assert_close(&g0.to_vec_f32()?, &[4.0, 6.0], 1e-5);
    let (v1, g1) = sw.call((Tensor::scalar_i64(1), s.clone()))?;
    assert!((v1.item()? - 35.0).abs() < 1e-5);
    assert_close(&g1.to_vec_f32()?, &[12.0, 27.0], 1e-5);
    let (v2, g2) = sw.call((Tensor::scalar_i64(2), s.clone()))?;
    assert!((v2.item()? - 50.0).abs() < 1e-5);
    assert_close(&g2.to_vec_f32()?, &[10.0, 10.0], 1e-5);

    // 3. vmap(cond) with per-element predicate automatically lowers to select
    let xs = Tensor::from_f32(&[-2.0, 3.0, -4.0, 5.0], &[4]);
    let vmapped = vmap(
        |elem: Tensor| cond(&elem.gt_scalar(0.0), &elem, |u| &u * 2.0, |u| -&u),
        &xs,
    );
    assert_close(&vmapped.to_vec_f32()?, &[2.0, 6.0, 4.0, 10.0], 1e-5);
    Ok(())
}

#[test]
fn forward_mode_jvp_jacfwd_and_hvp() -> Result<()> {
    init_cpu();

    // 1. jvp on nonlinear function f(x) = [x0^2 + sin(x1), x0 * exp(x1)]
    let x = Tensor::from_f32(&[2.0, 0.5], &[2]);
    let v = Tensor::from_f32(&[1.0, -3.0], &[2]);
    let f_vec = |t: Tensor| {
        let a = t.index(0);
        let b = t.index(1);
        let y0 = &a * &a + b.sin();
        let y1 = &a * b.exp();
        Tensor::stack(&[&y0, &y1], 0)
    };
    let (y, dy) = jvp(f_vec, &x, &v);
    let expected_y = [4.0 + 0.5_f32.sin(), 2.0 * 0.5_f32.exp()];
    let expected_dy = [
        2.0 * 2.0 * 1.0 + 0.5_f32.cos() * (-3.0),
        0.5_f32.exp() * 1.0 + 2.0 * 0.5_f32.exp() * (-3.0),
    ];
    assert_close(&y.to_vec_f32()?, &expected_y, 1e-5);
    assert_close(&dy.to_vec_f32()?, &expected_dy, 1e-5);

    // 2. jacfwd agrees with reverse-mode jacobian on tall function R^2 -> R^4
    let f_tall = |t: Tensor| {
        let a = t.index(0);
        let b = t.index(1);
        let y0 = &a * &b;
        let y1 = a.powf(3.0);
        let y2 = (a + &b).tanh();
        let y3 = b.exp();
        Tensor::stack(&[&y0, &y1, &y2, &y3], 0)
    };
    let jf = jacfwd(f_tall, &x);
    let jr = jacobian(f_tall, &x);
    assert_eq!(jf.shape(), vec![4, 2]);
    assert_close(&jf.to_vec_f32()?, &jr.to_vec_f32()?, 1e-4);

    // 3. hvp (forward-over-reverse) matches analytical Hessian * v on f(x) = x0^3 + 2*x0*x1^2 + x1^4
    // H = [[6*x0, 4*x1], [4*x1, 4*x0 + 12*x1^2]]
    let xh = Tensor::from_f32(&[2.0, 3.0], &[2]);
    let vh = Tensor::from_f32(&[1.0, -2.0], &[2]);
    let hv = hvp(
        |t: Tensor| {
            let a = t.index(0);
            let b = t.index(1);
            a.powf(3.0) + (&a * &b * &b) * 2.0 + b.powf(4.0)
        },
        &xh,
        &vh,
    );
    // H(2, 3) = [[12, 12], [12, 8 + 108]] = [[12, 12], [12, 116]]
    // H @ [1, -2] = [12 - 24, 12 - 232] = [-12, -220]
    assert_close(&hv.to_vec_f32()?, &[-12.0, -220.0], 1e-3);

    // 4. hvp works on a multi-leaf #[module] struct (Linear) inside jit!
    manual_seed(3);
    let lin = Linear::new(3, 2);
    let tan_lin = Linear {
        w: Tensor::ones(&[3, 2]),
        b: Tensor::ones(&[2]),
    };
    let bx = Tensor::randn(&[4, 3]);
    let bx_ref = bx.clone();
    let jit_hvp = jit(move |(m, tm): (Linear, Linear)| {
        hvp(|p: Linear| p.forward(&bx).powf(2.0).sum(), &m, &tm)
    });
    let h_lin = jit_hvp.call((lin, tan_lin.clone()))?;
    assert_eq!(h_lin.w.shape(), vec![3, 2]);
    // For L(W, b) = sum((X W + b)^2), dY = X v_W + v_b, so:
    // H_W = 2 X^T dY, H_b = 2 sum_axis(dY, 0).
    let dy_ref = bx_ref.matmul(&tan_lin.w) + &tan_lin.b;
    let exp_hw = bx_ref.transpose().matmul(&dy_ref) * 2.0;
    let exp_hb = dy_ref.sum_axis(0) * 2.0;
    assert_close(&h_lin.w.to_vec_f32()?, &exp_hw.to_vec_f32()?, 1e-4);
    assert_close(&h_lin.b.to_vec_f32()?, &exp_hb.to_vec_f32()?, 1e-4);
    Ok(())
}

#[test]
fn boolean_ops_multi_axis_indexing_and_segment_ops() -> Result<()> {
    init_cpu();

    // 1. Boolean logical ops on I1
    let a = Tensor::from_bool(&[true, true, false, false], &[4]);
    let b = Tensor::from_bool(&[true, false, true, false], &[4]);
    assert_close(
        &a.logical_and(&b).to_f32().to_vec_f32()?,
        &[1.0, 0.0, 0.0, 0.0],
        0.0,
    );
    assert_close(
        &a.logical_or(&b).to_f32().to_vec_f32()?,
        &[1.0, 1.0, 1.0, 0.0],
        0.0,
    );
    assert_close(
        &a.logical_xor(&b).to_f32().to_vec_f32()?,
        &[0.0, 1.0, 1.0, 0.0],
        0.0,
    );
    assert_close(
        &a.logical_not().to_f32().to_vec_f32()?,
        &[0.0, 0.0, 1.0, 1.0],
        0.0,
    );

    // 2. sort_axis, argsort_axis, argmax_axis, argmin_axis on 2D tensors
    let m = Tensor::from_f32(&[3.0, 1.0, 2.0, 10.0, 5.0, 20.0], &[2, 3]);
    assert_close(
        &m.sort_axis(1).to_vec_f32()?,
        &[1.0, 2.0, 3.0, 5.0, 10.0, 20.0],
        1e-6,
    );
    assert_close(
        &m.argsort_axis(1).to_f32().to_vec_f32()?,
        &[1.0, 2.0, 0.0, 1.0, 0.0, 2.0],
        0.0,
    );
    assert_close(&m.argmax_axis(1).to_f32().to_vec_f32()?, &[0.0, 2.0], 0.0);
    assert_close(&m.argmin_axis(1).to_f32().to_vec_f32()?, &[1.0, 1.0], 0.0);
    assert_close(
        &m.argmax_axis(0).to_f32().to_vec_f32()?,
        &[1.0, 1.0, 1.0],
        0.0,
    );
    assert_close(
        &m.argmin_axis(0).to_f32().to_vec_f32()?,
        &[0.0, 0.0, 0.0],
        0.0,
    );

    // 3. scatter_set forward + VJP (overwritten base elements get 0 grad)
    let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let sidx = Tensor::from_i32(&[2, 0], &[2, 1]);
    let supd = Tensor::from_f32(&[10.0, 20.0], &[2, 1]);
    let s_out = base.scatter_set(1, &sidx, &supd);
    assert_close(
        &s_out.to_vec_f32()?,
        &[1.0, 2.0, 10.0, 20.0, 5.0, 6.0],
        1e-6,
    );
    let weights = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let (dbase, dupd) = grad(
        |(b, u): (Tensor, Tensor)| (&b.scatter_set(1, &sidx, &u) * &weights).sum(),
        &(base.clone(), supd.clone()),
    );
    assert_close(&dbase.to_vec_f32()?, &[1.0, 2.0, 0.0, 0.0, 5.0, 6.0], 1e-5);
    assert_close(&dupd.to_vec_f32()?, &[3.0, 4.0], 1e-5);

    // 4. segment_sum (2D data + VJP + vmap)
    let seg_data = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]);
    let seg_ids = Tensor::from_i32(&[0, 2, 0, -1], &[4]);
    let seg_out = seg_data.segment_sum(&seg_ids, 3);
    assert_eq!(seg_out.shape(), vec![3, 2]);
    assert_close(
        &seg_out.to_vec_f32()?,
        &[6.0, 8.0, 0.0, 0.0, 3.0, 4.0],
        1e-5,
    );
    let sw = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
    let dseg = grad(
        |d: Tensor| (&d.segment_sum(&seg_ids, 3) * &sw).sum(),
        &seg_data,
    );
    assert_close(
        &dseg.to_vec_f32()?,
        &[1.0, 2.0, 5.0, 6.0, 1.0, 2.0, 0.0, 0.0],
        1e-5,
    );

    // 5. repeat_interleave
    let r_in = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_close(
        &r_in.repeat_interleave(2, 1).to_vec_f32()?,
        &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
        1e-6,
    );
    assert_close(
        &r_in.repeat_interleave(2, 0).to_vec_f32()?,
        &[1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0],
        1e-6,
    );

    // 6. cumlogsumexp forward + VJP + -inf safety
    let cl_in = Tensor::from_f32(&[0.0, 0.0, 1.0, 2.0, -1.0], &[5]);
    let cl_out = cl_in.cumlogsumexp();
    let mut running = f32::NEG_INFINITY;
    let mut expected_cl = Vec::new();
    for v in [0.0f32, 0.0, 1.0, 2.0, -1.0] {
        running = running.max(v) + (-(running - v).abs()).exp().ln_1p();
        expected_cl.push(running);
    }
    assert_close(&cl_out.to_vec_f32()?, &expected_cl, 1e-5);
    let cl_grad = grad(|t: Tensor| t.cumlogsumexp().index(-1), &cl_in);
    assert_close(&cl_grad.to_vec_f32()?, &cl_in.softmax().to_vec_f32()?, 1e-5);
    let neginf_in = Tensor::from_f32(&[f32::NEG_INFINITY, f32::NEG_INFINITY, 2.0], &[3]);
    let neginf_out = neginf_in.cumlogsumexp().to_vec_f32()?;
    assert!(neginf_out[0].is_infinite() && neginf_out[0].is_sign_negative());
    assert!(neginf_out[1].is_infinite() && neginf_out[1].is_sign_negative());
    assert!((neginf_out[2] - 2.0).abs() < 1e-5);

    // 7. searchsorted (left and right, out-of-range and duplicates)
    let sorted = Tensor::from_f32(&[1.0, 2.0, 2.0, 4.0], &[4]);
    let queries = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let left_idx = sorted.searchsorted(&queries, false);
    let right_idx = sorted.searchsorted(&queries, true);
    assert_eq!(left_idx.shape(), vec![2, 3]);
    assert_close(
        &left_idx.to_f32().to_vec_f32()?,
        &[0.0, 0.0, 1.0, 3.0, 3.0, 4.0],
        0.0,
    );
    assert_close(
        &right_idx.to_f32().to_vec_f32()?,
        &[0.0, 1.0, 3.0, 3.0, 4.0, 4.0],
        0.0,
    );

    // 8. Fixed-size unique inside jit
    let u_fn = jit(|x: Tensor| x.unique(4, -1.0));
    let u_out = u_fn.call(Tensor::from_i32(&[3, 1, 2, 1, 3], &[5]))?;
    assert_close(&u_out.to_f32().to_vec_f32()?, &[1.0, 2.0, 3.0, -1.0], 0.0);
    Ok(())
}

#[test]
fn precision_controls_einsum_in_adamw_mask_and_wsd() -> Result<()> {
    init_cpu();

    // 1. einsum_in with BF16 -> F32 and I8 -> I32 accumulation
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).to_bf16();
    let b = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2]).to_bf16();
    let c = einsum_in("ij,jk->ik", &[&a, &b], Dtype::F32);
    assert_eq!(c.dtype(), Dtype::F32);
    assert_close(&c.to_vec_f32()?, &[19.0, 22.0, 43.0, 50.0], 1e-3);
    let qa = Tensor::from_i8(&[10, 20, 30, 40], &[2, 2]);
    let qb = Tensor::from_i8(&[5, 6, 7, 8], &[2, 2]);
    let qc = Tensor::einsum_in("ij,jk->ik", &[&qa, &qb], Dtype::I32);
    assert_eq!(qc.dtype(), Dtype::I32);
    assert_close(
        &qc.to_f32().to_vec_f32()?,
        &[190.0, 220.0, 430.0, 500.0],
        0.0,
    );

    // 2. Precision::Highest emits precision = [HIGHEST, HIGHEST] on dot_general and conv (fwd + bwd)
    let f_dot = jit(|(x, w): (Tensor, Tensor)| {
        with_precision(Precision::Highest, || {
            value_and_grad(|p| x.matmul(&p).sum(), &w)
        })
    });
    let mx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let mw = Tensor::from_f32(&[0.5, -0.5, 1.0, 2.0], &[2, 2]);
    let mlir_dot = f_dot.mlir(&(mx.clone(), mw.clone()))?;
    assert!(
        mlir_dot.contains("precision = [HIGHEST, HIGHEST]"),
        "expected HIGHEST precision in dot MLIR:\n{}",
        mlir_dot
    );
    let (v_dot, g_dot) = f_dot.call((mx, mw))?;
    assert!((v_dot.item()? - 18.0).abs() < 1e-4);
    assert_close(&g_dot.to_vec_f32()?, &[4.0, 4.0, 6.0, 6.0], 1e-4);

    let f_conv = jit(|(img, k): (Tensor, Tensor)| {
        with_precision(Precision::Highest, || {
            value_and_grad(|kw| img.conv2d(&kw, [1, 1], [(0, 0), (0, 0)]).sum(), &k)
        })
    });
    let img = Tensor::ones(&[1, 3, 3, 2]);
    let k = Tensor::ones(&[2, 2, 2, 1]);
    let mlir_conv = f_conv.mlir(&(img.clone(), k.clone()))?;
    assert!(
        mlir_conv.contains("#stablehlo<precision HIGHEST>"),
        "expected HIGHEST precision_config in conv MLIR:\n{}",
        mlir_conv
    );
    let (cv, ck) = f_conv.call((img, k))?;
    assert!((cv.item()? - 32.0).abs() < 1e-4);
    assert_close(&ck.to_vec_f32()?, &[4.0; 8], 1e-4);

    // 3. AdamW per-parameter weight decay mask (no_decay_1d skips bias while decaying w)
    let mut lin = Linear {
        w: Tensor::ones(&[2, 2]),
        b: Tensor::ones(&[2]),
    };
    let mut opt = AdamW::new(&lin, 0.1).weight_decay(0.5).no_decay_1d(&lin);
    let zero_grads = lin.zeros_like();
    let step = jit(|(mut m, mut o, g): (Linear, AdamW<Linear>, Linear)| {
        o.step(&mut m, &g);
        (m, o)
    });
    (lin, opt) = step.call((lin, opt, zero_grads))?;
    let _ = opt;
    // With zero grads, w decays by lr * wd = 0.05 -> 0.95, while 1D bias b stays 1.0.
    assert_close(&lin.w.to_vec_f32()?, &[0.95; 4], 1e-5);
    assert_close(&lin.b.to_vec_f32()?, &[1.0, 1.0], 1e-5);

    // 4. optim::wsd_schedule (warmup -> stable -> linear decay)
    assert!((optim::wsd_schedule(1.0, 0, 4, 20, 4, 0.1) - 0.25).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 3, 4, 20, 4, 0.1) - 1.0).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 10, 4, 20, 4, 0.1) - 1.0).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 16, 4, 20, 4, 0.1) - 1.0).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 18, 4, 20, 4, 0.1) - 0.55).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 20, 4, 20, 4, 0.1) - 0.1).abs() < 1e-9);
    Ok(())
}

#[test]
fn dynamic_kv_cache_fixed_shape_jit_donation_and_gqa() -> Result<()> {
    init_cpu();
    manual_seed(99);
    let attn = MultiheadAttention::gqa(16, 4, 2);
    let rope = RoPE::new(4, 32);
    let x = Tensor::randn(&[1, 5, 16]);
    let full = attn.forward_with_rope(&x, &rope, 0, Some(&nn::causal_mask(5)));

    let attn_c = attn.clone();
    let rope_c = rope.clone();
    let decode_step = jit(move |(mut cache, tok, pos): (KvCache, Tensor, Tensor)| {
        let out = attn_c.forward_with_dynamic_cache(&tok, Some(&rope_c), &mut cache, &pos, None);
        (cache, out)
    });

    let mut cache = KvCache::new(1, 2, 16, 4);
    let tok0 = x.slice_axis(1, 0, 1);
    let pos0 = Tensor::scalar_i64(0);
    let mlir = decode_step.mlir(&(cache.clone(), tok0, pos0))?;
    assert!(
        mlir.contains("tf.aliasing_output = 0 : i32")
            && mlir.contains("tf.aliasing_output = 1 : i32")
            && mlir.contains("stablehlo.dynamic_update_slice"),
        "expected donated KV cache with dynamic_update_slice:\n{}",
        mlir
    );

    let mut outs = Vec::new();
    for t in 0..5 {
        let tok = x.slice_axis(1, t, t + 1);
        let out;
        (cache, out) = decode_step.call((cache, tok, Tensor::scalar_i64(t as i64)))?;
        outs.push(out);
    }
    let refs: Vec<&Tensor> = outs.iter().collect();
    let streamed = Tensor::concat(&refs, 1);
    assert_close(&streamed.to_vec_f32()?, &full.to_vec_f32()?, 1e-4);
    Ok(())
}

#[test]
fn ffi_custom_call_and_flash_attention() {
    let eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");

    // 1) Verify real XLA FFI custom kernel registration and zero-copy execution via PJRT_FFI_Extension.
    unsafe extern "C" fn scale_plus_one_f32(
        frame: *mut jacobi::XlaFfiCallFrame,
    ) -> *mut std::ffi::c_void {
        unsafe {
            let f = &mut *frame;
            if f.handle_metadata(0) {
                return std::ptr::null_mut();
            }
            if f.args.size < 1 || f.rets.size < 1 {
                return std::ptr::null_mut();
            }
            let in_buf = &*(*f.args.args as *const jacobi::XlaFfiBuffer);
            let out_buf = &*(*f.rets.rets as *const jacobi::XlaFfiBuffer);
            let n = in_buf.numel();
            let src = std::slice::from_raw_parts(in_buf.data as *const f32, n);
            let dst = std::slice::from_raw_parts_mut(out_buf.data as *mut f32, n);
            for i in 0..n {
                dst[i] = src[i] * 3.0 + 1.0;
            }
            std::ptr::null_mut()
        }
    }

    if eng.has_ffi() {
        register_ffi_handler("jacobi_test_scale_plus_one", scale_plus_one_f32)
            .expect("register_ffi_handler");

        // Forward + custom backward via ffi_call_with_vjp inside jit + value_and_grad!
        let f = jit(|x: Tensor| {
            let (loss, g) = value_and_grad(
                |v: Tensor| {
                    let y = ffi_call_with_vjp(
                        &v,
                        |a| {
                            let sh = a.shape();
                            let dt = a.dtype();
                            let out =
                                ffi_call_one("jacobi_test_scale_plus_one", &[&a], &sh, dt, "");
                            (out, ())
                        },
                        |(), cot| &cot * &Tensor::scalar(3.0),
                    );
                    y.sum()
                },
                &x,
            );
            (loss, g)
        });
        let mlir = f
            .compile_for(&Tensor::spec(&[4], Dtype::F32))
            .expect("ffi mlir");
        assert!(
            mlir.contains("call_target_name = \"jacobi_test_scale_plus_one\""),
            "MLIR:\n{mlir}"
        );
        assert!(mlir.contains("api_version = 4 : i32"), "MLIR:\n{mlir}");

        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let (loss, g) = f.call(x).expect("ffi execution");
        // sum(3*x + 1) = (4 + 7 + 10 + 13) = 34.0; grad = [3, 3, 3, 3]
        assert!((loss.item_f32().unwrap() - 34.0).abs() < 1e-4);
        assert_eq!(g.to_vec_f32().unwrap(), vec![3.0, 3.0, 3.0, 3.0]);
    }

    // 2) Verify __cudnn$fmha MLIR emission.
    let fmha_jit = jit(|(q, k, v): (Tensor, Tensor, Tensor)| {
        nn::cudnn_fmha_custom_call(&q, &k, &v, true, 0.25)
    });
    let fmha_mlir = fmha_jit
        .compile_for(&(
            Tensor::spec(&[1, 2, 4, 16], Dtype::F16),
            Tensor::spec(&[1, 2, 4, 16], Dtype::F16),
            Tensor::spec(&[1, 2, 4, 16], Dtype::F16),
        ))
        .unwrap_or_else(|e| {
            // CPU backend won't have a __cudnn$fmha kernel at compile time; verify MLIR via trace_export_mlir!
            assert!(
                e.to_string().contains("__cudnn$fmha") || e.to_string().contains("CustomCall"),
                "unexpected error: {e}"
            );
            jacobi::io::export::trace_export_mlir(
                &(),
                &(
                    Tensor::from_f32(&[0.0; 128], &[1, 2, 4, 16]).to_f16(),
                    Tensor::from_f32(&[0.0; 128], &[1, 2, 4, 16]).to_f16(),
                    Tensor::from_f32(&[0.0; 128], &[1, 2, 4, 16]).to_f16(),
                ),
                |_, (q, k, v)| nn::cudnn_fmha_custom_call(&q, &k, &v, true, 0.25),
            )
            .expect("trace_export_mlir __cudnn$fmha")
        });
    assert!(fmha_mlir.contains("__cudnn$fmha"), "{fmha_mlir}");

    // 3) Verify nn::flash_attention (causal + GQA) and nn::flash_attention_varlen numerical parity + VJP.
    manual_seed(77);
    let q = Tensor::randn(&[2, 4, 5, 8]);
    let k = Tensor::randn(&[2, 2, 5, 8]);
    let v = Tensor::randn(&[2, 2, 5, 8]);
    let k_rep = k.repeat_interleave(2, 1);
    let v_rep = v.repeat_interleave(2, 1);

    let fa = nn::flash_attention(&q, &k, &v, true, None);
    let mask = nn::causal_mask(5).reshape(&[1, 1, 5, 5]);
    let ref_sdpa = nn::scaled_dot_product_attention(&q, &k_rep, &v_rep, Some(&mask));
    let fa_v = fa.to_vec_f32().unwrap();
    let ref_v = ref_sdpa.to_vec_f32().unwrap();
    for (a, b) in fa_v.iter().zip(&ref_v) {
        assert!(
            (a - b).abs() < 1e-4,
            "flash_attention GQA mismatch: {a} vs {b}"
        );
    }

    // Variable-length attention: batch 0 has valid len 3, batch 1 has valid len 5.
    let q_lens = Tensor::from_i32(&[3, 5], &[2]);
    let kv_lens = Tensor::from_i32(&[3, 5], &[2]);
    let (vl_out, vl_grad) = eval(|| {
        let out = nn::flash_attention_varlen(&q, &k, &v, &q_lens, &kv_lens, true, None);
        let g = grad(
            |qi: Tensor| {
                nn::flash_attention_varlen(&qi, &k, &v, &q_lens, &kv_lens, true, None).sum()
            },
            &q,
        );
        (out, g)
    })
    .expect("varlen flash_attention");
    let vl_vals = vl_out.to_vec_f32().unwrap();
    // Padded query positions (pos 3 and 4 of batch 0) must be exact 0.0!
    for h in 0..4 {
        for pos in 3..5 {
            for d in 0..8 {
                let idx = (h * 5 + pos) * 8 + d;
                assert_eq!(
                    vl_vals[idx], 0.0,
                    "padded query not zero at h={h} pos={pos} d={d}"
                );
            }
        }
    }
    assert_eq!(vl_grad.shape(), q.shape());
}

#[test]
fn debugging_nans_print_and_memory_stats() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");

    // 1) debug_nans catches NaN and Inf inside jit, eval, and eager ops, and passes finite outputs.
    assert!(!debug_nans_enabled());
    let div_jit = jit(|(a, b): (Tensor, Tensor)| &a / &b);
    let ok = with_debug_nans(true, || {
        assert!(debug_nans_enabled());
        div_jit.call((
            Tensor::from_f32(&[4.0, 6.0], &[2]),
            Tensor::from_f32(&[2.0, 3.0], &[2]),
        ))
    })
    .expect("finite jit should pass");
    assert_eq!(ok.to_vec_f32().unwrap(), vec![2.0, 2.0]);
    assert!(!debug_nans_enabled());

    let nan_err = with_debug_nans(true, || {
        div_jit.call((
            Tensor::from_f32(&[0.0, 1.0], &[2]),
            Tensor::from_f32(&[0.0, 1.0], &[2]),
        ))
    })
    .expect_err("NaN must trigger debug_nans error");
    assert!(nan_err.to_string().contains("NaN"), "{nan_err}");

    let inf_err = with_debug_nans(true, || {
        eval(|| Tensor::from_f32(&[1.0], &[1]) / Tensor::from_f32(&[0.0], &[1]))
    })
    .expect_err("Inf must trigger debug_nans error");
    assert!(inf_err.to_string().contains("Inf"), "{inf_err}");

    // Eager NaN detection
    let eager_nan = with_debug_nans(true, || {
        let z = Tensor::from_f32(&[0.0], &[1]);
        (&z / &z).check()
    });
    assert!(eager_nan.is_err());

    // 2) debug_print works eagerly, inside jit, AND inside grad without breaking autodiff.
    let (res, lines) = with_debug_print_capture(|| {
        let eager_t = Tensor::from_f32(&[10.0, 20.0], &[2]);
        debug_print("eager_val", &eager_t);

        let f = jit(|x: Tensor| {
            let (loss, g) = value_and_grad(
                |v: Tensor| {
                    let mid = (&v * &v).debug_print("squared");
                    mid.sum()
                },
                &x,
            );
            debug_print("grad_val", &g);
            (loss, g)
        });
        f.call(Tensor::from_f32(&[2.0, 3.0], &[2]))
            .expect("jit with debug_print")
    });
    let (loss, g) = res;
    assert!((loss.item_f32().unwrap() - 13.0).abs() < 1e-4);
    assert_eq!(g.to_vec_f32().unwrap(), vec![4.0, 6.0]);
    assert_eq!(lines.len(), 3, "captured lines: {lines:?}");
    assert!(lines[0].contains("eager_val") && lines[0].contains("10.0"));
    assert!(lines[1].contains("squared") && lines[1].contains("4.0") && lines[1].contains("9.0"));
    assert!(lines[2].contains("grad_val") && lines[2].contains("4.0") && lines[2].contains("6.0"));

    // 3) PJRT_Device_MemoryStats returns either valid MemoryStats or a clean UNIMPLEMENTED error on CPU.
    match memory_stats() {
        Ok(st) => {
            assert_eq!(st.device_index, 0);
            assert!(st.bytes_in_use >= 0);
        }
        Err(e) => {
            let msg = e.to_string().to_lowercase();
            assert!(
                msg.contains("unimplemented")
                    || msg.contains("not implemented")
                    || msg.contains("not supported")
                    || msg.contains("allocator")
                    || msg.contains("memory"),
                "unexpected memory_stats error: {e}"
            );
        }
    }
}

#[test]
fn rich_error_traces_pinpoint_caller_location() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");

    // Eager matmul mismatch reports the exact user call site (file + line)
    let a = Tensor::zeros(&[2, 3]);
    let b = Tensor::zeros(&[4, 5]);
    let err = a.matmul(&b).check().expect_err("matmul mismatch");
    let msg = err.to_string();
    assert!(
        msg.contains("tests/framework.rs:"),
        "missing file trace: {msg}"
    );

    // Inside jit, operator + shape mismatch also preserves the exact call site
    let bad = jit(|(x, y): (Tensor, Tensor)| &x + &y);
    let jerr = bad
        .call((Tensor::zeros(&[2, 3]), Tensor::zeros(&[2, 4])))
        .expect_err("jit broadcast mismatch");
    let jmsg = jerr.to_string();
    assert!(
        jmsg.contains("tests/framework.rs:"),
        "missing jit file trace: {jmsg}"
    );

    // Reshape mismatch points directly to caller line
    let rerr = a.reshape(&[5, 5]).check().expect_err("reshape mismatch");
    assert!(rerr.to_string().contains("tests/framework.rs:"));
}

#[test]
fn lazy_eager_fusion_batches_ops_into_one_xla_call() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");
    sync();

    let a = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0], &[2, 2]);
    let b = Tensor::from_f32(&[0.5, 1.5, -1.0, 2.0], &[2, 2]);

    // A multi-op eager chain with shared intermediates flushes in ONE fused XLA call!
    let before = jacobi::lazy_flush_count();
    let h = (&a * 2.0 + &b).relu();
    let y = (&h * &a).sin().sum();
    let z = h.mean();
    assert_eq!(
        jacobi::lazy_flush_count(),
        before,
        "ops should stay lazy until materialized"
    );

    let yv = y.item_f32().expect("y item");
    assert_eq!(
        jacobi::lazy_flush_count(),
        before + 1,
        "entire eager chain should flush in exactly 1 XLA execution"
    );
    // z was realized in the same fused flush, so reading it causes ZERO extra XLA calls!
    let zv = z.item_f32().expect("z item");
    assert_eq!(jacobi::lazy_flush_count(), before + 1);

    // Verify exact math against manual values:
    // a*2+b = [2.5, -2.5, 5.0, 10.0], relu = [2.5, 0.0, 5.0, 10.0]
    let expected_z = (2.5 + 0.0 + 5.0 + 10.0) / 4.0;
    let expected_y =
        (2.5f32 * 1.0).sin() + 0.0f32.sin() + (5.0f32 * 3.0).sin() + (10.0f32 * 4.0).sin();
    assert!((zv - expected_z).abs() < 1e-5, "{zv} vs {expected_z}");
    assert!((yv - expected_y).abs() < 1e-4, "{yv} vs {expected_y}");

    // Passing a pending lazy tensor directly into jit auto-materializes cleanly.
    let pending = &a + &b;
    let f = jit(|t: Tensor| (&t * 3.0).sum());
    let out = f.call(pending).expect("jit on lazy tensor");
    let expected_jit: f32 = [1.5, -0.5, 2.0, 6.0].iter().map(|v| v * 3.0).sum();
    assert!((out.item_f32().unwrap() - expected_jit).abs() < 1e-4);
}

#[test]
fn sequential_layer_and_residual_training() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");
    manual_seed(123);

    // Build a PyTorch/Flax-style Sequential MLP with a nested residual block and activations
    let mut net = Sequential::new()
        .add(Linear::new(4, 16))
        .add_fn(|x| x.gelu())
        .add(LayerNorm::new(16))
        .add_residual(
            Sequential::new()
                .add(Linear::new(16, 16))
                .add_fn(|x| x.silu())
                .add(Linear::new(16, 16)),
        )
        .add(Linear::new(16, 2));

    assert_eq!(net.len(), 5);
    let named = jacobi::named_leaves(&net);
    assert!(named.iter().any(|(k, _)| k == "0.w"));
    assert!(named.iter().any(|(k, _)| k == "2.gain"));
    assert!(named.iter().any(|(k, _)| k == "3.0.w"));
    assert!(named.iter().any(|(k, _)| k == "4.b"));

    let x = Tensor::randn(&[16, 4]);
    let target = Tensor::randn(&[16, 2]);
    let mut opt = AdamW::new(&net, 3e-2);

    let step = jit(move |(mut m, mut o): (Sequential, AdamW<Sequential>)| {
        let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &target), &m);
        o.step(&mut m, &grads);
        (m, o, loss)
    });

    let mut first_loss = 0.0f32;
    let mut last_loss = 0.0f32;
    for i in 0..25 {
        let loss;
        (net, opt, loss) = step.call((net, opt)).expect("sequential train step");
        let l = loss.item_f32().unwrap();
        if i == 0 {
            first_loss = l;
        }
        last_loss = l;
    }
    assert!(
        last_loss < first_loss * 0.5,
        "Sequential loss did not decrease: {first_loss} -> {last_loss}"
    );

    // Verify safetensors save/load round-trip on Sequential
    let tmp = std::env::temp_dir().join(format!("jacobi_seq_{}.safetensors", std::process::id()));
    net.save(&tmp).expect("save sequential");
    let reloaded = net.zeros_like().load(&tmp).expect("load sequential");
    let _ = std::fs::remove_file(&tmp);
    let probe = Tensor::randn(&[2, 4]);
    let y1 = net.forward(&probe).to_vec_f32().unwrap();
    let y2 = reloaded.forward(&probe).to_vec_f32().unwrap();
    for (a, b) in y1.iter().zip(&y2) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn max_min_tie_gradients_vjp_and_jvp() -> Result<()> {
    init_cpu();

    // Reduce max/min split gradients equally across tied extrema (matching JAX/PyTorch)
    let x = Tensor::from_f32(&[2.0, 2.0, 1.0], &[3]);
    let g_max = grad(|t: Tensor| t.max(), &x).to_vec_f32()?;
    assert_close(&g_max, &[0.5, 0.5, 0.0], 1e-6);

    let x3 = Tensor::from_f32(&[5.0, 5.0, 5.0], &[3]);
    let g_max3 = grad(|t: Tensor| t.max(), &x3).to_vec_f32()?;
    assert_close(&g_max3, &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 1e-5);

    let xmin = Tensor::from_f32(&[1.0, 2.0, 1.0], &[3]);
    let g_min = grad(|t: Tensor| t.min(), &xmin).to_vec_f32()?;
    assert_close(&g_min, &[0.5, 0.0, 0.5], 1e-6);

    // Elementwise maximum/minimum split ties symmetrically 0.5 / 0.5
    let a = Tensor::from_f32(&[2.0, 3.0, 1.0], &[3]);
    let b = Tensor::from_f32(&[2.0, 1.0, 4.0], &[3]);
    let (da_max, db_max) = grad(
        |(u, v): (Tensor, Tensor)| u.maximum(&v).sum(),
        &(a.clone(), b.clone()),
    );
    assert_close(&da_max.to_vec_f32()?, &[0.5, 1.0, 0.0], 1e-6);
    assert_close(&db_max.to_vec_f32()?, &[0.5, 0.0, 1.0], 1e-6);

    let (da_min, db_min) = grad(
        |(u, v): (Tensor, Tensor)| u.minimum(&v).sum(),
        &(a.clone(), b.clone()),
    );
    assert_close(&da_min.to_vec_f32()?, &[0.5, 0.0, 1.0], 1e-6);
    assert_close(&db_min.to_vec_f32()?, &[0.5, 1.0, 0.0], 1e-6);

    // JVP matches the exact same tie-splitting adjoint
    let tx = Tensor::from_f32(&[1.0, 0.0, 7.0], &[3]);
    let (y_rmax, dy_rmax) = jvp(|t: Tensor| t.max(), &x, &tx);
    assert!((y_rmax.item_f32()? - 2.0).abs() < 1e-6);
    assert!((dy_rmax.item_f32()? - 0.5).abs() < 1e-6);

    let ta = Tensor::from_f32(&[4.0, 10.0, 100.0], &[3]);
    let tb = Tensor::from_f32(&[6.0, 20.0, 200.0], &[3]);
    let (_, dy_emax) = jvp(|(u, v): (Tensor, Tensor)| u.maximum(&v), &(a, b), &(ta, tb));
    assert_close(&dy_emax.to_vec_f32()?, &[5.0, 10.0, 200.0], 1e-6);
    Ok(())
}

#[test]
fn jit_cache_key_respects_precision_autocast_and_engine() -> Result<()> {
    init_cpu();
    let f = jit(|(a, b): (Tensor, Tensor)| a.matmul(&b));
    let a = Tensor::zeros(&[4, 4]);
    let b = Tensor::zeros(&[4, 4]);

    let mlir_default = f.mlir(&(a.clone(), b.clone()))?;
    assert!(
        !mlir_default.contains("HIGHEST"),
        "default precision should not emit HIGHEST: {mlir_default}"
    );

    let mlir_highest = with_precision(Precision::Highest, || f.mlir(&(a.clone(), b.clone())))?;
    assert!(
        mlir_highest.contains("HIGHEST"),
        "Precision::Highest must not reuse Default cache entry: {mlir_highest}"
    );

    let mlir_bf16 = with_autocast(Dtype::BF16, || f.mlir(&(a.clone(), b.clone())))?;
    assert!(
        mlir_bf16.contains("bf16"),
        "BF16 autocast must not reuse f32 cache entry: {mlir_bf16}"
    );

    // Switching Engine instances must compile/run on the new engine, not reuse old engine's entry.
    let e1 = jacobi::Engine::with_config(
        jacobi::EngineConfig::default()
            .backend(Backend::Cpu)
            .disk_cache(false),
    )?;
    let e2 = jacobi::Engine::with_config(
        jacobi::EngineConfig::default()
            .backend(Backend::Cpu)
            .disk_cache(false),
    )?;
    jacobi::set_engine(e1.clone());
    let x1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    jacobi::set_engine(e2.clone());
    let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let g = jit(|t: Tensor| &t * 2.0);

    let c1_before = e1.compile_count();
    let c2_before = e2.compile_count();
    let o1 = g.call(x1)?;
    assert_eq!(e1.compile_count(), c1_before + 1);
    assert_eq!(o1.engine().as_ref().map(jacobi::Engine::id), Some(e1.id()));

    let o2 = g.call(x2)?;
    assert_eq!(e2.compile_count(), c2_before + 1);
    assert_eq!(o2.engine().as_ref().map(jacobi::Engine::id), Some(e2.id()));
    assert_close(&o2.to_vec_f32()?, &[2.0, 4.0, 6.0, 8.0], 1e-6);
    Ok(())
}

#[test]
fn bounded_exec_cache_and_disk_cache_eviction() -> Result<()> {
    // 1. Bounded in-memory LRU cache evicts least-recently-used executables.
    let eng = jacobi::Engine::with_config(
        jacobi::EngineConfig::default()
            .backend(Backend::Cpu)
            .disk_cache(false)
            .max_cached_executables(3),
    )?;
    let mut mlirs = Vec::new();
    for k in 1..=5 {
        mlirs.push(format!(
            "module {{\n  func.func @main(%0: tensor<{}xf32>) -> (tensor<{}xf32>) {{\n    %1 = stablehlo.add %0, %0 : tensor<{}xf32>\n    return %1 : tensor<{}xf32>\n  }}\n}}\n",
            k, k, k, k
        ));
    }
    for m in &mlirs[..3] {
        eng.compile(m)?;
    }
    assert_eq!(eng.exec_cache_len(), 3);
    assert_eq!(eng.compile_count(), 3);

    // Touch mlirs[0] so mlirs[1] becomes the LRU entry, then insert mlirs[3].
    eng.compile(&mlirs[0])?;
    assert_eq!(eng.compile_count(), 3, "cache hit must not recompile");
    eng.compile(&mlirs[3])?;
    assert_eq!(eng.exec_cache_len(), 3, "cache must stay bounded at 3");
    assert_eq!(eng.compile_count(), 4);

    // mlirs[0] must still be cached; mlirs[1] was evicted so recompiles.
    eng.compile(&mlirs[0])?;
    assert_eq!(eng.compile_count(), 4, "MRU entry must remain cached");
    eng.compile(&mlirs[1])?;
    assert_eq!(eng.compile_count(), 5, "evicted LRU entry must recompile");
    assert_eq!(eng.exec_cache_len(), 3);

    // 2. Bounded disk cache evicts oldest .exec/.mlir pairs when exceeding cap.
    let tmp_dir =
        std::env::temp_dir().join(format!("jacobi_disk_cache_evict_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let eng_disk = jacobi::Engine::with_config(
        jacobi::EngineConfig::default()
            .backend(Backend::Cpu)
            .cache_dir(&tmp_dir)
            .disk_cache(true)
            .max_disk_cache_bytes(1),
    )?;
    for m in &mlirs[..3] {
        eng_disk.compile(m)?;
    }
    let exec_files: Vec<_> = std::fs::read_dir(&tmp_dir)?
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("exec"))
        .collect();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        exec_files.len() <= 1,
        "disk cache should evict older entries above cap, found {}",
        exec_files.len()
    );
    Ok(())
}

#[test]
fn rng_state_preserved_across_failed_execution() -> Result<()> {
    init_cpu();

    // Baseline sequence with seed 777
    manual_seed(777);
    let r0_ref = Tensor::rand(&[4]).to_vec_f32()?;
    let r1_ref = Tensor::rand(&[4]).to_vec_f32()?;

    // Seed 0 reference (to prove we did NOT accidentally reset to [0, 0])
    manual_seed(0);
    let zero_draw = Tensor::rand(&[4]).to_vec_f32()?;

    // Repeat with a failing traced/eager op in between r0 and r1
    manual_seed(777);
    let r0 = Tensor::rand(&[4]).to_vec_f32()?;
    assert_close(&r0, &r0_ref, 1e-7);

    let bad = jit(|x: Tensor| {
        let _u = Tensor::rand(&[4]);
        x.matmul(&Tensor::zeros(&[9, 9]))
    });
    assert!(bad.call(Tensor::zeros(&[2, 3])).is_err());

    let r1 = Tensor::rand(&[4]).to_vec_f32()?;
    assert_close(&r1, &r1_ref, 1e-7);
    assert_ne!(r1, zero_draw);
    Ok(())
}

#[test]
fn lazy_eager_varying_scalars_cap_rollback_rng_and_engine_switch() -> Result<()> {
    // 1. Varying Rust f64 scalars (e.g. learning rate schedule) must NOT recompile on every step
    //    and must NOT write transient micro-graphs to the on-disk cache.
    let tmp_disk = std::env::temp_dir().join(format!("jacobi_lazy_no_disk_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_disk);
    let eng1 = jacobi::Engine::with_config(
        jacobi::EngineConfig::default()
            .backend(Backend::Cpu)
            .cache_dir(&tmp_disk)
            .disk_cache(true),
    )?;
    jacobi::set_engine(eng1.clone());
    sync();

    let mut w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let g = Tensor::from_f32(&[0.5, -0.5, 1.0, 0.25], &[4]);
    let mut w_ref = [1.0f32, 2.0, 3.0, 4.0];
    let g_ref = [0.5f32, -0.5, 1.0, 0.25];
    let compiles_before = eng1.compile_count();
    for step in 1..=15 {
        let lr = 0.01 * step as f64;
        w = (&w - &g * lr).relu();
        sync();
        for i in 0..4 {
            w_ref[i] = (w_ref[i] - g_ref[i] * lr as f32).max(0.0);
        }
    }
    assert_close(&w.to_vec_f32()?, &w_ref, 1e-5);
    assert_eq!(
        eng1.compile_count() - compiles_before,
        1,
        "varying scalar schedule must compile only once, not once per step"
    );
    let disk_entries = std::fs::read_dir(&tmp_disk)
        .map(|rd| rd.count())
        .unwrap_or(0);
    let _ = std::fs::remove_dir_all(&tmp_disk);
    assert_eq!(
        disk_entries, 0,
        "lazy-eager flushes must stay ephemeral and never write to disk cache"
    );

    // 2. Exceeding the 128-node auto-flush cap in a loop that never reads intermediate values.
    sync();
    let flushes_before = jacobi::lazy_flush_count();
    let mut acc = Tensor::from_f32(&[1.0, 2.0], &[2]);
    for _ in 0..160 {
        acc = &acc + 1.0;
    }
    assert!(
        jacobi::lazy_flush_count() > flushes_before,
        "crossing 128 pending nodes must trigger an automatic flush"
    );
    assert_close(&acc.to_vec_f32()?, &[161.0, 162.0], 1e-4);

    // 3. Rollback after a failing op leaves previously queued lazy tensors completely intact.
    sync();
    let base = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2]);
    let good = &base * 3.0 + 1.0;
    let bad = base.matmul(&Tensor::zeros(&[5, 5]));
    assert!(bad.check().is_err(), "bad matmul must report an error");
    assert_close(&good.to_vec_f32()?, &[7.0, 10.0, 13.0, 16.0], 1e-5);

    // 4. Lazy eager RNG is reproducible and survives a rolled-back error cleanly.
    manual_seed(99);
    let r_a = Tensor::rand(&[4]) * 2.0;
    let r_err = r_a.matmul(&Tensor::zeros(&[7, 7]));
    assert!(r_err.check().is_err());
    let r_b = Tensor::randn(&[4]) + 1.0;
    let a_vals = r_a.to_vec_f32()?;
    let b_vals = r_b.to_vec_f32()?;

    manual_seed(99);
    let r_a_ref = (Tensor::rand(&[4]) * 2.0).to_vec_f32()?;
    let r_b_ref = (Tensor::randn(&[4]) + 1.0).to_vec_f32()?;
    assert_close(&a_vals, &r_a_ref, 1e-6);
    assert_close(&b_vals, &r_b_ref, 1e-6);

    // 5. Switching engines flushes pending lazy tensors on the previous engine cleanly.
    let eng2 = jacobi::Engine::with_config(
        jacobi::EngineConfig::default()
            .backend(Backend::Cpu)
            .disk_cache(false),
    )?;
    let p1 = Tensor::from_f32(&[10.0, 20.0], &[2]) * 2.0;
    jacobi::set_engine(eng2.clone());
    let p2 = Tensor::from_f32(&[3.0, 4.0], &[2]) + 5.0;
    assert_close(&p1.to_vec_f32()?, &[20.0, 40.0], 1e-6);
    assert_close(&p2.to_vec_f32()?, &[8.0, 9.0], 1e-6);
    assert_eq!(
        p1.engine().as_ref().map(jacobi::Engine::id),
        Some(eng1.id())
    );
    assert_eq!(
        p2.engine().as_ref().map(jacobi::Engine::id),
        Some(eng2.id())
    );
    Ok(())
}

#[test]
fn nd_take_one_hot_and_nested_for_loop_vjp() -> Result<()> {
    init_cpu();

    // 1. N-D `take` (2D [B, T] indices into [V, H] table) + VJP gradient
    let table = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2]);
    let idx_2d = Tensor::from_i32(&[0, 2, 3, 2, 1, 0], &[2, 3]);
    let gathered = table.take(&idx_2d);
    assert_eq!(gathered.shape(), vec![2, 3, 2]);
    assert_close(
        &gathered.to_vec_f32()?,
        &[1.0, 2.0, 5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 3.0, 4.0, 1.0, 2.0],
        1e-6,
    );
    let g_table = grad(|t: Tensor| t.take(&idx_2d).sum(), &table);
    assert_close(
        &g_table.to_vec_f32()?,
        &[2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
        1e-6,
    );

    // 2. N-D `one_hot` (2D [S, K] top-k indices -> [S, K, E])
    let top_idx = Tensor::from_i32(&[0, 3, 2, 1], &[2, 2]);
    let oh = top_idx.one_hot(4);
    assert_eq!(oh.shape(), vec![2, 2, 4]);
    assert_close(
        &oh.to_vec_f32()?,
        &[
            1.0, 0.0, 0.0, 0.0, // (0, 0) -> 0
            0.0, 0.0, 0.0, 1.0, // (0, 1) -> 3
            0.0, 0.0, 1.0, 0.0, // (1, 0) -> 2
            0.0, 1.0, 0.0, 0.0, // (1, 1) -> 1
        ],
        1e-6,
    );

    // 3. Nested `for_loop` inside `for_loop` inside `grad` (looped-core transformer pattern)
    let w = Tensor::from_f32(&[1.1, 0.9, 1.2, 0.8], &[2, 2]);
    let x0 = Tensor::from_f32(&[1.0, -0.5], &[2]);
    let (y, dw) = value_and_grad(
        |weights: Tensor| {
            let h = for_loop(2, x0.clone(), |_pass, st| {
                for_loop(2, st, |l, inner| {
                    let wl = weights.dynamic_slice(&l, 1).squeeze(0);
                    &inner * &wl + 0.1
                })
            });
            (&h * &h).sum()
        },
        &w,
    );
    let (y_ref, dw_ref) = value_and_grad(
        |weights: Tensor| {
            let w0 = weights.slice_axis(0, 0, 1).squeeze(0);
            let w1 = weights.slice_axis(0, 1, 2).squeeze(0);
            let mut h = x0.clone();
            for _ in 0..2 {
                h = &h * &w0 + 0.1;
                h = &h * &w1 + 0.1;
            }
            (&h * &h).sum()
        },
        &w,
    );
    assert_close(&[y.item_f32()?], &[y_ref.item_f32()?], 1e-5);
    assert_close(&dw.to_vec_f32()?, &dw_ref.to_vec_f32()?, 1e-4);
    Ok(())
}

#[test]
fn efficient_grad_and_low_rank_adamw() -> Result<()> {
    init_cpu();
    manual_seed(11);

    // 1. Exact recovery of a rank-4 matrix gradient using rank-8 efficient_grad.
    let u = randn(&[64, 4]);
    let v = randn(&[4, 96]);
    let target_g = u.matmul(&v);
    let w0 = Tensor::zeros(&[64, 96]);
    let eg = efficient_grad(|w: Tensor| (&w * &target_g).sum(), &w0, 8);
    assert!(eg.leaves[0].is_low_rank());
    assert_eq!(eg.leaves[0].left.shape(), vec![64, 8]);
    assert_eq!(eg.leaves[0].right.as_ref().unwrap().shape(), vec![8, 96]);
    assert!(eg.compression_ratio() > 4.0);
    let rec = eg.to_dense(&w0);
    let err = (&rec - &target_g).powf(2.0).sum().sqrt().item()?
        / target_g.powf(2.0).sum().sqrt().item()?;
    assert!(
        err < 1e-3,
        "low-rank recovery relative error too large: {err}"
    );

    // 2. Subspace accumulation preserves sum of two gradients in low-rank form.
    let eg2 = eg.add_in_subspace(&eg);
    let rec2 = eg2.to_dense(&w0);
    let doubled = &target_g * 2.0;
    let err2 = (&rec2 - &doubled).powf(2.0).sum().sqrt().item()?
        / doubled.powf(2.0).sum().sqrt().item()?;
    assert!(err2 < 1e-3, "subspace accumulation error too large: {err2}");

    // 3. Full jit + for_loop training with EfficientAdamW (factorized + subspace variance).
    let x = Tensor::linspace(-std::f64::consts::PI, std::f64::consts::PI, 128).reshape(&[128, 1]);
    let y = x.sin();
    let model0 = (Linear::new(1, 64), Linear::new(64, 64), Linear::new(64, 1));
    let loss_fn = |(l1, l2, l3): &(Linear, Linear, Linear)| -> Tensor {
        let h1 = l1.forward(&x).tanh();
        let h2 = l2.forward(&h1).tanh();
        let diff = l3.forward(&h2) - &y;
        (&diff * &diff).mean()
    };
    let init_loss = loss_fn(&model0).item()?;

    type ThreeLin = (Linear, Linear, Linear);
    for sub_var in [false, true] {
        let opt = if sub_var {
            EfficientAdamW::subspace_variance(&model0, 1e-2, 8).weight_decay(0.0)
        } else {
            EfficientAdamW::new(&model0, 1e-2, 8).weight_decay(0.0)
        };
        assert!(opt.compression_ratio(&model0) > 2.0);
        let train = jit(|(m, o): (ThreeLin, EfficientAdamW<ThreeLin>)| {
            for_loop(30, (m, o), |_, (mut m, mut o)| {
                let (_, g) = o.value_and_grad(|p| loss_fn(&p), &m);
                o.step(&mut m, &g);
                (m, o)
            })
        });
        let m_copy = (
            Linear {
                w: model0.0.w.clone(),
                b: model0.0.b.clone(),
            },
            Linear {
                w: model0.1.w.clone(),
                b: model0.1.b.clone(),
            },
            Linear {
                w: model0.2.w.clone(),
                b: model0.2.b.clone(),
            },
        );
        let (trained, _) = train.call((m_copy, opt))?;
        let final_loss = loss_fn(&trained).item()?;
        assert!(
            final_loss < init_loss * 0.2,
            "EfficientAdamW (sub_var={sub_var}) failed to converge: {init_loss} -> {final_loss}"
        );
    }

    // 4. Non-multiple-of-32 large GEMM parity (exercises SME2 edge tiles on Apple Silicon).
    let a = randn(&[131, 137]);
    let b = randn(&[137, 139]);
    let c = a.matmul(&b);
    assert_eq!(c.shape(), vec![131, 139]);
    let row0 = a.slice_axis(0, 0, 1).matmul(&b);
    assert_close(
        &c.slice_axis(0, 0, 1).to_vec_f32()?,
        &row0.to_vec_f32()?,
        1e-3,
    );
    Ok(())
}

#[test]
fn scientific_ops_linalg_qr_inv_det_eigh_svd_and_bar_plot() -> Result<()> {
    init_cpu();

    // 1. Axis stats, norm_axis, log2, log10, logaddexp, full_like, rand_uniform, meshgrid
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 6.0, 8.0], &[2, 3]);
    assert_close(&x.var_axis(1).to_vec_f32()?, &[2.0 / 3.0, 8.0 / 3.0], 1e-5);
    assert_close(
        &x.std_axis(1).to_vec_f32()?,
        &[(2.0f32 / 3.0).sqrt(), (8.0f32 / 3.0).sqrt()],
        1e-5,
    );
    assert_close(
        &x.norm_axis(1).to_vec_f32()?,
        &[14.0f32.sqrt(), 116.0f32.sqrt()],
        1e-5,
    );
    assert_close(
        &Tensor::from_f32(&[1.0, 2.0, 8.0], &[3])
            .log2()
            .to_vec_f32()?,
        &[0.0, 1.0, 3.0],
        1e-5,
    );
    assert_close(
        &Tensor::from_f32(&[1.0, 10.0, 1000.0], &[3])
            .log10()
            .to_vec_f32()?,
        &[0.0, 1.0, 3.0],
        1e-5,
    );
    let lae = Tensor::scalar(2.0).logaddexp(&Tensor::scalar(2.0)).item()?;
    assert!((lae - (2.0 + 2.0f32.ln())).abs() < 1e-5);
    assert_close(&x.full_like(5.0).to_vec_f32()?, &[5.0; 6], 1e-6);
    let u = Tensor::rand_uniform(&[16], -2.0, 3.0).to_vec_f32()?;
    assert!(u.iter().all(|&v| (-2.0..=3.0).contains(&v)));
    let (xx, yy) = Tensor::meshgrid(
        &Tensor::from_f32(&[0.0, 1.0, 2.0], &[3]),
        &Tensor::from_f32(&[10.0, 20.0], &[2]),
    );
    assert_eq!(xx.shape(), vec![2, 3]);
    assert_eq!(yy.shape(), vec![2, 3]);
    assert_close(&xx.to_vec_f32()?, &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0], 1e-6);
    assert_close(
        &yy.to_vec_f32()?,
        &[10.0, 10.0, 10.0, 20.0, 20.0, 20.0],
        1e-6,
    );

    // 2. dot, outer, cross, kron, trace
    let a = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]);
    let b = Tensor::from_f32(&[4.0, 5.0, 6.0], &[3]);
    assert!((a.dot(&b).item()? - 32.0).abs() < 1e-5);
    assert_close(
        &a.outer(&Tensor::from_f32(&[2.0, -1.0], &[2]))
            .to_vec_f32()?,
        &[2.0, -1.0, 4.0, -2.0, 6.0, -3.0],
        1e-5,
    );
    assert_close(&a.cross(&b).to_vec_f32()?, &[-3.0, 6.0, -3.0], 1e-5);
    let k1 = Tensor::from_f32(&[1.0, 0.0, 0.0, -1.0], &[2, 2]);
    let k2 = Tensor::from_f32(&[0.0, 1.0, 1.0, 0.0], &[2, 2]);
    let kr = k1.kron(&k2);
    assert_eq!(kr.shape(), vec![4, 4]);
    assert_close(
        &kr.to_vec_f32()?,
        &[
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0,
        ],
        1e-6,
    );
    assert!(
        (Tensor::from_f32(&[3.0, 1.0, 2.0, 5.0], &[2, 2])
            .trace()
            .item()?
            - 8.0)
            .abs()
            < 1e-5
    );

    // 3. qr, inv, det (including negative determinant & differentiability)
    let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0], &[3, 3]);
    let (q, r) = m.qr();
    assert_eq!(q.shape(), vec![3, 3]);
    assert_eq!(r.shape(), vec![3, 3]);
    assert_close(&q.matmul(&r).to_vec_f32()?, &m.to_vec_f32()?, 1e-4);
    assert_close(
        &q.transpose().matmul(&q).to_vec_f32()?,
        &Tensor::eye(3).to_vec_f32()?,
        1e-4,
    );
    let m_inv = m.inv();
    assert_close(
        &m.matmul(&m_inv).to_vec_f32()?,
        &Tensor::eye(3).to_vec_f32()?,
        1e-4,
    );
    // det([[1,2,3],[0,1,4],[5,6,0]]) = 1*(0-24) - 2*(0-20) + 3*(0-5) = -24 + 40 - 15 = 1.0
    assert!((m.det().item()? - 1.0).abs() < 1e-4);
    // Negative determinant: det([[0, 2], [3, 0]]) = -6.0
    let neg_m = Tensor::from_f32(&[0.0, 2.0, 3.0, 0.0], &[2, 2]);
    assert!((neg_m.det().item()? + 6.0).abs() < 1e-4);

    // Tall QR (4 x 2)
    let tall = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0], &[4, 2]);
    let (qt, rt) = tall.qr();
    assert_eq!(qt.shape(), vec![4, 2]);
    assert_eq!(rt.shape(), vec![2, 2]);
    assert_close(&qt.matmul(&rt).to_vec_f32()?, &tall.to_vec_f32()?, 1e-4);

    // 4. eigh (symmetric eigendecomposition via cyclic Jacobi)
    let sym = Tensor::from_f32(&[4.0, 1.0, 1.0, 1.0, 3.0, 0.5, 1.0, 0.5, 2.0], &[3, 3]);
    let (w, v) = sym.eigh();
    let recon = v.matmul(&w.diag()).matmul(&v.transpose());
    assert_close(&recon.to_vec_f32()?, &sym.to_vec_f32()?, 1e-4);
    let wv = w.to_vec_f32()?;
    assert!(wv[0] <= wv[1] && wv[1] <= wv[2]);

    // 5. svd (tall 4x2 and wide 2x4)
    let (ut, st, vtt) = tall.svd();
    assert_eq!(ut.shape(), vec![4, 2]);
    assert_eq!(st.shape(), vec![2]);
    assert_eq!(vtt.shape(), vec![2, 2]);
    assert_close(
        &ut.matmul(&st.diag()).matmul(&vtt).to_vec_f32()?,
        &tall.to_vec_f32()?,
        1e-4,
    );
    let wide = tall.transpose();
    let (uw, sw, vtw) = wide.svd();
    assert_eq!(uw.shape(), vec![2, 2]);
    assert_eq!(sw.shape(), vec![2]);
    assert_eq!(vtw.shape(), vec![2, 4]);
    assert_close(
        &uw.matmul(&sw.diag()).matmul(&vtw).to_vec_f32()?,
        &wide.to_vec_f32()?,
        1e-4,
    );

    // 6. Figure::bar SVG rendering
    let svg = jacobi::io::plot::Figure::new()
        .title("Bar test")
        .bar(
            &Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]),
            &Tensor::from_f32(&[4.0, 7.0, 2.0], &[3]),
            Some("counts"),
        )?
        .render_svg()?;
    assert!(svg.contains("<rect") && svg.contains("counts"));

    // 7. sign, trig/hyperbolic, allclose, pinv, matrix_rank, hessian, integer/bool host reads
    let sgn = Tensor::from_f32(&[-3.0, 0.0, 5.0], &[3]).sign();
    assert_close(&sgn.to_vec_f32()?, &[-1.0, 0.0, 1.0], 1e-6);
    let ang = Tensor::from_f32(&[-0.5, 0.0, 0.5], &[3]);
    assert!(ang.sin().asin().allclose(&ang, 1e-4, 1e-4)?);
    assert!(ang.cos().acos().allclose(&ang.abs(), 1e-4, 1e-4)?);
    assert!(ang.tan().atan().allclose(&ang, 1e-4, 1e-4)?);
    assert!((ang.cosh().powf(2.0) - ang.sinh().powf(2.0)).allclose(
        &Tensor::ones(&[3]),
        1e-4,
        1e-4
    )?);
    assert_eq!(tall.matrix_rank()?, 2);
    let pinv_t = tall.pinv();
    assert!(pinv_t.matmul(&tall).allclose(&Tensor::eye(2), 1e-3, 1e-3)?);
    let h = hessian(
        |v: Tensor| v.index(0).powf(2.0) * 3.0 + v.index(1).powf(2.0) * 5.0,
        &Tensor::from_f32(&[1.0, 2.0], &[2]),
    );
    assert!(h.allclose(
        &Tensor::from_f32(&[6.0, 0.0, 0.0, 10.0], &[2, 2]),
        1e-3,
        1e-3
    )?);
    let ints = Tensor::from_i32(&[-5, -1, 0, 1, 5], &[5]);
    assert_eq!(
        ints.modulo(&Tensor::from_i32(&[3, 3, 3, 3, 3], &[5]))
            .to_vec_i32()?,
        vec![1, 2, 0, 1, 2]
    );
    let b1 = Tensor::from_bool(&[true, false, true], &[3]);
    let b2 = Tensor::from_bool(&[true, true, false], &[3]);
    assert_eq!(b1.eq_tensor(&b2).to_vec_i32()?, vec![1, 0, 0]);
    assert!(Tensor::from_bool(&[true], &[]).item_bool()?);
    assert_eq!(Tensor::scalar_i32(7).item_i32()?, 7);
    assert_eq!(Tensor::scalar_i64(9).item_i64()?, 9);

    // 8. Batched 2D sample_top_k / sample_top_p
    manual_seed(42);
    let batch_logits = Tensor::randn(&[5, 10]);
    assert_eq!(sample_top_k(&batch_logits, 3, 1.0).shape(), vec![5]);
    assert_eq!(sample_top_p(&batch_logits, 0.8, 1.0).shape(), vec![5]);

    // 9. custom_vjp inside checkpointed scan inside grad (SNN surrogate-gradient BPTT)
    let xs = Tensor::ones(&[4, 2]);
    let w_snn = Tensor::from_f32(&[0.5, -0.3], &[2]);
    let g_snn = grad(
        |w: Tensor| {
            let (_last, ys) = scan(&xs, Tensor::scalar(0.0), |u, x_t| {
                let u_next = u * 0.8 + x_t.dot(&w);
                let s = custom_vjp(
                    &u_next,
                    |z| (z.ge_scalar(0.5).to_f32(), z),
                    |z, g| g / (1.0 + (&z - 0.5).abs()).powf(2.0),
                );
                (u_next, s)
            });
            ys.sum()
        },
        &w_snn,
    );
    let g_vals = g_snn.to_vec_f32()?;
    assert!(g_vals.iter().all(|v| v.is_finite() && *v > 0.0));
    Ok(())
}
