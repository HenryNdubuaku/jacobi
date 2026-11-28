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
    let fp = x.conv2d(&Tensor::from_f32(&k_plus, &[2, 3, 2, 3]), [1, 2], [(1, 0), (1, 1)]).sum().item()?;
    let fm = x.conv2d(&Tensor::from_f32(&k_minus, &[2, 3, 2, 3]), [1, 2], [(1, 0), (1, 1)]).sum().item()?;
    approx_eq(dk.to_vec_f32()?[0], (fp - fm) / (2.0 * eps), 1e-2);

    // PyTorch-order Conv2d(in_ch, out_ch, kernel_size).stride(2)
    let conv = Conv2d::new(2, 4, 3).stride(2);
    let conv_out = conv.forward(&x);
    assert_eq!(conv_out.shape(), vec![2, 3, 3, 4]);

    let img = Tensor::from_f32(
        &[1.0, 3.0, 2.0, 4.0, 5.0, 6.0, 8.0, 7.0, 9.0, 1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[1, 4, 4, 1],
    );
    let mp = img.max_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]);
    assert_eq!(mp.to_vec_f32()?, vec![6.0, 8.0, 9.0, 6.0]);
    let dmp = grad(|im| im.max_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]).sum(), &img);
    approx_eq(dmp.sum().item()?, 4.0, 1e-5);

    let ap = img.avg_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]);
    approx_eq(ap.to_vec_f32()?[0], (1.0 + 3.0 + 5.0 + 6.0) / 4.0, 1e-5);
    let dap = grad(|im| im.avg_pool2d([2, 2], [2, 2], [(0, 0), (0, 0)]).sum(), &img);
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
    assert!(d_out.to_vec_f32()?.iter().all(|&v| v == 0.0 || (v - 2.0).abs() < 1e-5));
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
    assert_eq!(model.num_params(), 2 * 16 + 16 + 16 + 16 + 16 * 1 + 1);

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
    assert!(after < before * 0.2, "XOR loss should drop sharply: {} -> {}", before, after);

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
            self.l2.forward(&self.ln.forward(&self.l1.forward(x)).relu())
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
    assert!(fp8_mlir.contains("f8E4M3FN"), "expected f8E4M3FN dot_general in MLIR");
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
    assert!(fp4_mlir.contains("f4E2M1FN"), "expected f4E2M1FN dot_general in MLIR");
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
