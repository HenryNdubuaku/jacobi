use crate::{approx_eq, assert_close, init_cpu};
use jacobi::prelude::*;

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
fn conv1d_conv3d_grouped_depthwise_and_batchnorm2d() -> Result<()> {
    init_cpu();
    manual_seed(123);

    let eps = 1e-3f32;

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

    let mut bn = BatchNorm2d::new(3).momentum(0.5);
    let bx = Tensor::randn(&[4, 4, 4, 3]) * 2.0 + 3.0;
    let (by, stats) = bn.forward_train(&bx);
    assert_eq!(by.shape(), vec![4, 4, 4, 3]);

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

    let logits2d = Tensor::from_f32(&[1.0, 2.0, 3.0, -1.0, 0.0, 1.0], &[2, 3]);
    let lsm = nn::log_softmax(&logits2d);
    assert_close(&lsm.exp().sum_axis(1).to_vec_f32()?, &[1.0, 1.0], 1e-5);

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

    assert_close(&dce[6..9], &[0.0, 0.0, 0.0], 1e-6);
    Ok(())
}

#[test]
fn schedules_ema_rmsprop_and_muon() -> Result<()> {
    init_cpu();
    manual_seed(7);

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

    let mut w = Tensor::from_f32(&[0.0, 0.0], &[2]);
    let mut ema = Ema::new(&w, 0.9);
    w = Tensor::from_f32(&[10.0, 20.0], &[2]);
    ema.step(&w);
    assert_close(&ema.params().to_vec_f32()?, &[1.0, 2.0], 1e-5);
    ema.copy_to(&mut w);
    assert_close(&w.to_vec_f32()?, &[1.0, 2.0], 1e-5);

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

    let bern = bernoulli(0.3, &[4000]);
    let bvals = bern.to_vec_f32()?;
    assert!(bvals.iter().all(|&v| v == 0.0 || v == 1.0));
    let mean = bern.mean().item()?;
    assert!((mean - 0.3).abs() < 0.04, "bernoulli mean {}", mean);

    let tn = truncated_normal(&[2000], -1.5, 1.5);
    let tvals = tn.to_vec_f32()?;
    assert!(
        tvals
            .iter()
            .all(|&v| v.is_finite() && (-1.5..=1.5).contains(&v))
    );
    assert!(tn.mean().item()?.abs() < 0.1);
    assert!(tn.std().item()? > 0.5);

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
fn rope_groupnorm_gqa_kvcache_and_dataloader() -> Result<()> {
    init_cpu();
    manual_seed(42);

    let gn = GroupNorm::new(2, 6);
    let gx = Tensor::randn(&[2, 4, 4, 6]) * 3.0 + 5.0;
    let gy = gn.forward(&gx);
    assert_eq!(gy.shape(), vec![2, 4, 4, 6]);

    let grouped = gy.reshape(&[2, 16, 2, 3]);
    let gmean = grouped.mean_axes(&[1, 3]).to_vec_f32()?;
    let gvar = (&grouped * &grouped).mean_axes(&[1, 3]).to_vec_f32()?;
    assert!(gmean.iter().all(|v| v.abs() < 1e-4));
    assert!(gvar.iter().all(|v| (v - 1.0).abs() < 1e-3));

    let rope = RoPE::new(8, 16);
    let q = Tensor::randn(&[2, 4, 6, 8]);
    let q_rot = rope.apply(&q, 0);
    assert_eq!(q_rot.shape(), vec![2, 4, 6, 8]);

    let norm_before = (&q * &q).sum_axis(3).to_vec_f32()?;
    let norm_after = (&q_rot * &q_rot).sum_axis(3).to_vec_f32()?;
    assert_close(&norm_before, &norm_after, 1e-4);

    let q_tail = rope.apply(&q.slice_axis(2, 3, 6), 3);
    assert_close(
        &q_rot.slice_axis(2, 3, 6).to_vec_f32()?,
        &q_tail.to_vec_f32()?,
        1e-5,
    );

    let mha = MultiheadAttention::gqa(16, 4, 2);
    let mha_rope = RoPE::new(4, 16);
    let seq = Tensor::randn(&[2, 5, 16]);
    let causal = nn::causal_mask(5);
    let full_out = mha.forward_with_rope(&seq, &mha_rope, 0, Some(&causal));
    assert_eq!(full_out.shape(), vec![2, 5, 16]);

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
fn transposed_convs_and_extra_pooling() -> Result<()> {
    init_cpu();
    manual_seed(77);
    let eps = 1e-3f32;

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
    assert!((adap3.to_vec_f32()?[0] - 4.0).abs() < 1e-5);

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

        assert!((loss.item_f32().unwrap() - 34.0).abs() < 1e-4);
        assert_eq!(g.to_vec_f32().unwrap(), vec![3.0, 3.0, 3.0, 3.0]);
    }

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
fn sequential_layer_and_residual_training() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");
    manual_seed(123);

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
fn scatter_rows_masked_attention_optim_and_grown_io() -> Result<()> {
    init_cpu();
    manual_seed(314);

    let base = Tensor::zeros(&[4, 3]);
    let idx = Tensor::from_i32(&[1, 4, 1, -1, 3], &[5]);
    let upd = Tensor::from_f32(
        &[
            1.0, 2.0, 3.0, 99.0, 99.0, 99.0, 4.0, 5.0, 6.0, 88.0, 88.0, 88.0, 7.0, 8.0, 9.0,
        ],
        &[5, 3],
    );
    let out = base.scatter_add_rows(&idx, &upd);
    assert_close(
        &out.to_vec_f32()?,
        &[0.0, 0.0, 0.0, 5.0, 7.0, 9.0, 0.0, 0.0, 0.0, 7.0, 8.0, 9.0],
        1e-5,
    );
    let (db, du) = grad(
        |(b, u): (Tensor, Tensor)| b.scatter_add_rows(&idx, &u).sum(),
        &(base, upd),
    );
    assert_close(&db.to_vec_f32()?, &[1.0; 12], 1e-5);
    assert_close(
        &du.to_vec_f32()?,
        &[
            1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0,
        ],
        1e-5,
    );

    let q = Tensor::randn(&[2, 4, 6, 8]);
    let k = Tensor::randn(&[2, 2, 6, 8]);
    let v = Tensor::randn(&[2, 2, 6, 12]);
    let mask = Tensor::ones(&[2, 1, 6, 6]).gt_scalar(0.0);
    let lens = Tensor::from_i32(&[4, 6], &[2]);
    let attn = nn::flash_attention_masked(&q, &k, &v, Some(&mask), Some(&lens), Some(&lens), None);
    assert_eq!(attn.shape(), vec![2, 4, 6, 12]);
    let tail = attn.index(0).slice_axis(1, 4, 6).to_vec_f32()?;
    assert!(tail.iter().all(|&x| x.abs() < 1e-6));

    let lin = Linear::new(4, 3);
    let opt = AdamW::new(&lin, 0.01).betas(0.9, 0.95).weight_decay(0.1);
    let step_fn = jit(
        |(mut m, mut o, x, lr): (Linear, AdamW<Linear>, Tensor, Tensor)| {
            let (loss, mut g) =
                value_and_grad(|mod_: Linear| mod_.forward(&x).powf(2.0).mean(), &m);
            let gnorm = optim::clip_grad_norm_with_norm(&mut g, 1.0);
            o.set_lr_tensor(lr);
            o.step(&mut m, &g);
            (m, o, loss, gnorm)
        },
    );
    let x = Tensor::randn(&[8, 4]);
    let lr0 = optim::wsd_cosine_schedule(1e-2, 5, 10, 100, 20, 5e-4);
    assert!((lr0 - 5e-3).abs() < 1e-9);
    let lr_mid = optim::wsd_cosine_schedule(1e-2, 50, 10, 100, 20, 5e-4);
    assert!((lr_mid - 1e-2).abs() < 1e-9);
    let lr_end = optim::wsd_cosine_schedule(1e-2, 100, 10, 100, 20, 5e-4);
    assert!((lr_end - 5e-4).abs() < 1e-9);
    let (_lin2, _opt2, l1, gn) = step_fn.call((lin, opt, x, Tensor::scalar(lr0)))?;
    assert!(l1.item()?.is_finite() && gn.item()?.is_finite() && gn.item()? >= 0.0);

    let small = Linear::new(4, 3);
    let big = Linear::new(6, 5);
    let tmp = std::env::temp_dir().join(format!("jacobi_grown_{}.safetensors", std::process::id()));
    jacobi::io::safetensors::save_atomic(&small, &tmp)?;
    let loaded_map = jacobi::io::safetensors::load_map(&tmp)?;
    let grown = jacobi::io::safetensors::load_from_map_grown(&big, &loaded_map)?;
    assert_eq!(grown.w.shape(), vec![6, 5]);
    assert_close(
        &grown
            .w
            .slice_axis(0, 0, 4)
            .slice_axis(1, 0, 3)
            .to_vec_f32()?,
        &small.w.to_vec_f32()?,
        1e-6,
    );
    let _ = std::fs::remove_file(&tmp);
    Ok(())
}

#[test]
fn multihead_attention_forward_documents_matches_masked_forward() -> Result<()> {
    init_cpu();
    manual_seed(21);
    let (b, t, e) = (2, 8, 16);
    let mha = MultiheadAttention::gqa(e, 4, 2);
    let x = Tensor::randn(&[b, t, e]);
    // The additive mask of what documents allow: keys of the same document, at or before the
    // query unless both are in the document's prefix.
    let dense_mask = |docs: &[(usize, usize, usize)]| {
        let (mut doc, mut pre) = (vec![usize::MAX; b * t], vec![false; b * t]);
        for (i, &(start, p, len)) in docs.iter().enumerate() {
            for j in 0..len {
                doc[start + j] = i;
                pre[start + j] = j < p;
            }
        }
        let mut mask = vec![-1e9f32; b * t * t];
        for r in 0..b {
            for qi in 0..t {
                for ki in 0..t {
                    let (q, k) = (r * t + qi, r * t + ki);
                    if doc[q] == doc[k] && (ki <= qi || (pre[q] && pre[k])) {
                        mask[q * t + ki] = 0.0;
                    }
                }
            }
        }
        Tensor::from_f32(&mask, &[b, 1, t, t])
    };
    let sq = |o: Tensor| (&o * &o).sum();

    // Several documents per row (a prefix-LM, a causal and a bidirectional one), no RoPE.
    let docs = [(0, 2, 3), (3, 0, 5), (8, 8, 8)];
    let layout = nn::Documents::new(b, t, &docs, 4);
    let mask = dense_mask(&docs);
    let packed = sq(mha.forward_documents(&x, None, &layout));
    let plain = sq(mha.forward(&x, Some(&mask)));
    assert_close(&packed.to_vec_f32()?, &plain.to_vec_f32()?, 1e-4);
    let gp = grad(|x: Tensor| sq(mha.forward_documents(&x, None, &layout)), &x);
    let gm = grad(|x: Tensor| sq(mha.forward(&x, Some(&mask))), &x);
    assert_close(&gp.to_vec_f32()?, &gm.to_vec_f32()?, 1e-4);

    // One document per row, from the row's start, with RoPE at in-document positions.
    let docs = [(0, 3, 8), (8, 0, 8)];
    let layout = nn::Documents::new(b, t, &docs, 2);
    let mask = dense_mask(&docs);
    let rope = RoPE::new(4, 16);
    let packed = mha.forward_documents(&x, Some(&rope), &layout);
    let plain = mha.forward_with_rope(&x, &rope, 0, Some(&mask));
    assert_close(&packed.to_vec_f32()?, &plain.to_vec_f32()?, 1e-4);

    // Deterministic mode takes the masked path, with the same values.
    set_deterministic(true);
    let det = mha.forward_documents(&x, Some(&rope), &layout);
    set_deterministic(false);
    assert_close(&det.to_vec_f32()?, &packed.to_vec_f32()?, 1e-5);
    Ok(())
}
