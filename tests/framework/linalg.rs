use crate::{assert_close, init_cpu};
use jacobi::prelude::*;

#[test]
fn implicit_pytorch_rng_across_eager_jit_loops_and_vmap() -> Result<()> {
    init_cpu();

    manual_seed(42);
    let a1 = Tensor::rand(&[8]).to_vec_f32()?;
    let b1 = Tensor::randn(&[8]).to_vec_f32()?;
    manual_seed(42);
    let a2 = Tensor::rand(&[8]).to_vec_f32()?;
    let b2 = Tensor::randn(&[8]).to_vec_f32()?;
    assert_eq!(a1, a2);
    assert_eq!(b1, b2);
    assert!(a1.iter().all(|&x| (0.0..1.0).contains(&x)));

    let draw = jit(|(): ()| Tensor::rand(&[6]));
    manual_seed(123);
    let j1 = draw.call(())?.to_vec_f32()?;
    let j2 = draw.call(())?.to_vec_f32()?;
    assert_ne!(j1, j2);
    manual_seed(123);
    assert_eq!(draw.call(())?.to_vec_f32()?, j1);
    assert_eq!(draw.call(())?.to_vec_f32()?, j2);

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

    let batch = Tensor::zeros(&[3, 4]);
    let vdraws = eval(|| vmap(|row| row + Tensor::rand(&[4]), &batch))?.to_vec_f32()?;
    assert_ne!(&vdraws[0..4], &vdraws[4..8]);
    assert_ne!(&vdraws[4..8], &vdraws[8..12]);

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

    let specs = eval_shape(&x, |inp| {
        let h = net.fc1.forward(&inp).gelu();
        (net.fc2.forward(&h), h)
    })?;
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].shape, vec![5, 3]);
    assert_eq!(specs[0].dtype, Dtype::F32);
    assert_eq!(specs[1].shape, vec![5, 8]);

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

    assert_close(&x.gelu_exact().to_vec_f32()?, &x.gelu().to_vec_f32()?, 1e-3);

    let small = Tensor::from_f32(&[-0.5, 1e-6, 0.5], &[3]);
    let em1 = small.expm1().to_vec_f32()?;
    assert!((em1[1] - 1e-6).abs() < 1e-11);
    let dem1 = grad(|t: Tensor| t.expm1().sum(), &small).to_vec_f32()?;
    assert_close(&dem1, &[(-0.5_f32).exp(), 1.0, (0.5_f32).exp()], 1e-5);

    let l1p = small.log1p().to_vec_f32()?;
    assert!((l1p[1] - 1e-6).abs() < 1e-11);
    let dl1p = grad(|t: Tensor| t.log1p().sum(), &small).to_vec_f32()?;
    assert_close(&dl1p, &[2.0, 1.0, 1.0 / 1.5], 1e-5);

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

    let (v0, i0) = x2.top_k_axis(1, 0);
    assert_eq!(v0.shape(), vec![1, 4]);
    assert_close(&v0.to_vec_f32()?, &[8.0, 5.0, 9.0, 6.0], 1e-6);
    assert_eq!(i0.to_vec_f32()?, vec![1.0, 1.0, 1.0, 1.0]);

    let (vv, vi) = vmap(|row: Tensor| row.top_k(2), &x2);
    assert_close(&vv.to_vec_f32()?, &[4.0, 3.0, 9.0, 8.0], 1e-6);
    assert_eq!(vi.to_vec_f32()?, vec![1.0, 3.0, 2.0, 0.0]);
    Ok(())
}

#[test]
fn linalg_cholesky_triangular_solve_solve_and_fft() -> Result<()> {
    init_cpu();
    let eps = 1e-3f32;

    let a = Tensor::from_f32(&[4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0], &[3, 3]);
    let l = a.cholesky();
    let recon = l.matmul(&l.transpose());
    assert_close(&recon.to_vec_f32()?, &a.to_vec_f32()?, 1e-5);

    assert_close(&l.triu(1).to_vec_f32()?, &[0.0; 9], 1e-6);

    let w_chol = Tensor::from_f32(&[1.0, 0.0, 0.0, 2.0, 3.0, 0.0, -1.0, 0.5, 4.0], &[3, 3]);
    let da = grad(|m: Tensor| (m.cholesky() * &w_chol).sum(), &a).to_vec_f32()?;
    let a_vals = a.to_vec_f32()?;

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

    let expected_db = a_gen.transpose().solve(&Tensor::ones(&[3]));
    assert_close(&db_gen.to_vec_f32()?, &expected_db.to_vec_f32()?, 1e-4);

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
fn rng_state_preserved_across_failed_execution() -> Result<()> {
    init_cpu();

    manual_seed(777);
    let r0_ref = Tensor::rand(&[4]).to_vec_f32()?;
    let r1_ref = Tensor::rand(&[4]).to_vec_f32()?;

    manual_seed(0);
    let zero_draw = Tensor::rand(&[4]).to_vec_f32()?;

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
fn scientific_ops_linalg_qr_inv_det_eigh_svd_and_bar_plot() -> Result<()> {
    init_cpu();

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

    assert!((m.det().item()? - 1.0).abs() < 1e-4);

    let neg_m = Tensor::from_f32(&[0.0, 2.0, 3.0, 0.0], &[2, 2]);
    assert!((neg_m.det().item()? + 6.0).abs() < 1e-4);

    let tall = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0], &[4, 2]);
    let (qt, rt) = tall.qr();
    assert_eq!(qt.shape(), vec![4, 2]);
    assert_eq!(rt.shape(), vec![2, 2]);
    assert_close(&qt.matmul(&rt).to_vec_f32()?, &tall.to_vec_f32()?, 1e-4);

    let sym = Tensor::from_f32(&[4.0, 1.0, 1.0, 1.0, 3.0, 0.5, 1.0, 0.5, 2.0], &[3, 3]);
    let (w, v) = sym.eigh();
    let recon = v.matmul(&w.diag()).matmul(&v.transpose());
    assert_close(&recon.to_vec_f32()?, &sym.to_vec_f32()?, 1e-4);
    let wv = w.to_vec_f32()?;
    assert!(wv[0] <= wv[1] && wv[1] <= wv[2]);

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

    let svg = jacobi::io::plot::Figure::new()
        .title("Bar test")
        .bar(
            &Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]),
            &Tensor::from_f32(&[4.0, 7.0, 2.0], &[3]),
            Some("counts"),
        )?
        .render_svg()?;
    assert!(svg.contains("<rect") && svg.contains("counts"));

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

    manual_seed(42);
    let batch_logits = Tensor::randn(&[5, 10]);
    assert_eq!(sample_top_k(&batch_logits, 3, 1.0).shape(), vec![5]);
    assert_eq!(sample_top_p(&batch_logits, 0.8, 1.0).shape(), vec![5]);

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
