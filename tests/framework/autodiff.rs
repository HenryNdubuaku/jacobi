use crate::{approx_eq, assert_close, init_cpu};
use jacobi::prelude::*;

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

    let x = Tensor::scalar(3.0);
    let dg = grad(|t| &t * &t.detach() + &t * 2.0, &x);
    approx_eq(dg.item()?, 5.0, 1e-5);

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
fn blelloch_cumsum_einsum_and_nd_gather_scatter_vjp() -> Result<()> {
    init_cpu();
    manual_seed(77);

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

    let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let x = Tensor::from_f32(&[0.5, -1.0, 2.0, 3.0, 1.5], &[5]);
    let dx = grad(|t| (&t.cumsum() * &w).sum(), &x);
    assert_close(&dx.to_vec_f32()?, &[15.0, 14.0, 12.0, 9.0, 5.0], 1e-5);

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

    let dsrc = grad(|t| t.gather(2, &idx).sum(), &src);
    assert_close(
        &dsrc.to_vec_f32()?,
        &[1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        1e-5,
    );

    let d2src = grad(|t| (&t * &t).gather(2, &idx).sum(), &src);
    let d2_ref: Vec<f32> = src
        .to_vec_f32()?
        .iter()
        .zip(dsrc.to_vec_f32()?)
        .map(|(&s, m)| 2.0 * s * m)
        .collect();
    assert_close(&d2src.to_vec_f32()?, &d2_ref, 1e-4);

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

    let s = Tensor::scalar(2.5);
    let d2 = grad(
        |t: Tensor| grad(|u: Tensor| checkpoint(|z: Tensor| &z * &z * &z, &u), &t),
        &s,
    );
    assert!((d2.item()? - 15.0).abs() < 1e-4);
    Ok(())
}

#[test]
fn custom_vjp_ste_residuals_higher_order_and_while_loop() -> Result<()> {
    init_cpu();

    let ste_round = |x: &Tensor| custom_vjp(x, |t| (t.round(), ()), |(), g| g);
    let x = Tensor::from_f32(&[1.2, 2.7, -0.6], &[3]);
    assert_close(&ste_round(&x).to_vec_f32()?, &[1.0, 3.0, -1.0], 1e-6);
    let g_ste = grad(
        |t: Tensor| (ste_round(&t) * Tensor::from_f32(&[2.0, 3.0, 4.0], &[3])).sum(),
        &x,
    );
    assert_close(&g_ste.to_vec_f32()?, &[2.0, 3.0, 4.0], 1e-6);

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

    let mlir = run.mlir(&(Tensor::scalar(1.0), x.clone(), w_true, w_false))?;
    assert!(
        mlir.contains("stablehlo.if"),
        "expected stablehlo.if:\n{}",
        mlir
    );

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

    assert_close(&hv.to_vec_f32()?, &[-12.0, -220.0], 1e-3);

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

    let dy_ref = bx_ref.matmul(&tan_lin.w) + &tan_lin.b;
    let exp_hw = bx_ref.transpose().matmul(&dy_ref) * 2.0;
    let exp_hb = dy_ref.sum_axis(0) * 2.0;
    assert_close(&h_lin.w.to_vec_f32()?, &exp_hw.to_vec_f32()?, 1e-4);
    assert_close(&h_lin.b.to_vec_f32()?, &exp_hb.to_vec_f32()?, 1e-4);
    Ok(())
}

#[test]
fn max_min_tie_gradients_vjp_and_jvp() -> Result<()> {
    init_cpu();

    let x = Tensor::from_f32(&[2.0, 2.0, 1.0], &[3]);
    let g_max = grad(|t: Tensor| t.max(), &x).to_vec_f32()?;
    assert_close(&g_max, &[0.5, 0.5, 0.0], 1e-6);

    let x3 = Tensor::from_f32(&[5.0, 5.0, 5.0], &[3]);
    let g_max3 = grad(|t: Tensor| t.max(), &x3).to_vec_f32()?;
    assert_close(&g_max3, &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], 1e-5);

    let xmin = Tensor::from_f32(&[1.0, 2.0, 1.0], &[3]);
    let g_min = grad(|t: Tensor| t.min(), &xmin).to_vec_f32()?;
    assert_close(&g_min, &[0.5, 0.0, 0.5], 1e-6);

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
fn nd_take_one_hot_and_nested_for_loop_vjp() -> Result<()> {
    init_cpu();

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

    let top_idx = Tensor::from_i32(&[0, 3, 2, 1], &[2, 2]);
    let oh = top_idx.one_hot(4);
    assert_eq!(oh.shape(), vec![2, 2, 4]);
    assert_close(
        &oh.to_vec_f32()?,
        &[
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
        ],
        1e-6,
    );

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

    let eg2 = eg.add_in_subspace(&eg);
    let rec2 = eg2.to_dense(&w0);
    let doubled = &target_g * 2.0;
    let err2 = (&rec2 - &doubled).powf(2.0).sum().sqrt().item()?
        / doubled.powf(2.0).sum().sqrt().item()?;
    assert!(err2 < 1e-3, "subspace accumulation error too large: {err2}");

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
fn cond_custom_vjp_remat_inside_checkpointed_for_loop() -> Result<()> {
    init_cpu();
    manual_seed(2026);

    let x0 = Tensor::randn(&[2, 4]);
    let w = Tensor::randn(&[6, 4, 4]) * 0.2;
    let ranks = Tensor::from_i32(&[0, 3, 1, 4, 2, 5], &[6]);
    let active = Tensor::scalar_i32(4);

    let run_loop = jit(|(xi, wi, act): (Tensor, Tensor, Tensor)| {
        value_and_grad(
            |(x, p): (Tensor, Tensor)| {
                let y = for_loop(6, x, |i, state| {
                    let r = ranks.dynamic_slice(&i, 1).squeeze(0);
                    let w_i = p.dynamic_slice(&i, 1).squeeze(0);
                    let active_flag = r.lt(&act);
                    cond(
                        &active_flag,
                        &state,
                        |s| {
                            remat(
                                |st| {
                                    let proj = custom_vjp(
                                        &(st, w_i.clone()),
                                        |(a, b)| {
                                            let out = a.matmul(&b);
                                            (out, (a, b))
                                        },
                                        |(a, b), dout| {
                                            (
                                                dout.matmul(&b.transpose()),
                                                a.transpose().matmul(&dout),
                                            )
                                        },
                                    );
                                    &state + &proj.tanh() * 0.5
                                },
                                &s,
                            )
                        },
                        |s| s,
                    )
                });
                (&y * &y).mean()
            },
            &(xi, wi),
        )
    });

    let run_unrolled = jit(|(xi, wi): (Tensor, Tensor)| {
        value_and_grad(
            |(x, p): (Tensor, Tensor)| {
                let rank_vals = [0i32, 3, 1, 4, 2, 5];
                let mut state = x;
                for (idx, &rv) in rank_vals.iter().enumerate() {
                    if rv < 4 {
                        let w_i = p.index(idx as isize);
                        state = &state + &state.matmul(&w_i).tanh() * 0.5;
                    }
                }
                (&state * &state).mean()
            },
            &(xi, wi),
        )
    });

    let (l_loop, (dx_loop, dw_loop)) = run_loop.call((x0.clone(), w.clone(), active))?;
    let (l_ref, (dx_ref, dw_ref)) = run_unrolled.call((x0, w))?;
    assert!((l_loop.item()? - l_ref.item()?).abs() < 1e-5);
    assert_close(&dx_loop.to_vec_f32()?, &dx_ref.to_vec_f32()?, 1e-4);
    assert_close(&dw_loop.to_vec_f32()?, &dw_ref.to_vec_f32()?, 1e-4);
    Ok(())
}

#[test]
fn take_axis_and_map_chunks_grad() -> Result<()> {
    init_cpu();
    manual_seed(77);

    let x = Tensor::randn(&[2, 3, 4]);
    let idx = Tensor::from_i32(&[2, 0, 2], &[3]);
    let weights = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3, 1]);
    let g = grad(
        |t: Tensor| {
            let gathered = t.take_axis(&idx, 1);
            (&gathered * &weights).sum()
        },
        &x,
    );
    assert_eq!(g.shape(), vec![2, 3, 4]);
    let expected_row = [2.0f32, 0.0, 4.0];
    let gv = g.to_vec_f32()?;
    for b in 0..2 {
        for r in 0..3 {
            for c in 0..4 {
                approx_eq(gv[(b * 3 + r) * 4 + c], expected_row[r], 1e-5);
            }
        }
    }

    for (n, chunk_size) in [(8usize, 2usize), (7usize, 3usize), (4usize, 8usize)] {
        let a = Tensor::randn(&[n, 5]);
        let b = Tensor::randn(&[n, 5]);
        let w = Tensor::randn(&[5, 4]) * 0.3;

        let step_ref = jit(|(xa, xb, pw): (Tensor, Tensor, Tensor)| {
            value_and_grad(
                |(ia, ib, w_in): (Tensor, Tensor, Tensor)| {
                    let h = (&ia + &ib).matmul(&w_in).tanh();
                    (&h * &h).sum()
                },
                &(xa, xb, pw),
            )
        });
        let step_chunked = jit(move |(xa, xb, pw): (Tensor, Tensor, Tensor)| {
            value_and_grad(
                |(ia, ib, w_in): (Tensor, Tensor, Tensor)| {
                    let (h1, h2) = map_chunks(chunk_size, &(ia, ib), |(ca, cb)| {
                        let h = (&ca + &cb).matmul(&w_in).tanh();
                        (h.clone(), &h * 0.5)
                    });
                    (&h1 * &h1 + &h2 * 0.0).sum()
                },
                &(xa, xb, pw),
            )
        });

        let (l_ref, (ga_ref, gb_ref, gw_ref)) = step_ref.call((a.clone(), b.clone(), w.clone()))?;
        let (l_chk, (ga_chk, gb_chk, gw_chk)) = step_chunked.call((a, b, w))?;
        approx_eq(l_chk.item()?, l_ref.item()?, 1e-4);
        assert_close(&ga_chk.to_vec_f32()?, &ga_ref.to_vec_f32()?, 1e-4);
        assert_close(&gb_chk.to_vec_f32()?, &gb_ref.to_vec_f32()?, 1e-4);
        assert_close(&gw_chk.to_vec_f32()?, &gw_ref.to_vec_f32()?, 1e-4);
    }
    Ok(())
}
