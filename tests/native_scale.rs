use jacobi::prelude::*;

fn cpu_engine() -> jacobi::Engine {
    jacobi::use_backend(Backend::Cpu).expect("cpu backend")
}

#[test]
fn test_moe_swiglu_dispatch_matches_dense_forward_and_grad() {
    let _eng = cpu_engine();
    manual_seed(42);

    let s_tok = 32;
    let h = 16;
    let inter = 24;
    let n_experts = 8;
    let k = 2;

    let x = randn(&[s_tok, h]) * 0.25;
    let router_w = randn(&[h, n_experts]) * 0.25;
    let w_gate = randn(&[n_experts, h, inter]) * 0.2;
    let w_up = randn(&[n_experts, h, inter]) * 0.2;
    let w_down = randn(&[n_experts, inter, h]) * 0.2;

    // Sparse capacity-bounded path (cap = ceil(2.5 * 32 * 2 / 8) = 24 < 32, so sparse path runs
    // with generous headroom so no token is dropped -> exact match with dense MoE!).
    let cfg = MoeDispatchConfig::default().capacity_factor(2.5);

    let sparse_loss_fn = |(x, rw, wg, wu, wd): (Tensor, Tensor, Tensor, Tensor, Tensor)| {
        let logits = x.matmul(&rw);
        let (vals, idx) = logits.top_k(k);
        let weights = vals.softmax();
        let y = moe_swiglu_dispatch(&x, &idx, &weights, &wg, &wu, &wd, n_experts, 1, None, cfg);
        (&y * &y).mean()
    };

    let dense_loss_fn = |(x, rw, wg, wu, wd): (Tensor, Tensor, Tensor, Tensor, Tensor)| {
        let logits = x.matmul(&rw);
        let (vals, idx) = logits.top_k(k);
        let weights = vals.softmax();
        let oh = idx.one_hot(n_experts);
        let routing = (&oh * &weights.unsqueeze(2)).sum_axis(1);
        let gate = einsum("sh,ehi->sei", &[&x, &wg]);
        let up = einsum("sh,ehi->sei", &[&x, &wu]);
        let act = &(gate.silu() * up) * &routing.unsqueeze(2);
        let y = einsum("sei,eih->sh", &[&act, &wd]);
        (&y * &y).mean()
    };

    let params = (
        x.clone(),
        router_w.clone(),
        w_gate.clone(),
        w_up.clone(),
        w_down.clone(),
    );
    let (ls, (gx_s, gr_s, gwg_s, gwu_s, gwd_s)) = value_and_grad(sparse_loss_fn, &params);
    let (ld, (gx_d, gr_d, gwg_d, gwu_d, gwd_d)) = value_and_grad(dense_loss_fn, &params);

    let ls_v = ls.to_vec_f32().unwrap()[0];
    let ld_v = ld.to_vec_f32().unwrap()[0];
    assert!(
        (ls_v - ld_v).abs() < 1e-5,
        "loss mismatch: sparse={ls_v} dense={ld_v}"
    );

    for (name, a, b) in [
        ("dx", gx_s, gx_d),
        ("drouter", gr_s, gr_d),
        ("dw_gate", gwg_s, gwg_d),
        ("dw_up", gwu_s, gwu_d),
        ("dw_down", gwd_s, gwd_d),
    ] {
        let va = a.to_vec_f32().unwrap();
        let vb = b.to_vec_f32().unwrap();
        let max_err = va
            .iter()
            .zip(&vb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "{name} grad mismatch: max_err={max_err}");
    }
}

#[test]
fn test_gqa_4d_flash_attention_matches_reference() {
    let _eng = cpu_engine();
    manual_seed(7);

    let (b, h_q, h_kv, s, d) = (2, 8, 2, 16, 16);
    let q = randn(&[b, h_q, s, d]) * 0.25;
    let k = randn(&[b, h_kv, s, d]) * 0.25;
    let v = randn(&[b, h_kv, s, d]) * 0.25;

    let flash_fn = |(q, k, v): (Tensor, Tensor, Tensor)| {
        let y = nn::flash_attention(&q, &k, &v, true, None);
        (&y * &y).mean()
    };

    let ref_fn = |(q, k, v): (Tensor, Tensor, Tensor)| {
        let g = h_q / h_kv;
        let k_exp = k
            .unsqueeze(2)
            .broadcast_to(&[b, h_kv, g, s, d])
            .reshape(&[b, h_q, s, d]);
        let v_exp = v
            .unsqueeze(2)
            .broadcast_to(&[b, h_kv, g, s, d])
            .reshape(&[b, h_q, s, d]);
        let scores = q.matmul(&k_exp.permute(&[0, 1, 3, 2])) * (1.0 / (d as f64).sqrt());
        let mask = Tensor::ones(&[s, s]).tril(0).reshape(&[1, 1, s, s]);
        let scores = scores + (&mask - 1.0) * 1e9;
        let probs = scores.softmax();
        let y = probs.matmul(&v_exp);
        (&y * &y).mean()
    };

    let params = (q, k, v);
    let (lf, (gqf, gkf, gvf)) = value_and_grad(flash_fn, &params);
    let (lr, (gqr, gkr, gvr)) = value_and_grad(ref_fn, &params);

    let lf_v = lf.to_vec_f32().unwrap()[0];
    let lr_v = lr.to_vec_f32().unwrap()[0];
    assert!(
        (lf_v - lr_v).abs() < 1e-5,
        "loss mismatch: {lf_v} vs {lr_v}"
    );
    for (name, a, b) in [("dq", gqf, gqr), ("dk", gkf, gkr), ("dv", gvf, gvr)] {
        let max_err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "{name} mismatch: max_err={max_err}");
    }
}

#[test]
fn test_symbolic_rope_exact_values() {
    let _eng = cpu_engine();
    let rope = RoPE::with_base(8, 16, 10_000.0);
    let cos_v = rope.cos.to_vec_f32().unwrap();
    let sin_v = rope.sin.to_vec_f32().unwrap();
    assert_eq!(cos_v.len(), 16 * 4);
    for pos in 0..16 {
        for i in 0..4 {
            let freq = 1.0f64 / 10_000.0f64.powf((2 * i) as f64 / 8.0);
            let angle = pos as f64 * freq;
            let idx = pos * 4 + i;
            assert!(
                (cos_v[idx] - angle.cos() as f32).abs() < 1e-5,
                "cos mismatch at ({pos}, {i})"
            );
            assert!(
                (sin_v[idx] - angle.sin() as f32).abs() < 1e-5,
                "sin mismatch at ({pos}, {i})"
            );
        }
    }
}

#[test]
fn test_efficient_adamw_dp_sync_and_hybrid_mesh() {
    let _eng = cpu_engine();
    let n = num_devices().expect("num_devices");

    // Verify Mesh::hybrid_dp_ep builds a valid 2D mesh with axes ["dp", "ep"].
    let hybrid = Mesh::hybrid_dp_ep().expect("hybrid_dp_ep");
    assert_eq!(hybrid.axis_names(), &["dp", "ep"]);
    assert_eq!(
        hybrid.axis_size("dp").unwrap() * hybrid.axis_size("ep").unwrap(),
        n
    );

    // Build a 2D mesh where dp=n, ep=1 so every CPU device is a DP replica with distinct input.
    let mesh = Mesh::new(&["dp", "ep"], &[n, 1]).unwrap();
    manual_seed(123);
    let layer = Linear::new(16, 16);
    let mut opt = EfficientAdamW::new(&layer, 1e-2, 4);
    opt.min_dim = 8;

    let step = shard_map(
        mesh,
        vec![],
        vec![],
        |(mut m, mut o, x): (Linear, EfficientAdamW<Linear>, Tensor)| {
            let (loss, eg) = o.value_and_grad_dp(
                |mdl| {
                    let y = mdl.forward(&x);
                    (&y * &y).mean()
                },
                &m,
                "dp",
            );
            o.step(&mut m, &eg);
            (loss, m, o)
        },
    );

    let m_reps = replicate_n(&layer, n).unwrap();
    let o_reps = replicate_n(&opt, n).unwrap();
    let inputs: Vec<_> = m_reps
        .into_iter()
        .zip(o_reps)
        .enumerate()
        .map(|(d, (m_d, o_d))| {
            let x = Tensor::full(&[4, 16], (d + 1) as f64 * 0.1, Dtype::F32)
                .to_device(d)
                .unwrap();
            (m_d, o_d, x)
        })
        .collect();

    let outs = step.call_sharded(inputs).expect("dp efficient step");
    let ref_loss = outs[0].0.to_vec_f32().unwrap()[0];
    let ref_w = outs[0].1.w.to_vec_f32().unwrap();
    assert!(ref_loss.is_finite());
    for (d, (loss, m2, _)) in outs.iter().enumerate() {
        let l = loss.to_vec_f32().unwrap()[0];
        assert!((l - ref_loss).abs() < 1e-5, "replica {d} loss diverged");
        let w = m2.w.to_vec_f32().unwrap();
        let diff = w
            .iter()
            .zip(&ref_w)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "replica {d} weights diverged: max_diff={diff}");
    }
}

#[test]
fn test_causal_block_tiled_flash_attention_1024_exact() {
    let _eng = cpu_engine();
    manual_seed(99);

    let (b, h_q, h_kv, s, d) = (1, 2, 1, 1024, 16);
    let q = randn(&[b, h_q, s, d]) * 0.1;
    let k = randn(&[b, h_kv, s, d]) * 0.1;
    let v = randn(&[b, h_kv, s, d]) * 0.1;

    let tiled_fn = |(q, k, v): (Tensor, Tensor, Tensor)| {
        let y = nn::flash_attention(&q, &k, &v, true, None);
        (&y * &y).mean()
    };

    let ref_fn = |(q, k, v): (Tensor, Tensor, Tensor)| {
        let g = h_q / h_kv;
        let k_exp = k
            .unsqueeze(2)
            .broadcast_to(&[b, h_kv, g, s, d])
            .reshape(&[b, h_q, s, d]);
        let v_exp = v
            .unsqueeze(2)
            .broadcast_to(&[b, h_kv, g, s, d])
            .reshape(&[b, h_q, s, d]);
        let scores = q.matmul(&k_exp.permute(&[0, 1, 3, 2])) * (1.0 / (d as f64).sqrt());
        let mask = Tensor::ones(&[s, s]).tril(0).reshape(&[1, 1, s, s]);
        let scores = scores + (&mask - 1.0) * 1e9;
        let probs = scores.softmax();
        let y = probs.matmul(&v_exp);
        (&y * &y).mean()
    };

    let params = (q, k, v);
    let (lf, (gqf, gkf, gvf)) = value_and_grad(tiled_fn, &params);
    let (lr, (gqr, gkr, gvr)) = value_and_grad(ref_fn, &params);

    let lf_v = lf.to_vec_f32().unwrap()[0];
    let lr_v = lr.to_vec_f32().unwrap()[0];
    assert!(
        (lf_v - lr_v).abs() < 1e-5,
        "loss mismatch: {lf_v} vs {lr_v}"
    );
    for (name, a, b) in [("dq", gqf, gqr), ("dk", gkf, gkr), ("dv", gvf, gvr)] {
        let max_err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "{name} mismatch: max_err={max_err}");
    }
}

#[test]
fn test_chunked_lm_head_and_cross_entropy_exact() {
    let _eng = cpu_engine();
    manual_seed(55);

    let (b, t, h, v) = (2, 16, 12, 32);
    let hidden = randn(&[b, t, h]) * 0.2;
    let lm_w = randn(&[h, v]) * 0.2;
    let targets = Tensor::from_i32(
        &(0..(b * t)).map(|i| (i % v) as i32).collect::<Vec<_>>(),
        &[b, t],
    );

    let (lc, (ghc, gwc)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| {
            chunked_lm_head_loss(&hd, &w, 8, |logits| (&logits * &logits).mean())
        },
        &(hidden.clone(), lm_w.clone()),
    );
    let (lr, (ghr, gwr)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| {
            let logits = hd.reshape(&[b * t, h]).matmul(&w);
            (&logits * &logits).mean()
        },
        &(hidden.clone(), lm_w.clone()),
    );
    assert!((lc.to_vec_f32().unwrap()[0] - lr.to_vec_f32().unwrap()[0]).abs() < 1e-5);
    for (name, a, b) in [("dh", ghc, ghr), ("dw", gwc, gwr)] {
        let err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "chunked_lm_head_loss {name} err={err}");
    }

    let (cec, (gh_cec, gw_cec)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| chunked_cross_entropy(&hd, &w, &targets, 8),
        &(hidden.clone(), lm_w.clone()),
    );
    let (cer, (gh_cer, gw_cer)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| {
            let logits = hd.reshape(&[b * t, h]).matmul(&w);
            nn::cross_entropy(&logits, &targets.reshape(&[b * t]))
        },
        &(hidden, lm_w),
    );
    assert!((cec.to_vec_f32().unwrap()[0] - cer.to_vec_f32().unwrap()[0]).abs() < 1e-5);
    for (name, a, b) in [("dh", gh_cec, gh_cer), ("dw", gw_cec, gw_cer)] {
        let err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "chunked_cross_entropy {name} err={err}");
    }
}

#[test]
fn test_remat_tiled_flash_attention_inside_for_loop_plus_chunked_lm_head() {
    let _eng = cpu_engine();
    manual_seed(77);

    // Exercises the exact production training stack:
    //   for_loop(2 layers) containing causal block-tiled `flash_attention` (which uses `remat`)
    //   followed by `chunked_lm_head_loss` (a second `for_loop` over token chunks).
    let (b, s, h, v) = (1, 1024, 16, 32);
    let x = randn(&[b, s, h]) * 0.1;
    let w_proj = randn(&[2, h, h]) * 0.1;
    let lm_w = randn(&[h, v]) * 0.1;

    let (loss, (gx, gw, glm)) = value_and_grad(
        |(x, wp, lmw): (Tensor, Tensor, Tensor)| {
            let h_out = for_loop(2, x, |layer_idx, st| {
                let w = wp.dynamic_slice(&layer_idx, 1).squeeze(0);
                let q = st.reshape(&[b * s, h]).matmul(&w).reshape(&[b, 1, s, h]);
                let attn = nn::flash_attention(&q, &q, &q, true, None).reshape(&[b, s, h]);
                st + attn
            });
            chunked_lm_head_loss(&h_out, &lmw, 256, |logits| (&logits * &logits).mean())
        },
        &(x, w_proj, lm_w),
    );
    let lv = loss.to_vec_f32().unwrap()[0];
    assert!(lv.is_finite() && lv > 0.0, "bad loss: {lv}");
    for (name, g) in [("gx", gx), ("gw", gw), ("glm", glm)] {
        let vals = g.to_vec_f32().unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{name} had non-finite grad"
        );
        let norm: f32 = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm > 0.0, "{name} grad was zero");
    }
}

#[test]
fn test_all_to_all_axis_and_moe_all_to_all_exact_forward_and_grad() {
    let _eng = cpu_engine();
    let n = num_devices().expect("num_devices");
    manual_seed(314);

    // 1. Direct AllToAll forward + VJP test across all CPU devices.
    let mesh = Mesh::new(&["ep"], &[n]).unwrap();
    let a2a_fn = shard_map(mesh.clone(), vec![], vec![], |x: Tensor| {
        let (loss, g) = value_and_grad(
            |v: Tensor| {
                let y = all_to_all_axis(&v, "ep", 0, 1);
                // Weighted sum so adjoint AllToAll is non-trivial across ranks.
                let w = Tensor::arange(1.0, (y.numel() + 1) as f64, 1.0).reshape(&y.shape());
                (&y * &w).sum()
            },
            &x,
        );
        (loss, g)
    });
    let xs: Vec<Tensor> = (0..n)
        .map(|d| {
            Tensor::full(&[n, 2], (d + 1) as f64, Dtype::F32)
                .to_device(d)
                .unwrap()
        })
        .collect();
    let a2a_outs = a2a_fn.call_sharded(xs).expect("all_to_all_axis");
    for (d, (loss, g)) in a2a_outs.iter().enumerate() {
        assert!(loss.to_vec_f32().unwrap()[0].is_finite());
        let gv = g.to_vec_f32().unwrap();
        assert_eq!(gv.len(), n * 2);
        // Device d sent slice r to rank r where it landed at column d*2..d*2+2 (weights 2d+1, 2d+2).
        for r in 0..n {
            let e0 = (2 * d + 1) as f32;
            let e1 = (2 * d + 2) as f32;
            assert!(
                (gv[r * 2] - e0).abs() < 1e-4 && (gv[r * 2 + 1] - e1).abs() < 1e-4,
                "dev {d} slice {r} grad mismatch: got [{}, {}], expected [{e0}, {e1}]",
                gv[r * 2],
                gv[r * 2 + 1]
            );
        }
    }

    // 2. Multi-device token-sharded `moe_swiglu_dispatch_all_to_all` matches single-device dense MoE!
    let s_local = 8;
    let s_total = s_local * n;
    let h = 16;
    let inter = 24;
    let e_local = 2;
    let n_experts = e_local * n;
    let k = 2;

    let x_all = randn(&[s_total, h]) * 0.25;
    let router_w = randn(&[h, n_experts]) * 0.25;
    let wg_all = randn(&[n_experts, h, inter]) * 0.2;
    let wu_all = randn(&[n_experts, h, inter]) * 0.2;
    let wd_all = randn(&[n_experts, inter, h]) * 0.2;

    // Single-device exact dense reference over all `s_total` tokens.
    let (ref_loss, (ref_gx, ref_gr, ref_gwg, ref_gwu, ref_gwd)) = value_and_grad(
        |(x, rw, wg, wu, wd): (Tensor, Tensor, Tensor, Tensor, Tensor)| {
            let logits = x.matmul(&rw);
            let (vals, idx) = logits.top_k(k);
            let weights = vals.softmax();
            let oh = idx.one_hot(n_experts);
            let routing = (&oh * &weights.unsqueeze(2)).sum_axis(1);
            let gate = einsum("sh,ehi->sei", &[&x, &wg]);
            let up = einsum("sh,ehi->sei", &[&x, &wu]);
            let act = &(gate.silu() * up) * &routing.unsqueeze(2);
            let y = einsum("sei,eih->sh", &[&act, &wd]);
            (&y * &y).mean()
        },
        &(
            x_all.clone(),
            router_w.clone(),
            wg_all.clone(),
            wu_all.clone(),
            wd_all.clone(),
        ),
    );

    // Multi-device token-sharded All-to-All MoE across `n` devices.
    // Generous capacity_factor = 4.0 so zero tokens drop -> exact match!
    let cfg = MoeDispatchConfig::default().capacity_factor(4.0);
    let ep_fn = shard_map(
        mesh,
        vec![],
        vec![],
        move |(x_l, rw, wg_l, wu_l, wd_l): (Tensor, Tensor, Tensor, Tensor, Tensor)| {
            let (loss, (gx, gr, gwg, gwu, gwd)) = value_and_grad(
                |(x, rw, wg, wu, wd): (Tensor, Tensor, Tensor, Tensor, Tensor)| {
                    let logits = x.matmul(&rw);
                    let (vals, idx) = logits.top_k(k);
                    let weights = vals.softmax();
                    let y = moe_swiglu_dispatch_all_to_all(
                        &x,
                        &idx,
                        &weights,
                        &wg,
                        &wu,
                        &wd,
                        n_experts,
                        n,
                        Some("ep"),
                        cfg,
                    );
                    (&y * &y).mean() * (1.0 / n as f64)
                },
                &(x_l, rw, wg_l, wu_l, wd_l),
            );
            (
                psum_axis(&loss, "ep"),
                gx,
                psum_axis(&gr, "ep"),
                gwg,
                gwu,
                gwd,
            )
        },
    );

    let rw_reps = replicate_n(&router_w, n).unwrap();
    let inputs: Vec<_> = (0..n)
        .map(|d| {
            let x_d = x_all
                .slice_axis(0, d * s_local, (d + 1) * s_local)
                .to_device(d)
                .unwrap();
            let wg_d = wg_all
                .slice_axis(0, d * e_local, (d + 1) * e_local)
                .to_device(d)
                .unwrap();
            let wu_d = wu_all
                .slice_axis(0, d * e_local, (d + 1) * e_local)
                .to_device(d)
                .unwrap();
            let wd_d = wd_all
                .slice_axis(0, d * e_local, (d + 1) * e_local)
                .to_device(d)
                .unwrap();
            (x_d, rw_reps[d].clone(), wg_d, wu_d, wd_d)
        })
        .collect();

    let ep_outs = ep_fn.call_sharded(inputs).expect("moe_all_to_all");
    let ref_lv = ref_loss.to_vec_f32().unwrap()[0];
    let ep_lv = ep_outs[0].0.to_vec_f32().unwrap()[0];
    assert!(
        (ref_lv - ep_lv).abs() < 1e-5,
        "loss mismatch: ref={ref_lv} ep={ep_lv}"
    );

    let ref_gr_v = ref_gr.to_vec_f32().unwrap();
    let ep_gr_v = ep_outs[0].2.to_vec_f32().unwrap();
    let gr_err = ref_gr_v
        .iter()
        .zip(&ep_gr_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gr_err < 1e-4, "drouter mismatch: {gr_err}");

    for (d, ep_out) in ep_outs.iter().enumerate() {
        let ref_gx_d = ref_gx
            .slice_axis(0, d * s_local, (d + 1) * s_local)
            .to_vec_f32()
            .unwrap();
        let ep_gx_d = ep_out.1.to_vec_f32().unwrap();
        let gx_err = ref_gx_d
            .iter()
            .zip(&ep_gx_d)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(gx_err < 1e-4, "dev {d} dx mismatch: {gx_err}");

        for (name, r_all, ep_t) in [
            ("dw_gate", &ref_gwg, &ep_out.3),
            ("dw_up", &ref_gwu, &ep_out.4),
            ("dw_down", &ref_gwd, &ep_out.5),
        ] {
            let rv = r_all
                .slice_axis(0, d * e_local, (d + 1) * e_local)
                .to_vec_f32()
                .unwrap();
            let ev = ep_t.to_vec_f32().unwrap();
            let err = rv
                .iter()
                .zip(&ev)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "dev {d} {name} mismatch: {err}");
        }
    }
}

#[test]
fn test_for_loop_inplace_scatter_outer_grad_exact() {
    let _eng = cpu_engine();
    manual_seed(123);

    let (l, b, h) = (6, 4, 8);
    let x0 = randn(&[b, h]) * 0.2;
    let w = randn(&[l, h, h]) * 0.2;

    // Looped layers (visit each weight twice: 0,1,2,3,4,5,0,1,2,3,4,5) to verify both
    // disjoint and overlapping slice scatter-add accumulation in `vjp_checkpointed_while`.
    let loop_fn = |(x, w): (Tensor, Tensor)| {
        let out = for_loop(l * 2, x, |step, st| {
            let idx = step.modulo(&Tensor::full(&[], l as f64, Dtype::I64));
            let wl = w.dynamic_slice(&idx, 1).squeeze(0);
            (&st + st.matmul(&wl).tanh()) * 0.9
        });
        (&out * &out).mean()
    };
    let unrolled_fn = |(x, w): (Tensor, Tensor)| {
        let mut st = x;
        for step in 0..(l * 2) {
            let idx = step % l;
            let wl = w.slice_axis(0, idx, idx + 1).squeeze(0);
            st = (&st + st.matmul(&wl).tanh()) * 0.9;
        }
        (&st * &st).mean()
    };

    let (ll, (gxl, gwl)) = value_and_grad(loop_fn, &(x0.clone(), w.clone()));
    let (lu, (gxu, gwu)) = value_and_grad(unrolled_fn, &(x0, w));
    assert!(
        (ll.to_vec_f32().unwrap()[0] - lu.to_vec_f32().unwrap()[0]).abs() < 1e-5,
        "loss mismatch"
    );
    for (name, a, b) in [("dx", gxl, gxu), ("dw", gwl, gwu)] {
        let err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "{name} mismatch: {err}");
    }
}

#[test]
fn test_generalized_nn_primitives_non_divisible_chunks_and_3d_moe() {
    let _eng = cpu_engine();
    manual_seed(321);

    // 1. Non-divisible chunked LM-head & cross-entropy (30 tokens with chunk_tokens = 8 -> 3*8 + 6)
    let (b, t, h, v) = (2, 15, 8, 24);
    let hidden = randn(&[b, t, h]) * 0.2;
    let lm_w = randn(&[h, v]) * 0.2;
    let targets = Tensor::from_i32(
        &(0..(b * t)).map(|i| (i % v) as i32).collect::<Vec<_>>(),
        &[b, t],
    );

    let (lc, (ghc, gwc)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| {
            chunked_lm_head_loss(&hd, &w, 8, |logits| {
                let s = nn::softcap(&logits, 30.0);
                (&s * &s).mean()
            })
        },
        &(hidden.clone(), lm_w.clone()),
    );
    let (lr, (ghr, gwr)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| {
            let logits = nn::softcap(&hd.reshape(&[b * t, h]).matmul(&w), 30.0);
            (&logits * &logits).mean()
        },
        &(hidden.clone(), lm_w.clone()),
    );
    assert!((lc.to_vec_f32().unwrap()[0] - lr.to_vec_f32().unwrap()[0]).abs() < 1e-5);
    for (name, a, b) in [("dh", ghc, ghr), ("dw", gwc, gwr)] {
        let err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err < 1e-4,
            "non-divisible chunked_lm_head_loss {name}: {err}"
        );
    }

    let (cec, (gh_cec, gw_cec)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| chunked_cross_entropy(&hd, &w, &targets, 8),
        &(hidden.clone(), lm_w.clone()),
    );
    let (cer, (gh_cer, gw_cer)) = value_and_grad(
        |(hd, w): (Tensor, Tensor)| {
            nn::cross_entropy(
                &hd.reshape(&[b * t, h]).matmul(&w),
                &targets.reshape(&[b * t]),
            )
        },
        &(hidden.clone(), lm_w.clone()),
    );
    assert!((cec.to_vec_f32().unwrap()[0] - cer.to_vec_f32().unwrap()[0]).abs() < 1e-5);
    for (name, a, b) in [("dh", gh_cec, gh_cer), ("dw", gw_cec, gw_cer)] {
        let err = a
            .to_vec_f32()
            .unwrap()
            .iter()
            .zip(b.to_vec_f32().unwrap())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err < 1e-4,
            "non-divisible chunked_cross_entropy {name}: {err}"
        );
    }

    // 2. nn::rms_norm matches RmsNorm::forward and nn::quantized_matmul handles FP8 & BF16 weights
    let rn = RmsNorm::new(h).eps(1e-6);
    let y_layer = rn.forward(&hidden).to_vec_f32().unwrap();
    let y_fn = nn::rms_norm(&hidden, &rn.gain, 1e-6).to_vec_f32().unwrap();
    let rn_err = y_layer
        .iter()
        .zip(&y_fn)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(rn_err < 1e-6, "nn::rms_norm mismatch: {rn_err}");

    let w_fp8 = (randn(&[h, h]) * 0.2).cast(Dtype::F8E4M3FN);
    let q_out = nn::quantized_matmul(&hidden.to_bf16(), &w_fp8);
    assert_eq!(q_out.shape(), vec![b, t, h]);
    q_out.check().unwrap();

    // 3. 3D [B, T, H] moe_swiglu_dispatch_all_to_all matches flattened 2D [B*T, H]
    let (e, k, inter) = (4, 2, 12);
    let x3 = randn(&[b, t, h]) * 0.2;
    let r_logits = x3.matmul(&(randn(&[h, e]) * 0.2));
    let (tv, ti) = r_logits.top_k(k);
    let tw = tv.softmax();
    let wg = randn(&[e, h, inter]) * 0.2;
    let wu = randn(&[e, h, inter]) * 0.2;
    let wd = randn(&[e, inter, h]) * 0.2;
    let cfg = MoeDispatchConfig::default().capacity_factor(4.0);
    let y3 = moe_swiglu_dispatch_all_to_all(&x3, &ti, &tw, &wg, &wu, &wd, e, 1, None, cfg);
    assert_eq!(y3.shape(), vec![b, t, h]);
    let y2 = moe_swiglu_dispatch_all_to_all(
        &x3.reshape(&[b * t, h]),
        &ti.reshape(&[b * t, k]),
        &tw.reshape(&[b * t, k]),
        &wg,
        &wu,
        &wd,
        e,
        1,
        None,
        cfg,
    );
    let moe_err = y3
        .to_vec_f32()
        .unwrap()
        .iter()
        .zip(y2.to_vec_f32().unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(moe_err < 1e-5, "3D vs 2D MoE mismatch: {moe_err}");
}
