use jacobi::prelude::*;

fn cpu_engine() -> jacobi::Engine {
    jacobi::use_backend(Backend::Cpu).expect("cpu backend")
}

#[test]
fn test_devices_and_pmap_collectives() {
    let _eng = cpu_engine();
    let devs = devices().expect("devices");
    assert!(!devs.is_empty());
    let n = num_devices().expect("num_devices");
    assert_eq!(devs.len(), n);
    for (idx, d) in devs.iter().enumerate() {
        assert_eq!(d.index, idx);
        assert!(!d.debug_string.is_empty() || !d.kind.is_empty());
    }

    let host_per_dev: Vec<Tensor> = (0..n)
        .map(|d| {
            let v = (d + 1) as f32;
            Tensor::from_f32(&[v, v * 10.0], &[2])
                .to_device(d)
                .expect("to_device")
        })
        .collect();

    let f = pmap(|x: Tensor| {
        let s = psum(&x);
        let m = pmean(&x);
        let mx = pmax(&x);
        let mn = pmin(&x);
        let g = all_gather(&x, 0);
        let rid = replica_id();
        (s, m, mx, mn, g, rid)
    });

    let mlir = f.mlir(&host_per_dev[0]).expect("pmap mlir");
    if n > 1 {
        assert!(mlir.contains("stablehlo.all_reduce"), "MLIR:\n{}", mlir);
        assert!(mlir.contains("stablehlo.all_gather"), "MLIR:\n{}", mlir);
        assert!(mlir.contains("stablehlo.replica_id"), "MLIR:\n{}", mlir);
    }

    let outs = f.call(host_per_dev).expect("pmap call");
    assert_eq!(outs.len(), n);

    let expected_sum: f32 = (1..=n).map(|d| d as f32).sum();
    let expected_mean = expected_sum / n as f32;
    let expected_max = n as f32;
    let expected_min = 1.0f32;
    let mut expected_gather = Vec::with_capacity(2 * n);
    for d in 1..=n {
        expected_gather.push(d as f32);
        expected_gather.push(d as f32 * 10.0);
    }

    for (d, (s, m, mx, mn, g, rid)) in outs.iter().enumerate() {
        assert_eq!(s.device_index().unwrap(), d);
        let sv = s.to_vec_f32().unwrap();
        let mv = m.to_vec_f32().unwrap();
        let mxv = mx.to_vec_f32().unwrap();
        let mnv = mn.to_vec_f32().unwrap();
        let gv = g.to_vec_f32().unwrap();
        let rv = rid.to_vec_f32().unwrap();

        assert!((sv[0] - expected_sum).abs() < 1e-4, "dev {d} sum: {sv:?}");
        assert!((sv[1] - expected_sum * 10.0).abs() < 1e-3);
        assert!((mv[0] - expected_mean).abs() < 1e-4);
        assert!((mxv[0] - expected_max).abs() < 1e-4);
        assert!((mnv[0] - expected_min).abs() < 1e-4);
        assert_eq!(gv.len(), expected_gather.len());
        for (a, b) in gv.iter().zip(&expected_gather) {
            assert!(
                (a - b).abs() < 1e-4,
                "gather mismatch: {gv:?} vs {expected_gather:?}"
            );
        }
        assert_eq!(rv, vec![d as f32]);
    }
}

#[test]
fn test_pmap_data_parallel_training_and_collective_vjp() {
    let _eng = cpu_engine();
    let n = num_devices().expect("num_devices");

    let grad_test = pmap(|x: Tensor| {
        grad(
            |v: Tensor| {
                let gathered = all_gather(&v, 0);
                let sq = &gathered * &gathered;
                sq.sum() * Tensor::scalar(0.5)
            },
            &x,
        )
    });
    let xs: Vec<Tensor> = (0..n)
        .map(|d| {
            Tensor::from_f32(&[(d + 1) as f32, (d + 2) as f32], &[2])
                .to_device(d)
                .unwrap()
        })
        .collect();
    let g_outs = grad_test.call(xs).expect("all_gather vjp");
    for (d, g) in g_outs.iter().enumerate() {
        let vals = g.to_vec_f32().unwrap();
        let e0 = n as f32 * (d + 1) as f32;
        let e1 = n as f32 * (d + 2) as f32;
        assert!(
            (vals[0] - e0).abs() < 1e-4 && (vals[1] - e1).abs() < 1e-4,
            "dev {d}: got {vals:?}, expected [{e0}, {e1}]"
        );
    }

    let w_init = Tensor::from_f32(&[0.5, -0.3, 0.2, 0.4], &[2, 2]);
    let b_init = Tensor::from_f32(&[0.1, -0.1], &[2]);
    let model = Linear {
        w: w_init.clone(),
        b: b_init.clone(),
    };

    let total_batch = 2 * n;
    let x_data: Vec<f32> = (0..total_batch * 2)
        .map(|i| (i as f32 - 3.0) * 0.25)
        .collect();
    let y_data: Vec<f32> = (0..total_batch * 2)
        .map(|i| (i as f32) * 0.1 - 0.2)
        .collect();
    let x_full = Tensor::from_f32(&x_data, &[total_batch, 2]);
    let y_full = Tensor::from_f32(&y_data, &[total_batch, 2]);

    let loss_fn = |m: &Linear, x: &Tensor, y: &Tensor| {
        let pred = m.forward(x);
        nn::mse_loss(&pred, y)
    };

    let (ref_loss, ref_grads) = eval(|| value_and_grad(|m| loss_fn(&m, &x_full, &y_full), &model))
        .expect("single-device reference");
    let ref_w_grad = ref_grads.w.to_vec_f32().unwrap();
    let ref_b_grad = ref_grads.b.to_vec_f32().unwrap();

    let replicas = replicate(&model).expect("replicate");
    let x_shards = shard_batch(&x_full).expect("shard_batch x");
    let y_shards = shard_batch(&y_full).expect("shard_batch y");

    let gathered_x = gather_shards(&x_shards).expect("gather_shards");
    assert_eq!(gathered_x.shape(), x_full.shape());
    assert_eq!(gathered_x.to_vec_f32().unwrap(), x_data);

    let dp_step = pmap(|(m, x, y): (Linear, Tensor, Tensor)| {
        let (loss, grads) = value_and_grad(|m| loss_fn(&m, &x, &y), &m);
        let avg_grads = pmean(&grads);
        let avg_loss = pmean(&loss);
        let lr = Tensor::scalar(0.1);
        let next_w = &m.w - &avg_grads.w * &lr;
        let next_b = &m.b - &avg_grads.b * &lr;
        let next_m = Linear {
            w: next_w,
            b: next_b,
        };
        (next_m, avg_grads, avg_loss)
    });

    let per_dev_in: Vec<(Linear, Tensor, Tensor)> = replicas
        .into_iter()
        .zip(x_shards)
        .zip(y_shards)
        .map(|((m, x), y)| (m, x, y))
        .collect();
    let per_dev_out = dp_step.call(per_dev_in).expect("dp_step");

    let mut next_models = Vec::new();
    for (d, (nm, g, l)) in per_dev_out.into_iter().enumerate() {
        assert!((l.item_f32().unwrap() - ref_loss.item_f32().unwrap()).abs() < 1e-5);
        let gw = g.w.to_vec_f32().unwrap();
        let gb = g.b.to_vec_f32().unwrap();
        for (a, b) in gw.iter().zip(&ref_w_grad) {
            assert!(
                (a - b).abs() < 1e-5,
                "dev {d} weight grad mismatch: {gw:?} vs {ref_w_grad:?}"
            );
        }
        for (a, b) in gb.iter().zip(&ref_b_grad) {
            assert!(
                (a - b).abs() < 1e-5,
                "dev {d} bias grad mismatch: {gb:?} vs {ref_b_grad:?}"
            );
        }
        next_models.push(nm);
    }

    let trained = unreplicate(&next_models).expect("unreplicate");
    let w0 = trained.w.to_vec_f32().unwrap();
    for (d, nm) in next_models.iter().enumerate() {
        let wd = nm.w.to_vec_f32().unwrap();
        for (a, b) in w0.iter().zip(&wd) {
            assert!(
                (a - b).abs() < 1e-6,
                "replica {d} drifted: {wd:?} vs {w0:?}"
            );
        }
    }
}

#[test]
fn test_spmd_mesh_shard_map_fsdp_and_aot_compile_for() {
    let _eng = cpu_engine();
    let n = num_devices().expect("num_devices");

    let f = jit(|(x, w): (Tensor, Tensor)| x.matmul(&w).relu());
    let spec_in = (
        Tensor::spec(&[4, 3], Dtype::F32),
        Tensor::spec(&[3, 2], Dtype::F32),
    );
    let aot_mlir = f.compile_for(&spec_in).expect("compile_for");
    assert!(aot_mlir.contains("stablehlo.dot_general"));

    let rx = Tensor::from_f32(&[1.0; 12], &[4, 3]);
    let rw = Tensor::from_f32(&[0.5; 6], &[3, 2]);
    let rout = f.call((rx, rw)).expect("post-AOT call");
    assert_eq!(rout.shape(), vec![4, 2]);
    assert!((rout.to_vec_f32().unwrap()[0] - 1.5).abs() < 1e-5);

    barrier().expect("barrier");

    if n >= 4 {
        let mesh2d = Mesh::new(&["dp", "tp"], &[2, 2]).expect("2d mesh");
        assert_eq!(
            mesh2d.axis_groups("dp").unwrap(),
            vec![vec![0, 2], vec![1, 3]]
        );
        assert_eq!(
            mesh2d.axis_groups("tp").unwrap(),
            vec![vec![0, 1], vec![2, 3]]
        );
        let sh_2d = NamedSharding::new(
            mesh2d.clone(),
            PartitionSpec::new(&[Some("dp"), Some("tp")]),
        );
        assert_eq!(sh_2d.mhlo_sharding(2).unwrap(), "{devices=[2,2]0,1,2,3}");
        let sh_dp = NamedSharding::new(mesh2d.clone(), PartitionSpec::new(&[Some("dp"), None]));
        assert_eq!(
            sh_dp.mhlo_sharding(2).unwrap(),
            "{devices=[2,1,2]0,1,2,3 last_tile_dim_replicate}"
        );
        let sh_tp = NamedSharding::new(mesh2d.clone(), PartitionSpec::new(&[None, Some("tp")]));
        assert_eq!(
            sh_tp.mhlo_sharding(2).unwrap(),
            "{devices=[1,2,2]0,2,1,3 last_tile_dim_replicate}"
        );

        let sh_for_trace = sh_dp.clone();
        let constrained = jit(move |x: Tensor| {
            let y = with_sharding_constraint(&x, &sh_for_trace);
            (&y * &y).sum()
        });
        let c_mlir = constrained
            .compile_for(&Tensor::spec(&[4, 2], Dtype::F32))
            .expect("constrained mlir");
        assert!(
            c_mlir.contains("call_target_name = \"Sharding\""),
            "{c_mlir}"
        );
        assert!(c_mlir.contains("mhlo.sharding"), "{c_mlir}");

        let x_data: Vec<f32> = (0..24).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let w_data: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let x_global = Tensor::from_f32(&x_data, &[4, 6]);
        let w_global = Tensor::from_f32(&w_data, &[6, 4]);
        let ref_y = x_global.matmul(&w_global).to_vec_f32().unwrap();

        let tp_dp = shard_map(
            mesh2d.clone(),
            vec![
                PartitionSpec::new(&[Some("dp"), Some("tp")]),
                PartitionSpec::new(&[Some("tp"), None]),
            ],
            vec![
                PartitionSpec::new(&[Some("dp"), None]),
                PartitionSpec::new(&[Some("dp"), Some("tp")]),
            ],
            |(x_loc, w_loc): (Tensor, Tensor)| {
                let partial = x_loc.matmul(&w_loc);
                let y_loc = psum_axis(&partial, "tp");
                let dp_i = axis_index("dp").cast(Dtype::F32);
                let tp_i = axis_index("tp").cast(Dtype::F32);
                let coord = (&dp_i * &Tensor::scalar(10.0) + &tp_i).reshape(&[1, 1]);
                (y_loc, coord)
            },
        );
        let aot_sm = tp_dp
            .compile_for(&(
                Tensor::spec(&[4, 6], Dtype::F32),
                Tensor::spec(&[6, 4], Dtype::F32),
            ))
            .expect("shard_map compile_for");
        assert!(aot_sm.contains("stablehlo.all_reduce"));

        let (y_global, coords_global) = tp_dp.call((x_global, w_global)).expect("2d shard_map");
        assert_eq!(y_global.shape(), vec![4, 4]);
        let y_vals = y_global.to_vec_f32().unwrap();
        for (a, b) in y_vals.iter().zip(&ref_y) {
            assert!(
                (a - b).abs() < 1e-4,
                "2D TP+DP mismatch: {y_vals:?} vs {ref_y:?}"
            );
        }

        assert_eq!(coords_global.shape(), vec![2, 2]);
        assert_eq!(
            coords_global.to_vec_f32().unwrap(),
            vec![0.0, 1.0, 10.0, 11.0]
        );
    }

    let fsdp_mesh = Mesh::data_parallel("fsdp").expect("fsdp mesh");
    let total_batch = 2 * n;
    let in_dim = 4 * n;
    let out_dim = 3;
    let x_fsdp = Tensor::from_f32(
        &(0..total_batch * in_dim)
            .map(|i| (i as f32) * 0.05)
            .collect::<Vec<_>>(),
        &[total_batch, in_dim],
    );
    let w_fsdp = Tensor::from_f32(
        &(0..in_dim * out_dim)
            .map(|i| (i as f32 - 5.0) * 0.1)
            .collect::<Vec<_>>(),
        &[in_dim, out_dim],
    );
    let ref_fsdp = x_fsdp.matmul(&w_fsdp).to_vec_f32().unwrap();

    let fsdp_fwd = shard_map(
        fsdp_mesh,
        vec![
            PartitionSpec::by_axis("fsdp"),
            PartitionSpec::by_axis("fsdp"),
        ],
        vec![PartitionSpec::by_axis("fsdp")],
        |(x_loc, w_shard): (Tensor, Tensor)| {
            let w_full = all_gather_axis(&w_shard, 0, "fsdp");
            x_loc.matmul(&w_full)
        },
    );
    let y_fsdp = fsdp_fwd.call((x_fsdp, w_fsdp)).expect("fsdp shard_map");
    assert_eq!(y_fsdp.shape(), vec![total_batch, out_dim]);
    let y_fsdp_vals = y_fsdp.to_vec_f32().unwrap();
    for (a, b) in y_fsdp_vals.iter().zip(&ref_fsdp) {
        assert!(
            (a - b).abs() < 1e-4,
            "FSDP mismatch: {y_fsdp_vals:?} vs {ref_fsdp:?}"
        );
    }
}

#[test]
fn sharded_handle_with_pmap_and_shard_map() {
    use_backend(Backend::Cpu).expect("CPU backend");
    let n = num_devices().expect("num_devices");

    let w0 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let w_sharded = Sharded::replicate(&w0).expect("Sharded::replicate");
    assert_eq!(w_sharded.len(), n);
    assert!(!w_sharded.is_empty());

    let x_sharded = Sharded::from_fn(n, |d| {
        let base = (d as f32 + 1.0) * 10.0;
        Tensor::from_f32_on(&[base, base + 1.0, base + 2.0, base + 3.0], &[4], d)
    })
    .expect("Sharded::from_fn");

    let step_pmap = pmap(|(w, x): (Tensor, Tensor)| {
        let next_w = &w + &x;
        let loss = pmean(&next_w.mean());
        (next_w, loss)
    });
    let (next_w, losses) = step_pmap
        .call_sharded(w_sharded.clone().zip(x_sharded.clone()).expect("zip"))
        .expect("pmap call_sharded")
        .unzip();
    assert_eq!(next_w.len(), n);
    assert_eq!(losses.len(), n);
    let w_unrep = next_w.unreplicate().expect("unreplicate");
    assert_eq!(w_unrep.to_vec_f32().unwrap(), vec![11.0, 13.0, 15.0, 17.0]);

    let mesh = Mesh::data_parallel("data").expect("mesh");
    let step_smap = shard_map(
        mesh,
        vec![
            PartitionSpec::replicated(),
            PartitionSpec::by_axis("data"),
            PartitionSpec::replicated(),
        ],
        vec![
            PartitionSpec::replicated(),
            PartitionSpec::by_axis("data"),
            PartitionSpec::replicated(),
        ],
        |(w, x, scale): (Tensor, Tensor, Tensor)| {
            let scaled = &x * &scale;
            let avg = pmean_axis(&(&w + &scaled), "data");
            (avg, scaled, scale)
        },
    );
    let scales = Sharded::replicate(&Tensor::scalar(2.0)).expect("scales");
    let (avg_out, scaled_out, scale_out) = step_smap
        .call_sharded_handle(w_sharded.zip3(x_sharded, scales).expect("zip3"))
        .expect("call_sharded_handle")
        .unzip3();
    assert_eq!(avg_out.len(), n);
    assert_eq!(scaled_out.len(), n);
    assert_eq!(scale_out.len(), n);
    let mean_base = (1..=n).map(|d| (d as f32) * 10.0).sum::<f32>() / (n as f32);
    let expected: Vec<f32> = (0..4)
        .map(|i| (i as f32 + 1.0) + 2.0 * (mean_base + i as f32))
        .collect();
    let got = avg_out.first().to_vec_f32().unwrap();
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-4, "mismatch: {got:?} vs {expected:?}");
    }
}

#[test]
fn pmap_and_shard_map_donate_strict_and_cache_bounds() {
    use_backend(Backend::Cpu).expect("CPU backend");
    let n = num_devices().expect("num_devices");

    let pm = pmap(|x: Tensor| &x + 1.0)
        .donate_strict(true)
        .max_cache_entries(1);
    let x_sharded =
        Sharded::from_fn(n, |d| Tensor::from_f32_on(&[d as f32, 2.0], &[2], d)).unwrap();
    let keep_clone = x_sharded.first().clone();
    assert!(
        pm.call_sharded(x_sharded).is_err(),
        "pmap donate_strict must reject live clone of donated input"
    );
    drop(keep_clone);

    let x_unique = Sharded::from_fn(n, |d| Tensor::from_f32_on(&[d as f32, 2.0], &[2], d)).unwrap();
    let out = pm.call_sharded(x_unique).expect("unique pmap donation");
    assert_eq!(pm.donation_copies(), 0);
    assert_eq!(pm.cache_len(), 1);
    assert_eq!(out.first().to_vec_f32().unwrap(), vec![1.0, 3.0]);
    pm.clear_cache();
    assert_eq!(pm.cache_len(), 0);

    let mesh = Mesh::data_parallel("data").expect("mesh");
    let sm = shard_map(
        mesh,
        vec![PartitionSpec::by_axis("data")],
        vec![PartitionSpec::by_axis("data")],
        |x: Tensor| &x * 3.0,
    )
    .donate_strict(true)
    .max_cache_entries(1);
    let s_in = Sharded::from_fn(n, |d| Tensor::from_f32_on(&[d as f32 + 1.0], &[1], d)).unwrap();
    let keep_s = s_in.first().clone();
    assert!(
        sm.call_sharded_handle(s_in).is_err(),
        "shard_map donate_strict must reject live clone of donated input"
    );
    drop(keep_s);
    let s_unique =
        Sharded::from_fn(n, |d| Tensor::from_f32_on(&[d as f32 + 1.0], &[1], d)).unwrap();
    let s_out = sm
        .call_sharded_handle(s_unique)
        .expect("unique shard_map donation");
    assert_eq!(sm.donation_copies(), 0);
    assert_eq!(sm.cache_len(), 1);
    assert_eq!(s_out.first().to_vec_f32().unwrap(), vec![3.0]);
    sm.clear_cache();
    assert_eq!(sm.cache_len(), 0);
}
