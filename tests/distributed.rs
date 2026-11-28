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

    // Build per-device inputs: device d gets [d + 1.0, (d + 1.0) * 10.0]
    let host_per_dev: Vec<Tensor> = (0..n)
        .map(|d| {
            let v = (d + 1) as f32;
            Tensor::from_f32(&[v, v * 10.0], &[2])
                .to_device(d)
                .expect("to_device")
        })
        .collect();

    // Test psum, pmean, pmax, pmin, all_gather, and replica_id inside one pmap!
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

    // 1) Verify VJP through psum and all_gather inside pmap.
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

    // 2) Full data-parallel Linear training step using replicate / shard_batch / pmean / unreplicate.
    // Compare 1 multi-device step against equivalent single-device full-batch step.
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

    // Single-device reference step
    let (ref_loss, ref_grads) = eval(|| value_and_grad(|m| loss_fn(&m, &x_full, &y_full), &model))
        .expect("single-device reference");
    let ref_w_grad = ref_grads.w.to_vec_f32().unwrap();
    let ref_b_grad = ref_grads.b.to_vec_f32().unwrap();

    // Multi-device data-parallel step via pmap + pmean
    let replicas = replicate(&model).expect("replicate");
    let x_shards = shard_batch(&x_full).expect("shard_batch x");
    let y_shards = shard_batch(&y_full).expect("shard_batch y");

    // Verify gather_shards round-trip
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

    // All replicas must stay bit-for-bit synchronized after the update.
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
