use crate::{approx_eq, assert_close, init_cpu};
use jacobi::prelude::*;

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

#[test]
fn buffer_donation_async_dispatch_prefetch_and_autocast() -> Result<()> {
    init_cpu();
    manual_seed(101);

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

    let w0_snapshot = w0.clone();
    let (w1, b1) = step_fn.call((w0, b0))?;
    assert_close(&w1.to_vec_f32()?, &[1.9, 2.8, 3.7], 1e-5);
    assert_close(&b1.to_vec_f32()?, &[10.5, 20.5], 1e-5);
    assert_close(&w0_snapshot.to_vec_f32()?, &[1.0, 2.0, 3.0], 1e-5);

    let no_donate = jit(|x: Tensor| &x + 1.0).donate(false);
    assert!(!no_donate.mlir(&w1)?.contains("tf.aliasing_output"));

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

    // Pipelined dispatch: each call takes the previous call's (donated) outputs before that call
    // has been waited on, and a loss is read one call late.
    let step = jit(|(w, x): (Tensor, Tensor)| {
        let w2 = &w * 0.5 + &x;
        let loss = (&w2 * &w2).sum();
        (w2, loss)
    });
    let mut w = Tensor::from_f32(&[2.0, 4.0], &[2]);
    let mut in_flight: Option<(Tensor, CallCompletion)> = None;
    let mut losses = Vec::new();
    for i in 0..4 {
        let x = Tensor::from_f32(&[i as f32, 1.0], &[2]);
        let ((w2, loss), done) = step.call_async((w, x))?.outputs()?;
        w = w2;
        if let Some((prev_loss, prev_done)) = in_flight.take() {
            prev_done.wait()?;
            losses.push(prev_loss.item_f32()?);
        }
        in_flight = Some((loss, done));
    }
    let (last_loss, last_done) = in_flight.take().unwrap();
    drop(last_done);
    losses.push(last_loss.item_f32()?);
    let (mut a, mut b, mut expected) = (2.0f32, 4.0f32, Vec::new());
    for i in 0..4 {
        a = a * 0.5 + i as f32;
        b = b * 0.5 + 1.0;
        expected.push(a * a + b * b);
    }
    assert_close(&losses, &expected, 1e-5);
    assert_close(&w.to_vec_f32()?, &[a, b], 1e-5);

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
fn everyday_tensor_helpers() -> Result<()> {
    init_cpu();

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

    let b = Tensor::from_f32(&[1.0, 2.0, 0.0, 4.0], &[2, 2]).gt_scalar(0.0);
    assert_eq!(b.all().to_vec_f32()?, vec![0.0]);
    assert_eq!(b.any().to_vec_f32()?, vec![1.0]);
    assert_eq!(b.all_axis(1).to_vec_f32()?, vec![1.0, 0.0]);
    assert_eq!(b.any_axis(1).to_vec_f32()?, vec![1.0, 1.0]);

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
fn int8_and_uint8_dtypes_and_quantized_matmul() -> Result<()> {
    init_cpu();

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

    let qa = Tensor::from_i8(&[1, 2, -3, 4], &[2, 2]);
    let qb = Tensor::from_i8(&[5, -1, 2, 3], &[2, 2]);
    let acc = qa.matmul_in(&qb, Dtype::I32);
    assert_eq!(acc.dtype(), Dtype::I32);
    assert_eq!(acc.to_host()?.as_i32()?, &[9, 5, -7, 15]);

    let f = Tensor::from_f32(&[-10.0, 3.0, 42.0], &[3]);
    assert_eq!(f.to_i8().to_host()?.as_i8()?, &[-10, 3, 42]);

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
fn boolean_ops_multi_axis_indexing_and_segment_ops() -> Result<()> {
    init_cpu();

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
    // [B, T, K] x [K, N] matches the flattened 2-D product, values and gradients.
    let a3 = Tensor::from_f32(
        &(0..24).map(|i| (i as f32 * 0.37).sin()).collect::<Vec<_>>(),
        &[2, 3, 4],
    );
    let w2 = Tensor::from_f32(
        &(0..20).map(|i| (i as f32 * 0.21).cos()).collect::<Vec<_>>(),
        &[4, 5],
    );
    let r3 = Tensor::from_f32(
        &(0..30).map(|i| i as f32 * 0.1 - 1.0).collect::<Vec<_>>(),
        &[2, 3, 5],
    );
    let (l3, (ga3, gw3)) = value_and_grad(
        |(a, w): (Tensor, Tensor)| (a.matmul(&w) * &r3).sum(),
        &(a3.clone(), w2.clone()),
    );
    let (l2, (ga2, gw2)) = value_and_grad(
        |(a, w): (Tensor, Tensor)| (a.reshape(&[6, 4]).matmul(&w).reshape(&[2, 3, 5]) * &r3).sum(),
        &(a3.clone(), w2.clone()),
    );
    assert_close(&l3.to_vec_f32()?, &l2.to_vec_f32()?, 1e-5);
    assert_close(&ga3.to_vec_f32()?, &ga2.to_vec_f32()?, 1e-5);
    assert_close(&gw3.to_vec_f32()?, &gw2.to_vec_f32()?, 1e-5);
    assert_eq!(a3.matmul(&w2).shape(), vec![2, 3, 5]);
    // Optimization barriers (with and without an ordering dependency) pass values and
    // gradients through unchanged.
    let xb = Tensor::from_f32(&[1.0, -2.0, 3.0], &[3]);
    let dep = Tensor::from_f32(&[5.0, 6.0], &[2]);
    let (lb, gb) = value_and_grad(
        |x: Tensor| (x.optimization_barrier_after(&dep).optimization_barrier() * &x).sum(),
        &xb,
    );
    assert_close(&lb.to_vec_f32()?, &[14.0], 1e-6);
    assert_close(&gb.to_vec_f32()?, &[2.0, -4.0, 6.0], 1e-6);
    // Integer max / min reductions use the type's range as their identity.
    let mi = Tensor::from_i32(&[-3, 7, -9, 2, 5, -1], &[2, 3]);
    let max_min = jit(|x: Tensor| (x.max_axis(1), x.min_axis(1)));
    let (mx, mn) = max_min.call(mi)?;
    assert_close(&mx.to_f32().to_vec_f32()?, &[7.0, 5.0], 0.0);
    assert_close(&mn.to_f32().to_vec_f32()?, &[-9.0, -1.0], 0.0);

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

    let u_fn = jit(|x: Tensor| x.unique(4, -1.0));
    let u_out = u_fn.call(Tensor::from_i32(&[3, 1, 2, 1, 3], &[5]))?;
    assert_close(&u_out.to_f32().to_vec_f32()?, &[1.0, 2.0, 3.0, -1.0], 0.0);
    Ok(())
}

#[test]
fn precision_controls_einsum_in_adamw_mask_and_wsd() -> Result<()> {
    init_cpu();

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

    assert_close(&lin.w.to_vec_f32()?, &[0.95; 4], 1e-5);
    assert_close(&lin.b.to_vec_f32()?, &[1.0, 1.0], 1e-5);

    assert!((optim::wsd_schedule(1.0, 0, 4, 20, 4, 0.1) - 0.25).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 3, 4, 20, 4, 0.1) - 1.0).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 10, 4, 20, 4, 0.1) - 1.0).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 16, 4, 20, 4, 0.1) - 1.0).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 18, 4, 20, 4, 0.1) - 0.55).abs() < 1e-9);
    assert!((optim::wsd_schedule(1.0, 20, 4, 20, 4, 0.1) - 0.1).abs() < 1e-9);
    Ok(())
}

#[test]
fn debugging_nans_print_and_memory_stats() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");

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

    let eager_nan = with_debug_nans(true, || {
        let z = Tensor::from_f32(&[0.0], &[1]);
        (&z / &z).check()
    });
    assert!(eager_nan.is_err());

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

    let a = Tensor::zeros(&[2, 3]);
    let b = Tensor::zeros(&[4, 5]);
    let err = a.matmul(&b).check().expect_err("matmul mismatch");
    let msg = err.to_string();
    assert!(
        msg.contains("tests/framework/core.rs:"),
        "missing file trace: {msg}"
    );

    let bad = jit(|(x, y): (Tensor, Tensor)| &x + &y);
    let jerr = bad
        .call((Tensor::zeros(&[2, 3]), Tensor::zeros(&[2, 4])))
        .expect_err("jit broadcast mismatch");
    let jmsg = jerr.to_string();
    assert!(
        jmsg.contains("tests/framework/core.rs:"),
        "missing jit file trace: {jmsg}"
    );

    let rerr = a.reshape(&[5, 5]).check().expect_err("reshape mismatch");
    assert!(rerr.to_string().contains("tests/framework/core.rs:"));
}

#[test]
fn lazy_eager_fusion_batches_ops_into_one_xla_call() {
    let _eng = jacobi::use_backend(Backend::Cpu).expect("cpu backend");
    sync();

    let a = Tensor::from_f32(&[1.0, -2.0, 3.0, 4.0], &[2, 2]);
    let b = Tensor::from_f32(&[0.5, 1.5, -1.0, 2.0], &[2, 2]);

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

    let zv = z.item_f32().expect("z item");
    assert_eq!(jacobi::lazy_flush_count(), before + 1);

    let expected_z = (2.5 + 0.0 + 5.0 + 10.0) / 4.0;
    let expected_y =
        (2.5f32 * 1.0).sin() + 0.0f32.sin() + (5.0f32 * 3.0).sin() + (10.0f32 * 4.0).sin();
    assert!((zv - expected_z).abs() < 1e-5, "{zv} vs {expected_z}");
    assert!((yv - expected_y).abs() < 1e-4, "{yv} vs {expected_y}");

    let pending = &a + &b;
    let f = jit(|t: Tensor| (&t * 3.0).sum());
    let out = f.call(pending).expect("jit on lazy tensor");
    let expected_jit: f32 = [1.5, -0.5, 2.0, 6.0].iter().map(|v| v * 3.0).sum();
    assert!((out.item_f32().unwrap() - expected_jit).abs() < 1e-4);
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

    eng.compile(&mlirs[0])?;
    assert_eq!(eng.compile_count(), 3, "cache hit must not recompile");
    eng.compile(&mlirs[3])?;
    assert_eq!(eng.exec_cache_len(), 3, "cache must stay bounded at 3");
    assert_eq!(eng.compile_count(), 4);

    eng.compile(&mlirs[0])?;
    assert_eq!(eng.compile_count(), 4, "MRU entry must remain cached");
    eng.compile(&mlirs[1])?;
    assert_eq!(eng.compile_count(), 5, "evicted LRU entry must recompile");
    assert_eq!(eng.exec_cache_len(), 3);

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
fn lazy_eager_varying_scalars_cap_rollback_rng_and_engine_switch() -> Result<()> {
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

    sync();
    let base = Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2]);
    let good = &base * 3.0 + 1.0;
    let bad = base.matmul(&Tensor::zeros(&[5, 5]));
    assert!(bad.check().is_err(), "bad matmul must report an error");
    assert_close(&good.to_vec_f32()?, &[7.0, 10.0, 13.0, 16.0], 1e-5);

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
fn uploads_copy_the_host_data_before_returning() -> Result<()> {
    init_cpu();
    // Uploads return before their transfers finish, so the host data may change or be freed at
    // once: every tensor keeps the values it was uploaded with.
    let mut tensors = Vec::new();
    let mut want = Vec::new();
    for i in 0..16 {
        let mut data: Vec<f32> = (0..4096).map(|j| (i * 4096 + j) as f32).collect();
        tensors.push(Tensor::from_f32_on(&data, &[64, 64], 0)?);
        want.push(data.iter().map(|&v| v as f64).sum::<f64>());
        data.iter_mut().for_each(|v| *v = -1.0);
        drop(data);
    }
    for (t, w) in tensors.iter().zip(&want) {
        let got = t.to_f64().sum().item_f64()?;
        assert!(
            (got - w).abs() < 1e-6 * w.abs().max(1.0),
            "{got} against {w}"
        );
    }
    Ok(())
}

#[test]
fn calls_return_while_running_and_chain_in_order() -> Result<()> {
    init_cpu();
    // Calls return their outputs before the device finishes them; each call reads the previous
    // one's donated output, far more calls than are held in flight at once.
    let step = jit(|x: Tensor| &x * 0.5 + 1.0);
    let mut x = Tensor::from_f32(&[0.0; 4096], &[64, 64]);
    let mut want = 0.0f64;
    for _ in 0..40 {
        x = step.call(x)?;
        want = want * 0.5 + 1.0;
    }
    assert_eq!(step.donation_copies(), 0);
    let got = x.to_vec_f32()?;
    assert!(
        got.iter().all(|&v| (v as f64 - want).abs() < 1e-6),
        "{} against {want}",
        got[0]
    );
    jacobi::default_engine()?.synchronize()?;
    Ok(())
}

#[test]
fn a_call_reading_a_tensor_leaves_it_free_to_donate() -> Result<()> {
    init_cpu();
    // The first call reads `w` without taking it; the second takes it. Returning before the
    // first finishes must not keep `w` from being donated (no copy).
    let read = jit(|w: Tensor| w.sum()).donate(false);
    let take = jit(|w: Tensor| &w + 1.0).donate_strict(true);
    let w = Tensor::from_f32(&[2.0; 4096], &[64, 64]);
    let total = read.call(w.clone())?;
    let w = take.call(w)?;
    assert_eq!(take.donation_copies(), 0);
    approx_eq(total.item_f32()?, 8192.0, 1e-3);
    approx_eq(w.sum().item_f32()?, 12288.0, 1e-3);
    Ok(())
}

#[test]
fn owned_uploads_are_read_in_place_until_their_transfers_finish() -> Result<()> {
    init_cpu();
    // Each upload hands its host data to the engine and returns at once; a computation queued
    // before the next upload is still reading the earlier tensors.
    let step = jit(|(x, y): (Tensor, Tensor)| &x * 2.0 + &y);
    let n = 1 << 16;
    let mut acc = Tensor::from_f32(&vec![0.0; n], &[n]);
    let mut want = vec![0.0f32; n];
    // 16 doublings of values under 101 stay exact in f32.
    for i in 0..16 {
        let data: Vec<f32> = (0..n).map(|j| ((i * 7 + j) % 101) as f32).collect();
        for (w, d) in want.iter_mut().zip(&data) {
            *w = *w * 2.0 + d;
        }
        let y = Tensor::from_host_owned_on(HostTensor::from_f32(data, vec![n])?, 0)?;
        acc = step.call((acc, y))?;
    }
    assert_eq!(acc.to_vec_f32()?, want);
    jacobi::default_engine()?.synchronize()?;
    Ok(())
}

#[test]
fn recycled_buffers_reuse_finished_owned_uploads_and_come_back_zeroed() -> Result<()> {
    init_cpu();
    // Each buffer goes to an owned upload and is read back (so its transfer is done); the upload
    // after it hands its memory back, and a later `recycled_bf16` of that length reuses it.
    let n = (1 << 16) + 3;
    let mut seen = std::collections::HashSet::new();
    for i in 0..8 {
        let mut data = jacobi::recycled_bf16(n);
        assert!(data.len() == n && data.iter().all(|&b| b == 0));
        seen.insert(data.as_ptr() as usize);
        let v = i as f32 + 1.0;
        data.fill(jacobi::runtime::f32_to_bf16(v));
        let t = Tensor::from_host_owned_on(HostTensor::from_bf16(data, vec![n])?, 0)?;
        assert_eq!(t.to_vec_f32()?, vec![v; n]);
    }

    assert!(
        seen.len() < 8,
        "no buffer was reused: {} distinct",
        seen.len()
    );
    jacobi::default_engine()?.synchronize()?;
    Ok(())
}

#[test]
fn direct_device_upload_half_and_module_to_device() -> Result<()> {
    init_cpu();
    let host = HostTensor::from_f32(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2])?;
    let t_host = Tensor::from_host_on(&host, 0)?;
    assert_eq!(t_host.device_index()?, 0);
    assert_close(&t_host.to_vec_f32()?, &[1.0, 2.0, 3.0, 4.0], 1e-6);

    let t_f32 = Tensor::from_f32_on(&[5.0, 6.0], &[2], 0)?;
    assert_close(&t_f32.to_vec_f32()?, &[5.0, 6.0], 1e-6);

    // IEEE-754 binary16 bit patterns for [1.0, -2.5, 0.5, 4.0]
    let f16_bits: [u16; 4] = [0x3c00, 0xc100, 0x3800, 0x4400];
    let t_f16 = Tensor::from_f16(&f16_bits, &[2, 2])?;
    assert_eq!(t_f16.dtype(), Dtype::F16);
    assert_close(&t_f16.to_f32().to_vec_f32()?, &[1.0, -2.5, 0.5, 4.0], 1e-3);

    let t_f16_on = Tensor::from_f16_on(&f16_bits, &[4], 0)?;
    assert_eq!(t_f16_on.dtype(), Dtype::F16);
    assert_eq!(t_f16_on.device_index()?, 0);
    assert_close(
        &t_f16_on.to_f32().to_vec_f32()?,
        &[1.0, -2.5, 0.5, 4.0],
        1e-3,
    );

    let bf16_bits: Vec<u16> = [1.5f32, -3.0, 0.25, 8.0]
        .iter()
        .map(|&v| (v.to_bits() >> 16) as u16)
        .collect();
    let t_bf16 = Tensor::from_bf16(&bf16_bits, &[2, 2])?;
    assert_eq!(t_bf16.dtype(), Dtype::BF16);
    assert_close(
        &t_bf16.to_f32().to_vec_f32()?,
        &[1.5, -3.0, 0.25, 8.0],
        1e-2,
    );

    let t_bf16_on = Tensor::from_bf16_on(&bf16_bits, &[4], 0)?;
    assert_eq!(t_bf16_on.dtype(), Dtype::BF16);
    assert_close(
        &t_bf16_on.to_f32().to_vec_f32()?,
        &[1.5, -3.0, 0.25, 8.0],
        1e-2,
    );

    let t_i16 = Tensor::from_i16_on(&[-10, 0, 42], &[3], 0)?;
    assert_eq!(t_i16.dtype(), Dtype::I16);
    assert_close(&t_i16.to_f32().to_vec_f32()?, &[-10.0, 0.0, 42.0], 1e-6);

    let t_u8 = Tensor::from_u8_on(&[1, 128, 255], &[3], 0)?;
    assert_eq!(t_u8.dtype(), Dtype::U8);
    assert_close(&t_u8.to_f32().to_vec_f32()?, &[1.0, 128.0, 255.0], 1e-6);

    let t_bool = Tensor::from_bool_on(&[true, false, true], &[3], 0)?;
    assert_eq!(t_bool.dtype(), Dtype::I1);
    assert_close(&t_bool.to_f32().to_vec_f32()?, &[1.0, 0.0, 1.0], 1e-6);

    let pair = (
        Tensor::from_f32(&[1.0, 2.0], &[2]),
        Tensor::from_i32(&[3, 4], &[2]),
    );
    let moved = pair.to_device(0)?;
    assert_eq!(moved.0.device_index()?, 0);
    assert_eq!(moved.1.device_index()?, 0);
    let moved_free = to_device(&pair, 0)?;
    assert_close(&moved_free.0.to_vec_f32()?, &[1.0, 2.0], 1e-6);
    Ok(())
}

#[test]
fn host_constructors_upload_to_the_device_of_on_device() -> Result<()> {
    init_cpu();
    assert_eq!(jacobi::upload_device(), 0);
    let nested = jacobi::on_device(3, || {
        let inner = jacobi::on_device(5, jacobi::upload_device);
        (jacobi::upload_device(), inner)
    });
    assert_eq!(nested, (3, 5));
    assert_eq!(jacobi::upload_device(), 0);
    let panicked = std::panic::catch_unwind(|| {
        jacobi::on_device(2, || -> usize {
            std::panic::resume_unwind(Box::new("inside"))
        })
    });
    assert!(panicked.is_err());
    assert_eq!(jacobi::upload_device(), 0, "restored after a panic");

    let last = num_devices()? - 1;
    let (ids, mask, x, host) = jacobi::on_device(last, || {
        (
            Tensor::from_i32(&[1, 2, 3], &[3]),
            Tensor::from_bool(&[true, false], &[2]),
            Tensor::scalar(2.5),
            Tensor::from_host(&HostTensor::from_f32(vec![4.0, 5.0], vec![2]).unwrap()),
        )
    });
    for t in [&ids, &mask, &x, &host] {
        assert_eq!(t.device_index()?, last);
    }
    assert_eq!(ids.to_vec_i32()?, vec![1, 2, 3]);
    assert_eq!(mask.to_vec_f64()?, vec![1.0, 0.0]);
    assert_close(&x.to_vec_f32()?, &[2.5], 1e-6);
    assert_close(&host.to_vec_f32()?, &[4.0, 5.0], 1e-6);
    assert_eq!(Tensor::from_i32(&[7], &[1]).device_index()?, 0);
    Ok(())
}

#[test]
fn take_axis_and_argsort_stable() -> Result<()> {
    init_cpu();
    let x = Tensor::arange(0.0, 24.0, 1.0).reshape(&[2, 3, 4]);

    let idx1 = Tensor::from_i32(&[2, 0], &[2]);
    let y1 = x.take_axis(&idx1, 1);
    assert_eq!(y1.shape(), vec![2, 2, 4]);
    assert_close(
        &y1.to_vec_f32()?,
        &[
            8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0, 20.0, 21.0, 22.0, 23.0, 12.0, 13.0, 14.0,
            15.0,
        ],
        1e-6,
    );

    let idx2 = Tensor::from_i32(&[3, 1, 1, 0], &[2, 2]);
    let y2 = x.take_axis(&idx2, 2);
    assert_eq!(y2.shape(), vec![2, 3, 2, 2]);
    let y2v = y2.to_vec_f32()?;
    assert_close(&y2v[0..4], &[3.0, 1.0, 1.0, 0.0], 1e-6);
    assert_close(&y2v[4..8], &[7.0, 5.0, 5.0, 4.0], 1e-6);

    let idx_scalar = Tensor::scalar_i32(1);
    let y_scalar = x.take_axis(&idx_scalar, 1);
    assert_eq!(y_scalar.shape(), vec![2, 4]);
    assert_close(
        &y_scalar.to_vec_f32()?,
        &[4.0, 5.0, 6.0, 7.0, 16.0, 17.0, 18.0, 19.0],
        1e-6,
    );

    let keys = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0, 2.0, 0.0], &[6]);
    let order = keys.argsort_stable();
    assert_eq!(order.to_vec_i32()?, vec![5, 1, 3, 0, 2, 4]);

    let mat = Tensor::from_f32(&[3.0, 1.0, 3.0, 1.0, 2.0, 2.0, 1.0, 2.0], &[2, 4]);
    let order2d = mat.argsort_stable_axis(1);
    assert_eq!(order2d.to_vec_i32()?, vec![1, 3, 0, 2, 2, 0, 1, 3]);
    Ok(())
}

#[test]
fn prefetcher_parallel_and_staged() {
    let pf = Prefetcher::parallel(10, 34, 4, 8, |step| {
        if step % 3 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        step * 10 + 1
    });
    let got: Vec<usize> = pf.collect();
    let expected: Vec<usize> = (10..34).map(|s| s * 10 + 1).collect();
    assert_eq!(got, expected);

    let mut early = Prefetcher::parallel(0, 1000, 3, 4, |step| step);
    assert_eq!(early.next(), Some(0));
    assert_eq!(early.next(), Some(1));
    drop(early);

    let stage0: StageFactory<(usize, usize)> =
        std::sync::Arc::new(|_worker| Box::new(move |step| (0usize, step)));
    let stage1: StageFactory<(usize, usize)> =
        std::sync::Arc::new(|_worker| Box::new(move |step| (1usize, step)));
    let staged = Prefetcher::staged(vec![(0, stage0), (10, stage1)], 6, 15, 3, 6);
    let staged_out: Vec<(usize, usize)> = staged.collect();
    let expected_staged: Vec<(usize, usize)> = (6..15).map(|s| (usize::from(s >= 10), s)).collect();
    assert_eq!(staged_out, expected_staged);
}

#[test]
fn prefetcher_parallel_bounds_in_flight_window() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let release_zero = Arc::new(AtomicBool::new(false));
    let max_started = Arc::new(AtomicUsize::new(0));
    let rel_c = Arc::clone(&release_zero);
    let max_c = Arc::clone(&max_started);

    let mut pf = Prefetcher::parallel(0, 200, 4, 6, move |step| {
        max_c.fetch_max(step, Ordering::SeqCst);
        if step == 0 {
            while !rel_c.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        step
    });

    std::thread::sleep(std::time::Duration::from_millis(30));
    let observed_max = max_started.load(Ordering::SeqCst);
    assert!(
        observed_max < 6,
        "workers must not run past bounded window 6 while step 0 is stalled, saw step {observed_max}"
    );

    release_zero.store(true, Ordering::Release);
    let out: Vec<usize> = pf.by_ref().collect();
    assert_eq!(out, (0..200).collect::<Vec<_>>());
}

#[test]
fn jit_bounded_cache_clear_on_device_duplicate_and_exact_i64() -> Result<()> {
    init_cpu();

    let f = jit(|x: Tensor| &x * 2.0 + 1.0).max_cache_entries(2);
    let _ = f.call(Tensor::from_f32(&[1.0], &[1]))?;
    let _ = f.call(Tensor::from_f32(&[1.0, 2.0], &[2]))?;
    assert_eq!(f.cache_len(), 2);
    let _ = f.call(Tensor::from_f32(&[1.0, 2.0, 3.0], &[3]))?;
    assert_eq!(f.cache_len(), 2, "LRU cache must stay bounded at 2");
    let mlir = f.mlir(&Tensor::spec(&[3], Dtype::F32))?;
    assert!(mlir.contains("func.func @main"));
    f.clear_cache();
    assert_eq!(f.cache_len(), 0);

    // Non-strict donation with a live clone duplicates on-device without corrupting the clone
    let live = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3]);
    let same_dev = live.to_device(0)?;
    assert_eq!(same_dev.device_index()?, 0);
    let out = f.call(same_dev)?;
    assert_eq!(f.donation_copies(), 1);
    assert_close(&live.to_vec_f32()?, &[10.0, 20.0, 30.0], 1e-6);
    assert_close(&out.to_vec_f32()?, &[21.0, 41.0, 61.0], 1e-6);

    // Exact i64 round-trip beyond 2^53 without f64 truncation
    let big = (1i64 << 55) + 12345;
    let t_i64 = Tensor::from_i64(&[big, -big, 42], &[3]);
    assert_eq!(t_i64.to_vec_i64()?, vec![big, -big, 42]);
    assert_eq!(t_i64.to_host()?.into_vec_i64(), vec![big, -big, 42]);
    Ok(())
}

#[test]
fn dataloader_parallel_sharded_resumable_pooled_bf16_and_mmap_sync() -> Result<()> {
    use std::sync::Arc;
    init_cpu();

    let data: Arc<Vec<usize>> = Arc::new((0..25usize).collect());
    let single = DataLoader::new(Arc::clone(&data), 4, |v| v)
        .shuffle(true)
        .seed(99)
        .num_workers(1)
        .prefetch(2);
    let multi = DataLoader::new(Arc::clone(&data), 4, |v| v)
        .shuffle(true)
        .seed(99)
        .num_workers(4)
        .prefetch(4);
    let b1: Vec<Vec<usize>> = single.iter_epoch(3).collect();
    let b4: Vec<Vec<usize>> = multi.iter_epoch(3).collect();
    assert_eq!(
        b1, b4,
        "multi-worker DataLoader must match single-worker order exactly"
    );
    assert_eq!(b1.len(), single.num_batches());

    // Mid-epoch resume must match tail of full epoch exactly
    let resumed: Vec<Vec<usize>> = multi.iter_epoch_from(3, 3).collect();
    assert_eq!(resumed, b1[3..].to_vec());

    // Distributed sharding across 3 ranks covers every item once with drop_last=false
    let mut union = Vec::new();
    for rank in 0..3 {
        let sharded = DataLoader::new(Arc::clone(&data), 4, |v| v)
            .shuffle(true)
            .seed(99)
            .shard(rank, 3)
            .num_workers(2);
        let batches: Vec<Vec<usize>> = sharded.iter_epoch(1).collect();
        assert_eq!(batches.len(), sharded.num_batches());
        for batch in batches {
            union.extend(batch);
        }
    }
    union.sort_unstable();
    assert_eq!(union, (0..25usize).collect::<Vec<_>>());

    // drop_last + shard gives identical batch counts on every rank
    for rank in 0..3 {
        let sharded = DataLoader::new(Arc::clone(&data), 4, |v| v)
            .drop_last(true)
            .shard(rank, 3);
        assert_eq!(sharded.num_batches(), 2);
        assert_eq!(sharded.iter().count(), 2);
    }

    // Prefetcher::pooled recycles exact pre-allocated buffer pointers with zero reallocations
    let b_a = vec![0u32; 64];
    let b_b = vec![0u32; 64];
    let ptrs = [b_a.as_ptr() as usize, b_b.as_ptr() as usize];
    let mut step = 0u32;
    let mut pooled = Prefetcher::pooled(vec![b_a, b_b], move |buf| {
        if step >= 12 {
            return false;
        }
        buf.fill(step);
        step += 1;
        true
    });
    let mut seen = Vec::new();
    while let Some(buf) = pooled.next() {
        assert!(
            ptrs.contains(&(buf.as_ptr() as usize)),
            "pooled buffer must not reallocate"
        );
        seen.push(buf[0]);
        pooled.recycle(buf);
    }
    assert_eq!(seen, (0..12u32).collect::<Vec<_>>());

    // Early drop of pooled prefetcher exits cleanly without hanging
    let mut early = Prefetcher::pooled(vec![vec![0u8; 8], vec![0u8; 8]], |buf| {
        buf[0] = buf[0].wrapping_add(1);
        true
    });
    let first = early.next().unwrap();
    early.recycle(first);
    drop(early);

    // HostTensor BF16 / F16 zero-copy upload via Tensor::from_host
    let vals = [1.0f32, -2.5, 0.25, 3.5];
    let bf16_bits: Vec<u16> = vals
        .iter()
        .map(|&v| jacobi::runtime::f32_to_bf16(v))
        .collect();
    let h_bf16 = HostTensor::from_bf16(bf16_bits.clone(), vec![2, 2])?;
    assert_eq!(h_bf16.dtype(), Dtype::BF16);
    assert_eq!(h_bf16.as_bf16()?, bf16_bits.as_slice());
    let t_bf16 = Tensor::from_host(&h_bf16);
    assert_eq!(t_bf16.dtype(), Dtype::BF16);
    assert_close(&t_bf16.to_f32().to_vec_f32()?, &vals, 1e-2);

    // MmapFile is Send + Sync for multi-worker datasets
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<jacobi::io::mmap::MmapFile>();
    Ok(())
}
