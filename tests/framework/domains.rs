use jacobi::nn::audio::{
    CausalConv1d, ConformerConvModule, ctc_loss, hann_window, log_mel_spectrogram, mel_filterbank,
    spec_augment, stft_power,
};
use jacobi::nn::diffusion::{
    NoiseSchedule, ada_ln_zero, flow_matching_interpolate, flow_matching_loss,
    logit_normal_timesteps, modulate, patchify_2d, rope_2d, timestep_embedding, unpatchify_2d,
};
use jacobi::nn::rl::{
    RolloutKvCache, batched_rollout_loop, dpo_loss, gae_advantages, gather_token_log_probs,
    grpo_advantages, grpo_loss, kv_cache_attention, ppo_clipped_loss,
};
use jacobi::nn::{
    MoeDispatchConfig, chunked_cross_entropy, chunked_cross_entropy_tn,
    chunked_cross_entropy_with_softcap, flash_attention, flash_attention_masked,
    flash_attention_varlen, moe_swiglu_dispatch_local, scaled_dot_product_attention,
};
use jacobi::prelude::*;

use crate::{approx_eq, assert_close, init_cpu};

#[test]
fn test_flash_attention_forward_and_backward_parity() -> Result<()> {
    init_cpu();
    manual_seed(11);

    let q = randn(&[2, 4, 8, 16]);
    let k = randn(&[2, 2, 8, 16]);
    let v = randn(&[2, 2, 8, 16]);

    let k_rep = k
        .unsqueeze(2)
        .broadcast_to(&[2, 2, 2, 8, 16])
        .reshape(&[2, 4, 8, 16]);
    let v_rep = v
        .unsqueeze(2)
        .broadcast_to(&[2, 2, 2, 8, 16])
        .reshape(&[2, 4, 8, 16]);

    let cmask = nn::causal_mask(8);
    for causal in [false, true] {
        let m_opt = causal.then_some(&cmask);
        let f_out = flash_attention(&q, &k, &v, causal, None);
        let ref_out = scaled_dot_product_attention(&q, &k_rep, &v_rep, m_opt);
        assert_close(&f_out.to_vec_f32()?, &ref_out.to_vec_f32()?, 1e-4);

        let w = randn(&[2, 4, 8, 16]);
        let (fl, (fgq, fgk, fgv)) = value_and_grad(
            |(qi, ki, vi): (Tensor, Tensor, Tensor)| {
                (flash_attention(&qi, &ki, &vi, causal, None) * &w).sum()
            },
            &(q.clone(), k.clone(), v.clone()),
        );
        let (rl, (rgq, rgk, rgv)) = value_and_grad(
            |(qi, ki, vi): (Tensor, Tensor, Tensor)| {
                let kr = ki
                    .unsqueeze(2)
                    .broadcast_to(&[2, 2, 2, 8, 16])
                    .reshape(&[2, 4, 8, 16]);
                let vr = vi
                    .unsqueeze(2)
                    .broadcast_to(&[2, 2, 2, 8, 16])
                    .reshape(&[2, 4, 8, 16]);
                (scaled_dot_product_attention(&qi, &kr, &vr, m_opt) * &w).sum()
            },
            &(q.clone(), k.clone(), v.clone()),
        );
        approx_eq(fl.item()?, rl.item()?, 1e-3);
        assert_close(&fgq.to_vec_f32()?, &rgq.to_vec_f32()?, 1e-3);
        assert_close(&fgk.to_vec_f32()?, &rgk.to_vec_f32()?, 1e-3);
        assert_close(&fgv.to_vec_f32()?, &rgv.to_vec_f32()?, 1e-3);
    }

    let v_asym = randn(&[2, 2, 8, 24]);
    let mask = Tensor::ones(&[2, 1, 8, 8]).to_dtype(Dtype::I1);
    let asym_out = flash_attention_masked(&q, &k, &v_asym, Some(&mask), None, None, None);
    assert_eq!(asym_out.shape(), vec![2, 4, 8, 24]);
    let seq_lens = Tensor::from_i32(&[6, 8], &[2]);
    let var_out = flash_attention_varlen(&q, &k, &v, &seq_lens, &seq_lens, true, None);
    assert_eq!(var_out.shape(), vec![2, 4, 8, 16]);
    assert!(var_out.to_vec_f32()?.iter().all(|x| x.is_finite()));
    Ok(())
}

#[test]
fn test_moe_swiglu_dispatch_local_forward_and_backward() -> Result<()> {
    init_cpu();
    manual_seed(23);

    let (t, d, inter, e, k) = (8usize, 16usize, 32usize, 4usize, 2usize);
    let x = randn(&[t, d]);
    let router_logits = randn(&[t, e]);
    let (top_vals, top_idx) = router_logits.top_k_axis(k, 1);
    let weights = nn::softmax(&top_vals);
    let w_gate = randn(&[e, d, inter]) * 0.1;
    let w_up = randn(&[e, d, inter]) * 0.1;
    let w_down = randn(&[e, inter, d]) * 0.1;

    let cfg = MoeDispatchConfig::default().capacity_factor(2.0);
    let out = moe_swiglu_dispatch_local(
        &x, &top_idx, &weights, &w_gate, &w_up, &w_down, e, 1, None, cfg,
    );
    assert_eq!(out.shape(), vec![t, d]);

    let mut expected = Tensor::zeros(&[t, d]);
    for exp_id in 0..e {
        let wg_e = w_gate.slice_axis(0, exp_id, exp_id + 1).squeeze(0);
        let wu_e = w_up.slice_axis(0, exp_id, exp_id + 1).squeeze(0);
        let wd_e = w_down.slice_axis(0, exp_id, exp_id + 1).squeeze(0);
        let gate = x.matmul(&wg_e);
        let up = x.matmul(&wu_e);
        let h = nn::swiglu(&gate, &up).matmul(&wd_e);
        let mask = top_idx
            .eq_tensor(&Tensor::scalar_i32(exp_id as i32))
            .where_scalars(1.0, 0.0);
        let w_sum = (&weights * &mask).sum_axis(1).unsqueeze(1);
        expected = expected + h * w_sum;
    }
    assert_close(&out.to_vec_f32()?, &expected.to_vec_f32()?, 1e-3);

    let target = randn(&[t, d]);
    let (loss, (gx, gw, gwg, gwu, gwd)) = value_and_grad(
        |(xi, wi, wgi, wui, wdi): (Tensor, Tensor, Tensor, Tensor, Tensor)| {
            let y =
                moe_swiglu_dispatch_local(&xi, &top_idx, &wi, &wgi, &wui, &wdi, e, 1, None, cfg);
            nn::mse_loss(&y, &target)
        },
        &(
            x.clone(),
            weights.clone(),
            w_gate.clone(),
            w_up.clone(),
            w_down.clone(),
        ),
    );
    assert!(loss.item()?.is_finite());
    assert!(gx.abs().sum().item()? > 0.0);
    assert!(gw.abs().sum().item()? > 0.0);
    assert!(gwg.abs().sum().item()? > 0.0);
    assert!(gwu.abs().sum().item()? > 0.0);
    assert!(gwd.abs().sum().item()? > 0.0);
    Ok(())
}

#[test]
fn test_fp8_master_weights_converge_under_small_lr() -> Result<()> {
    init_cpu();
    manual_seed(31);

    let x = randn(&[16, 16]);
    let target = x.matmul(&randn(&[16, 16])) * 0.5;
    let mut w = (randn(&[16, 16]) * 0.25).to_fp8_e4m3();
    let mut opt = AdamW::new(&w, 1e-3).weight_decay(0.0);

    let init_loss = nn::mse_loss(&x.matmul(&w.to_f32()), &target).item()?;
    for _ in 0..80 {
        let (_, g) = value_and_grad(
            |wi: Tensor| nn::mse_loss(&x.matmul(&wi.to_f32()), &target),
            &w,
        );
        opt.step(&mut w, &g);
    }
    let final_loss = nn::mse_loss(&x.matmul(&w.to_f32()), &target).item()?;
    assert!(
        final_loss < init_loss * 0.85,
        "FP8 AdamW with FP32 master weights should converge under small lr: init={init_loss}, final={final_loss}"
    );
    assert_eq!(w.dtype(), Dtype::F8E4M3FN);

    let mut w2 = (randn(&[16, 16]) * 0.25).to_fp8_e4m3();
    let mut eff = EfficientAdamW::new(&w2, 1e-3, 4).weight_decay(0.0);
    let init2 = nn::mse_loss(&x.matmul(&w2.to_f32()), &target).item()?;
    for _ in 0..80 {
        let (_, g) = eff.value_and_grad(
            |wi: Tensor| nn::mse_loss(&x.matmul(&wi.to_f32()), &target),
            &w2,
        );
        eff.step(&mut w2, &g);
    }
    let final2 = nn::mse_loss(&x.matmul(&w2.to_f32()), &target).item()?;
    assert!(
        final2 < init2 * 0.9,
        "FP8 EfficientAdamW with FP32 master weights should converge under small lr: init={init2}, final={final2}"
    );
    Ok(())
}

#[test]
fn test_jit_donate_strict_detects_live_clones() -> Result<()> {
    init_cpu();

    let strict_fn = jit(|x: Tensor| &x + 1.0).donate(true).donate_strict(true);
    let x = Tensor::ones(&[4, 4]);
    let live_clone = x.clone();
    let err = strict_fn.call(x);
    assert!(
        err.is_err(),
        "donate_strict(true) must error when another clone is still live"
    );
    drop(live_clone);

    let unique = Tensor::ones(&[4, 4]);
    let out = strict_fn.call(unique)?;
    assert_eq!(strict_fn.donation_copies(), 0);
    approx_eq(out.mean().item()?, 2.0, 1e-5);

    let soft_fn = jit(|x: Tensor| &x + 1.0).donate(true).donate_strict(false);
    let y = Tensor::ones(&[4, 4]);
    let keep = y.clone();
    let out2 = soft_fn.call(y)?;
    assert_eq!(soft_fn.donation_copies(), 1);
    approx_eq(out2.mean().item()?, 2.0, 1e-5);
    drop(keep);
    Ok(())
}

#[test]
fn test_chunked_cross_entropy_matches_dense() -> Result<()> {
    init_cpu();
    manual_seed(41);

    let h = randn(&[2, 10, 16]);
    let w = randn(&[16, 32]) * 0.2;
    let w_tn = w.transpose();
    let targets = randint(0, 32, &[2, 10]);

    let dense_logits = h.reshape(&[20, 16]).matmul(&w);
    let ref_ce = nn::cross_entropy(&dense_logits, &targets.reshape(&[20])).item()?;
    let chunk_ce = chunked_cross_entropy(&h, &w, &targets, 6).item()?;
    let chunk_tn = chunked_cross_entropy_tn(&h, &w_tn, &targets, 6, None).item()?;
    approx_eq(chunk_ce, ref_ce, 1e-5);
    approx_eq(chunk_tn, ref_ce, 1e-5);

    let cap_logits = nn::softcap(&dense_logits, 5.0);
    let ref_cap = nn::cross_entropy(&cap_logits, &targets.reshape(&[20])).item()?;
    let chunk_cap = chunked_cross_entropy_with_softcap(&h, &w, &targets, 7, Some(5.0)).item()?;
    let chunk_cap_tn = chunked_cross_entropy_tn(&h, &w_tn, &targets, 7, Some(5.0)).item()?;
    approx_eq(chunk_cap, ref_cap, 1e-5);
    approx_eq(chunk_cap_tn, ref_cap, 1e-5);
    Ok(())
}

#[test]
fn test_rl_rollout_kv_cache_and_objectives() -> Result<()> {
    init_cpu();
    manual_seed(53);

    let (l, b, h_q, h_kv, s_max, d) = (2usize, 2usize, 4usize, 2usize, 12usize, 8usize);
    let cache = RolloutKvCache::new(l, b, h_kv, s_max, d, Dtype::F32);
    let k0 = randn(&[b, h_kv, 4, d]);
    let v0 = randn(&[b, h_kv, 4, d]);
    let q0 = randn(&[b, h_q, 4, d]);
    let pos0 = Tensor::scalar_i32(0);
    let l0 = Tensor::scalar_i32(0);

    let (cache1, k_full, v_full) = cache.update_layer(&l0, &k0, &v0, &pos0);
    let cached_attn = kv_cache_attention(&q0, &k_full, &v_full, &pos0);
    let ref_attn = flash_attention(&q0, &k0, &v0, true, None);
    assert_close(&cached_attn.to_vec_f32()?, &ref_attn.to_vec_f32()?, 1e-4);

    let grouped = cache1.repeat_for_group(3);
    assert_eq!(grouped.k.shape(), vec![l, b * 3, h_kv, s_max, d]);
    let gathered = grouped.gather_batch(&Tensor::from_i32(&[0, 3, 5], &[3]));
    assert_eq!(gathered.k.shape(), vec![l, 3, h_kv, s_max, d]);
    assert_eq!(gathered.reset().k.abs().sum().item()?, 0.0);

    let (toks, lps, _) = batched_rollout_loop(
        5,
        Tensor::from_i32(&[1, 2], &[2, 1]),
        cache1,
        Tensor::scalar_i32(4),
        |tok, _pos, c| {
            let next = tok + Tensor::scalar_i32(1);
            let lp = Tensor::full(&[2, 1], -0.5, Dtype::F32);
            (next, lp, c)
        },
    );
    assert_eq!(toks.shape(), vec![2, 5]);
    assert_eq!(lps.shape(), vec![2, 5]);
    assert_eq!(toks.to_vec_i32()?, vec![2, 3, 4, 5, 6, 3, 4, 5, 6, 7]);

    let rewards = Tensor::from_f32(&[1.0, 3.0, 2.0, 2.0], &[4]);
    let adv = grpo_advantages(&rewards, 2, 1e-6).to_vec_f32()?;
    assert!(adv[0] < -0.9 && adv[1] > 0.9);
    approx_eq(adv[2], 0.0, 1e-5);

    let logits = randn(&[4, 5, 16]);
    let actions = randint(0, 16, &[4, 5]);
    let old_lp = gather_token_log_probs(&logits, &actions).detach();
    let ref_lp = (&old_lp - 0.1).detach();
    let adv_col = Tensor::from_f32(&[-1.0, 1.0, 0.5, -0.5], &[4, 1]);
    let mask = Tensor::ones(&[4, 5]);

    let (p_loss, g_logits) = value_and_grad(
        |lg: Tensor| {
            let pi = gather_token_log_probs(&lg, &actions);
            ppo_clipped_loss(&pi, &old_lp, &adv_col, Some(&mask), 0.2)
        },
        &logits,
    );
    assert!(p_loss.item()?.is_finite());
    assert!(g_logits.abs().sum().item()? > 0.0);

    let (g_loss, g_logits2) = value_and_grad(
        |lg: Tensor| {
            let pi = gather_token_log_probs(&lg, &actions);
            grpo_loss(&pi, &old_lp, &ref_lp, &adv_col, Some(&mask), 0.2, 0.05)
        },
        &logits,
    );
    assert!(g_loss.item()?.is_finite());
    assert!(g_logits2.abs().sum().item()? > 0.0);

    let (gae, rets) = gae_advantages(
        &Tensor::from_f32(&[1.0, 1.0, 1.0], &[1, 3]),
        &Tensor::from_f32(&[0.5, 0.5, 0.5], &[1, 3]),
        &Tensor::from_f32(&[0.0, 0.0, 1.0], &[1, 3]),
        &Tensor::from_f32(&[0.0], &[1]),
        0.99,
        0.95,
    );
    assert_eq!(gae.shape(), vec![1, 3]);
    assert_eq!(rets.shape(), vec![1, 3]);
    assert!(gae.to_vec_f32()?.iter().all(|v| v.is_finite() && *v > 0.0));

    let dl = dpo_loss(
        &Tensor::from_f32(&[-1.0, -0.8], &[2]),
        &Tensor::from_f32(&[-2.0, -1.5], &[2]),
        &Tensor::from_f32(&[-1.2, -1.0], &[2]),
        &Tensor::from_f32(&[-1.8, -1.4], &[2]),
        0.1,
    );
    assert!(dl.item()?.is_finite() && dl.item()? > 0.0);
    Ok(())
}

#[test]
fn test_diffusion_primitives_and_flow_matching() -> Result<()> {
    init_cpu();
    manual_seed(61);

    let t = logit_normal_timesteps(4, 0.0, 1.0);
    let t_vals = t.to_vec_f32()?;
    assert!(t_vals.iter().all(|&v| v > 0.0 && v < 1.0));

    let temb = timestep_embedding(&t, 32, 10000.0);
    assert_eq!(temb.shape(), vec![4, 32]);

    let img = randn(&[2, 3, 16, 16]);
    let patches = patchify_2d(&img, 4);
    assert_eq!(patches.shape(), vec![2, 16, 48]);
    let restored = unpatchify_2d(&patches, 4, 16, 16, 3);
    assert_close(&restored.to_vec_f32()?, &img.to_vec_f32()?, 1e-6);

    let q2d = randn(&[2, 4, 16, 16]);
    let rot = rope_2d(&q2d, 4, 4, 10000.0);
    assert_eq!(rot.shape(), vec![2, 4, 16, 16]);
    let orig_norm = (&q2d * &q2d).sum_axis(3).to_vec_f32()?;
    let rot_norm = (&rot * &rot).sum_axis(3).to_vec_f32()?;
    assert_close(&rot_norm, &orig_norm, 1e-4);

    let x = randn(&[2, 16, 32]);
    let shift = randn(&[2, 32]);
    let scale = randn(&[2, 32]);
    let gate = randn(&[2, 32]);
    let m = modulate(&x, &shift, &scale);
    assert_eq!(m.shape(), vec![2, 16, 32]);
    let y = ada_ln_zero(&x, &x, &shift, &scale, &gate, |h| h * 0.5);
    assert_eq!(y.shape(), vec![2, 16, 32]);

    let x0 = randn(&[4, 3, 8, 8]);
    let x1 = randn(&[4, 3, 8, 8]);
    let xt = flow_matching_interpolate(&x0, &x1, &t);
    assert_eq!(xt.shape(), vec![4, 3, 8, 8]);
    let (fm_loss, g_v) = value_and_grad(|vp: Tensor| flow_matching_loss(&vp, &x0, &x1, None), &xt);
    assert!(fm_loss.item()?.is_finite());
    assert!(g_v.abs().sum().item()? > 0.0);

    let lin = NoiseSchedule::linear(100, 1e-4, 0.02);
    let cos = NoiseSchedule::cosine(100, 0.008);
    let ts = Tensor::from_i32(&[0, 25, 50, 99], &[4]);
    let q_lin = lin.q_sample(&x1, &ts, &x0);
    let v_cos = cos.v_target(&x1, &ts, &x0);
    assert_eq!(q_lin.shape(), x1.shape());
    assert_eq!(v_cos.shape(), x1.shape());
    Ok(())
}

#[test]
fn test_speech_audio_primitives_and_ctc_loss() -> Result<()> {
    init_cpu();
    manual_seed(71);

    let win = hann_window(64);
    assert_eq!(win.shape(), vec![64]);
    let fb = mel_filterbank(64, 16, 16000.0, 0.0, 8000.0);
    assert_eq!(fb.shape(), vec![33, 16]);

    let wav = randn(&[2, 256]);
    let power = stft_power(&wav, 64, 32);
    assert_eq!(power.shape(), vec![2, 7, 33]);
    let mel = log_mel_spectrogram(&wav, 64, 32, 16, 16000.0, 0.0, 8000.0, 1e-6);
    assert_eq!(mel.shape(), vec![2, 7, 16]);
    assert!(mel.to_vec_f32()?.iter().all(|v| v.is_finite()));

    let aug = spec_augment(&mel, 4, 2, 1, 1);
    assert_eq!(aug.shape(), mel.shape());

    let cc = CausalConv1d::new(8, 8, 5, 1);
    let seq_a = randn(&[1, 12, 8]);
    let mut seq_b_vec = seq_a.to_vec_f32()?;
    for v in seq_b_vec.iter_mut().skip(6 * 8) {
        *v += 10.0;
    }
    let seq_b = Tensor::from_f32(&seq_b_vec, &[1, 12, 8]);
    let out_a = cc.forward(&seq_a).slice_axis(1, 0, 6).to_vec_f32()?;
    let out_b = cc.forward(&seq_b).slice_axis(1, 0, 6).to_vec_f32()?;
    assert_close(&out_a, &out_b, 1e-5);

    let conf = ConformerConvModule::new(16, 5, true);
    let (cl, gc) = value_and_grad(
        |m: ConformerConvModule| m.forward(&mel).powf(2.0).mean(),
        &conf,
    );
    assert!(cl.item()?.is_finite());
    assert!(gc.dw_conv.kernel.abs().sum().item()? > 0.0);

    let logits = randn(&[2, 8, 6]);
    let targets = Tensor::from_i32(&[1, 2, 2, 3, 1, 4], &[2, 3]);
    let in_lens = Tensor::from_i32(&[8, 7], &[2]);
    let tgt_lens = Tensor::from_i32(&[3, 2], &[2]);
    let (loss, g_lg) = value_and_grad(
        |lg: Tensor| {
            let lp = nn::log_softmax_axis(&lg, 2);
            ctc_loss(&lp, &targets, &in_lens, &tgt_lens, 0)
        },
        &logits,
    );
    let lv = loss.item()?;
    assert!(lv.is_finite() && lv > 0.0, "ctc_loss invalid: {lv}");
    assert!(g_lg.abs().sum().item()? > 0.0);
    Ok(())
}

#[test]
fn test_fp8_modes_across_optimizers_and_accounting() -> Result<()> {
    init_cpu();
    manual_seed(97);

    let x = randn(&[16, 16]);
    let target = x.matmul(&randn(&[16, 16])) * 0.5;

    for mode in [
        Fp8UpdateMode::MasterF32,
        Fp8UpdateMode::MasterBf16,
        Fp8UpdateMode::StochasticRounding,
    ] {
        let mut w_sgd = (randn(&[16, 16]) * 0.25).to_fp8_e4m3();
        let mut sgd = Sgd::with_fp8_mode(&w_sgd, 2e-2, 0.9, mode);
        let l0 = nn::mse_loss(&x.matmul(&w_sgd.to_f32()), &target).item()?;
        for _ in 0..40 {
            let (_, g) = value_and_grad(
                |wi: Tensor| nn::mse_loss(&x.matmul(&wi.to_f32()), &target),
                &w_sgd,
            );
            sgd.step(&mut w_sgd, &g);
        }
        let l1 = nn::mse_loss(&x.matmul(&w_sgd.to_f32()), &target).item()?;
        assert_eq!(w_sgd.dtype(), Dtype::F8E4M3FN);
        assert!(l1 < l0, "Sgd {:?} did not improve: {l0} -> {l1}", mode);

        let mut w_rms = (randn(&[16, 16]) * 0.25).to_fp8_e4m3();
        let mut rms = RMSprop::with_fp8_mode(&w_rms, 5e-3, 0.0, mode);
        let r0 = nn::mse_loss(&x.matmul(&w_rms.to_f32()), &target).item()?;
        for _ in 0..40 {
            let (_, g) = value_and_grad(
                |wi: Tensor| nn::mse_loss(&x.matmul(&wi.to_f32()), &target),
                &w_rms,
            );
            rms.step(&mut w_rms, &g);
        }
        let r1 = nn::mse_loss(&x.matmul(&w_rms.to_f32()), &target).item()?;
        assert_eq!(w_rms.dtype(), Dtype::F8E4M3FN);
        assert!(r1 < r0, "RMSprop {:?} did not improve: {r0} -> {r1}", mode);

        let w_eff = (randn(&[32, 32]) * 0.25).to_fp8_e4m3();
        let eff = EfficientAdamW::with_fp8_mode(&w_eff, 1e-3, 4, mode);
        let dense_total = EfficientAdamW::dense_adamw_bytes_for_mode(&w_eff, mode);
        let dense_mom = EfficientAdamW::dense_adamw_bytes(&w_eff);
        assert!(eff.state_bytes() < dense_total);
        assert!(eff.moment_state_bytes() < dense_mom);
        assert_eq!(
            eff.state_bytes() - eff.moment_state_bytes(),
            w_eff.numel() * mode.master_bytes_per_param()
        );
        assert!(eff.compression_ratio(&w_eff) > 1.0);
        assert!(eff.moment_compression_ratio(&w_eff) > 1.0);
    }

    let mut w_muon = (randn(&[16, 16]) * 0.25).to_fp8_e4m3();
    let mut muon = Muon::with_fp8_mode(&w_muon, 5e-3, Fp8UpdateMode::StochasticRounding);
    let m0 = nn::mse_loss(&x.matmul(&w_muon.to_f32()), &target).item()?;
    for _ in 0..30 {
        let (_, g) = value_and_grad(
            |wi: Tensor| nn::mse_loss(&x.matmul(&wi.to_f32()), &target),
            &w_muon,
        );
        muon.step(&mut w_muon, &g);
    }
    let m1 = nn::mse_loss(&x.matmul(&w_muon.to_f32()), &target).item()?;
    assert_eq!(w_muon.dtype(), Dtype::F8E4M3FN);
    assert!(m1 < m0, "Muon SR did not improve: {m0} -> {m1}");
    Ok(())
}

#[test]
fn test_stochastic_round_unbiased_at_powers_of_two_and_grid_points() -> Result<()> {
    init_cpu();
    manual_seed(2026);

    // Exact grid points (including powers of two, subnormals, zero, and max_finite) must NEVER drift.
    let e4m3_exact = [
        0.0f32,
        1.0 / 512.0,
        1.0 / 64.0,
        0.25,
        0.5,
        1.0,
        -1.0,
        1.5,
        2.0,
        -2.0,
        4.0,
        16.0,
        256.0,
        448.0,
        -448.0,
    ];
    for &val in &e4m3_exact {
        let xs = Tensor::full(&[4096], val as f64, Dtype::F32);
        let ys = stochastic_round(&xs, Dtype::F8E4M3FN)
            .to_f32()
            .to_vec_f32()?;
        assert!(
            ys.iter().all(|&y| y == val),
            "exact F8E4M3FN grid point {val} drifted under stochastic_round (min={}, max={})",
            ys.iter().copied().fold(f32::INFINITY, f32::min),
            ys.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        );
    }

    for &(dt, vals) in &[
        (
            Dtype::F8E5M2,
            &[
                0.0f32,
                1.0 / 65536.0,
                1.0 / 16384.0,
                1.0,
                -1.0,
                2.0,
                32768.0,
                57344.0,
            ][..],
        ),
        (
            Dtype::F4E2M1FN,
            &[0.0f32, 0.5, -0.5, 1.0, -1.0, 1.5, 2.0, 4.0, 6.0, -6.0][..],
        ),
    ] {
        for &val in vals {
            let xs = Tensor::full(&[2048], val as f64, Dtype::F32);
            let ys = stochastic_round(&xs, dt).to_f32().to_vec_f32()?;
            assert!(
                ys.iter().all(|&y| y == val),
                "exact {:?} grid point {val} drifted under stochastic_round",
                dt
            );
        }
    }

    // Off-grid values right below/above powers of two and in subnormals must be unbiased and
    // bracketed strictly by their two adjacent grid points [lo, hi].
    let cases: &[(Dtype, f32, f32, f32, f32)] = &[
        (Dtype::F8E4M3FN, 0.96875, 0.9375, 1.0, 2e-3),
        (Dtype::F8E4M3FN, 0.99, 0.9375, 1.0, 2e-3),
        (Dtype::F8E4M3FN, -0.99, -1.0, -0.9375, 2e-3),
        (Dtype::F8E4M3FN, 1.03125, 1.0, 1.125, 2e-3),
        (Dtype::F8E4M3FN, 1.01, 1.0, 1.125, 2e-3),
        (Dtype::F8E4M3FN, 0.0005, 0.0, 1.0 / 512.0, 2e-4),
        (Dtype::F8E5M2, 0.9, 0.875, 1.0, 3e-3),
        (Dtype::F8E5M2, 1.1, 1.0, 1.25, 3e-3),
        (Dtype::F4E2M1FN, 0.75, 0.5, 1.0, 5e-3),
        (Dtype::F4E2M1FN, 1.25, 1.0, 1.5, 5e-3),
    ];
    for &(dt, target, lo, hi, tol) in cases {
        let n = 65_536usize;
        let xs = Tensor::full(&[n], target as f64, Dtype::F32);
        let ys = stochastic_round(&xs, dt).to_f32().to_vec_f32()?;
        assert!(
            ys.iter().all(|&y| y == lo || y == hi),
            "{:?} target={target} produced out-of-bracket value outside [{lo}, {hi}]",
            dt
        );
        let mean: f64 = ys.iter().map(|&y| y as f64).sum::<f64>() / n as f64;
        assert!(
            (mean - target as f64).abs() < tol as f64,
            "{:?} target={target} mean={mean} biased beyond tol={tol}",
            dt
        );
    }
    Ok(())
}

#[test]
fn test_sage_attention_and_sliding_window_rollout_cache() -> Result<()> {
    init_cpu();
    manual_seed(109);

    let (b, h_q, h_kv, s_kv, d) = (2usize, 8usize, 2usize, 16usize, 32usize);
    let q = randn(&[b, h_q, 1, d]);
    let k = randn(&[b, h_kv, s_kv, d]);
    let v = randn(&[b, h_kv, s_kv, d]);
    let pos = Tensor::scalar_i32(7);
    let mask = nn::kv_cache_sliding_window_mask(s_kv, 1, &pos, 4);

    let out_sage = nn::sage_attention(&q, &k, &v, Some(&mask), None);
    let k_rep = k
        .unsqueeze(2)
        .broadcast_to(&[b, h_kv, h_q / h_kv, s_kv, d])
        .reshape(&[b, h_q, s_kv, d]);
    let v_rep = v
        .unsqueeze(2)
        .broadcast_to(&[b, h_kv, h_q / h_kv, s_kv, d])
        .reshape(&[b, h_q, s_kv, d]);
    let out_ref = scaled_dot_product_attention(&q, &k_rep, &v_rep, Some(&mask));
    assert_eq!(out_sage.shape(), vec![b, h_q, 1, d]);
    assert_close(&out_sage.to_vec_f32()?, &out_ref.to_vec_f32()?, 1e-4);

    let mut cache = RolloutKvCache::new_sliding_window(2, b, h_kv, 4, d, Dtype::F32);
    for step in 0..6 {
        let p = Tensor::scalar_i32(step);
        let l0 = Tensor::scalar_i32(0);
        let kt = randn(&[b, h_kv, 1, d]);
        let vt = randn(&[b, h_kv, 1, d]);
        let (next_c, kc, vc) = cache.update_layer(&l0, &kt, &vt, &p);
        let attn = nn::kv_cache_attention_with_options(
            &q,
            &kc,
            &vc,
            &p,
            next_c.sliding_window,
            true,
            None,
        );
        assert_eq!(attn.shape(), vec![b, h_q, 1, d]);
        assert!(attn.to_vec_f32()?.iter().all(|x| x.is_finite()));
        cache = next_c;
    }

    let rcfg = nn::RolloutConfig::default();
    assert_eq!(rcfg.group_size, 16);
    assert_eq!(rcfg.sliding_window, Some(512));
    assert_eq!(rcfg.kv_dtype, Dtype::F8E4M3FN);
    assert!(rcfg.use_sage_attention);
    let def_cache = RolloutKvCache::default_rollout(1, 1, h_kv, d);
    assert_eq!(def_cache.k.dtype(), Dtype::F8E4M3FN);
    assert_eq!(def_cache.max_seq_len, 512);
    assert_eq!(def_cache.sliding_window, Some(512));
    assert_eq!(def_cache.repeat_default_group().k.shape()[1], 16);
    let fp8_kv = nn::KvCache::new_fp8(1, h_kv, 64, d);
    assert_eq!(fp8_kv.k.dtype(), Dtype::F8E4M3FN);
    assert_eq!(fp8_kv.sliding_window, Some(512));
    Ok(())
}
