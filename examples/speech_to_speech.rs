use std::time::Instant;

use jacobi::nn::audio::{
    CausalConv1d, ConformerConvModule, ctc_loss, log_mel_spectrogram, spec_augment,
};
use jacobi::nn::{LayerNorm, Linear, flash_attention, log_softmax_axis, mse_loss, swiglu};
use jacobi::prelude::*;

#[derive(Clone)]
struct SpeechConfig {
    sample_rate: f64,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    hidden_size: usize,
    num_heads: usize,
    ffn_dim: usize,
    conv_kernel: usize,
    num_layers: usize,
    unit_vocab: usize,
}

#[module]
#[derive(Clone)]
struct StreamingConformerBlock {
    norm_attn: LayerNorm,
    wqkv: Linear,
    wo: Linear,
    conv: ConformerConvModule,
    norm_ffn: LayerNorm,
    w_gate_up: Linear,
    w_down: Linear,
}

impl StreamingConformerBlock {
    fn new(cfg: &SpeechConfig) -> Self {
        let d = cfg.hidden_size;
        Self {
            norm_attn: LayerNorm::new(d),
            wqkv: Linear::new(d, 3 * d),
            wo: Linear::new(d, d),
            conv: ConformerConvModule::new(d, cfg.conv_kernel, true),
            norm_ffn: LayerNorm::new(d),
            w_gate_up: Linear::new(d, 2 * cfg.ffn_dim),
            w_down: Linear::new(cfg.ffn_dim, d),
        }
    }

    fn forward(&self, x: &Tensor, cfg: &SpeechConfig) -> Tensor {
        let s = x.shape();
        let (b, t, d) = (s[0], s[1], s[2]);
        let hd = d / cfg.num_heads;

        let h = self.norm_attn.forward(x);
        let qkv = self.wqkv.forward(&h);
        let q = qkv
            .slice_axis(2, 0, d)
            .reshape(&[b, t, cfg.num_heads, hd])
            .permute(&[0, 2, 1, 3]);
        let k = qkv
            .slice_axis(2, d, 2 * d)
            .reshape(&[b, t, cfg.num_heads, hd])
            .permute(&[0, 2, 1, 3]);
        let v = qkv
            .slice_axis(2, 2 * d, 3 * d)
            .reshape(&[b, t, cfg.num_heads, hd])
            .permute(&[0, 2, 1, 3]);
        let attn = flash_attention(&q, &k, &v, true, None)
            .permute(&[0, 2, 1, 3])
            .reshape(&[b, t, d]);
        let x = x + self.wo.forward(&attn);

        let x = &x + &self.conv.forward(&x);

        let hf = self.norm_ffn.forward(&x);
        let gu = self.w_gate_up.forward(&hf);
        let gate = gu.slice_axis(2, 0, cfg.ffn_dim);
        let up = gu.slice_axis(2, cfg.ffn_dim, 2 * cfg.ffn_dim);
        &x + &self.w_down.forward(&swiglu(&gate, &up))
    }
}

#[module]
#[derive(Clone)]
struct SpeechToSpeechModel {
    frontend: CausalConv1d,
    blocks: Vec<StreamingConformerBlock>,
    final_norm: LayerNorm,
    unit_head: Linear,
    mel_decoder: CausalConv1d,
}

impl SpeechToSpeechModel {
    fn new(cfg: &SpeechConfig) -> Self {
        let blocks = (0..cfg.num_layers)
            .map(|_| StreamingConformerBlock::new(cfg))
            .collect();
        Self {
            frontend: CausalConv1d::new(cfg.n_mels, cfg.hidden_size, 3, 1),
            blocks,
            final_norm: LayerNorm::new(cfg.hidden_size),
            unit_head: Linear::new(cfg.hidden_size, cfg.unit_vocab),
            mel_decoder: CausalConv1d::new(cfg.hidden_size, cfg.n_mels, 3, 1),
        }
    }

    fn forward_mel(&self, mel: &Tensor, cfg: &SpeechConfig) -> (Tensor, Tensor) {
        let mut h = self.frontend.forward(mel);
        for blk in &self.blocks {
            h = blk.forward(&h, cfg);
        }
        let h = self.final_norm.forward(&h);
        let unit_logits = self.unit_head.forward(&h);
        let pred_mel = self.mel_decoder.forward(&h);
        (unit_logits, pred_mel)
    }
}

fn synthetic_waveforms(batch: usize, samples: usize, sr: f64, pitch_shift: f64) -> Tensor {
    let mut data = Vec::with_capacity(batch * samples);
    for b in 0..batch {
        let f0 = (180.0 + (b as f64) * 35.0) * pitch_shift;
        for i in 0..samples {
            let t = (i as f64) / sr;
            let env = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
            let sig = env * (2.0 * std::f64::consts::PI * f0 * t).sin()
                + 0.3 * (2.0 * std::f64::consts::PI * 2.0 * f0 * t).sin();
            data.push(sig as f32);
        }
    }
    Tensor::from_f32(&data, &[batch, samples])
}

fn main() -> Result<()> {
    manual_seed(42);
    let cfg = SpeechConfig {
        sample_rate: 16000.0,
        n_fft: 256,
        hop_length: 128,
        n_mels: 32,
        hidden_size: 64,
        num_heads: 4,
        ffn_dim: 128,
        conv_kernel: 5,
        num_layers: 2,
        unit_vocab: 16,
    };

    let batch = 4;
    let samples = 2048;
    let steps = 30;

    let src_wav = synthetic_waveforms(batch, samples, cfg.sample_rate, 1.0);
    let tgt_wav = synthetic_waveforms(batch, samples, cfg.sample_rate, 1.25);

    let src_mel = log_mel_spectrogram(
        &src_wav,
        cfg.n_fft,
        cfg.hop_length,
        cfg.n_mels,
        cfg.sample_rate,
        40.0,
        7600.0,
        1e-5,
    );
    let tgt_mel = log_mel_spectrogram(
        &tgt_wav,
        cfg.n_fft,
        cfg.hop_length,
        cfg.n_mels,
        cfg.sample_rate,
        40.0,
        7600.0,
        1e-5,
    );
    let num_frames = src_mel.shape()[1];
    let unit_targets = Tensor::from_i32(
        &[1, 3, 5, 2, 2, 4, 6, 1, 3, 5, 7, 2, 4, 6, 8, 3],
        &[batch, 4],
    );
    let in_lens = Tensor::from_i32(&vec![num_frames as i32; batch], &[batch]);
    let tgt_lens = Tensor::from_i32(&vec![4; batch], &[batch]);

    let model = SpeechToSpeechModel::new(&cfg);
    let opt = AdamW::new(&model, 3e-3);

    let cfg_t = cfg.clone();
    let train_step = jit(
        move |(mut m, mut o, s_mel, t_mel, u_tgt, in_l, tgt_l): (
            SpeechToSpeechModel,
            AdamW<SpeechToSpeechModel>,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
        )| {
            let aug_mel = spec_augment(&s_mel, 4, 2, 1, 1);
            let (total_loss, grads) = value_and_grad(
                |p: SpeechToSpeechModel| {
                    let (unit_logits, pred_mel) = p.forward_mel(&aug_mel, &cfg_t);
                    let lp = log_softmax_axis(&unit_logits, 2);
                    let l_ctc = ctc_loss(&lp, &u_tgt, &in_l, &tgt_l, 0);
                    let l_mel = mse_loss(&pred_mel, &t_mel);
                    &l_mel + &l_ctc * 0.25
                },
                &m,
            );
            let (u_l, p_m) = m.forward_mel(&s_mel, &cfg_t);
            let ctc_eval = ctc_loss(&log_softmax_axis(&u_l, 2), &u_tgt, &in_l, &tgt_l, 0);
            let mel_eval = mse_loss(&p_m, &t_mel);
            o.step(&mut m, &grads);
            (m, o, total_loss, ctc_eval, mel_eval)
        },
    );

    println!(
        "Streaming Conformer Speech-to-Speech (mel={}x{}, {} layers, {} params) on {}",
        num_frames,
        cfg.n_mels,
        cfg.num_layers,
        model.num_params(),
        backend_name()?
    );

    let (mut m, mut o, l0, c0, r0) = train_step.call((
        model,
        opt,
        src_mel.clone(),
        tgt_mel.clone(),
        unit_targets.clone(),
        in_lens.clone(),
        tgt_lens.clone(),
    ))?;
    let init_total = l0.item()?;
    let init_ctc = c0.item()?;
    let init_mel = r0.item()?;

    let t0 = Instant::now();
    let mut last_total = init_total;
    let mut last_ctc = init_ctc;
    let mut last_mel = init_mel;
    for _ in 1..steps {
        let (nm, no, lt, lc, lm) = train_step.call((
            m,
            o,
            src_mel.clone(),
            tgt_mel.clone(),
            unit_targets.clone(),
            in_lens.clone(),
            tgt_lens.clone(),
        ))?;
        m = nm;
        o = no;
        last_total = lt.item()?;
        last_ctc = lc.item()?;
        last_mel = lm.item()?;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "  train ({steps} steps): total {init_total:.4} -> {last_total:.4} | mel MSE {init_mel:.4} -> {last_mel:.4} | CTC {init_ctc:.4} -> {last_ctc:.4} ({:.1} steps/s)",
        (steps - 1) as f64 / dt.max(1e-9)
    );
    assert!(last_total.is_finite() && last_mel.is_finite() && last_ctc.is_finite());
    Ok(())
}
