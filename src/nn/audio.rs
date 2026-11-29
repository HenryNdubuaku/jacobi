use jacobi_macros::module;

use super::{Conv1d, LayerNorm, sigmoid, silu};
use crate::error::Error;
use crate::ir::graph::Dtype;
use crate::tensor::Tensor;
use crate::transform::scan;

/// Periodic Hann window `[length]` in `f32`.
pub fn hann_window(length: usize) -> Tensor {
    let mut vals = Vec::with_capacity(length);
    for i in 0..length {
        let w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / length as f64).cos());
        vals.push(w as f32);
    }
    Tensor::from_f32(&vals, &[length])
}

/// Slaney-normalized Mel filterbank `[n_fft / 2 + 1, n_mels]` in `f32`.
pub fn mel_filterbank(
    n_fft: usize,
    n_mels: usize,
    sample_rate: f64,
    f_min: f64,
    f_max: f64,
) -> Tensor {
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10.0f64.powf(m / 2595.0) - 1.0);

    let bins = n_fft / 2 + 1;
    let m_min = hz_to_mel(f_min);
    let m_max = hz_to_mel(f_max.min(sample_rate * 0.5));
    let mut edges_hz = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = m_min + (m_max - m_min) * (i as f64) / ((n_mels + 1) as f64);
        edges_hz.push(mel_to_hz(m));
    }

    let mut fb = vec![0.0f32; bins * n_mels];
    for b in 0..bins {
        let freq = sample_rate * (b as f64) / (n_fft as f64);
        for m in 0..n_mels {
            let (left, center, right) = (edges_hz[m], edges_hz[m + 1], edges_hz[m + 2]);
            let up = if center > left {
                (freq - left) / (center - left)
            } else {
                0.0
            };
            let down = if right > center {
                (right - freq) / (right - center)
            } else {
                0.0
            };
            let w = up.min(down).max(0.0);
            let norm = if right > left {
                2.0 / (right - left)
            } else {
                1.0
            };
            fb[b * n_mels + m] = (w * norm) as f32;
        }
    }
    Tensor::from_f32(&fb, &[bins, n_mels])
}

/// On-device batched STFT power spectrogram `[B, T] -> [B, num_frames, n_fft / 2 + 1]`.
///
/// Framed with `hop_length` and windowed with a Hann window before calling `rfft`, so the
/// entire audio frontend executes inside XLA/Metal without CPU preprocessing bottlenecks.
pub fn stft_power(waveform: &Tensor, n_fft: usize, hop_length: usize) -> Tensor {
    let s = waveform.shape();
    if s.len() != 2 {
        return Tensor::from_error(Error::msg(format!(
            "stft_power expects 2D [B, samples], got {:?}",
            s
        )));
    }
    let (batch, samples) = (s[0], s[1]);
    if n_fft == 0 || hop_length == 0 || samples < n_fft {
        return Tensor::from_error(Error::msg(format!(
            "stft_power invalid params: samples={}, n_fft={}, hop_length={}",
            samples, n_fft, hop_length
        )));
    }
    let num_frames = (samples - n_fft) / hop_length + 1;
    let starts = Tensor::arange(0.0, num_frames as f64, 1.0)
        .to_dtype(Dtype::I32)
        .reshape(&[num_frames, 1])
        * Tensor::scalar_i32(hop_length as i32);
    let offsets = Tensor::arange(0.0, n_fft as f64, 1.0)
        .to_dtype(Dtype::I32)
        .reshape(&[1, n_fft]);
    let flat_idx = (starts + offsets).reshape(&[num_frames * n_fft]);

    let x = waveform.to_f32();
    let idx_2d = flat_idx
        .unsqueeze(0)
        .broadcast_to(&[batch, num_frames * n_fft]);
    let framed = x.gather(1, &idx_2d).reshape(&[batch, num_frames, n_fft]);
    let win = hann_window(n_fft).reshape(&[1, 1, n_fft]);
    let (re, im) = (framed * win).rfft();
    &re * &re + &im * &im
}

/// End-to-end on-device log-Mel spectrogram `[B, samples] -> [B, num_frames, n_mels]`.
#[allow(clippy::too_many_arguments)]
pub fn log_mel_spectrogram(
    waveform: &Tensor,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    sample_rate: f64,
    f_min: f64,
    f_max: f64,
    log_floor: f64,
) -> Tensor {
    let power = stft_power(waveform, n_fft, hop_length);
    let fb = mel_filterbank(n_fft, n_mels, sample_rate, f_min, f_max);
    let mel = power.matmul(&fb);
    mel.max_scalar(log_floor).log()
}

/// JIT-compatible SpecAugment applying random contiguous frequency and time masks to `[B, T, F]`.
pub fn spec_augment(
    mel: &Tensor,
    freq_mask_param: usize,
    time_mask_param: usize,
    num_freq_masks: usize,
    num_time_masks: usize,
) -> Tensor {
    let s = mel.shape();
    if s.len() != 3 {
        return Tensor::from_error(Error::msg(format!(
            "spec_augment expects 3D [B, T, F], got {:?}",
            s
        )));
    }
    let (b, t, f) = (s[0], s[1], s[2]);
    let mut out = mel.clone();
    let t_grid = Tensor::arange(0.0, t as f64, 1.0).reshape(&[1, t, 1]);
    let f_grid = Tensor::arange(0.0, f as f64, 1.0).reshape(&[1, 1, f]);
    let zero = Tensor::zeros(&s).to_dtype(mel.dtype());

    if freq_mask_param > 0 && f > 1 {
        let f_cap = freq_mask_param.min(f) as f64;
        for _ in 0..num_freq_masks {
            let width = (crate::rng::rand(&[b, 1, 1]) * f_cap).floor();
            let start =
                (crate::rng::rand(&[b, 1, 1]) * (f as f64 - &width).max_scalar(1.0)).floor();
            let masked = f_grid
                .ge(&start)
                .logical_and(&f_grid.lt(&(&start + &width)));
            out = Tensor::where_select(&masked, &zero, &out);
        }
    }
    if time_mask_param > 0 && t > 1 {
        let t_cap = time_mask_param.min(t) as f64;
        for _ in 0..num_time_masks {
            let width = (crate::rng::rand(&[b, 1, 1]) * t_cap).floor();
            let start =
                (crate::rng::rand(&[b, 1, 1]) * (t as f64 - &width).max_scalar(1.0)).floor();
            let masked = t_grid
                .ge(&start)
                .logical_and(&t_grid.lt(&(&start + &width)));
            out = Tensor::where_select(&masked, &zero, &out);
        }
    }
    out
}

/// Left-padded causal 1D convolution `[B, T, C_in] -> [B, T, C_out]` for streaming speech/audio.
///
/// Uses fused asymmetric `(kernel_size - 1, 0)` padding directly in `stablehlo.convolution`.
#[module]
#[derive(Debug)]
pub struct CausalConv1d {
    pub conv: Conv1d,
}

impl CausalConv1d {
    /// Construct a causal 1D convolution preserving sequence length via fused left zero-padding.
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize, groups: usize) -> Self {
        let left_pad = kernel_size.saturating_sub(1) as i64;
        let conv = Conv1d::grouped(in_channels, out_channels, kernel_size, groups)
            .padding_pair(left_pad, 0);
        Self { conv }
    }

    /// Forward pass on channel-last `[B, T, C_in]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.conv.forward(x)
    }
}

/// Conformer convolution module (LayerNorm -> Pointwise Conv -> GLU -> Depthwise Conv1d -> LayerNorm -> SiLU -> Pointwise Conv).
///
/// Operates natively in channel-last `[B, T, D]` layout with zero transposes.
#[module]
#[derive(Debug)]
pub struct ConformerConvModule {
    pub norm: LayerNorm,
    pub pw_in: Conv1d,
    pub dw_conv: Conv1d,
    pub post_norm: LayerNorm,
    pub pw_out: Conv1d,
    pub channels: usize,
}

impl ConformerConvModule {
    /// Build a bidirectional or causal Conformer convolution module.
    pub fn new(channels: usize, kernel_size: usize, causal: bool) -> Self {
        let dw_conv = if causal {
            Conv1d::depthwise(channels, kernel_size)
                .padding_pair(kernel_size.saturating_sub(1) as i64, 0)
        } else {
            let p = (kernel_size / 2) as i64;
            Conv1d::depthwise(channels, kernel_size).padding(p)
        };
        Self {
            norm: LayerNorm::new(channels),
            pw_in: Conv1d::new(channels, channels * 2, 1).padding(0),
            dw_conv,
            post_norm: LayerNorm::new(channels),
            pw_out: Conv1d::new(channels, channels, 1).padding(0),
            channels,
        }
    }

    /// Apply Conformer convolution block to `[B, T, D]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let h = self.norm.forward(x);
        let gated = self.pw_in.forward(&h);
        let a = gated.slice_axis(2, 0, self.channels);
        let b = gated.slice_axis(2, self.channels, self.channels * 2);
        let glu = a * sigmoid(&b);
        let dw = self.dw_conv.forward(&glu);
        let act = silu(&self.post_norm.forward(&dw));
        self.pw_out.forward(&act)
    }
}

fn log_add_exp_2(a: &Tensor, b: &Tensor) -> Tensor {
    let m = a.maximum(b);
    let safe_m = m.max_scalar(-1e20);
    &safe_m
        + ((a - &safe_m).exp() + (b - &safe_m).exp())
            .max_scalar(1e-30)
            .log()
}

fn log_add_exp_3(a: &Tensor, b: &Tensor, c: &Tensor) -> Tensor {
    let m = a.maximum(b).maximum(c);
    let safe_m = m.max_scalar(-1e20);
    &safe_m
        + ((a - &safe_m).exp() + (b - &safe_m).exp() + (c - &safe_m).exp())
            .max_scalar(1e-30)
            .log()
}

/// Differentiable Connectionist Temporal Classification (CTC) loss in log space via `scan`.
///
/// - `log_probs`: `[B, T, V]` log-probabilities (output of `nn::log_softmax_axis(..., 2)`).
/// - `targets`: `[B, U]` integer label sequence (excluding `blank`).
/// - `input_lengths`: `[B]` valid frame counts `<= T`.
/// - `target_lengths`: `[B]` valid target counts `<= U`.
/// - `blank`: blank token id (typically `0`).
///
/// Returns scalar mean negative log-likelihood normalized by batch size.
pub fn ctc_loss(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    blank: usize,
) -> Tensor {
    let lps = log_probs.shape();
    let ts = targets.shape();
    if lps.len() != 3 || ts.len() != 2 || lps[0] != ts[0] {
        return Tensor::from_error(Error::msg(format!(
            "ctc_loss expects log_probs [B, T, V] and targets [B, U], got {:?} and {:?}",
            lps, ts
        )));
    }
    let (b, t_max, _v) = (lps[0], lps[1], lps[2]);
    let u_max = ts[1];
    let s_len = 2 * u_max + 1;
    let neg_inf = -1e9f64;

    let blank_col = Tensor::full(&[b, u_max], blank as f64, Dtype::I32);
    let tgt_i32 = targets.to_dtype(Dtype::I32);
    let interleaved = Tensor::stack(&[&blank_col, &tgt_i32], 2).reshape(&[b, 2 * u_max]);
    let ext_labels = Tensor::concat(
        &[
            &interleaved,
            &Tensor::full(&[b, 1], blank as f64, Dtype::I32),
        ],
        1,
    );

    let same_prev2 = if s_len > 2 {
        let cur = ext_labels.slice_axis(1, 2, s_len);
        let prev2 = ext_labels.slice_axis(1, 0, s_len - 2);
        let eq = cur.eq_tensor(&prev2);
        let pad2 = Tensor::full(&[b, 2], 1.0, Dtype::I1);
        Tensor::concat(&[&pad2, &eq], 1)
    } else {
        Tensor::full(&[b, s_len], 1.0, Dtype::I1)
    };
    let is_blank = ext_labels.eq_tensor(&Tensor::scalar_i32(blank as i32));
    let block_skip = same_prev2.logical_or(&is_blank);

    let lp_f32 = log_probs.to_f32();
    let ext_idx = ext_labels.unsqueeze(1).broadcast_to(&[b, t_max, s_len]);
    let emit = lp_f32.gather(2, &ext_idx).permute(&[1, 0, 2]);

    let emit0 = emit.slice_axis(0, 0, 1).squeeze(0);
    let s_range = Tensor::arange(0.0, s_len as f64, 1.0).reshape(&[1, s_len]);
    let init_mask = s_range.lt_scalar(2.0);
    let neg_inf_row = Tensor::full(&[b, s_len], neg_inf, Dtype::F32);
    let alpha0 = Tensor::where_select(&init_mask, &emit0, &neg_inf_row);

    let emit_rest = if t_max > 1 {
        emit.slice_axis(0, 1, t_max)
    } else {
        Tensor::zeros(&[0, b, s_len])
    };
    let time_idx = if t_max > 1 {
        Tensor::arange(1.0, t_max as f64, 1.0).to_dtype(Dtype::I32)
    } else {
        Tensor::full(&[0], 0.0, Dtype::I32)
    };
    let in_len_b = input_lengths.to_dtype(Dtype::I32).reshape(&[b, 1]);

    let alpha_final = if t_max > 1 {
        let neg_col1 = Tensor::full(&[b, 1], neg_inf, Dtype::F32);
        let neg_col2 = Tensor::full(&[b, 2], neg_inf, Dtype::F32);
        let neg_full = Tensor::full(&[b, s_len], neg_inf, Dtype::F32);
        let (last_a, _) = scan(
            &(emit_rest, time_idx),
            alpha0,
            move |alpha, (e_t, t_step)| {
                let a_prev1 = Tensor::concat(&[&neg_col1, &alpha.slice_axis(1, 0, s_len - 1)], 1);
                let a_prev2 = if s_len > 2 {
                    Tensor::concat(&[&neg_col2, &alpha.slice_axis(1, 0, s_len - 2)], 1)
                } else {
                    neg_full.clone()
                };
                let a_skip = Tensor::where_select(&block_skip, &neg_full, &a_prev2);
                let next_a = log_add_exp_3(&alpha, &a_prev1, &a_skip) + e_t;
                let active = t_step.lt(&in_len_b);
                let kept = Tensor::where_select(&active, &next_a, &alpha);
                (kept, Tensor::scalar(0.0))
            },
        );
        last_a
    } else {
        alpha0
    };

    let tgt_len_i32 = target_lengths.to_dtype(Dtype::I32);
    let idx_end_blank = (&tgt_len_i32 * Tensor::scalar_i32(2)).reshape(&[b, 1]);
    let idx_end_label = (&tgt_len_i32 * Tensor::scalar_i32(2) - Tensor::scalar_i32(1))
        .max_scalar(0.0)
        .reshape(&[b, 1]);
    let a_blank = alpha_final.gather(1, &idx_end_blank).squeeze(1);
    let a_label = alpha_final.gather(1, &idx_end_label).squeeze(1);
    let has_label = tgt_len_i32.gt(&Tensor::scalar_i32(0));
    let total_ll = Tensor::where_select(&has_label, &log_add_exp_2(&a_blank, &a_label), &a_blank);
    (-total_ll).mean()
}
