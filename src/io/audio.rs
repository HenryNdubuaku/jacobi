use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub struct AudioClip {
    pub samples: Tensor,
    pub sample_rate: u32,
}

struct Wav {
    format: u16,
    channels: usize,
    rate: u32,
    bits: usize,
    data_start: usize,
    data_len: usize,
}

fn u16le(bytes: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([bytes[pos], bytes[pos + 1]])
}

fn u32le(bytes: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap())
}

fn parse_wav(bytes: &[u8], path: &str) -> Result<Wav> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::msg(format!("{} is not a .wav file", path)));
    }
    let mut fmt = None;
    let mut data = None;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32le(bytes, pos + 4) as usize;
        let body = pos + 8;
        if body + size > bytes.len() {
            return Err(Error::msg(format!("{} is truncated", path)));
        }
        match id {
            b"fmt " if size >= 16 => {
                fmt = Some((
                    u16le(bytes, body),
                    u16le(bytes, body + 2) as usize,
                    u32le(bytes, body + 4),
                    u16le(bytes, body + 14) as usize,
                ));
            }
            b"data" => data = Some((body, size)),
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    let (format, channels, rate, bits) =
        fmt.ok_or_else(|| Error::msg(format!("{} is missing its fmt chunk", path)))?;
    let (data_start, data_len) =
        data.ok_or_else(|| Error::msg(format!("{} is missing its data chunk", path)))?;
    if !matches!((format, bits), (1, 8 | 16 | 24 | 32) | (3, 32)) {
        return Err(Error::msg(format!(
            "{} has an unsupported encoding (format {}, {} bits); re-save as PCM",
            path, format, bits
        )));
    }
    if channels == 0 || rate == 0 {
        return Err(Error::msg(format!("{} has a malformed fmt chunk", path)));
    }
    Ok(Wav {
        format,
        channels,
        rate,
        bits,
        data_start,
        data_len,
    })
}

pub fn load_wav(path: impl AsRef<Path>) -> Result<AudioClip> {
    let path_str = path.as_ref().to_string_lossy();
    let bytes = fs::read(path.as_ref())?;
    let w = parse_wav(&bytes, &path_str)?;
    let frame = w.channels * w.bits / 8;
    let n = w.data_len / frame;
    if n == 0 {
        return Err(Error::msg(format!("{} has no samples", path_str)));
    }
    let shape = if w.channels == 1 {
        vec![n]
    } else {
        vec![n, w.channels]
    };
    let count: usize = shape.iter().product();
    let sample = w.bits / 8;
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        let o = w.data_start + i * sample;
        let v = match (w.format, w.bits) {
            (1, 8) => (bytes[o] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([bytes[o], bytes[o + 1]]) as f32 / 32768.0,
            (1, 24) => {
                let raw = (bytes[o] as i32)
                    | ((bytes[o + 1] as i32) << 8)
                    | ((bytes[o + 2] as i32) << 16);
                ((raw << 8) >> 8) as f32 / 8388608.0
            }
            (1, 32) => {
                i32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as f32 / 2147483648.0
            }
            _ => f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()),
        };
        vals.push(v);
    }
    let samples = Tensor::from_f32(&vals, &shape);
    samples.check()?;
    Ok(AudioClip {
        samples,
        sample_rate: w.rate,
    })
}

/// Load a 16-bit PCM `.wav` file directly as a `Dtype::I16` tensor without scaling to `f32`.
pub fn load_wav_i16(path: impl AsRef<Path>) -> Result<AudioClip> {
    let path_str = path.as_ref().to_string_lossy();
    let bytes = fs::read(path.as_ref())?;
    let w = parse_wav(&bytes, &path_str)?;
    if w.format != 1 || w.bits != 16 {
        return Err(Error::msg(format!(
            "{} is not 16-bit PCM (format {}, {} bits)",
            path_str, w.format, w.bits
        )));
    }
    let frame = w.channels * 2;
    let n = w.data_len / frame;
    if n == 0 {
        return Err(Error::msg(format!("{} has no samples", path_str)));
    }
    let shape = if w.channels == 1 {
        vec![n]
    } else {
        vec![n, w.channels]
    };
    let payload = &bytes[w.data_start..w.data_start + n * frame];
    let samples = Tensor::from_raw_bytes(payload, &shape, crate::ir::graph::Dtype::I16)?;
    Ok(AudioClip {
        samples,
        sample_rate: w.rate,
    })
}

pub fn save_wav(samples: &Tensor, sample_rate: u32, path: impl AsRef<Path>) -> Result<()> {
    if sample_rate == 0 {
        return Err(Error::msg("wav sample_rate must be positive"));
    }
    let host = samples.to_host()?;
    let shape = host.shape();
    if !matches!(shape.len(), 1 | 2) || host.is_empty() {
        return Err(Error::msg(format!(
            "wav samples must be [n] or [n, channels], got {:?}",
            shape
        )));
    }
    let channels = if shape.len() == 2 { shape[1] } else { 1 };
    if channels > 64 {
        return Err(Error::msg(format!(
            "wav supports at most 64 channels, got {}",
            channels
        )));
    }
    let mut data = Vec::new();
    for v in host.to_vec_f64() {
        let s = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        data.extend(s.to_le_bytes());
    }
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend(b"RIFF");
    out.extend((36 + data.len() as u32).to_le_bytes());
    out.extend(b"WAVE");
    out.extend(b"fmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend((channels as u16).to_le_bytes());
    out.extend(sample_rate.to_le_bytes());
    out.extend((sample_rate * channels as u32 * 2).to_le_bytes());
    out.extend((channels as u16 * 2).to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend((data.len() as u32).to_le_bytes());
    out.extend(data);
    fs::write(path, out)?;
    Ok(())
}
