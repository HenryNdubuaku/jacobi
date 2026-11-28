use std::fs;
use std::io::Read;
use std::path::Path;

use crate::error::{Error, Result};
use crate::graph::Dtype;
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

pub fn load_npy_host(path: impl AsRef<Path>) -> Result<HostTensor> {
    let path_str = path.as_ref().to_string_lossy();
    let mut f = fs::File::open(path.as_ref())?;
    let mut intro = [0u8; 8];
    f.read_exact(&mut intro)?;
    if &intro[0..6] != b"\x93NUMPY" {
        return Err(Error::msg(format!("{} is not a .npy file", path_str)));
    }
    let header_len = match intro[6] {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            u16::from_le_bytes(b) as usize
        }
        2 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        }
        v => {
            return Err(Error::msg(format!(
                "unsupported .npy version {} in {}",
                v, path_str
            )))
        }
    };
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let header = String::from_utf8_lossy(&header_bytes);
    let dtype = if header.contains("'<f4'") {
        Dtype::F32
    } else if header.contains("'<f8'") {
        Dtype::F64
    } else if header.contains("'<i4'") {
        Dtype::I32
    } else if header.contains("'<i8'") {
        Dtype::I64
    } else {
        return Err(Error::msg(format!(
            "unsupported dtype in {} (need little-endian f32/f64/i32/i64): {}",
            path_str,
            header.trim()
        )));
    };
    if !header.contains("'fortran_order': False") {
        return Err(Error::msg(format!(
            "{} is Fortran-ordered; only C order is supported",
            path_str
        )));
    }
    let open = header
        .find('(')
        .ok_or_else(|| Error::msg(format!("malformed .npy header in {}", path_str)))?;
    let close = header[open..]
        .find(')')
        .ok_or_else(|| Error::msg(format!("malformed .npy header in {}", path_str)))?;
    let mut shape = Vec::new();
    for s in header[open + 1..open + close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let d = s
            .parse::<usize>()
            .map_err(|_| Error::msg(format!("malformed shape in {}", path_str)))?;
        shape.push(d);
    }
    let count: usize = shape.iter().product();
    let expected_bytes = count * dtype.byte_size();
    let mut data = vec![0u8; expected_bytes];
    f.read_exact(&mut data)?;
    match dtype {
        Dtype::F32 => HostTensor::from_f32(
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            shape,
        ),
        Dtype::F64 => HostTensor::from_f64(
            data.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            shape,
        ),
        Dtype::I32 => HostTensor::from_i32(
            data.chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            shape,
        ),
        Dtype::I64 => HostTensor::from_i64(
            data.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            shape,
        ),
        _ => unreachable!(),
    }
}

pub fn load_npy(path: impl AsRef<Path>) -> Result<Tensor> {
    let host = load_npy_host(path)?;
    let t = Tensor::from_host(&host);
    t.check()?;
    Ok(t)
}

pub fn save_npy(tensor: &Tensor, path: impl AsRef<Path>) -> Result<()> {
    let host = tensor.to_host()?;
    save_npy_host(&host, path)
}

pub fn save_npy_host(host: &HostTensor, path: impl AsRef<Path>) -> Result<()> {
    let descr = match host.dtype() {
        Dtype::F32 => "<f4",
        Dtype::F64 => "<f8",
        Dtype::I32 => "<i4",
        Dtype::I64 => "<i8",
        other => {
            return Err(Error::msg(format!(
                "cannot save dtype {} to .npy",
                other
            )))
        }
    };
    let dims: Vec<String> = host.shape().iter().map(|d| d.to_string()).collect();
    let shape = match dims.len() {
        0 => "()".to_string(),
        1 => format!("({},)", dims[0]),
        _ => format!("({})", dims.join(", ")),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        descr, shape
    );
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend((header.len() as u16).to_le_bytes());
    bytes.extend(header.as_bytes());
    bytes.extend(host.le_bytes());
    fs::write(path, bytes)?;
    Ok(())
}

/// Load gzipped IDX files (the MNIST image/label format) as an `f32` tensor.
pub fn load_idx_gz(path: impl AsRef<Path>) -> Result<Tensor> {
    let path_str = path.as_ref().to_string_lossy();
    let raw = fs::read(path.as_ref())?;
    let bytes = crate::io::image::gunzip(&raw, &path_str)?;
    if bytes.len() < 4 || bytes[0] != 0 || bytes[1] != 0 || bytes[2] != 0x08 {
        return Err(Error::msg(format!(
            "{} is not an unsigned-byte IDX file",
            path_str
        )));
    }
    let ndims = bytes[3] as usize;
    let header = 4 + 4 * ndims;
    if ndims == 0 || bytes.len() < header {
        return Err(Error::msg(format!("{} has a malformed IDX header", path_str)));
    }
    let shape: Vec<usize> = (0..ndims)
        .map(|d| u32::from_be_bytes(bytes[4 + 4 * d..8 + 4 * d].try_into().unwrap()) as usize)
        .collect();
    let count: usize = shape.iter().product();
    if bytes.len() != header + count {
        return Err(Error::msg(format!(
            "{} is truncated: {} bytes for shape {:?}",
            path_str,
            bytes.len() - header,
            shape
        )));
    }
    let vals: Vec<f32> = bytes[header..].iter().map(|&b| b as f32).collect();
    let t = Tensor::from_f32(&vals, &shape);
    t.check()?;
    Ok(t)
}
