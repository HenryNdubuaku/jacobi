use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::io::mmap::MmapFile;
use crate::ir::graph::Dtype;
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

fn parse_npy_header<'a>(bytes: &'a [u8], path_str: &str) -> Result<(Dtype, Vec<usize>, &'a [u8])> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(Error::msg(format!("{} is not a .npy file", path_str)));
    }
    let (header_len, header_start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 => {
            if bytes.len() < 12 {
                return Err(Error::msg(format!(
                    "truncated .npy v2 header in {}",
                    path_str
                )));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        v => {
            return Err(Error::msg(format!(
                "unsupported .npy version {} in {}",
                v, path_str
            )));
        }
    };
    let data_start = header_start + header_len;
    if bytes.len() < data_start {
        return Err(Error::msg(format!("truncated .npy header in {}", path_str)));
    }
    let header = String::from_utf8_lossy(&bytes[header_start..data_start]);
    let dtype = if header.contains("'<f4'") {
        Dtype::F32
    } else if header.contains("'<f8'") {
        Dtype::F64
    } else if header.contains("'<f2'") {
        Dtype::F16
    } else if header.contains("'|i1'") {
        Dtype::I8
    } else if header.contains("'|u1'") {
        Dtype::U8
    } else if header.contains("'<i2'") {
        Dtype::I16
    } else if header.contains("'<i4'") {
        Dtype::I32
    } else if header.contains("'<i8'") {
        Dtype::I64
    } else if header.contains("'<u4'") {
        Dtype::U32
    } else if header.contains("'|b1'") {
        Dtype::I1
    } else {
        return Err(Error::msg(format!(
            "unsupported dtype in {} (need little-endian f32/f64/f16/i32/i64/u32/bool): {}",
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
    let payload = bytes
        .get(data_start..data_start + expected_bytes)
        .ok_or_else(|| Error::msg(format!("truncated .npy payload in {}", path_str)))?;
    Ok((dtype, shape, payload))
}

pub fn load_npy_host(path: impl AsRef<Path>) -> Result<HostTensor> {
    let path_str = path.as_ref().to_string_lossy();
    let mapped = MmapFile::open(path.as_ref())?;
    let (dtype, shape, data) = parse_npy_header(&mapped, &path_str)?;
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
        Dtype::I8 => HostTensor::from_i8(data.iter().map(|&b| b as i8).collect(), shape),
        Dtype::U8 => HostTensor::from_u8(data.to_vec(), shape),
        Dtype::I16 => HostTensor::from_i16(
            data.chunks_exact(2)
                .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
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
        Dtype::U32 => HostTensor::from_u32(
            data.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            shape,
        ),
        Dtype::I1 => HostTensor::from_bool(data.iter().map(|&b| b != 0).collect(), shape),
        other => Err(Error::msg(format!(
            "load_npy_host does not support dtype {} (use load_npy for device upload)",
            other
        ))),
    }
}

/// Memory-map a `.npy` file and upload its raw tensor payload directly onto device memory
/// without copying through an intermediate Rust heap vector.
pub fn load_npy(path: impl AsRef<Path>) -> Result<Tensor> {
    let path_str = path.as_ref().to_string_lossy();
    let mapped = MmapFile::open(path.as_ref())?;
    let (dtype, shape, payload) = parse_npy_header(&mapped, &path_str)?;
    Tensor::from_raw_bytes(payload, &shape, dtype)
}

pub fn save_npy(tensor: &Tensor, path: impl AsRef<Path>) -> Result<()> {
    let host = tensor.to_host()?;
    save_npy_host(&host, path)
}

pub fn save_npy_host(host: &HostTensor, path: impl AsRef<Path>) -> Result<()> {
    let descr = match host.dtype() {
        Dtype::F32 => "<f4",
        Dtype::F64 => "<f8",
        Dtype::I8 => "|i1",
        Dtype::U8 => "|u1",
        Dtype::I16 => "<i2",
        Dtype::I32 => "<i4",
        Dtype::I64 => "<i8",
        other => return Err(Error::msg(format!("cannot save dtype {} to .npy", other))),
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
        return Err(Error::msg(format!(
            "{} has a malformed IDX header",
            path_str
        )));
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
