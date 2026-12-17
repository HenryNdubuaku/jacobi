use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{Error, Result};
use crate::ir::graph::Dtype;

pub(crate) fn slice_as_bytes<T>(s: &[T]) -> &[u8] {
    // SAFETY: Crate-internal callers only pass slices of primitive numeric or `bool` types with no
    // padding; `s` is valid for `size_of_val(s)` bytes and `u8` has alignment 1.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

pub(crate) fn slice_as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: Crate-internal callers only pass mutable slices of initialized primitive numeric
    // types (no padding, every bit pattern valid); `s` is exclusively borrowed for `size_of_val(s)` bytes.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 {
        if (bits & 0x007f_ffff) != 0 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        return (bits >> 16) as u16;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fffu32 + lsb) >> 16) as u16
}

pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

pub(super) fn f8e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

/// OCP E8M0: the byte is a biased exponent, `2^(b - 127)`; 255 is NaN.
pub(super) fn f8e8m0fnu_to_f32(bits: u8) -> f32 {
    if bits == 0xff {
        return f32::NAN;
    }
    f32::from_bits((bits as u32) << 23).max(2.0f32.powi(-127))
}

pub(super) fn f4e2m1fn_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nibble & 0x0f) as usize]
}

#[derive(Debug, Clone, PartialEq)]
pub enum HostData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    BF16(Vec<u16>),
    F16(Vec<u16>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U32(Vec<u32>),
    Bool(Vec<bool>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HostTensor {
    data: HostData,
    shape: Vec<usize>,
}

impl HostTensor {
    pub fn from_f32(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::F32(data),
            shape,
        })
    }

    pub fn from_f64(data: Vec<f64>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::F64(data),
            shape,
        })
    }

    pub fn from_bf16(bits: Vec<u16>, shape: Vec<usize>) -> Result<Self> {
        check_len(bits.len(), &shape)?;
        Ok(Self {
            data: HostData::BF16(bits),
            shape,
        })
    }

    pub fn from_f16(bits: Vec<u16>, shape: Vec<usize>) -> Result<Self> {
        check_len(bits.len(), &shape)?;
        Ok(Self {
            data: HostData::F16(bits),
            shape,
        })
    }

    pub fn from_i8(data: Vec<i8>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I8(data),
            shape,
        })
    }

    pub fn from_i16(data: Vec<i16>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I16(data),
            shape,
        })
    }

    pub fn from_i32(data: Vec<i32>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I32(data),
            shape,
        })
    }

    pub fn from_i64(data: Vec<i64>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I64(data),
            shape,
        })
    }

    pub fn from_u8(data: Vec<u8>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::U8(data),
            shape,
        })
    }

    pub fn from_u32(data: Vec<u32>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::U32(data),
            shape,
        })
    }

    pub fn from_bool(data: Vec<bool>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::Bool(data),
            shape,
        })
    }

    pub fn scalar_f32(v: f32) -> Self {
        Self {
            data: HostData::F32(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_f64(v: f64) -> Self {
        Self {
            data: HostData::F64(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_i32(v: i32) -> Self {
        Self {
            data: HostData::I32(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_i64(v: i64) -> Self {
        Self {
            data: HostData::I64(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_u32(v: u32) -> Self {
        Self {
            data: HostData::U32(vec![v]),
            shape: vec![],
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product::<usize>().max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    pub fn dtype(&self) -> Dtype {
        match &self.data {
            HostData::F32(_) => Dtype::F32,
            HostData::F64(_) => Dtype::F64,
            HostData::BF16(_) => Dtype::BF16,
            HostData::F16(_) => Dtype::F16,
            HostData::I8(_) => Dtype::I8,
            HostData::I16(_) => Dtype::I16,
            HostData::I32(_) => Dtype::I32,
            HostData::I64(_) => Dtype::I64,
            HostData::U8(_) => Dtype::U8,
            HostData::U32(_) => Dtype::U32,
            HostData::Bool(_) => Dtype::I1,
        }
    }

    pub fn data(&self) -> &HostData {
        &self.data
    }

    pub fn as_bf16(&self) -> Result<&[u16]> {
        match &self.data {
            HostData::BF16(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected bf16 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_f16(&self) -> Result<&[u16]> {
        match &self.data {
            HostData::F16(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected f16 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i8(&self) -> Result<&[i8]> {
        match &self.data {
            HostData::I8(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i8 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i16(&self) -> Result<&[i16]> {
        match &self.data {
            HostData::I16(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i16 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_u8(&self) -> Result<&[u8]> {
        match &self.data {
            HostData::U8(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected u8 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            HostData::F32(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected f32 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_f64(&self) -> Result<&[f64]> {
        match &self.data {
            HostData::F64(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected f64 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i32(&self) -> Result<&[i32]> {
        match &self.data {
            HostData::I32(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i32 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i64(&self) -> Result<&[i64]> {
        match &self.data {
            HostData::I64(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i64 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn into_vec_f32(self) -> Vec<f32> {
        match self.data {
            HostData::F32(v) => v,
            HostData::F64(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::BF16(v) => v.into_iter().map(bf16_to_f32).collect(),
            HostData::F16(v) => v.into_iter().map(f16_to_f32).collect(),
            HostData::I8(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::I16(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::I32(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::I64(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::U8(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::U32(v) => v.into_iter().map(|x| x as f32).collect(),
            HostData::Bool(v) => v.into_iter().map(|x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    pub fn into_vec_f64(self) -> Vec<f64> {
        match self.data {
            HostData::F32(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::F64(v) => v,
            HostData::BF16(v) => v.into_iter().map(|x| bf16_to_f32(x) as f64).collect(),
            HostData::F16(v) => v.into_iter().map(|x| f16_to_f32(x) as f64).collect(),
            HostData::I8(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::I16(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::I32(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::I64(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::U8(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::U32(v) => v.into_iter().map(|x| x as f64).collect(),
            HostData::Bool(v) => v.into_iter().map(|x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    pub fn into_vec_i32(self) -> Vec<i32> {
        match self.data {
            HostData::I32(v) => v,
            HostData::F32(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::F64(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::BF16(v) => v.into_iter().map(|x| bf16_to_f32(x) as i32).collect(),
            HostData::F16(v) => v.into_iter().map(|x| f16_to_f32(x) as i32).collect(),
            HostData::I8(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::I16(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::I64(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::U8(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::U32(v) => v.into_iter().map(|x| x as i32).collect(),
            HostData::Bool(v) => v.into_iter().map(i32::from).collect(),
        }
    }

    pub fn into_vec_i64(self) -> Vec<i64> {
        match self.data {
            HostData::I64(v) => v,
            HostData::F32(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::F64(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::BF16(v) => v.into_iter().map(|x| bf16_to_f32(x) as i64).collect(),
            HostData::F16(v) => v.into_iter().map(|x| f16_to_f32(x) as i64).collect(),
            HostData::I8(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::I16(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::I32(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::U8(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::U32(v) => v.into_iter().map(|x| x as i64).collect(),
            HostData::Bool(v) => v.into_iter().map(i64::from).collect(),
        }
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        match &self.data {
            HostData::F32(v) => v.clone(),
            HostData::F64(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::BF16(v) => v.iter().map(|&x| bf16_to_f32(x)).collect(),
            HostData::F16(v) => v.iter().map(|&x| f16_to_f32(x)).collect(),
            HostData::I8(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I16(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I32(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I64(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::U8(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::U32(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    pub fn to_vec_f64(&self) -> Vec<f64> {
        match &self.data {
            HostData::F32(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::F64(v) => v.clone(),
            HostData::BF16(v) => v.iter().map(|&x| bf16_to_f32(x) as f64).collect(),
            HostData::F16(v) => v.iter().map(|&x| f16_to_f32(x) as f64).collect(),
            HostData::I8(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::I16(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::I32(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::I64(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::U8(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::U32(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    pub fn item_f32(&self) -> Result<f32> {
        let vals = self.to_vec_f32();
        if vals.len() != 1 {
            return Err(Error::msg(format!(
                "item_f32 requires a 1-element tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok(vals[0])
    }

    pub fn item_f64(&self) -> Result<f64> {
        let vals = self.to_vec_f64();
        if vals.len() != 1 {
            return Err(Error::msg(format!(
                "item_f64 requires a 1-element tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok(vals[0])
    }

    pub fn le_bytes(&self) -> Vec<u8> {
        match &self.data {
            HostData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::BF16(v) | HostData::F16(v) => {
                v.iter().flat_map(|x| x.to_le_bytes()).collect()
            }
            HostData::I8(v) => v.iter().map(|&x| x as u8).collect(),
            HostData::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::U8(v) => v.clone(),
            HostData::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::Bool(v) => v.iter().map(|&x| x as u8).collect(),
        }
    }
}

/// Buffers of finished owned uploads ([`crate::Tensor::from_host_owned_on`]), kept for
/// [`recycled_bf16`] once a caller has asked for one.
static SPENT: Mutex<Vec<Vec<u16>>> = Mutex::new(Vec::new());
static RECYCLING: AtomicBool = AtomicBool::new(false);
/// The most spent buffers kept; more are freed.
const SPENT_KEPT: usize = 64;

/// A zeroed bf16 buffer of `len` elements, reusing the memory of a finished owned upload of the
/// same length when there is one. A loop that builds a large input every step and hands it to
/// [`crate::Tensor::from_host_owned_on`] then refills the same memory: a fresh buffer is mapped
/// and faulted in by whoever fills it, and unmapped on the thread that drives the devices when
/// its transfer is done, which costs a busy multi-threaded process tens of milliseconds a step.
pub fn recycled_bf16(len: usize) -> Vec<u16> {
    RECYCLING.store(true, Ordering::Relaxed);
    let reused = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        spent
            .iter()
            .rposition(|v| v.len() == len)
            .map(|i| spent.swap_remove(i))
    };

    match reused {
        Some(mut v) => {
            v.fill(0);
            v
        }
        None => vec![0u16; len],
    }
}

/// Keeps the buffer of a finished owned upload for [`recycled_bf16`] once that is in use, and
/// frees it otherwise.
pub(crate) fn recycle(host: HostTensor) {
    if !RECYCLING.load(Ordering::Relaxed) {
        return;
    }

    let HostData::BF16(v) = host.data else { return };
    let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
    if spent.len() < SPENT_KEPT {
        spent.push(v);
    }
}

fn check_len(len: usize, shape: &[usize]) -> Result<()> {
    let expected: usize = shape.iter().product();
    if len != expected {
        return Err(Error::msg(format!(
            "data length {} does not match shape {:?} ({} elements)",
            len, shape, expected
        )));
    }
    Ok(())
}

fn format_typed<T: fmt::Display>(data: &[T], shape: &[usize]) -> String {
    fn rec<T: fmt::Display>(data: &[T], shape: &[usize]) -> String {
        if shape.is_empty() {
            return format!("{}", data[0]);
        }
        let inner: usize = shape[1..].iter().product::<usize>().max(1);
        let parts: Vec<String> = (0..shape[0])
            .map(|i| rec(&data[i * inner..(i + 1) * inner], &shape[1..]))
            .collect();
        format!("[{}]", parts.join(", "))
    }
    rec(data, shape)
}

impl fmt::Display for HostTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values = match &self.data {
            HostData::F32(v) => format_typed(v, &self.shape),
            HostData::F64(v) => format_typed(v, &self.shape),
            HostData::BF16(v) => {
                let f: Vec<f32> = v.iter().map(|&x| bf16_to_f32(x)).collect();
                format_typed(&f, &self.shape)
            }
            HostData::F16(v) => {
                let f: Vec<f32> = v.iter().map(|&x| f16_to_f32(x)).collect();
                format_typed(&f, &self.shape)
            }
            HostData::I8(v) => format_typed(v, &self.shape),
            HostData::I16(v) => format_typed(v, &self.shape),
            HostData::I32(v) => format_typed(v, &self.shape),
            HostData::I64(v) => format_typed(v, &self.shape),
            HostData::U8(v) => format_typed(v, &self.shape),
            HostData::U32(v) => format_typed(v, &self.shape),
            HostData::Bool(v) => format_typed(v, &self.shape),
        };
        write!(f, "{} : {}", values, self.dtype())
    }
}
