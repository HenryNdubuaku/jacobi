use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;

use crate::backend::pjrt::Buffer;
use crate::error::{Error, Result};
use crate::ir::graph::Dtype;
use crate::tensor::Tensor;

pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;
pub const K_DL_CUDA_HOST: i32 = 3;
pub const K_DL_OPENCL: i32 = 4;
pub const K_DL_VULKAN: i32 = 7;
pub const K_DL_METAL: i32 = 8;
pub const K_DL_VPI: i32 = 9;
pub const K_DL_ROCM: i32 = 10;
pub const K_DL_ROCM_HOST: i32 = 11;
pub const K_DL_CUDA_MANAGED: i32 = 13;
pub const K_DL_ONE_API: i32 = 14;

pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_BOOL: u8 = 6;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

impl DLDataType {
    pub fn from_dtype(dtype: Dtype) -> Result<Self> {
        let (code, bits) = match dtype {
            Dtype::I1 => (K_DL_BOOL, 8),
            Dtype::I8 => (K_DL_INT, 8),
            Dtype::I16 => (K_DL_INT, 16),
            Dtype::I32 => (K_DL_INT, 32),
            Dtype::I64 => (K_DL_INT, 64),
            Dtype::U8 => (K_DL_UINT, 8),
            Dtype::U32 => (K_DL_UINT, 32),
            Dtype::F16 => (K_DL_FLOAT, 16),
            Dtype::F32 => (K_DL_FLOAT, 32),
            Dtype::F64 => (K_DL_FLOAT, 64),
            Dtype::BF16 => (K_DL_BFLOAT, 16),
            other => {
                return Err(Error::msg(format!(
                    "DLPack does not define a standard dtype code for {}",
                    other
                )));
            }
        };
        Ok(Self {
            code,
            bits,
            lanes: 1,
        })
    }

    pub fn to_dtype(self) -> Result<Dtype> {
        if self.lanes != 1 {
            return Err(Error::msg(format!(
                "DLPack vectorized lanes ({}) are not supported",
                self.lanes
            )));
        }
        match (self.code, self.bits) {
            (K_DL_BOOL, 8) => Ok(Dtype::I1),
            (K_DL_INT, 8) => Ok(Dtype::I8),
            (K_DL_INT, 16) => Ok(Dtype::I16),
            (K_DL_INT, 32) => Ok(Dtype::I32),
            (K_DL_INT, 64) => Ok(Dtype::I64),
            (K_DL_UINT, 8) => Ok(Dtype::U8),
            (K_DL_UINT, 32) => Ok(Dtype::U32),
            (K_DL_FLOAT, 16) => Ok(Dtype::F16),
            (K_DL_FLOAT, 32) => Ok(Dtype::F32),
            (K_DL_FLOAT, 64) => Ok(Dtype::F64),
            (K_DL_BFLOAT, 16) => Ok(Dtype::BF16),
            (c, b) => Err(Error::msg(format!(
                "unsupported DLPack dtype (code={}, bits={})",
                c, b
            ))),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

enum BackingStorage {
    PjrtExternal(Rc<Buffer>),

    OwnedHost(#[allow(dead_code)] Vec<u8>),
}

struct DlPackOwner {
    storage: BackingStorage,
    _shape: Box<[i64]>,
    _strides: Box<[i64]>,
}

// SAFETY: DLPack deleter callback invoked at most once with a `DLManagedTensor` allocated by `to_dlpack`.
unsafe extern "C" fn jacobi_dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    // SAFETY: `managed` was allocated via `Box::into_raw` in `to_dlpack`, its `manager_ctx`
    // (when non-null) was allocated via `Box::into_raw(Box<DlPackOwner>)`, and DLPack guarantees
    // the deleter is called at most once.
    unsafe {
        let boxed_managed = Box::from_raw(managed);
        if !boxed_managed.manager_ctx.is_null() {
            let owner = Box::from_raw(boxed_managed.manager_ctx as *mut DlPackOwner);
            if let BackingStorage::PjrtExternal(ref buf) = owner.storage {
                let _ = buf.release_external_ref();
            }
            drop(owner);
        }
    }
}

fn c_contiguous_strides(shape: &[usize]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    let mut acc = 1i64;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc *= shape[i].max(1) as i64;
    }
    strides
}

pub struct DlPackCapsule {
    ptr: *mut DLManagedTensor,
}

impl DlPackCapsule {
    /// Wraps a raw `DLManagedTensor` pointer in an owning [`DlPackCapsule`].
    ///
    /// # Safety
    ///
    /// `ptr` must be null (returns an error) or a uniquely owned, properly initialized
    /// `DLManagedTensor` whose `dl_tensor` fields remain valid until its `deleter` is invoked
    /// on drop.
    pub unsafe fn from_raw(ptr: *mut DLManagedTensor) -> Result<Self> {
        if ptr.is_null() {
            return Err(Error::msg("DLManagedTensor pointer is null"));
        }
        Ok(Self { ptr })
    }

    pub fn as_ptr(&self) -> *const DLManagedTensor {
        self.ptr
    }

    pub fn into_raw(mut self) -> *mut DLManagedTensor {
        let p = self.ptr;
        self.ptr = ptr::null_mut();
        p
    }

    pub fn dl_tensor(&self) -> &DLTensor {
        // SAFETY: `self.ptr` is guaranteed non-null and valid for the lifetime of `self`.
        unsafe { &(*self.ptr).dl_tensor }
    }

    pub fn device(&self) -> DLDevice {
        self.dl_tensor().device
    }

    pub fn dtype(&self) -> Result<Dtype> {
        self.dl_tensor().dtype.to_dtype()
    }

    pub fn shape(&self) -> Vec<usize> {
        let t = self.dl_tensor();
        if t.ndim <= 0 || t.shape.is_null() {
            return Vec::new();
        }
        // SAFETY: `t.ndim > 0` and `t.shape` is non-null; the DLManagedTensor contract guarantees
        // `t.shape` points to `t.ndim` initialized `i64` dimensions.
        let s = unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) };
        s.iter().map(|&d| d as usize).collect()
    }

    pub fn to_tensor(self) -> Result<Tensor> {
        from_dlpack(self)
    }
}

impl Drop for DlPackCapsule {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let p = self.ptr;
            self.ptr = ptr::null_mut();
            // SAFETY: `self` uniquely owns `p`; nulling `self.ptr` first ensures the DLPack
            // deleter is invoked at most once.
            unsafe {
                if let Some(del) = (*p).deleter {
                    del(p);
                }
            }
        }
    }
}

pub fn to_dlpack(tensor: &Tensor) -> Result<DlPackCapsule> {
    let concrete = tensor
        .materialize()
        .map_err(|_| Error::msg("to_dlpack() requires a concrete tensor outside jit/grad/vmap"))?;

    let dl_dtype = DLDataType::from_dtype(concrete.dtype)?;
    let mut shape_box: Box<[i64]> = concrete
        .shape
        .iter()
        .map(|&d| d as i64)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let mut strides_box: Box<[i64]> = c_contiguous_strides(&concrete.shape).into_boxed_slice();

    let shape_ptr = if shape_box.is_empty() {
        ptr::null_mut()
    } else {
        shape_box.as_mut_ptr()
    };
    let strides_ptr = if strides_box.is_empty() {
        ptr::null_mut()
    } else {
        strides_box.as_mut_ptr()
    };

    let dev_id = concrete.buffer.device_index().unwrap_or(0) as i32;
    let dl_dev_type = match concrete.engine.backend_name() {
        "cpu" => Some(K_DL_CPU),
        "cuda" => Some(K_DL_CUDA),
        "rocm" => Some(K_DL_ROCM),
        "oneapi" => Some(K_DL_ONE_API),
        _ => None,
    };

    let (data_ptr, device, storage) = if let Some(dev_type) = dl_dev_type {
        if let Ok(raw_ptr) = concrete.buffer.acquire_external_data_ptr() {
            (
                raw_ptr,
                DLDevice {
                    device_type: dev_type,
                    device_id: dev_id,
                },
                BackingStorage::PjrtExternal(Rc::clone(&concrete.buffer)),
            )
        } else {
            let mut bytes = concrete.engine.download_raw(&concrete.buffer)?.2;
            let p = bytes.as_mut_ptr() as *mut c_void;
            (
                p,
                DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                BackingStorage::OwnedHost(bytes),
            )
        }
    } else {
        let mut bytes = concrete.engine.download_raw(&concrete.buffer)?.2;
        let p = bytes.as_mut_ptr() as *mut c_void;
        (
            p,
            DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            BackingStorage::OwnedHost(bytes),
        )
    };

    let owner = Box::new(DlPackOwner {
        storage,
        _shape: shape_box,
        _strides: strides_box,
    });
    let managed = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr,
            device,
            ndim: concrete.shape.len() as i32,
            dtype: dl_dtype,
            shape: shape_ptr,
            strides: strides_ptr,
            byte_offset: 0,
        },
        manager_ctx: Box::into_raw(owner) as *mut c_void,
        deleter: Some(jacobi_dlpack_deleter),
    });
    Ok(DlPackCapsule {
        ptr: Box::into_raw(managed),
    })
}

pub fn from_dlpack(capsule: DlPackCapsule) -> Result<Tensor> {
    let raw = capsule.into_raw();
    // SAFETY: `capsule` owned a valid `DLManagedTensor` pointer, and `into_raw()` transfers
    // unique ownership directly to `from_dlpack_ptr`.
    unsafe { from_dlpack_ptr(raw) }
}

/// Imports a [`Tensor`] from a raw `DLManagedTensor` pointer, taking ownership of the capsule
/// and invoking its deleter before returning.
///
/// # Safety
///
/// `ptr` must be a valid, uniquely owned `DLManagedTensor` pointer whose `dl_tensor` metadata
/// (`shape`, `strides`, `data`, `byte_offset`, `ndim`, `dtype`) describes valid readable host
/// memory for the tensor's elements, and whose `deleter` (if present) is safe to call once.
pub unsafe fn from_dlpack_ptr(ptr: *mut DLManagedTensor) -> Result<Tensor> {
    // SAFETY: Caller guarantees `ptr` is a uniquely owned, valid `DLManagedTensor` pointer.
    let capsule = unsafe { DlPackCapsule::from_raw(ptr)? };
    let dl = capsule.dl_tensor();
    let dtype = dl.dtype.to_dtype()?;
    if dl.ndim < 0 {
        return Err(Error::msg(format!("invalid DLPack ndim {}", dl.ndim)));
    }
    let ndim = dl.ndim as usize;
    let shape: Vec<usize> = if ndim == 0 {
        Vec::new()
    } else {
        if dl.shape.is_null() {
            return Err(Error::msg("DLTensor has ndim > 0 but null shape pointer"));
        }
        // SAFETY: `dl.shape` is non-null and valid for `ndim` initialized `i64` elements per DLPack.
        let raw_shape = unsafe { std::slice::from_raw_parts(dl.shape, ndim) };
        let mut out = Vec::with_capacity(ndim);
        for &d in raw_shape {
            if d < 0 {
                return Err(Error::msg(format!("negative DLPack dimension {}", d)));
            }
            out.push(d as usize);
        }
        out
    };

    let host_readable = matches!(
        dl.device.device_type,
        K_DL_CPU | K_DL_CUDA_HOST | K_DL_ROCM_HOST | K_DL_CUDA_MANAGED
    );
    if !host_readable {
        return Err(Error::msg(format!(
            "cannot import non-host DLPack device_type={} directly from host memory (move to CPU or use a matching device runtime)",
            dl.device.device_type
        )));
    }

    let elem_size = dtype.byte_size();
    let numel: usize = shape.iter().product();
    if numel == 0 {
        return Tensor::from_raw_bytes(&[], &shape, dtype);
    }
    if dl.data.is_null() {
        return Err(Error::msg(
            "DLTensor has non-empty shape but null data pointer",
        ));
    }

    // SAFETY: `dl.data` is non-null and `dl.byte_offset` lies within the tensor's backing allocation.
    let base_ptr = unsafe { (dl.data as *const u8).add(dl.byte_offset as usize) };
    let expected_strides = c_contiguous_strides(&shape);
    let is_contiguous = if dl.strides.is_null() || ndim == 0 {
        true
    } else {
        // SAFETY: `dl.strides` is non-null and valid for `ndim` initialized `i64` elements per DLPack.
        let strides = unsafe { std::slice::from_raw_parts(dl.strides, ndim) };
        strides
            .iter()
            .zip(&expected_strides)
            .zip(&shape)
            .all(|((&s, &es), &dim)| dim <= 1 || s == es)
    };

    if is_contiguous {
        // SAFETY: Contiguous host-readable DLPack buffer has `numel * elem_size` initialized bytes at `base_ptr`.
        let bytes = unsafe { std::slice::from_raw_parts(base_ptr, numel * elem_size) };
        Tensor::from_raw_bytes(bytes, &shape, dtype)
    } else {
        // SAFETY: `dl.strides` is non-null (otherwise `is_contiguous` is true) and valid for `ndim` elements.
        let strides = unsafe { std::slice::from_raw_parts(dl.strides, ndim) };
        let mut out = Vec::with_capacity(numel * elem_size);
        let mut coords = vec![0usize; ndim];
        for _ in 0..numel {
            let mut elem_off: isize = 0;
            for d in 0..ndim {
                elem_off += coords[d] as isize * strides[d] as isize;
            }
            // SAFETY: Each strided coordinate `(coords)` maps to an in-bounds element within the DLPack buffer.
            let src = unsafe { base_ptr.offset(elem_off * elem_size as isize) };
            // SAFETY: `src` points to `elem_size` readable bytes for this tensor element.
            let chunk = unsafe { std::slice::from_raw_parts(src, elem_size) };
            out.extend_from_slice(chunk);

            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Tensor::from_raw_bytes(&out, &shape, dtype)
    }
}
