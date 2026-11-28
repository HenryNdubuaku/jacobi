//! DLPack C-ABI tensor interchange (`to_dlpack` / `from_dlpack`).
//!
//! Exports Jacobi [`Tensor`]s as standard `DLManagedTensor` structures (using zero-copy PJRT
//! external buffer references when supported by the backend, falling back cleanly to owned
//! native-endian host buffers otherwise) and imports external `DLManagedTensor` buffers from
//! PyTorch, NumPy, JAX, CuPy, or C/C++ libraries.

use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;

use crate::backend::pjrt::Buffer;
use crate::error::{Error, Result};
use crate::ir::graph::Dtype;
use crate::tensor::{Tensor, TensorInner};

// Standard DLPack device type codes (dlpack.h).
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

// Standard DLPack dtype codes (dlpack.h).
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_BOOL: u8 = 6;

/// DLPack device descriptor (`DLDevice`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

/// DLPack scalar data type descriptor (`DLDataType`).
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

/// Core DLPack tensor header (`DLTensor`).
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

/// Managed DLPack tensor with ownership deleter (`DLManagedTensor`).
#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

enum BackingStorage {
    /// Zero-copy reference to a live PJRT device buffer with an active external reference count.
    PjrtExternal(Rc<Buffer>),
    /// Owned contiguous native-endian host bytes (kept alive until `deleter` drops `DlPackOwner`).
    OwnedHost(#[allow(dead_code)] Vec<u8>),
}

struct DlPackOwner {
    storage: BackingStorage,
    _shape: Box<[i64]>,
    _strides: Box<[i64]>,
}

unsafe extern "C" fn jacobi_dlpack_deleter(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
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

/// Safe RAII owner of a `DLManagedTensor*`.
///
/// Dropping a `DlPackCapsule` automatically invokes its DLPack `deleter`. Call [`Self::into_raw`]
/// to transfer ownership to an external C/Python consumer (such as `torch.from_dlpack`), or pass
/// it to [`from_dlpack`] to import back into a Jacobi [`Tensor`].
pub struct DlPackCapsule {
    ptr: *mut DLManagedTensor,
}

impl DlPackCapsule {
    /// Wrap a raw `DLManagedTensor*` produced by an external runtime.
    ///
    /// # Safety
    /// `ptr` must be a valid non-null `DLManagedTensor` owned by the caller, whose `deleter`
    /// may be invoked once when this capsule is dropped or consumed.
    pub unsafe fn from_raw(ptr: *mut DLManagedTensor) -> Result<Self> {
        if ptr.is_null() {
            return Err(Error::msg("DLManagedTensor pointer is null"));
        }
        Ok(Self { ptr })
    }

    /// Borrow the underlying raw `DLManagedTensor*` without transferring ownership.
    pub fn as_ptr(&self) -> *const DLManagedTensor {
        self.ptr
    }

    /// Transfer ownership of the raw `DLManagedTensor*` to a foreign consumer (e.g. PyTorch).
    /// After calling this, the consumer is responsible for invoking `deleter`.
    pub fn into_raw(mut self) -> *mut DLManagedTensor {
        let p = self.ptr;
        self.ptr = ptr::null_mut();
        p
    }

    pub fn dl_tensor(&self) -> &DLTensor {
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
        let s = unsafe { std::slice::from_raw_parts(t.shape, t.ndim as usize) };
        s.iter().map(|&d| d as usize).collect()
    }

    /// Consume this capsule and convert it into a Jacobi [`Tensor`].
    pub fn to_tensor(self) -> Result<Tensor> {
        from_dlpack(self)
    }
}

impl Drop for DlPackCapsule {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let p = self.ptr;
            self.ptr = ptr::null_mut();
            unsafe {
                if let Some(del) = (*p).deleter {
                    del(p);
                }
            }
        }
    }
}

/// Export a concrete Jacobi [`Tensor`] as a standard [`DlPackCapsule`] (`DLManagedTensor`).
///
/// Uses zero-copy PJRT external device memory pointers (`PJRT_Buffer_OpaqueDeviceMemoryDataPointer`)
/// whenever supported by the backend (`kDLCPU`, `kDLCUDA`, `kDLROCM`, `kDLOneAPI`), and falls back
/// seamlessly to an owned native-endian host `kDLCPU` buffer otherwise.
pub fn to_dlpack(tensor: &Tensor) -> Result<DlPackCapsule> {
    let concrete = match &tensor.inner {
        TensorInner::Concrete(c) => c,
        TensorInner::Traced(_) | TensorInner::Abstract { .. } => {
            return Err(Error::msg(
                "to_dlpack() requires a concrete tensor outside jit/grad/vmap",
            ));
        }
        TensorInner::Error(e) => return Err(e.clone()),
    };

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

    // Attempt true zero-copy export via PJRT external buffer reference.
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

/// Import a [`DlPackCapsule`] into a Jacobi [`Tensor`], invoking the capsule's `deleter` once
/// the data has been materialized on the active PJRT backend.
pub fn from_dlpack(capsule: DlPackCapsule) -> Result<Tensor> {
    let raw = capsule.into_raw();
    unsafe { from_dlpack_ptr(raw) }
}

/// Import a raw `DLManagedTensor*` (for example from PyTorch, NumPy, or C/C++ FFI) into a Jacobi
/// [`Tensor`]. Always calls the tensor's `deleter` before returning.
///
/// # Safety
/// `ptr` must be a valid, owned `DLManagedTensor*` following the DLPack specification.
pub unsafe fn from_dlpack_ptr(ptr: *mut DLManagedTensor) -> Result<Tensor> {
    // Wrap in DlPackCapsule immediately so `deleter` is guaranteed to run even on early error.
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

    let base_ptr = unsafe { (dl.data as *const u8).add(dl.byte_offset as usize) };
    let expected_strides = c_contiguous_strides(&shape);
    let is_contiguous = if dl.strides.is_null() || ndim == 0 {
        true
    } else {
        let strides = unsafe { std::slice::from_raw_parts(dl.strides, ndim) };
        strides
            .iter()
            .zip(&expected_strides)
            .zip(&shape)
            .all(|((&s, &es), &dim)| dim <= 1 || s == es)
    };

    if is_contiguous {
        let bytes = unsafe { std::slice::from_raw_parts(base_ptr, numel * elem_size) };
        Tensor::from_raw_bytes(bytes, &shape, dtype)
    } else {
        // Gather strided elements into a contiguous native-endian byte buffer.
        let strides = unsafe { std::slice::from_raw_parts(dl.strides, ndim) };
        let mut out = Vec::with_capacity(numel * elem_size);
        let mut coords = vec![0usize; ndim];
        for _ in 0..numel {
            let mut elem_off: isize = 0;
            for d in 0..ndim {
                elem_off += coords[d] as isize * strides[d] as isize;
            }
            let src = unsafe { base_ptr.offset(elem_off * elem_size as isize) };
            let chunk = unsafe { std::slice::from_raw_parts(src, elem_size) };
            out.extend_from_slice(chunk);

            // Increment row-major multi-index.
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
