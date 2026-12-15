#![allow(non_camel_case_types, non_snake_case, dead_code)]

mod abi;
mod client;
mod exec;

pub use client::{Api, Client};
pub use exec::{Buffer, LoadedExecutable, PendingEvent};

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::io::Write;
use std::ptr;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::error::{Error, Result};

pub(crate) fn native_logs_enabled() -> bool {
    for key in ["JACOBI_LOGS", "VECTOR_LOGS"] {
        if let Some(val) = std::env::var_os(key) {
            let s = val.to_string_lossy().to_ascii_lowercase();
            if !s.is_empty() && !matches!(s.as_str(), "0" | "false" | "no" | "off") {
                return true;
            }
        }
    }
    false
}

#[cfg(unix)]
pub(super) struct NativeLogSilencer {
    _lock: Option<MutexGuard<'static, ()>>,
    saved_stderr: Option<c_int>,
    saved_stdout: Option<c_int>,
}

#[cfg(unix)]
impl NativeLogSilencer {
    pub(super) fn new(silence_stdout: bool) -> Self {
        use std::os::unix::io::AsRawFd;

        // SAFETY: Standard POSIX libc fd-duplication and stdio flush symbols.
        unsafe extern "C" {
            fn dup(oldfd: c_int) -> c_int;
            fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
            fn fflush(stream: *mut c_void) -> c_int;
        }

        if native_logs_enabled() {
            return Self {
                _lock: None,
                saved_stderr: None,
                saved_stdout: None,
            };
        }

        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let lock = LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        // SAFETY: Passing NULL to `fflush` flushes all open C stdio output streams while `LOCK` is held.
        unsafe {
            fflush(ptr::null_mut());
        }

        let devnull = match std::fs::OpenOptions::new().write(true).open("/dev/null") {
            Ok(f) => f,
            Err(_) => {
                return Self {
                    _lock: Some(lock),
                    saved_stderr: None,
                    saved_stdout: None,
                };
            }
        };
        let null_fd = devnull.as_raw_fd();

        // SAFETY: `LOCK` serializes fd redirection; `null_fd` is a valid open descriptor to `/dev/null`
        // and `saved` is checked `>= 0` before redirecting fd 2.
        let saved_stderr = unsafe {
            let saved = dup(2);
            if saved >= 0 {
                dup2(null_fd, 2);
                Some(saved)
            } else {
                None
            }
        };

        let saved_stdout = if silence_stdout {
            // SAFETY: `LOCK` serializes fd redirection; `null_fd` is valid and `saved` is checked `>= 0`
            // before redirecting fd 1.
            unsafe {
                let saved = dup(1);
                if saved >= 0 {
                    dup2(null_fd, 1);
                    Some(saved)
                } else {
                    None
                }
            }
        } else {
            None
        };

        drop(devnull);

        Self {
            _lock: Some(lock),
            saved_stderr,
            saved_stdout,
        }
    }
}

#[cfg(unix)]
impl Drop for NativeLogSilencer {
    fn drop(&mut self) {
        // SAFETY: Standard POSIX libc fd restoration and stdio flush symbols.
        unsafe extern "C" {
            fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
            fn close(fd: c_int) -> c_int;
            fn fflush(stream: *mut c_void) -> c_int;
        }

        if self.saved_stderr.is_some() || self.saved_stdout.is_some() {
            // SAFETY: `self._lock` is still held during drop; each saved fd came from `dup`,
            // is restored via `dup2`, and is closed exactly once via `Option::take`.
            unsafe {
                fflush(ptr::null_mut());
                if let Some(fd) = self.saved_stderr.take() {
                    dup2(fd, 2);
                    close(fd);
                }
                if let Some(fd) = self.saved_stdout.take() {
                    dup2(fd, 1);
                    close(fd);
                }
            }
        }
    }
}

#[cfg(not(unix))]
pub(super) struct NativeLogSilencer;

#[cfg(not(unix))]
impl NativeLogSilencer {
    pub(super) fn new(_silence_stdout: bool) -> Self {
        Self
    }
}

#[cfg(unix)]
pub(super) mod dl {
    use super::*;

    #[cfg(target_os = "macos")]
    const RTLD_FLAGS: c_int = 0x2 | 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_FLAGS: c_int = 0x2;

    // SAFETY: Standard POSIX dynamic linker (`libdl`) symbols.
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    /// Dynamically loads the shared library at `path` and returns its opaque handle.
    ///
    /// # Safety
    ///
    /// Loading a shared library runs its native constructors; `path` must refer to a trusted
    /// library compatible with this process.
    pub unsafe fn open(path: &str) -> Result<*mut c_void> {
        let cpath = CString::new(path).map_err(|_| Error::msg("plugin path contains null byte"))?;
        // SAFETY: `cpath` is a valid NUL-terminated C string; caller vouches for loading `path`.
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_FLAGS) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns a thread-local C string describing the preceding `dlopen` failure, or null.
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "dlopen failed".to_string()
            } else {
                // SAFETY: `err` is non-null and guaranteed NUL-terminated by `dlerror`.
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(Error::msg(msg));
        }
        Ok(handle)
    }

    /// Resolves a NUL-terminated symbol `name` from a loaded library `handle`.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid handle returned by `open`, and `name` must be a NUL-terminated
    /// byte slice.
    pub unsafe fn symbol(handle: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        // SAFETY: Caller guarantees `handle` is valid and `name` is NUL-terminated.
        let sym = unsafe { dlsym(handle, name.as_ptr() as *const c_char) };
        if sym.is_null() {
            // SAFETY: `dlerror` returns a thread-local C string describing the preceding `dlsym` failure, or null.
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "symbol not found".to_string()
            } else {
                // SAFETY: `err` is non-null and guaranteed NUL-terminated by `dlerror`.
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(Error::msg(msg));
        }
        Ok(sym)
    }
}

#[cfg(windows)]
pub(super) mod dl {
    use super::*;

    // SAFETY: Standard Win32 `kernel32` dynamic library loading symbols.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    /// Dynamically loads the DLL at `path` and returns its module handle.
    ///
    /// # Safety
    ///
    /// Loading a DLL runs its `DllMain`; `path` must refer to a trusted library compatible with
    /// this process.
    pub unsafe fn open(path: &str) -> Result<*mut c_void> {
        let cpath = CString::new(path).map_err(|_| Error::msg("plugin path contains null byte"))?;
        // SAFETY: `cpath` is a valid NUL-terminated C string; caller vouches for loading `path`.
        let handle = unsafe { LoadLibraryA(cpath.as_ptr()) };
        if handle.is_null() {
            return Err(Error::msg(format!("LoadLibraryA failed for {}", path)));
        }
        Ok(handle)
    }

    /// Resolves a NUL-terminated exported symbol `name` from a loaded DLL `handle`.
    ///
    /// # Safety
    ///
    /// `handle` must be a valid module handle returned by `open`, and `name` must be a
    /// NUL-terminated byte slice.
    pub unsafe fn symbol(handle: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        // SAFETY: Caller guarantees `handle` is valid and `name` is NUL-terminated.
        let sym = unsafe { GetProcAddress(handle, name.as_ptr() as *const c_char) };
        if sym.is_null() {
            return Err(Error::msg("GetProcAddress failed"));
        }
        Ok(sym)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub index: usize,
    pub id: i32,
    pub process_index: i32,
    pub local_hardware_id: i32,
    pub kind: String,
    pub debug_string: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryStats {
    pub device_index: usize,
    pub bytes_in_use: i64,
    pub peak_bytes_in_use: Option<i64>,
    pub num_allocs: Option<i64>,
    pub largest_alloc_size: Option<i64>,
    pub bytes_limit: Option<i64>,
    pub bytes_reserved: Option<i64>,
    pub peak_bytes_reserved: Option<i64>,
    pub bytes_reservable_limit: Option<i64>,
    pub largest_free_block_bytes: Option<i64>,
    pub pool_bytes: Option<i64>,
    pub peak_pool_bytes: Option<i64>,
    pub peak_allocated_bytes: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferType {
    Pred = 1,
    S8 = 2,
    S16 = 3,
    S32 = 4,
    S64 = 5,
    U8 = 6,
    U32 = 8,
    F16 = 10,
    F32 = 11,
    F64 = 12,
    BF16 = 13,
    F8E5M2 = 16,
    F8E4M3FN = 17,
    F8E8M0FNU = 28,
    F4E2M1FN = 29,
}

impl BufferType {
    pub(super) fn from_raw(v: c_uint) -> Result<Self> {
        match v {
            1 => Ok(Self::Pred),
            2 => Ok(Self::S8),
            3 => Ok(Self::S16),
            4 => Ok(Self::S32),
            5 => Ok(Self::S64),
            6 => Ok(Self::U8),
            8 => Ok(Self::U32),
            10 => Ok(Self::F16),
            11 => Ok(Self::F32),
            12 => Ok(Self::F64),
            13 => Ok(Self::BF16),
            16 => Ok(Self::F8E5M2),
            17 => Ok(Self::F8E4M3FN),
            28 => Ok(Self::F8E8M0FNU),
            29 => Ok(Self::F4E2M1FN),
            other => Err(Error::msg(format!(
                "unsupported PJRT buffer type code {}",
                other
            ))),
        }
    }
}
