use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use crate::error::{Error, Result};

pub struct MmapFile {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    data: Vec<u8>,
}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;

    // SAFETY: Standard POSIX `mmap`/`munmap` libc symbols.
    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
}

impl MmapFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let file = File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Self {
                    ptr: std::ptr::NonNull::dangling().as_ptr(),
                    len: 0,
                });
            }
            // SAFETY: `file` is a valid open descriptor and `len > 0`; `MAP_PRIVATE | PROT_READ`
            // creates a read-only mapping of `len` bytes starting at offset 0.
            let ptr = unsafe {
                sys::mmap(
                    std::ptr::null_mut(),
                    len,
                    sys::PROT_READ,
                    sys::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == (!0usize as *mut std::ffi::c_void) {
                return Err(Error::msg(format!(
                    "mmap failed for {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                )));
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
            })
        }
        #[cfg(not(unix))]
        {
            let data = std::fs::read(path)?;
            Ok(Self { data })
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        #[cfg(unix)]
        {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: `self.ptr` is a non-null read-only mmap region of `self.len` bytes
                // that remains mapped for the lifetime of `self`.
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }
        #[cfg(not(unix))]
        {
            &self.data
        }
    }
}

#[cfg(unix)]
// SAFETY: `MmapFile` holds an immutable `PROT_READ | MAP_PRIVATE` mapping whose address and length
// remain valid and unmodified until `Drop`.
unsafe impl Send for MmapFile {}

#[cfg(unix)]
// SAFETY: Concurrent shared reads from an immutable `PROT_READ | MAP_PRIVATE` mapping are data-race free.
unsafe impl Sync for MmapFile {}

impl Deref for MmapFile {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(unix)]
impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` come from a successful `mmap` in `MmapFile::open`
            // and are unmapped exactly once on drop.
            unsafe {
                let _ = sys::munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}
