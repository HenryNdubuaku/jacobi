#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::io::Write;
use std::ptr;
use std::rc::Rc;
use std::slice;
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::backend::distributed::{DistributedConfig, KvError, KvStoreClient};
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
struct NativeLogSilencer {
    _lock: Option<MutexGuard<'static, ()>>,
    saved_stderr: Option<c_int>,
    saved_stdout: Option<c_int>,
}

#[cfg(unix)]
impl NativeLogSilencer {
    fn new(silence_stdout: bool) -> Self {
        use std::os::unix::io::AsRawFd;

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
        unsafe extern "C" {
            fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
            fn close(fd: c_int) -> c_int;
            fn fflush(stream: *mut c_void) -> c_int;
        }

        if self.saved_stderr.is_some() || self.saved_stdout.is_some() {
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
struct NativeLogSilencer;

#[cfg(not(unix))]
impl NativeLogSilencer {
    fn new(_silence_stdout: bool) -> Self {
        Self
    }
}

#[cfg(unix)]
mod dl {
    use super::*;

    #[cfg(target_os = "macos")]
    const RTLD_FLAGS: c_int = 0x2 | 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_FLAGS: c_int = 0x2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    pub unsafe fn open(path: &str) -> Result<*mut c_void> {
        let cpath = CString::new(path).map_err(|_| Error::msg("plugin path contains null byte"))?;
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_FLAGS) };
        if handle.is_null() {
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "dlopen failed".to_string()
            } else {
                unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(Error::msg(msg));
        }
        Ok(handle)
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        let sym = unsafe { dlsym(handle, name.as_ptr() as *const c_char) };
        if sym.is_null() {
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "symbol not found".to_string()
            } else {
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
mod dl {
    use super::*;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open(path: &str) -> Result<*mut c_void> {
        let cpath = CString::new(path).map_err(|_| Error::msg("plugin path contains null byte"))?;
        let handle = unsafe { LoadLibraryA(cpath.as_ptr()) };
        if handle.is_null() {
            return Err(Error::msg(format!("LoadLibraryA failed for {}", path)));
        }
        Ok(handle)
    }

    pub unsafe fn symbol(handle: *mut c_void, name: &[u8]) -> Result<*mut c_void> {
        let sym = unsafe { GetProcAddress(handle, name.as_ptr() as *const c_char) };
        if sym.is_null() {
            return Err(Error::msg("GetProcAddress failed"));
        }
        Ok(sym)
    }
}

#[repr(C)]
struct PJRT_Extension_Base {
    struct_size: usize,
    type_: c_uint,
    next: *mut PJRT_Extension_Base,
}

const PJRT_EXTENSION_TYPE_FFI: c_uint = 5;

#[repr(C)]
struct PJRT_FFI_Register_Handler_Args {
    struct_size: usize,
    target_name: *const c_char,
    target_name_size: usize,
    handler: *mut c_void,
    platform_name: *const c_char,
    platform_name_size: usize,
    traits: c_uint,
}

#[repr(C)]
struct PJRT_FFI_Extension {
    base: PJRT_Extension_Base,
    type_register: *const c_void,
    user_data_add: *const c_void,
    register_handler:
        Option<unsafe extern "C" fn(*mut PJRT_FFI_Register_Handler_Args) -> *mut PJRT_Error>,
}

#[repr(C)]
struct PJRT_Error {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Event {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Client {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Device {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Memory {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Executable {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_LoadedExecutable {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_SerializedExecutable {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Buffer {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Buffer_MemoryLayout {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
enum PJRT_NamedValue_Type {
    String = 0,
    Int64 = 1,
    Int64List = 2,
    Float = 3,
    Bool = 4,
}

#[repr(C)]
#[derive(Clone, Copy)]
union PJRT_NamedValue_Union {
    string_value: *const c_char,
    int64_value: i64,
    int64_array_value: *const i64,
    float_value: f32,
    bool_value: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PJRT_NamedValue {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    name: *const c_char,
    name_size: usize,
    ty: PJRT_NamedValue_Type,
    val: PJRT_NamedValue_Union,
    value_size: usize,
}

#[repr(C)]
struct PJRT_ExecuteContext {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_SendCallbackInfo {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_RecvCallbackInfo {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PJRT_Api_Version {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    major_version: c_int,
    minor_version: c_int,
}

#[repr(C)]
struct PJRT_Plugin_Initialize_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
}

#[repr(C)]
struct PJRT_Error_Destroy_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    error: *mut PJRT_Error,
}

#[repr(C)]
struct PJRT_Error_Message_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    error: *const PJRT_Error,
    message: *const c_char,
    message_size: usize,
}

#[repr(C)]
struct PJRT_Event_Destroy_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    event: *mut PJRT_Event,
}

#[repr(C)]
struct PJRT_Event_IsReady_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    event: *mut PJRT_Event,
    is_ready: bool,
}

#[repr(C)]
struct PJRT_Event_Error_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    event: *mut PJRT_Event,
}

#[repr(C)]
struct PJRT_Event_Await_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    event: *mut PJRT_Event,
}

const PJRT_ERROR_CODE_DEADLINE_EXCEEDED: c_uint = 4;
const PJRT_ERROR_CODE_NOT_FOUND: c_uint = 5;
const PJRT_ERROR_CODE_INTERNAL: c_uint = 13;

type PJRT_CallbackError = unsafe extern "C" fn(c_uint, *const c_char, usize) -> *mut PJRT_Error;
type PJRT_KeyValueValueDeleter = unsafe extern "C" fn(*mut c_char);

#[repr(C)]
struct PJRT_KeyValueGetCallback_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    key: *const c_char,
    key_size: usize,
    timeout_in_ms: c_int,
    callback_error: *const PJRT_CallbackError,
    user_arg: *mut c_void,
    value: *mut c_char,
    value_size: usize,
    value_deleter_callback: Option<PJRT_KeyValueValueDeleter>,
}

#[repr(C)]
struct PJRT_KeyValueTryGetCallback_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    key: *const c_char,
    key_size: usize,
    callback_error: *const PJRT_CallbackError,
    user_arg: *mut c_void,
    value: *mut c_char,
    value_size: usize,
    value_deleter_callback: Option<PJRT_KeyValueValueDeleter>,
}

#[repr(C)]
struct PJRT_KeyValuePutCallback_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    key: *const c_char,
    key_size: usize,
    value: *const c_char,
    value_size: usize,
    callback_error: *const PJRT_CallbackError,
    user_arg: *mut c_void,
}

#[repr(C)]
struct PJRT_Client_ProcessIndex_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
    process_index: c_int,
}

#[repr(C)]
struct PJRT_Client_Devices_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
    devices: *const *mut PJRT_Device,
    num_devices: usize,
}

#[repr(C)]
struct PJRT_Client_Create_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    create_options: *const PJRT_NamedValue,
    num_options: usize,
    kv_get_callback: *const c_void,
    kv_get_user_arg: *mut c_void,
    kv_put_callback: *const c_void,
    kv_put_user_arg: *mut c_void,
    client: *mut PJRT_Client,
    kv_try_get_callback: *const c_void,
    kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
struct PJRT_Client_Destroy_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
}

#[repr(C)]
struct PJRT_DeviceDescription {
    _opaque: [u8; 0],
}

#[repr(C)]
struct PJRT_Device_GetDescription_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device: *mut PJRT_Device,
    device_description: *mut PJRT_DeviceDescription,
}

#[repr(C)]
struct PJRT_DeviceDescription_Id_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device_description: *mut PJRT_DeviceDescription,
    id: c_int,
}

#[repr(C)]
struct PJRT_DeviceDescription_ProcessIndex_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device_description: *mut PJRT_DeviceDescription,
    process_index: c_int,
}

#[repr(C)]
struct PJRT_DeviceDescription_Kind_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device_description: *mut PJRT_DeviceDescription,
    device_kind: *const c_char,
    device_kind_size: usize,
}

#[repr(C)]
struct PJRT_DeviceDescription_DebugString_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device_description: *mut PJRT_DeviceDescription,
    debug_string: *const c_char,
    debug_string_size: usize,
}

#[repr(C)]
struct PJRT_Device_LocalHardwareId_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device: *mut PJRT_Device,
    local_hardware_id: c_int,
}

#[repr(C)]
struct PJRT_Device_MemoryStats_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    device: *mut PJRT_Device,
    bytes_in_use: i64,
    peak_bytes_in_use: i64,
    peak_bytes_in_use_is_set: bool,
    num_allocs: i64,
    num_allocs_is_set: bool,
    largest_alloc_size: i64,
    largest_alloc_size_is_set: bool,
    bytes_limit: i64,
    bytes_limit_is_set: bool,
    bytes_reserved: i64,
    bytes_reserved_is_set: bool,
    peak_bytes_reserved: i64,
    peak_bytes_reserved_is_set: bool,
    bytes_reservable_limit: i64,
    bytes_reservable_limit_is_set: bool,
    largest_free_block_bytes: i64,
    largest_free_block_bytes_is_set: bool,
    pool_bytes: i64,
    pool_bytes_is_set: bool,
    peak_pool_bytes: i64,
    peak_pool_bytes_is_set: bool,
    peak_allocated_bytes: i64,
    peak_allocated_bytes_is_set: bool,
}

#[repr(C)]
struct PJRT_Client_AddressableDevices_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
    addressable_devices: *const *mut PJRT_Device,
    num_addressable_devices: usize,
}

#[repr(C)]
struct PJRT_Program {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    code: *mut c_char,
    code_size: usize,
    format: *const c_char,
    format_size: usize,
}

#[repr(C)]
struct PJRT_Client_Compile_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
    program: *const PJRT_Program,
    compile_options: *const c_char,
    compile_options_size: usize,
    executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
struct PJRT_Client_BufferFromHostBuffer_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
    data: *const c_void,
    type_: c_uint,
    dims: *const i64,
    num_dims: usize,
    byte_strides: *const i64,
    num_byte_strides: usize,
    host_buffer_semantics: c_uint,
    device: *mut PJRT_Device,
    memory: *mut PJRT_Memory,
    device_layout: *mut PJRT_Buffer_MemoryLayout,
    done_with_host_buffer: *mut PJRT_Event,
    buffer: *mut PJRT_Buffer,
}

#[repr(C)]
struct PJRT_Executable_Destroy_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    executable: *mut PJRT_Executable,
}

#[repr(C)]
struct PJRT_Executable_NumOutputs_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    executable: *mut PJRT_Executable,
    num_outputs: usize,
}

#[repr(C)]
struct PJRT_Executable_Serialize_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    executable: *const PJRT_Executable,
    serialized_bytes: *const c_char,
    serialized_bytes_size: usize,
    serialized_executable: *mut PJRT_SerializedExecutable,
    serialized_executable_deleter: Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>,
}

#[repr(C)]
struct PJRT_Executable_DeserializeAndLoad_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    client: *mut PJRT_Client,
    serialized_executable: *const c_char,
    serialized_executable_size: usize,
    loaded_executable: *mut PJRT_LoadedExecutable,
    overridden_serialized_compile_options: *const c_char,
    overridden_serialized_compile_options_size: usize,
}

#[repr(C)]
struct PJRT_LoadedExecutable_Destroy_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
struct PJRT_LoadedExecutable_GetExecutable_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    loaded_executable: *mut PJRT_LoadedExecutable,
    executable: *mut PJRT_Executable,
}

#[repr(C)]
struct PJRT_ExecuteOptions {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    send_callbacks: *mut *mut PJRT_SendCallbackInfo,
    recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
    num_send_ops: usize,
    num_recv_ops: usize,
    launch_id: c_int,
    non_donatable_input_indices: *const i64,
    num_non_donatable_input_indices: usize,
    context: *mut PJRT_ExecuteContext,
    call_location: *const c_char,
    num_tasks: usize,
    task_ids: *mut c_int,
    incarnation_ids: *mut i64,
}

#[repr(C)]
struct PJRT_LoadedExecutable_Execute_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    executable: *mut PJRT_LoadedExecutable,
    options: *mut PJRT_ExecuteOptions,
    argument_lists: *const *const *mut PJRT_Buffer,
    num_devices: usize,
    num_args: usize,
    output_lists: *const *mut *mut PJRT_Buffer,
    device_complete_events: *mut *mut PJRT_Event,
    execute_device: *mut PJRT_Device,
}

#[repr(C)]
struct PJRT_Buffer_Destroy_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
}

#[repr(C)]
struct PJRT_Buffer_ElementType_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
    type_: c_uint,
}

#[repr(C)]
struct PJRT_Buffer_Dimensions_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
    dims: *const i64,
    num_dims: usize,
}

#[repr(C)]
struct PJRT_Buffer_Device_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
    device: *mut PJRT_Device,
}

#[repr(C)]
struct PJRT_Buffer_CopyToDevice_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
    dst_device: *mut PJRT_Device,
    dst_buffer: *mut PJRT_Buffer,
}

#[repr(C)]
struct PJRT_Buffer_ToHostBuffer_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    src: *mut PJRT_Buffer,
    host_layout: *mut PJRT_Buffer_MemoryLayout,
    dst: *mut c_void,
    dst_size: usize,
    event: *mut PJRT_Event,
}

#[repr(C)]
struct PJRT_Buffer_ReadyEvent_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
    event: *mut PJRT_Event,
}

#[repr(C)]
struct PJRT_Buffer_IncreaseExternalReferenceCount_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
}

#[repr(C)]
struct PJRT_Buffer_DecreaseExternalReferenceCount_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
}

#[repr(C)]
struct PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    buffer: *mut PJRT_Buffer,
    device_memory_ptr: *mut c_void,
}

#[repr(C)]
struct PJRT_Api {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
    pjrt_api_version: PJRT_Api_Version,
    PJRT_Error_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args)>,
    PJRT_Error_Message: Option<unsafe extern "C" fn(*mut PJRT_Error_Message_Args)>,
    _error_get_code: *const c_void,
    PJRT_Plugin_Initialize:
        Option<unsafe extern "C" fn(*mut PJRT_Plugin_Initialize_Args) -> *mut PJRT_Error>,
    _plugin_attributes: *const c_void,
    PJRT_Event_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error>,
    PJRT_Event_IsReady:
        Option<unsafe extern "C" fn(*mut PJRT_Event_IsReady_Args) -> *mut PJRT_Error>,
    PJRT_Event_Error: Option<unsafe extern "C" fn(*mut PJRT_Event_Error_Args) -> *mut PJRT_Error>,
    PJRT_Event_Await: Option<unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error>,
    _event_on_ready: *const c_void,
    PJRT_Client_Create:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error>,
    PJRT_Client_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error>,
    _client_platform_name: *const c_void,
    PJRT_Client_ProcessIndex:
        Option<unsafe extern "C" fn(*mut PJRT_Client_ProcessIndex_Args) -> *mut PJRT_Error>,
    _client_platform_version: *const c_void,
    PJRT_Client_Devices:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Devices_Args) -> *mut PJRT_Error>,
    PJRT_Client_AddressableDevices:
        Option<unsafe extern "C" fn(*mut PJRT_Client_AddressableDevices_Args) -> *mut PJRT_Error>,
    _client_lookup_device: *const c_void,
    _client_lookup_addressable_device: *const c_void,
    _client_addressable_memories: *const c_void,
    PJRT_Client_Compile:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error>,
    _client_default_device_assignment: *const c_void,
    PJRT_Client_BufferFromHostBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Client_BufferFromHostBuffer_Args) -> *mut PJRT_Error>,
    PJRT_DeviceDescription_Id:
        Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Id_Args) -> *mut PJRT_Error>,
    PJRT_DeviceDescription_ProcessIndex: Option<
        unsafe extern "C" fn(*mut PJRT_DeviceDescription_ProcessIndex_Args) -> *mut PJRT_Error,
    >,
    _device_description_attributes: *const c_void,
    PJRT_DeviceDescription_Kind:
        Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Kind_Args) -> *mut PJRT_Error>,
    PJRT_DeviceDescription_DebugString: Option<
        unsafe extern "C" fn(*mut PJRT_DeviceDescription_DebugString_Args) -> *mut PJRT_Error,
    >,
    _device_description_to_string: *const c_void,
    PJRT_Device_GetDescription:
        Option<unsafe extern "C" fn(*mut PJRT_Device_GetDescription_Args) -> *mut PJRT_Error>,
    _device_is_addressable: *const c_void,
    PJRT_Device_LocalHardwareId:
        Option<unsafe extern "C" fn(*mut PJRT_Device_LocalHardwareId_Args) -> *mut PJRT_Error>,
    _device_addressable_memories: *const c_void,
    _device_default_memory: *const c_void,
    PJRT_Device_MemoryStats:
        Option<unsafe extern "C" fn(*mut PJRT_Device_MemoryStats_Args) -> *mut PJRT_Error>,
    _memory_id: *const c_void,
    _memory_kind: *const c_void,
    _memory_debug_string: *const c_void,
    _memory_to_string: *const c_void,
    _memory_addressable_by_devices: *const c_void,
    PJRT_Executable_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error>,
    _executable_name: *const c_void,
    _executable_num_replicas: *const c_void,
    _executable_num_partitions: *const c_void,
    PJRT_Executable_NumOutputs:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error>,
    _executable_size_of_generated_code: *const c_void,
    _executable_get_cost_analysis: *const c_void,
    _executable_output_memory_kinds: *const c_void,
    _executable_optimized_program: *const c_void,
    PJRT_Executable_Serialize:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error>,
    PJRT_LoadedExecutable_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error>,
    PJRT_LoadedExecutable_GetExecutable: Option<
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error,
    >,
    _loaded_executable_addressable_devices: *const c_void,
    _loaded_executable_delete: *const c_void,
    _loaded_executable_is_deleted: *const c_void,
    PJRT_LoadedExecutable_Execute:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error>,
    PJRT_Executable_DeserializeAndLoad: Option<
        unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error,
    >,
    _loaded_executable_fingerprint: *const c_void,
    PJRT_Buffer_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error>,
    PJRT_Buffer_ElementType:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut PJRT_Error>,
    PJRT_Buffer_Dimensions:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut PJRT_Error>,
    _buffer_unpadded_dimensions: *const c_void,
    _buffer_dynamic_dimension_indices: *const c_void,
    _buffer_get_memory_layout: *const c_void,
    _buffer_on_device_size: *const c_void,
    PJRT_Buffer_Device:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Device_Args) -> *mut PJRT_Error>,
    _buffer_memory: *const c_void,
    _buffer_delete: *const c_void,
    _buffer_is_deleted: *const c_void,
    PJRT_Buffer_CopyToDevice:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyToDevice_Args) -> *mut PJRT_Error>,
    PJRT_Buffer_ToHostBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut PJRT_Error>,
    _buffer_is_on_cpu: *const c_void,
    PJRT_Buffer_ReadyEvent:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ReadyEvent_Args) -> *mut PJRT_Error>,
    _buffer_unsafe_pointer: *const c_void,
    PJRT_Buffer_IncreaseExternalReferenceCount: Option<
        unsafe extern "C" fn(
            *mut PJRT_Buffer_IncreaseExternalReferenceCount_Args,
        ) -> *mut PJRT_Error,
    >,
    PJRT_Buffer_DecreaseExternalReferenceCount: Option<
        unsafe extern "C" fn(
            *mut PJRT_Buffer_DecreaseExternalReferenceCount_Args,
        ) -> *mut PJRT_Error,
    >,
    PJRT_Buffer_OpaqueDeviceMemoryDataPointer: Option<
        unsafe extern "C" fn(
            *mut PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args,
        ) -> *mut PJRT_Error,
    >,
}

const PJRT_BUFFER_ELEMENT_TYPE_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Buffer_ElementType_Args, type_) + std::mem::size_of::<c_uint>();
const PJRT_EVENT_IS_READY_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Event_IsReady_Args, is_ready) + std::mem::size_of::<bool>();
const PJRT_DEVICE_DESC_ID_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_DeviceDescription_Id_Args, id) + std::mem::size_of::<c_int>();
const PJRT_DEVICE_DESC_PROC_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_DeviceDescription_ProcessIndex_Args, process_index)
        + std::mem::size_of::<c_int>();
const PJRT_DEVICE_LOCAL_HW_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Device_LocalHardwareId_Args, local_hardware_id)
        + std::mem::size_of::<c_int>();
const PJRT_FFI_REGISTER_HANDLER_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_FFI_Register_Handler_Args, traits) + std::mem::size_of::<c_uint>();
const PJRT_DEVICE_MEMORY_STATS_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Device_MemoryStats_Args, peak_allocated_bytes_is_set)
        + std::mem::size_of::<bool>();
const PJRT_CLIENT_PROCESS_INDEX_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Client_ProcessIndex_Args, process_index)
        + std::mem::size_of::<c_int>();

static KV_ALLOCS: OnceLock<Mutex<HashMap<usize, Vec<u8>>>> = OnceLock::new();

unsafe extern "C" fn kv_value_deleter(ptr: *mut c_char) {
    if !ptr.is_null() {
        if let Some(map) = KV_ALLOCS.get() {
            if let Ok(mut g) = map.lock() {
                g.remove(&(ptr as usize));
            }
        }
    }
}

fn alloc_kv_output(mut val: Vec<u8>) -> (*mut c_char, usize) {
    let real_len = val.len();
    if val.is_empty() {
        val.push(0);
    }
    let ptr = val.as_mut_ptr() as *mut c_char;
    let map = KV_ALLOCS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut g) = map.lock() {
        g.insert(ptr as usize, val);
    }
    (ptr, real_len)
}

unsafe fn make_cb_error(
    cb_err: *const PJRT_CallbackError,
    code: c_uint,
    msg: &str,
) -> *mut PJRT_Error {
    if cb_err.is_null() {
        return ptr::null_mut();
    }
    unsafe { (*cb_err)(code, msg.as_ptr() as *const c_char, msg.len()) }
}

unsafe extern "C" fn pjrt_kv_get_cb(args: *mut PJRT_KeyValueGetCallback_Args) -> *mut PJRT_Error {
    if args.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        let a = &mut *args;
        if a.user_arg.is_null() {
            return make_cb_error(
                a.callback_error,
                PJRT_ERROR_CODE_INTERNAL,
                "null kv_get user_arg",
            );
        }
        let client = &*(a.user_arg as *const KvStoreClient);
        let key = if a.key.is_null() || a.key_size == 0 {
            &[][..]
        } else {
            slice::from_raw_parts(a.key as *const u8, a.key_size)
        };
        match client.get(key, a.timeout_in_ms) {
            Ok(val) => {
                let (ptr, len) = alloc_kv_output(val);
                a.value = ptr;
                a.value_size = len;
                a.value_deleter_callback = Some(kv_value_deleter);
                ptr::null_mut()
            }
            Err(KvError::DeadlineExceeded(m)) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_DEADLINE_EXCEEDED, &m)
            }
            Err(KvError::NotFound) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_NOT_FOUND, "key not found")
            }
            Err(KvError::Internal(m)) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_INTERNAL, &m)
            }
        }
    }
}

unsafe extern "C" fn pjrt_kv_try_get_cb(
    args: *mut PJRT_KeyValueTryGetCallback_Args,
) -> *mut PJRT_Error {
    if args.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        let a = &mut *args;
        if a.user_arg.is_null() {
            return make_cb_error(
                a.callback_error,
                PJRT_ERROR_CODE_INTERNAL,
                "null kv_try_get user_arg",
            );
        }
        let client = &*(a.user_arg as *const KvStoreClient);
        let key = if a.key.is_null() || a.key_size == 0 {
            &[][..]
        } else {
            slice::from_raw_parts(a.key as *const u8, a.key_size)
        };
        match client.try_get(key) {
            Ok(Some(val)) => {
                let (ptr, len) = alloc_kv_output(val);
                a.value = ptr;
                a.value_size = len;
                a.value_deleter_callback = Some(kv_value_deleter);
                ptr::null_mut()
            }
            Ok(None) => make_cb_error(a.callback_error, PJRT_ERROR_CODE_NOT_FOUND, "key not found"),
            Err(KvError::DeadlineExceeded(m)) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_DEADLINE_EXCEEDED, &m)
            }
            Err(KvError::NotFound) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_NOT_FOUND, "key not found")
            }
            Err(KvError::Internal(m)) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_INTERNAL, &m)
            }
        }
    }
}

unsafe extern "C" fn pjrt_kv_put_cb(args: *mut PJRT_KeyValuePutCallback_Args) -> *mut PJRT_Error {
    if args.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        let a = &*args;
        if a.user_arg.is_null() {
            return make_cb_error(
                a.callback_error,
                PJRT_ERROR_CODE_INTERNAL,
                "null kv_put user_arg",
            );
        }
        let client = &*(a.user_arg as *const KvStoreClient);
        let key = if a.key.is_null() || a.key_size == 0 {
            &[][..]
        } else {
            slice::from_raw_parts(a.key as *const u8, a.key_size)
        };
        let val = if a.value.is_null() || a.value_size == 0 {
            &[][..]
        } else {
            slice::from_raw_parts(a.value as *const u8, a.value_size)
        };
        match client.put(key, val) {
            Ok(()) => ptr::null_mut(),
            Err(KvError::DeadlineExceeded(m)) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_DEADLINE_EXCEEDED, &m)
            }
            Err(KvError::NotFound) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_NOT_FOUND, "key not found")
            }
            Err(KvError::Internal(m)) => {
                make_cb_error(a.callback_error, PJRT_ERROR_CODE_INTERNAL, &m)
            }
        }
    }
}

const HOST_BUFFER_IMMUTABLE_UNTIL_TRANSFER_COMPLETES: c_uint = 1;

fn pb_write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn encode_compile_options(num_replicas: usize, num_partitions: usize, use_spmd: bool) -> Vec<u8> {
    let mut ebo = Vec::new();

    ebo.push(0x08);
    pb_write_varint(&mut ebo, (-1i64) as u64);

    ebo.push(0x20);
    pb_write_varint(&mut ebo, num_replicas.max(1) as u64);

    ebo.push(0x28);
    pb_write_varint(&mut ebo, num_partitions.max(1) as u64);

    if use_spmd {
        ebo.push(0x30);
        ebo.push(1);
    }
    let mut out = Vec::with_capacity(ebo.len() + 4);

    out.push(0x1a);
    pb_write_varint(&mut out, ebo.len() as u64);
    out.extend_from_slice(&ebo);
    out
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
    F4E2M1FN = 29,
}

impl BufferType {
    fn from_raw(v: c_uint) -> Result<Self> {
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
            29 => Ok(Self::F4E2M1FN),
            other => Err(Error::msg(format!(
                "unsupported PJRT buffer type code {}",
                other
            ))),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Api {
    ptr: *const PJRT_Api,
    major: i32,
    minor: i32,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

static PLUGIN_CACHE: OnceLock<Mutex<HashMap<String, Api>>> = OnceLock::new();

impl Api {
    pub fn load(path: &str) -> Result<Self> {
        let cache = PLUGIN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = cache
            .lock()
            .map_err(|_| Error::msg("PJRT plugin cache lock poisoned"))?;
        if let Some(&api) = guard.get(path) {
            return Ok(api);
        }

        let _silence = NativeLogSilencer::new(true);
        let api = unsafe {
            let handle = dl::open(path)?;
            let sym = dl::symbol(handle, b"GetPjrtApi\0")?;
            let get_api: unsafe extern "C" fn() -> *const PJRT_Api = std::mem::transmute(sym);
            let ptr = get_api();
            if ptr.is_null() {
                return Err(Error::msg("GetPjrtApi returned null"));
            }
            let ver = (*ptr).pjrt_api_version;
            let api = Api {
                ptr,
                major: ver.major_version,
                minor: ver.minor_version,
            };
            if let Some(init_fn) = (*ptr).PJRT_Plugin_Initialize {
                let mut args = PJRT_Plugin_Initialize_Args {
                    struct_size: std::mem::size_of::<PJRT_Plugin_Initialize_Args>(),
                    extension_start: ptr::null_mut(),
                };
                api.check_err(init_fn(&mut args))?;
            }
            api
        };
        drop(_silence);

        guard.insert(path.to_string(), api);
        Ok(api)
    }

    pub fn version(&self) -> (i32, i32) {
        (self.major, self.minor)
    }

    fn find_extension(&self, ext_type: c_uint) -> Option<*const PJRT_Extension_Base> {
        unsafe {
            let mut cur = self.raw().extension_start as *const PJRT_Extension_Base;
            let mut steps = 0;
            while !cur.is_null() && steps < 128 {
                if (*cur).type_ == ext_type {
                    return Some(cur);
                }
                cur = (*cur).next as *const PJRT_Extension_Base;
                steps += 1;
            }
            None
        }
    }

    pub fn has_ffi_extension(&self) -> bool {
        self.find_extension(PJRT_EXTENSION_TYPE_FFI).is_some()
    }

    pub fn register_ffi_handler(
        &self,
        target_name: &str,
        platform_name: &str,
        handler: *mut c_void,
        traits: u32,
    ) -> Result<()> {
        if handler.is_null() {
            return Err(Error::msg("FFI handler pointer cannot be null"));
        }
        let ext_ptr = self
            .find_extension(PJRT_EXTENSION_TYPE_FFI)
            .ok_or_else(|| Error::msg("PJRT plugin does not expose PJRT_FFI_Extension"))?;
        unsafe {
            let ffi_ext = &*(ext_ptr as *const PJRT_FFI_Extension);
            let min_size = std::mem::offset_of!(PJRT_FFI_Extension, register_handler)
                + std::mem::size_of::<*const c_void>();
            if ffi_ext.base.struct_size < min_size {
                return Err(Error::msg(
                    "PJRT plugin FFI extension version does not support register_handler",
                ));
            }
            let reg_fn = ffi_ext
                .register_handler
                .ok_or_else(|| Error::msg("PJRT plugin FFI extension has null register_handler"))?;
            let mut args = PJRT_FFI_Register_Handler_Args {
                struct_size: PJRT_FFI_REGISTER_HANDLER_ARGS_STRUCT_SIZE,
                target_name: target_name.as_ptr() as *const c_char,
                target_name_size: target_name.len(),
                handler,
                platform_name: platform_name.as_ptr() as *const c_char,
                platform_name_size: platform_name.len(),
                traits: traits as c_uint,
            };
            self.check_err(reg_fn(&mut args))
        }
    }

    #[inline]
    unsafe fn raw(&self) -> &PJRT_Api {
        unsafe { &*self.ptr }
    }

    unsafe fn check_err(&self, err: *mut PJRT_Error) -> Result<()> {
        if err.is_null() {
            return Ok(());
        }
        let msg = if let Some(msg_fn) = unsafe { self.raw().PJRT_Error_Message } {
            let mut args = PJRT_Error_Message_Args {
                struct_size: std::mem::size_of::<PJRT_Error_Message_Args>(),
                extension_start: ptr::null_mut(),
                error: err,
                message: ptr::null(),
                message_size: 0,
            };
            unsafe { msg_fn(&mut args) };
            if !args.message.is_null() && args.message_size > 0 {
                let bytes =
                    unsafe { slice::from_raw_parts(args.message as *const u8, args.message_size) };
                String::from_utf8_lossy(bytes).into_owned()
            } else {
                "PJRT error".to_string()
            }
        } else {
            "PJRT error".to_string()
        };

        if let Some(destroy_fn) = unsafe { self.raw().PJRT_Error_Destroy } {
            let mut args = PJRT_Error_Destroy_Args {
                struct_size: std::mem::size_of::<PJRT_Error_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            unsafe { destroy_fn(&mut args) };
        }
        Err(Error::msg(msg))
    }

    unsafe fn await_event(&self, event: *mut PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        struct EventGuard {
            api: Api,
            event: *mut PJRT_Event,
        }
        impl Drop for EventGuard {
            fn drop(&mut self) {
                unsafe {
                    if let Some(destroy_fn) = self.api.raw().PJRT_Event_Destroy {
                        let mut args = PJRT_Event_Destroy_Args {
                            struct_size: std::mem::size_of::<PJRT_Event_Destroy_Args>(),
                            extension_start: ptr::null_mut(),
                            event: self.event,
                        };
                        let err = destroy_fn(&mut args);
                        let _ = self.api.check_err(err);
                    }
                }
            }
        }
        let _guard = EventGuard { api: *self, event };

        let await_fn = unsafe { self.raw().PJRT_Event_Await }
            .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Event_Await"))?;
        let mut await_args = PJRT_Event_Await_Args {
            struct_size: std::mem::size_of::<PJRT_Event_Await_Args>(),
            extension_start: ptr::null_mut(),
            event,
        };
        unsafe { self.check_err(await_fn(&mut await_args))? };

        if let Some(err_fn) = unsafe { self.raw().PJRT_Event_Error } {
            let mut err_args = PJRT_Event_Error_Args {
                struct_size: std::mem::size_of::<PJRT_Event_Error_Args>(),
                extension_start: ptr::null_mut(),
                event,
            };
            unsafe { self.check_err(err_fn(&mut err_args))? };
        }
        Ok(())
    }

    pub fn create_client(&self) -> Result<Client> {
        let dist_cfg = DistributedConfig::from_env_or_config()?;
        let (kv_ptr, num_processes, process_id) = if let Some(ref dcfg) = dist_cfg {
            let kv = KvStoreClient::start(dcfg)?;
            (
                Some(Box::into_raw(Box::new(kv))),
                dcfg.num_processes,
                dcfg.process_id,
            )
        } else {
            (None, 1, 0)
        };

        unsafe {
            let create_fn = self
                .raw()
                .PJRT_Client_Create
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Client_Create"))?;
            let mut opt_names: Vec<Vec<u8>> = Vec::new();
            let mut opt_str_vals: Vec<Vec<u8>> = Vec::new();
            let mut options: Vec<PJRT_NamedValue> = Vec::new();

            let mem_frac = std::env::var("JACOBI_GPU_MEMORY_FRACTION")
                .or_else(|_| std::env::var("XLA_PYTHON_CLIENT_MEM_FRACTION"))
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|&v| v > 0.0 && v < 1.0);
            let prealloc = std::env::var("JACOBI_GPU_PREALLOCATE")
                .or_else(|_| std::env::var("XLA_PYTHON_CLIENT_PREALLOCATE"))
                .ok()
                .map(|s| {
                    !matches!(
                        s.to_ascii_lowercase().as_str(),
                        "0" | "false" | "no" | "off"
                    )
                });
            let allocator = std::env::var("JACOBI_GPU_ALLOCATOR")
                .or_else(|_| std::env::var("XLA_PYTHON_CLIENT_ALLOCATOR"))
                .ok()
                .filter(|s| !s.is_empty());

            opt_names.reserve(5);
            opt_str_vals.reserve(1);
            if let Some(frac) = mem_frac {
                opt_names.push(b"memory_fraction".to_vec());
                let name = opt_names.last().unwrap();
                options.push(PJRT_NamedValue {
                    struct_size: std::mem::size_of::<PJRT_NamedValue>(),
                    extension_start: ptr::null_mut(),
                    name: name.as_ptr() as *const c_char,
                    name_size: name.len(),
                    ty: PJRT_NamedValue_Type::Float,
                    val: PJRT_NamedValue_Union { float_value: frac },
                    value_size: 1,
                });
            }
            if let Some(flag) = prealloc {
                opt_names.push(b"preallocate".to_vec());
                let name = opt_names.last().unwrap();
                options.push(PJRT_NamedValue {
                    struct_size: std::mem::size_of::<PJRT_NamedValue>(),
                    extension_start: ptr::null_mut(),
                    name: name.as_ptr() as *const c_char,
                    name_size: name.len(),
                    ty: PJRT_NamedValue_Type::Bool,
                    val: PJRT_NamedValue_Union { bool_value: flag },
                    value_size: 1,
                });
            }
            if let Some(alloc) = allocator {
                opt_names.push(b"allocator".to_vec());
                opt_str_vals.push(alloc.into_bytes());
                let name = opt_names.last().unwrap();
                let val = opt_str_vals.last().unwrap();
                options.push(PJRT_NamedValue {
                    struct_size: std::mem::size_of::<PJRT_NamedValue>(),
                    extension_start: ptr::null_mut(),
                    name: name.as_ptr() as *const c_char,
                    name_size: name.len(),
                    ty: PJRT_NamedValue_Type::String,
                    val: PJRT_NamedValue_Union {
                        string_value: val.as_ptr() as *const c_char,
                    },
                    value_size: val.len(),
                });
            }
            if dist_cfg.is_some() {
                opt_names.push(b"node_id".to_vec());
                let name = opt_names.last().unwrap();
                options.push(PJRT_NamedValue {
                    struct_size: std::mem::size_of::<PJRT_NamedValue>(),
                    extension_start: ptr::null_mut(),
                    name: name.as_ptr() as *const c_char,
                    name_size: name.len(),
                    ty: PJRT_NamedValue_Type::Int64,
                    val: PJRT_NamedValue_Union {
                        int64_value: process_id as i64,
                    },
                    value_size: 1,
                });
                opt_names.push(b"num_nodes".to_vec());
                let name = opt_names.last().unwrap();
                options.push(PJRT_NamedValue {
                    struct_size: std::mem::size_of::<PJRT_NamedValue>(),
                    extension_start: ptr::null_mut(),
                    name: name.as_ptr() as *const c_char,
                    name_size: name.len(),
                    ty: PJRT_NamedValue_Type::Int64,
                    val: PJRT_NamedValue_Union {
                        int64_value: num_processes as i64,
                    },
                    value_size: 1,
                });
            }

            let mut args: PJRT_Client_Create_Args = std::mem::zeroed();
            args.struct_size = std::mem::size_of::<PJRT_Client_Create_Args>();
            if !options.is_empty() {
                args.create_options = options.as_ptr();
                args.num_options = options.len();
            }
            if let Some(kvp) = kv_ptr {
                args.kv_get_callback = pjrt_kv_get_cb as *const c_void;
                args.kv_get_user_arg = kvp as *mut c_void;
                args.kv_put_callback = pjrt_kv_put_cb as *const c_void;
                args.kv_put_user_arg = kvp as *mut c_void;
                args.kv_try_get_callback = pjrt_kv_try_get_cb as *const c_void;
                args.kv_try_get_user_arg = kvp as *mut c_void;
            }
            let _silence = NativeLogSilencer::new(true);
            let create_res = self.check_err(create_fn(&mut args));
            if let Err(e) = create_res {
                if dist_cfg.is_some() {
                    drop(_silence);
                    if let Some(kvp) = kv_ptr {
                        drop(Box::from_raw(kvp));
                    }
                    return Err(e);
                }
                if !options.is_empty() {
                    args.create_options = ptr::null();
                    args.num_options = 0;
                    args.client = ptr::null_mut();
                    let retry_res = self.check_err(create_fn(&mut args));
                    drop(_silence);
                    retry_res?;
                } else {
                    drop(_silence);
                    return Err(e);
                }
            } else {
                drop(_silence);
            }
            drop(options);
            drop(opt_str_vals);
            drop(opt_names);
            if args.client.is_null() {
                if let Some(kvp) = kv_ptr {
                    drop(Box::from_raw(kvp));
                }
                return Err(Error::msg("PJRT_Client_Create returned null client"));
            }
            let client = Client {
                raw: Rc::new(ClientRaw {
                    api: *self,
                    ptr: args.client,
                    kv_store: kv_ptr,
                    num_processes,
                    process_id,
                }),
            };
            Ok(client)
        }
    }
}

struct ClientRaw {
    api: Api,
    ptr: *mut PJRT_Client,
    kv_store: Option<*mut KvStoreClient>,
    num_processes: usize,
    process_id: usize,
}

impl Drop for ClientRaw {
    fn drop(&mut self) {
        unsafe {
            if let Some(destroy_fn) = self.api.raw().PJRT_Client_Destroy {
                let mut args = PJRT_Client_Destroy_Args {
                    struct_size: std::mem::size_of::<PJRT_Client_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    client: self.ptr,
                };
                let _silence = NativeLogSilencer::new(true);
                let err = destroy_fn(&mut args);
                drop(_silence);
                let _ = self.api.check_err(err);
            }
            if let Some(kvp) = self.kv_store.take() {
                drop(Box::from_raw(kvp));
            }
        }
    }
}

#[derive(Clone)]
pub struct Client {
    raw: Rc<ClientRaw>,
}

impl Client {
    pub fn api(&self) -> Api {
        self.raw.api
    }

    fn addressable_devices(&self) -> Result<Vec<*mut PJRT_Device>> {
        unsafe {
            let devs_fn = self
                .raw
                .api
                .raw()
                .PJRT_Client_AddressableDevices
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Client_AddressableDevices"))?;
            let mut args = PJRT_Client_AddressableDevices_Args {
                struct_size: std::mem::size_of::<PJRT_Client_AddressableDevices_Args>(),
                extension_start: ptr::null_mut(),
                client: self.raw.ptr,
                addressable_devices: ptr::null(),
                num_addressable_devices: 0,
            };
            self.raw.api.check_err(devs_fn(&mut args))?;
            if args.num_addressable_devices == 0 || args.addressable_devices.is_null() {
                return Err(Error::msg("PJRT client has no addressable devices"));
            }
            let devs =
                slice::from_raw_parts(args.addressable_devices, args.num_addressable_devices);
            Ok(devs.to_vec())
        }
    }

    pub fn num_devices(&self) -> Result<usize> {
        Ok(self.addressable_devices()?.len())
    }

    fn all_devices_raw(&self) -> Result<Vec<*mut PJRT_Device>> {
        unsafe {
            let Some(devs_fn) = self.raw.api.raw().PJRT_Client_Devices else {
                return self.addressable_devices();
            };
            let mut args = PJRT_Client_Devices_Args {
                struct_size: std::mem::size_of::<PJRT_Client_Devices_Args>(),
                extension_start: ptr::null_mut(),
                client: self.raw.ptr,
                devices: ptr::null(),
                num_devices: 0,
            };
            self.raw.api.check_err(devs_fn(&mut args))?;
            if args.num_devices == 0 || args.devices.is_null() {
                return self.addressable_devices();
            }
            let devs = slice::from_raw_parts(args.devices, args.num_devices);
            Ok(devs.to_vec())
        }
    }

    pub fn num_global_devices(&self) -> Result<usize> {
        Ok(self.all_devices_raw()?.len())
    }

    pub fn num_processes(&self) -> usize {
        self.raw.num_processes
    }

    pub fn process_index(&self) -> usize {
        unsafe {
            if let Some(f) = self.raw.api.raw().PJRT_Client_ProcessIndex {
                let mut args = PJRT_Client_ProcessIndex_Args {
                    struct_size: PJRT_CLIENT_PROCESS_INDEX_ARGS_STRUCT_SIZE,
                    extension_start: ptr::null_mut(),
                    client: self.raw.ptr,
                    process_index: 0,
                };
                if self.raw.api.check_err(f(&mut args)).is_ok() && args.process_index >= 0 {
                    return args.process_index as usize;
                }
            }
        }
        self.raw.process_id
    }

    pub fn memory_stats(&self, device_idx: usize) -> Result<MemoryStats> {
        let devs = self.addressable_devices()?;
        let dev = *devs.get(device_idx).ok_or_else(|| {
            Error::msg(format!(
                "device index {} out of range ({} addressable devices)",
                device_idx,
                devs.len()
            ))
        })?;
        unsafe {
            let f = self
                .raw
                .api
                .raw()
                .PJRT_Device_MemoryStats
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Device_MemoryStats"))?;
            let mut args: PJRT_Device_MemoryStats_Args = std::mem::zeroed();
            args.struct_size = PJRT_DEVICE_MEMORY_STATS_ARGS_STRUCT_SIZE;
            args.device = dev;
            self.raw.api.check_err(f(&mut args))?;
            Ok(MemoryStats {
                device_index: device_idx,
                bytes_in_use: args.bytes_in_use,
                peak_bytes_in_use: args
                    .peak_bytes_in_use_is_set
                    .then_some(args.peak_bytes_in_use),
                num_allocs: args.num_allocs_is_set.then_some(args.num_allocs),
                largest_alloc_size: args
                    .largest_alloc_size_is_set
                    .then_some(args.largest_alloc_size),
                bytes_limit: args.bytes_limit_is_set.then_some(args.bytes_limit),
                bytes_reserved: args.bytes_reserved_is_set.then_some(args.bytes_reserved),
                peak_bytes_reserved: args
                    .peak_bytes_reserved_is_set
                    .then_some(args.peak_bytes_reserved),
                bytes_reservable_limit: args
                    .bytes_reservable_limit_is_set
                    .then_some(args.bytes_reservable_limit),
                largest_free_block_bytes: args
                    .largest_free_block_bytes_is_set
                    .then_some(args.largest_free_block_bytes),
                pool_bytes: args.pool_bytes_is_set.then_some(args.pool_bytes),
                peak_pool_bytes: args.peak_pool_bytes_is_set.then_some(args.peak_pool_bytes),
                peak_allocated_bytes: args
                    .peak_allocated_bytes_is_set
                    .then_some(args.peak_allocated_bytes),
            })
        }
    }

    pub fn devices(&self) -> Result<Vec<DeviceInfo>> {
        let devs = self.addressable_devices()?;
        let mut out = Vec::with_capacity(devs.len());
        for (index, dev) in devs.into_iter().enumerate() {
            let mut id = index as i32;
            let mut process_index = 0i32;
            let mut local_hardware_id = index as i32;
            let mut kind = String::new();
            let mut debug_string = String::new();
            unsafe {
                let raw_api = self.raw.api.raw();
                if let Some(hw_fn) = raw_api.PJRT_Device_LocalHardwareId {
                    let mut a = PJRT_Device_LocalHardwareId_Args {
                        struct_size: PJRT_DEVICE_LOCAL_HW_ARGS_STRUCT_SIZE,
                        extension_start: ptr::null_mut(),
                        device: dev,
                        local_hardware_id: 0,
                    };
                    if self.raw.api.check_err(hw_fn(&mut a)).is_ok() {
                        local_hardware_id = a.local_hardware_id;
                    }
                }
                if let Some(desc_fn) = raw_api.PJRT_Device_GetDescription {
                    let mut da = PJRT_Device_GetDescription_Args {
                        struct_size: std::mem::size_of::<PJRT_Device_GetDescription_Args>(),
                        extension_start: ptr::null_mut(),
                        device: dev,
                        device_description: ptr::null_mut(),
                    };
                    if self.raw.api.check_err(desc_fn(&mut da)).is_ok()
                        && !da.device_description.is_null()
                    {
                        let desc = da.device_description;
                        if let Some(f) = raw_api.PJRT_DeviceDescription_Id {
                            let mut a = PJRT_DeviceDescription_Id_Args {
                                struct_size: PJRT_DEVICE_DESC_ID_ARGS_STRUCT_SIZE,
                                extension_start: ptr::null_mut(),
                                device_description: desc,
                                id: 0,
                            };
                            if self.raw.api.check_err(f(&mut a)).is_ok() {
                                id = a.id;
                            }
                        }
                        if let Some(f) = raw_api.PJRT_DeviceDescription_ProcessIndex {
                            let mut a = PJRT_DeviceDescription_ProcessIndex_Args {
                                struct_size: PJRT_DEVICE_DESC_PROC_ARGS_STRUCT_SIZE,
                                extension_start: ptr::null_mut(),
                                device_description: desc,
                                process_index: 0,
                            };
                            if self.raw.api.check_err(f(&mut a)).is_ok() {
                                process_index = a.process_index;
                            }
                        }
                        if let Some(f) = raw_api.PJRT_DeviceDescription_Kind {
                            let mut a = PJRT_DeviceDescription_Kind_Args {
                                struct_size: std::mem::size_of::<PJRT_DeviceDescription_Kind_Args>(
                                ),
                                extension_start: ptr::null_mut(),
                                device_description: desc,
                                device_kind: ptr::null(),
                                device_kind_size: 0,
                            };
                            if self.raw.api.check_err(f(&mut a)).is_ok()
                                && !a.device_kind.is_null()
                                && a.device_kind_size > 0
                            {
                                let bs = slice::from_raw_parts(
                                    a.device_kind as *const u8,
                                    a.device_kind_size,
                                );
                                kind = String::from_utf8_lossy(bs).into_owned();
                            }
                        }
                        if let Some(f) = raw_api.PJRT_DeviceDescription_DebugString {
                            let mut a = PJRT_DeviceDescription_DebugString_Args {
                                struct_size: std::mem::size_of::<
                                    PJRT_DeviceDescription_DebugString_Args,
                                >(),
                                extension_start: ptr::null_mut(),
                                device_description: desc,
                                debug_string: ptr::null(),
                                debug_string_size: 0,
                            };
                            if self.raw.api.check_err(f(&mut a)).is_ok()
                                && !a.debug_string.is_null()
                                && a.debug_string_size > 0
                            {
                                let bs = slice::from_raw_parts(
                                    a.debug_string as *const u8,
                                    a.debug_string_size,
                                );
                                debug_string = String::from_utf8_lossy(bs).into_owned();
                            }
                        }
                    }
                }
            }
            out.push(DeviceInfo {
                index,
                id,
                process_index,
                local_hardware_id,
                kind,
                debug_string,
            });
        }
        Ok(out)
    }

    fn default_device(&self) -> Result<*mut PJRT_Device> {
        Ok(self.addressable_devices()?[0])
    }

    pub fn compile_mlir(&self, mlir: &[u8]) -> Result<LoadedExecutable> {
        self.compile_mlir_with_options(mlir, 1, 1, false)
    }

    pub fn compile_mlir_with_options(
        &self,
        mlir: &[u8],
        num_replicas: usize,
        num_partitions: usize,
        use_spmd: bool,
    ) -> Result<LoadedExecutable> {
        let compile_opts = encode_compile_options(num_replicas, num_partitions, use_spmd);
        unsafe {
            let compile_fn = self
                .raw
                .api
                .raw()
                .PJRT_Client_Compile
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Client_Compile"))?;

            let mut nul_buf = Vec::with_capacity(mlir.len() + 1);
            nul_buf.extend_from_slice(mlir);
            nul_buf.push(0);
            let format = b"mlir\0";
            let program = PJRT_Program {
                struct_size: std::mem::size_of::<PJRT_Program>(),
                extension_start: ptr::null_mut(),
                code: nul_buf.as_ptr() as *mut c_char,
                code_size: mlir.len(),
                format: format.as_ptr() as *const c_char,
                format_size: 4,
            };
            let mut args = PJRT_Client_Compile_Args {
                struct_size: std::mem::size_of::<PJRT_Client_Compile_Args>(),
                extension_start: ptr::null_mut(),
                client: self.raw.ptr,
                program: &program,
                compile_options: compile_opts.as_ptr() as *const c_char,
                compile_options_size: compile_opts.len(),
                executable: ptr::null_mut(),
            };
            let _silence = NativeLogSilencer::new(true);
            let err = compile_fn(&mut args);
            drop(_silence);
            self.raw.api.check_err(err)?;
            if args.executable.is_null() {
                return Err(Error::msg("PJRT_Client_Compile returned null executable"));
            }
            LoadedExecutable::from_raw(self.clone(), args.executable)
        }
    }

    pub fn deserialize_and_load(&self, bytes: &[u8]) -> Result<LoadedExecutable> {
        unsafe {
            let load_fn = self
                .raw
                .api
                .raw()
                .PJRT_Executable_DeserializeAndLoad
                .ok_or_else(|| {
                    Error::msg("PJRT plugin missing PJRT_Executable_DeserializeAndLoad")
                })?;
            let mut args = PJRT_Executable_DeserializeAndLoad_Args {
                struct_size: std::mem::size_of::<PJRT_Executable_DeserializeAndLoad_Args>(),
                extension_start: ptr::null_mut(),
                client: self.raw.ptr,
                serialized_executable: bytes.as_ptr() as *const c_char,
                serialized_executable_size: bytes.len(),
                loaded_executable: ptr::null_mut(),
                overridden_serialized_compile_options: ptr::null(),
                overridden_serialized_compile_options_size: 0,
            };
            let _silence = NativeLogSilencer::new(true);
            let err = load_fn(&mut args);
            drop(_silence);
            self.raw.api.check_err(err)?;
            if args.loaded_executable.is_null() {
                return Err(Error::msg(
                    "PJRT_Executable_DeserializeAndLoad returned null",
                ));
            }
            LoadedExecutable::from_raw(self.clone(), args.loaded_executable)
        }
    }

    pub fn buffer_from_host(&self, data: &[u8], ty: BufferType, dims: &[i64]) -> Result<Buffer> {
        self.buffer_from_host_on_device(data, ty, dims, 0)
    }

    pub fn buffer_from_host_on_device(
        &self,
        data: &[u8],
        ty: BufferType,
        dims: &[i64],
        device_idx: usize,
    ) -> Result<Buffer> {
        let devs = self.addressable_devices()?;
        let device = *devs.get(device_idx).ok_or_else(|| {
            Error::msg(format!(
                "device index {} out of range ({} addressable devices)",
                device_idx,
                devs.len()
            ))
        })?;
        unsafe {
            let transfer_fn = self
                .raw
                .api
                .raw()
                .PJRT_Client_BufferFromHostBuffer
                .ok_or_else(|| {
                    Error::msg("PJRT plugin missing PJRT_Client_BufferFromHostBuffer")
                })?;
            let mut args = PJRT_Client_BufferFromHostBuffer_Args {
                struct_size: std::mem::size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                client: self.raw.ptr,
                data: data.as_ptr() as *const c_void,
                type_: ty as c_uint,
                dims: dims.as_ptr(),
                num_dims: dims.len(),
                byte_strides: ptr::null(),
                num_byte_strides: 0,
                host_buffer_semantics: HOST_BUFFER_IMMUTABLE_UNTIL_TRANSFER_COMPLETES,
                device,
                memory: ptr::null_mut(),
                device_layout: ptr::null_mut(),
                done_with_host_buffer: ptr::null_mut(),
                buffer: ptr::null_mut(),
            };
            self.raw.api.check_err(transfer_fn(&mut args))?;
            let done_res = self.raw.api.await_event(args.done_with_host_buffer);
            if args.buffer.is_null() {
                done_res?;
                return Err(Error::msg(
                    "PJRT_Client_BufferFromHostBuffer returned null buffer",
                ));
            }
            let buf = Buffer {
                client: self.clone(),
                ptr: args.buffer,
            };
            done_res?;
            Ok(buf)
        }
    }
}

struct Executable {
    api: Api,
    ptr: *mut PJRT_Executable,
}

impl Drop for Executable {
    fn drop(&mut self) {
        unsafe {
            if let Some(destroy_fn) = self.api.raw().PJRT_Executable_Destroy {
                let mut args = PJRT_Executable_Destroy_Args {
                    struct_size: std::mem::size_of::<PJRT_Executable_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    executable: self.ptr,
                };
                let _silence = NativeLogSilencer::new(true);
                let err = destroy_fn(&mut args);
                drop(_silence);
                let _ = self.api.check_err(err);
            }
        }
    }
}

impl Executable {
    fn num_outputs(&self) -> Result<usize> {
        unsafe {
            let f = self
                .api
                .raw()
                .PJRT_Executable_NumOutputs
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Executable_NumOutputs"))?;
            let mut args = PJRT_Executable_NumOutputs_Args {
                struct_size: std::mem::size_of::<PJRT_Executable_NumOutputs_Args>(),
                extension_start: ptr::null_mut(),
                executable: self.ptr,
                num_outputs: 0,
            };
            self.api.check_err(f(&mut args))?;
            Ok(args.num_outputs)
        }
    }

    fn serialize(&self) -> Result<Vec<u8>> {
        unsafe {
            let f = self
                .api
                .raw()
                .PJRT_Executable_Serialize
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Executable_Serialize"))?;
            let mut args = PJRT_Executable_Serialize_Args {
                struct_size: std::mem::size_of::<PJRT_Executable_Serialize_Args>(),
                extension_start: ptr::null_mut(),
                executable: self.ptr,
                serialized_bytes: ptr::null(),
                serialized_bytes_size: 0,
                serialized_executable: ptr::null_mut(),
                serialized_executable_deleter: None,
            };
            self.api.check_err(f(&mut args))?;
            let bytes = if !args.serialized_bytes.is_null() && args.serialized_bytes_size > 0 {
                slice::from_raw_parts(
                    args.serialized_bytes as *const u8,
                    args.serialized_bytes_size,
                )
                .to_vec()
            } else {
                Vec::new()
            };
            if let Some(deleter) = args.serialized_executable_deleter {
                deleter(args.serialized_executable);
            }
            Ok(bytes)
        }
    }
}

pub struct LoadedExecutable {
    client: Client,
    ptr: *mut PJRT_LoadedExecutable,
    num_outputs: usize,
}

impl Drop for LoadedExecutable {
    fn drop(&mut self) {
        unsafe {
            if let Some(destroy_fn) = self.client.api().raw().PJRT_LoadedExecutable_Destroy {
                let mut args = PJRT_LoadedExecutable_Destroy_Args {
                    struct_size: std::mem::size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    executable: self.ptr,
                };
                let _silence = NativeLogSilencer::new(true);
                let err = destroy_fn(&mut args);
                drop(_silence);
                let _ = self.client.api().check_err(err);
            }
        }
    }
}

pub struct PendingEvent {
    api: Api,
    ptr: *mut PJRT_Event,
}

impl PendingEvent {
    pub fn is_ready(&self) -> Result<bool> {
        if self.ptr.is_null() {
            return Ok(true);
        }
        unsafe {
            let Some(ready_fn) = self.api.raw().PJRT_Event_IsReady else {
                return Ok(false);
            };
            let mut args = PJRT_Event_IsReady_Args {
                struct_size: PJRT_EVENT_IS_READY_ARGS_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                event: self.ptr,
                is_ready: false,
            };
            self.api.check_err(ready_fn(&mut args))?;
            Ok(args.is_ready)
        }
    }

    pub fn wait(mut self) -> Result<()> {
        let ev = std::mem::replace(&mut self.ptr, ptr::null_mut());
        unsafe { self.api.await_event(ev) }
    }
}

impl Drop for PendingEvent {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let ev = std::mem::replace(&mut self.ptr, ptr::null_mut());
            unsafe {
                let _ = self.api.await_event(ev);
            }
        }
    }
}

impl LoadedExecutable {
    fn from_raw(client: Client, ptr: *mut PJRT_LoadedExecutable) -> Result<Self> {
        let mut exec = Self {
            client,
            ptr,
            num_outputs: 0,
        };
        exec.num_outputs = exec.executable()?.num_outputs()?;
        Ok(exec)
    }

    fn executable(&self) -> Result<Executable> {
        unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_LoadedExecutable_GetExecutable
                .ok_or_else(|| {
                    Error::msg("PJRT plugin missing PJRT_LoadedExecutable_GetExecutable")
                })?;
            let mut args = PJRT_LoadedExecutable_GetExecutable_Args {
                struct_size: std::mem::size_of::<PJRT_LoadedExecutable_GetExecutable_Args>(),
                extension_start: ptr::null_mut(),
                loaded_executable: self.ptr,
                executable: ptr::null_mut(),
            };
            self.client.api().check_err(f(&mut args))?;
            if args.executable.is_null() {
                return Err(Error::msg(
                    "PJRT_LoadedExecutable_GetExecutable returned null",
                ));
            }
            Ok(Executable {
                api: self.client.api(),
                ptr: args.executable,
            })
        }
    }

    pub fn serialize(&self) -> Result<Vec<u8>> {
        self.executable()?.serialize()
    }

    pub fn execute_async(&self, inputs: &[&Buffer]) -> Result<(Vec<Buffer>, Option<PendingEvent>)> {
        let num_outputs = self.num_outputs;
        let arg_ptrs: Vec<*mut PJRT_Buffer> = inputs.iter().map(|b| b.ptr).collect();
        let arg_lists: [*const *mut PJRT_Buffer; 1] = [arg_ptrs.as_ptr()];
        let mut out_ptrs: Vec<*mut PJRT_Buffer> = vec![ptr::null_mut(); num_outputs];
        let out_lists: [*mut *mut PJRT_Buffer; 1] = [out_ptrs.as_mut_ptr()];
        let mut complete_events: [*mut PJRT_Event; 1] = [ptr::null_mut()];

        unsafe {
            let exec_fn = self
                .client
                .api()
                .raw()
                .PJRT_LoadedExecutable_Execute
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_LoadedExecutable_Execute"))?;
            let mut options: PJRT_ExecuteOptions = std::mem::zeroed();
            options.struct_size = std::mem::size_of::<PJRT_ExecuteOptions>();

            let mut args = PJRT_LoadedExecutable_Execute_Args {
                struct_size: std::mem::size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: self.ptr,
                options: &mut options,
                argument_lists: arg_lists.as_ptr(),
                num_devices: 1,
                num_args: arg_ptrs.len(),
                output_lists: out_lists.as_ptr(),
                device_complete_events: complete_events.as_mut_ptr(),
                execute_device: ptr::null_mut(),
            };
            self.client.api().check_err(exec_fn(&mut args))?;

            let event = if complete_events[0].is_null() {
                None
            } else {
                Some(PendingEvent {
                    api: self.client.api(),
                    ptr: complete_events[0],
                })
            };
            let mut buffers = Vec::with_capacity(num_outputs);
            for p in out_ptrs {
                if !p.is_null() {
                    buffers.push(Buffer {
                        client: self.client.clone(),
                        ptr: p,
                    });
                }
            }
            if buffers.len() != num_outputs {
                drop(event);
                return Err(Error::msg("PJRT execution returned null output buffer"));
            }
            Ok((buffers, event))
        }
    }

    pub fn execute(&self, inputs: &[&Buffer]) -> Result<Vec<Buffer>> {
        let (buffers, event) = self.execute_async(inputs)?;
        if let Some(ev) = event {
            ev.wait()?;
        }
        Ok(buffers)
    }

    pub fn execute_multi(&self, per_device_inputs: &[Vec<&Buffer>]) -> Result<Vec<Vec<Buffer>>> {
        let num_devices = per_device_inputs.len();
        if num_devices == 0 {
            return Ok(Vec::new());
        }
        let num_args = per_device_inputs[0].len();
        let num_outputs = self.num_outputs;
        let arg_vecs: Vec<Vec<*mut PJRT_Buffer>> = per_device_inputs
            .iter()
            .map(|dev_in| dev_in.iter().map(|b| b.ptr).collect())
            .collect();
        let arg_lists: Vec<*const *mut PJRT_Buffer> = arg_vecs.iter().map(|v| v.as_ptr()).collect();
        let mut out_vecs: Vec<Vec<*mut PJRT_Buffer>> =
            vec![vec![ptr::null_mut(); num_outputs]; num_devices];
        let out_lists: Vec<*mut *mut PJRT_Buffer> =
            out_vecs.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let mut complete_events: Vec<*mut PJRT_Event> = vec![ptr::null_mut(); num_devices];

        unsafe {
            let exec_fn = self
                .client
                .api()
                .raw()
                .PJRT_LoadedExecutable_Execute
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_LoadedExecutable_Execute"))?;
            let mut options: PJRT_ExecuteOptions = std::mem::zeroed();
            options.struct_size = std::mem::size_of::<PJRT_ExecuteOptions>();

            let mut args = PJRT_LoadedExecutable_Execute_Args {
                struct_size: std::mem::size_of::<PJRT_LoadedExecutable_Execute_Args>(),
                extension_start: ptr::null_mut(),
                executable: self.ptr,
                options: &mut options,
                argument_lists: arg_lists.as_ptr(),
                num_devices,
                num_args,
                output_lists: out_lists.as_ptr(),
                device_complete_events: complete_events.as_mut_ptr(),
                execute_device: ptr::null_mut(),
            };
            self.client.api().check_err(exec_fn(&mut args))?;

            for ev in complete_events {
                if !ev.is_null() {
                    self.client.api().await_event(ev)?;
                }
            }
            let mut all_out = Vec::with_capacity(num_devices);
            for dev_ptrs in out_vecs {
                let mut dev_bufs = Vec::with_capacity(num_outputs);
                for p in dev_ptrs {
                    if !p.is_null() {
                        dev_bufs.push(Buffer {
                            client: self.client.clone(),
                            ptr: p,
                        });
                    }
                }
                all_out.push(dev_bufs);
            }
            Ok(all_out)
        }
    }
}

pub struct Buffer {
    client: Client,
    ptr: *mut PJRT_Buffer,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if let Some(destroy_fn) = self.client.api().raw().PJRT_Buffer_Destroy {
                let mut args = PJRT_Buffer_Destroy_Args {
                    struct_size: std::mem::size_of::<PJRT_Buffer_Destroy_Args>(),
                    extension_start: ptr::null_mut(),
                    buffer: self.ptr,
                };
                let err = destroy_fn(&mut args);
                let _ = self.client.api().check_err(err);
            }
        }
    }
}

impl Buffer {
    pub fn element_type(&self) -> Result<BufferType> {
        unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_Buffer_ElementType
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Buffer_ElementType"))?;
            let mut args = PJRT_Buffer_ElementType_Args {
                struct_size: PJRT_BUFFER_ELEMENT_TYPE_ARGS_STRUCT_SIZE,
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
                type_: 0,
            };
            self.client.api().check_err(f(&mut args))?;
            BufferType::from_raw(args.type_)
        }
    }

    pub fn dims(&self) -> Result<Vec<usize>> {
        unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_Buffer_Dimensions
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Buffer_Dimensions"))?;
            let mut args = PJRT_Buffer_Dimensions_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_Dimensions_Args>(),
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
                dims: ptr::null(),
                num_dims: 0,
            };
            self.client.api().check_err(f(&mut args))?;
            if args.num_dims == 0 {
                return Ok(Vec::new());
            }
            let raw_dims = slice::from_raw_parts(args.dims, args.num_dims);
            Ok(raw_dims.iter().map(|&d| d as usize).collect())
        }
    }

    fn device(&self) -> Result<*mut PJRT_Device> {
        unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_Buffer_Device
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Buffer_Device"))?;
            let mut args = PJRT_Buffer_Device_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_Device_Args>(),
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
                device: ptr::null_mut(),
            };
            self.client.api().check_err(f(&mut args))?;
            if args.device.is_null() {
                return Err(Error::msg("PJRT_Buffer_Device returned null device"));
            }
            Ok(args.device)
        }
    }

    fn await_ready(&self) -> Result<()> {
        unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_Buffer_ReadyEvent
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Buffer_ReadyEvent"))?;
            let mut args = PJRT_Buffer_ReadyEvent_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_ReadyEvent_Args>(),
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
                event: ptr::null_mut(),
            };
            self.client.api().check_err(f(&mut args))?;
            self.client.api().await_event(args.event)
        }
    }

    pub fn device_index(&self) -> Result<usize> {
        let dev = self.device()?;
        let devs = self.client.addressable_devices()?;
        devs.iter()
            .position(|&d| d == dev)
            .ok_or_else(|| Error::msg("buffer device not found in addressable devices"))
    }

    pub fn copy_to_device(&self, device_idx: usize) -> Result<Buffer> {
        let devs = self.client.addressable_devices()?;
        let dst_dev = *devs.get(device_idx).ok_or_else(|| {
            Error::msg(format!(
                "device index {} out of range ({} addressable devices)",
                device_idx,
                devs.len()
            ))
        })?;
        let copy_res = unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_Buffer_CopyToDevice
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Buffer_CopyToDevice"))?;
            let mut args = PJRT_Buffer_CopyToDevice_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_CopyToDevice_Args>(),
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
                dst_device: dst_dev,
                dst_buffer: ptr::null_mut(),
            };
            self.client.api().check_err(f(&mut args)).and_then(|()| {
                if args.dst_buffer.is_null() {
                    return Err(Error::msg("PJRT_Buffer_CopyToDevice returned null buffer"));
                }
                let buf = Buffer {
                    client: self.client.clone(),
                    ptr: args.dst_buffer,
                };
                buf.await_ready()?;
                Ok(buf)
            })
        };
        match copy_res {
            Ok(buf) => Ok(buf),
            Err(_) => {
                let (ty, dims, bytes) = self.to_host_bytes()?;
                let i64_dims: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
                self.client
                    .buffer_from_host_on_device(&bytes, ty, &i64_dims, device_idx)
            }
        }
    }

    pub fn duplicate(&self) -> Result<Buffer> {
        let idx = self.device_index().unwrap_or(0);
        self.copy_to_device(idx)
    }

    pub fn acquire_external_data_ptr(&self) -> Result<*mut c_void> {
        self.await_ready()?;
        unsafe {
            let api = self.client.api();
            let raw_api = api.raw();
            let min_size =
                std::mem::offset_of!(PJRT_Api, PJRT_Buffer_OpaqueDeviceMemoryDataPointer)
                    + std::mem::size_of::<*const c_void>();
            if raw_api.struct_size < min_size {
                return Err(Error::msg(
                    "PJRT plugin does not expose OpaqueDeviceMemoryDataPointer",
                ));
            }
            let inc_fn = raw_api
                .PJRT_Buffer_IncreaseExternalReferenceCount
                .ok_or_else(|| {
                    Error::msg("PJRT plugin missing PJRT_Buffer_IncreaseExternalReferenceCount")
                })?;
            let ptr_fn = raw_api
                .PJRT_Buffer_OpaqueDeviceMemoryDataPointer
                .ok_or_else(|| {
                    Error::msg("PJRT plugin missing PJRT_Buffer_OpaqueDeviceMemoryDataPointer")
                })?;
            let mut inc_args = PJRT_Buffer_IncreaseExternalReferenceCount_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_IncreaseExternalReferenceCount_Args>(),
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
            };
            self.client.api().check_err(inc_fn(&mut inc_args))?;
            let mut ptr_args = PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args>(),
                extension_start: ptr::null_mut(),
                buffer: self.ptr,
                device_memory_ptr: ptr::null_mut(),
            };
            if let Err(e) = self.client.api().check_err(ptr_fn(&mut ptr_args)) {
                let _ = self.release_external_ref();
                return Err(e);
            }
            if ptr_args.device_memory_ptr.is_null() {
                let _ = self.release_external_ref();
                return Err(Error::msg(
                    "PJRT_Buffer_OpaqueDeviceMemoryDataPointer returned null",
                ));
            }
            Ok(ptr_args.device_memory_ptr)
        }
    }

    pub fn release_external_ref(&self) -> Result<()> {
        unsafe {
            let api = self.client.api();
            let raw_api = api.raw();
            let min_size =
                std::mem::offset_of!(PJRT_Api, PJRT_Buffer_DecreaseExternalReferenceCount)
                    + std::mem::size_of::<*const c_void>();
            if raw_api.struct_size < min_size {
                return Ok(());
            }
            if let Some(dec_fn) = raw_api.PJRT_Buffer_DecreaseExternalReferenceCount {
                let mut args = PJRT_Buffer_DecreaseExternalReferenceCount_Args {
                    struct_size: std::mem::size_of::<PJRT_Buffer_DecreaseExternalReferenceCount_Args>(
                    ),
                    extension_start: ptr::null_mut(),
                    buffer: self.ptr,
                };
                self.client.api().check_err(dec_fn(&mut args))?;
            }
            Ok(())
        }
    }

    pub fn to_host_bytes(&self) -> Result<(BufferType, Vec<usize>, Vec<u8>)> {
        let ty = self.element_type()?;
        let dims = self.dims()?;
        unsafe {
            let f = self
                .client
                .api()
                .raw()
                .PJRT_Buffer_ToHostBuffer
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Buffer_ToHostBuffer"))?;

            let mut args = PJRT_Buffer_ToHostBuffer_Args {
                struct_size: std::mem::size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
                extension_start: ptr::null_mut(),
                src: self.ptr,
                host_layout: ptr::null_mut(),
                dst: ptr::null_mut(),
                dst_size: 0,
                event: ptr::null_mut(),
            };
            self.client.api().check_err(f(&mut args))?;
            let mut buf = vec![0u8; args.dst_size];
            args.dst = buf.as_mut_ptr() as *mut c_void;
            args.event = ptr::null_mut();
            self.client.api().check_err(f(&mut args))?;
            self.client.api().await_event(args.event)?;
            Ok((ty, dims, buf))
        }
    }
}
