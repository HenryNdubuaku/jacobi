use std::collections::HashMap;
use std::ffi::{c_char, c_uint, c_void};
use std::ptr;
use std::rc::Rc;
use std::slice;
use std::sync::{Mutex, OnceLock};

use super::abi::*;
use super::{
    Buffer, BufferType, DeviceInfo, LoadedExecutable, MemoryStats, NativeLogSilencer, PendingEvent,
    dl,
};
use crate::backend::distributed::{DistributedConfig, KvStoreClient};
use crate::error::{Error, Result};

/// The largest upload `Client::buffer_from_host_on_device` returns from before its transfer
/// is done (1 GiB); larger ones wait, so the plugin never stages a second copy of them.
pub(crate) const ASYNC_UPLOAD_MAX_BYTES: usize = 1 << 30;

/// `JACOBI_SYNC_UPLOADS=1`: every upload waits for its transfer (the behaviour before 0.1.6).
fn sync_uploads() -> bool {
    static SYNC: OnceLock<bool> = OnceLock::new();
    *SYNC.get_or_init(|| std::env::var("JACOBI_SYNC_UPLOADS").is_ok_and(|v| v == "1"))
}

#[derive(Clone, Copy)]
pub struct Api {
    pub(super) ptr: *const PJRT_Api,
    major: i32,
    minor: i32,
}

// SAFETY: `PJRT_Api` is a static, immutable C vtable loaded for the process lifetime and safe to
// transfer across threads.
unsafe impl Send for Api {}
// SAFETY: `PJRT_Api` is an immutable table of thread-safe PJRT C API function pointers.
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
        // SAFETY: Loads the PJRT shared library, resolves its `GetPjrtApi` C entry point, reads
        // the static `PJRT_Api` vtable (checked non-null), and calls `PJRT_Plugin_Initialize` once
        // while `PLUGIN_CACHE`'s mutex is held.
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
        // SAFETY: `self.raw()` points to a valid `PJRT_Api` whose `extension_start` is null or
        // the head of a valid, null-terminated linked list of `PJRT_Extension_Base` structs.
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
        // SAFETY: `ext_ptr` matched `PJRT_EXTENSION_TYPE_FFI`, `struct_size` is checked before
        // accessing `register_handler`, `handler` is non-null, and the string slices live through the call.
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

    // SAFETY: Caller must ensure `self` was constructed via `Api::load` with a valid static vtable.
    #[inline]
    pub(super) unsafe fn raw(&self) -> &PJRT_Api {
        // SAFETY: `self.ptr` was verified non-null in `Api::load` and points to a static `PJRT_Api`.
        unsafe { &*self.ptr }
    }

    // SAFETY: `err` must be null or an owned `PJRT_Error` returned by this plugin; it is consumed
    // and destroyed before returning.
    pub(super) unsafe fn check_err(&self, err: *mut PJRT_Error) -> Result<()> {
        if err.is_null() {
            return Ok(());
        }
        // SAFETY: `self.raw()` returns the valid static `PJRT_Api` vtable.
        let msg = if let Some(msg_fn) = unsafe { self.raw().PJRT_Error_Message } {
            let mut args = PJRT_Error_Message_Args {
                struct_size: std::mem::size_of::<PJRT_Error_Message_Args>(),
                extension_start: ptr::null_mut(),
                error: err,
                message: ptr::null(),
                message_size: 0,
            };
            // SAFETY: Caller passes an owned non-null `PJRT_Error` valid until `PJRT_Error_Destroy`.
            unsafe { msg_fn(&mut args) };
            if !args.message.is_null() && args.message_size > 0 {
                // SAFETY: `PJRT_Error_Message` populates `args.message` with `args.message_size`
                // readable bytes valid until `err` is destroyed below.
                let bytes =
                    unsafe { slice::from_raw_parts(args.message as *const u8, args.message_size) };
                String::from_utf8_lossy(bytes).into_owned()
            } else {
                "PJRT error".to_string()
            }
        } else {
            "PJRT error".to_string()
        };

        // SAFETY: `self.raw()` returns the valid static `PJRT_Api` vtable.
        if let Some(destroy_fn) = unsafe { self.raw().PJRT_Error_Destroy } {
            let mut args = PJRT_Error_Destroy_Args {
                struct_size: std::mem::size_of::<PJRT_Error_Destroy_Args>(),
                extension_start: ptr::null_mut(),
                error: err,
            };
            // SAFETY: Destroys the owned non-null `PJRT_Error` exactly once after reading its message.
            unsafe { destroy_fn(&mut args) };
        }
        Err(Error::msg(msg))
    }

    // SAFETY: `event` must be null or an owned `PJRT_Event` returned by this plugin; it is awaited
    // and destroyed before returning.
    pub(super) unsafe fn await_event(&self, event: *mut PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        struct EventGuard {
            pub(super) api: Api,
            event: *mut PJRT_Event,
        }
        impl Drop for EventGuard {
            fn drop(&mut self) {
                // SAFETY: `self.event` is an owned non-null `PJRT_Event` destroyed once on scope exit.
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

        // SAFETY: `self.raw()` returns the valid static `PJRT_Api` vtable.
        let await_fn = unsafe { self.raw().PJRT_Event_Await }
            .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Event_Await"))?;
        let mut await_args = PJRT_Event_Await_Args {
            struct_size: std::mem::size_of::<PJRT_Event_Await_Args>(),
            extension_start: ptr::null_mut(),
            event,
        };
        // SAFETY: `event` is a valid owned `PJRT_Event` kept alive by `_guard`; `check_err` consumes any error.
        unsafe { self.check_err(await_fn(&mut await_args))? };

        // SAFETY: `self.raw()` returns the valid static `PJRT_Api` vtable.
        if let Some(err_fn) = unsafe { self.raw().PJRT_Event_Error } {
            let mut err_args = PJRT_Event_Error_Args {
                struct_size: std::mem::size_of::<PJRT_Event_Error_Args>(),
                extension_start: ptr::null_mut(),
                event,
            };
            // SAFETY: `event` has completed (`PJRT_Event_Await` succeeded) and remains live until `_guard` drops.
            unsafe { self.check_err(err_fn(&mut err_args))? };
        }
        Ok(())
    }

    pub fn create_client(&self) -> Result<Client> {
        self.create_client_for_backend("")
    }

    pub fn create_client_for_backend(&self, backend_name: &str) -> Result<Client> {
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

        // SAFETY: `self.raw()` points to a valid `PJRT_Api` table; `PJRT_Client_Create_Args` is a
        // C struct valid when zeroed; all option buffers remain live across `create_fn`; and any
        // boxed `KvStoreClient` is reclaimed via `Box::from_raw` on error or transferred to `ClientRaw`.
        unsafe {
            let create_fn = self
                .raw()
                .PJRT_Client_Create
                .ok_or_else(|| Error::msg("PJRT plugin missing PJRT_Client_Create"))?;
            let mut opt_names: Vec<Vec<u8>> = Vec::new();
            let mut opt_str_vals: Vec<Vec<u8>> = Vec::new();
            let mut options: Vec<PJRT_NamedValue> = Vec::new();

            let mut mem_frac = std::env::var("JACOBI_GPU_MEMORY_FRACTION")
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
            if backend_name == "cuda"
                && mem_frac.is_none()
                && prealloc.is_none()
                && std::env::var_os("JACOBI_DISABLE_DEFAULT_XLA_FLAGS").is_none()
            {
                mem_frac = Some(0.92);
            }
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

pub(super) struct ClientRaw {
    pub(super) api: Api,
    pub(super) ptr: *mut PJRT_Client,
    kv_store: Option<*mut KvStoreClient>,
    num_processes: usize,
    process_id: usize,
}

impl Drop for ClientRaw {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is an owned `PJRT_Client` destroyed once here before reclaiming the
        // boxed `KvStoreClient` (via `Option::take`) so KV callbacks cannot fire after free.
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
    pub(super) raw: Rc<ClientRaw>,
}

impl Client {
    pub fn api(&self) -> Api {
        self.raw.api
    }

    pub(super) fn addressable_devices(&self) -> Result<Vec<*mut PJRT_Device>> {
        // SAFETY: `self.raw.ptr` is a live `PJRT_Client`; on success `args.addressable_devices`
        // points to `args.num_addressable_devices` device handles owned by the client.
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
        // SAFETY: `self.raw.ptr` is a live `PJRT_Client`; on success `args.devices` points to
        // `args.num_devices` device handles owned by the client.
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
        // SAFETY: `self.raw.ptr` is a live `PJRT_Client` and `PJRT_Client_ProcessIndex_Args` has
        // its ABI `struct_size` initialized.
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
        // SAFETY: `dev` is a live `PJRT_Device` from `self.addressable_devices()`, and
        // `PJRT_Device_MemoryStats_Args` is a C ABI struct valid when zeroed with `struct_size` set.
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
            // SAFETY: `dev` is a live `PJRT_Device` owned by `self`; any returned description and
            // string pointers remain valid for the client's lifetime and are copied into owned `String`s.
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

    pub(super) fn default_device(&self) -> Result<*mut PJRT_Device> {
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
        // SAFETY: `self.raw.ptr` is a live `PJRT_Client`; `nul_buf`, `format`, `program`, and
        // `compile_opts` remain live for the duration of `PJRT_Client_Compile`.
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
        // SAFETY: `self.raw.ptr` is a live `PJRT_Client` and `bytes` remains valid for the
        // synchronous `PJRT_Executable_DeserializeAndLoad` call.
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

    /// Uploads `data` to device `device_idx` and returns the buffer without waiting for the
    /// transfer: the plugin copies the host bytes during the call, and the transfer runs in the
    /// background, ordered before any computation that reads the buffer. A batch uploaded while a
    /// step runs therefore does not wait for that step, so the next step can be dispatched at
    /// once. Uploads over `ASYNC_UPLOAD_MAX_BYTES` (or every upload with `JACOBI_SYNC_UPLOADS=1`)
    /// are read in place and the call returns once the transfer is done, so a large upload never
    /// holds a second host copy.
    pub fn buffer_from_host_on_device(
        &self,
        data: &[u8],
        ty: BufferType,
        dims: &[i64],
        device_idx: usize,
    ) -> Result<Buffer> {
        let semantics = if data.len() <= ASYNC_UPLOAD_MAX_BYTES && !sync_uploads() {
            HOST_BUFFER_IMMUTABLE_ONLY_DURING_CALL
        } else {
            HOST_BUFFER_IMMUTABLE_UNTIL_TRANSFER_COMPLETES
        };
        // SAFETY: the done event is awaited before `data` is released (at once for
        // `HOST_BUFFER_IMMUTABLE_ONLY_DURING_CALL`, whose bytes the plugin has copied when the call
        // returns).
        let (buf, done) =
            unsafe { self.transfer_from_host(data, ty, dims, device_idx, semantics)? };
        done.wait()?;
        Ok(buf)
    }

    /// Uploads `data` to device `device_idx` read in place: no host copy is made and nothing is
    /// waited for. Returns the buffer and the event after which the plugin no longer reads `data`
    /// (the transfer is done; like every transfer, it runs in order with the device's work).
    ///
    /// # Safety
    ///
    /// `data` must stay alive and unchanged until the returned event is ready (or has been
    /// waited on or dropped, which waits).
    pub unsafe fn buffer_from_host_in_place(
        &self,
        data: &[u8],
        ty: BufferType,
        dims: &[i64],
        device_idx: usize,
    ) -> Result<(Buffer, PendingEvent)> {
        // SAFETY: forwarded to the caller.
        unsafe {
            self.transfer_from_host(
                data,
                ty,
                dims,
                device_idx,
                HOST_BUFFER_IMMUTABLE_UNTIL_TRANSFER_COMPLETES,
            )
        }
    }

    /// `PJRT_Client_BufferFromHostBuffer` with `semantics`, returning the buffer and its
    /// `done_with_host_buffer` event unawaited.
    ///
    /// # Safety
    ///
    /// `data` must stay alive and unchanged until the returned event is ready.
    unsafe fn transfer_from_host(
        &self,
        data: &[u8],
        ty: BufferType,
        dims: &[i64],
        device_idx: usize,
        semantics: c_uint,
    ) -> Result<(Buffer, PendingEvent)> {
        let devs = self.addressable_devices()?;
        let device = *devs.get(device_idx).ok_or_else(|| {
            Error::msg(format!(
                "device index {} out of range ({} addressable devices)",
                device_idx,
                devs.len()
            ))
        })?;
        // SAFETY: `self.raw.ptr` and `device` are live PJRT handles; `dims` outlives the call and
        // the caller keeps `data` alive until the returned done event is ready.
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
                host_buffer_semantics: semantics,
                device,
                memory: ptr::null_mut(),
                device_layout: ptr::null_mut(),
                done_with_host_buffer: ptr::null_mut(),
                buffer: ptr::null_mut(),
            };
            self.raw.api.check_err(transfer_fn(&mut args))?;
            let done = PendingEvent::from_raw(self.raw.api, args.done_with_host_buffer);
            if args.buffer.is_null() {
                done.wait()?;
                return Err(Error::msg(
                    "PJRT_Client_BufferFromHostBuffer returned null buffer",
                ));
            }
            let buf = Buffer {
                client: self.clone(),
                ptr: args.buffer,
            };
            Ok((buf, done))
        }
    }
}
