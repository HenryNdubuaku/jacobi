use std::ffi::c_void;
use std::ptr;
use std::slice;

use super::abi::*;
use super::{Api, BufferType, Client, NativeLogSilencer};
use crate::error::{Error, Result};

struct Executable {
    api: Api,
    ptr: *mut PJRT_Executable,
}

impl Drop for Executable {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is an owned `PJRT_Executable` destroyed exactly once on drop.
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
        // SAFETY: `self.ptr` is a live `PJRT_Executable` owned by `self`.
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
        // SAFETY: `self.ptr` is a live `PJRT_Executable`; serialized bytes are copied into a `Vec`
        // before invoking the plugin-provided `serialized_executable_deleter`.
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
    pub(super) client: Client,
    ptr: *mut PJRT_LoadedExecutable,
    num_outputs: usize,
}

impl Drop for LoadedExecutable {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is an owned `PJRT_LoadedExecutable` destroyed once on drop while
        // `self.client` keeps the parent `PJRT_Client` alive.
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
    /// Takes ownership of `ptr` (null: an event that is already ready).
    pub(super) fn from_raw(api: Api, ptr: *mut PJRT_Event) -> Self {
        Self { api, ptr }
    }

    pub fn is_ready(&self) -> Result<bool> {
        if self.ptr.is_null() {
            return Ok(true);
        }
        // SAFETY: `self.ptr` is a non-null owned `PJRT_Event` still live until `wait` or `drop`.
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
        // SAFETY: Nulling `self.ptr` transfers sole ownership of `ev` to `await_event`, which destroys it.
        unsafe { self.api.await_event(ev) }
    }
}

impl Drop for PendingEvent {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let ev = std::mem::replace(&mut self.ptr, ptr::null_mut());
            // SAFETY: Nulling `self.ptr` transfers sole ownership of `ev` to `await_event` so it is
            // awaited and destroyed exactly once.
            unsafe {
                let _ = self.api.await_event(ev);
            }
        }
    }
}

impl LoadedExecutable {
    pub(super) fn from_raw(client: Client, ptr: *mut PJRT_LoadedExecutable) -> Result<Self> {
        let mut exec = Self {
            client,
            ptr,
            num_outputs: 0,
        };
        exec.num_outputs = exec.executable()?.num_outputs()?;
        Ok(exec)
    }

    fn executable(&self) -> Result<Executable> {
        // SAFETY: `self.ptr` is a live `PJRT_LoadedExecutable`; the returned non-null `PJRT_Executable`
        // is immediately wrapped in an owning `Executable`.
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

        // SAFETY: `self.ptr` and all input `PJRT_Buffer` handles are live; `arg_lists`, `out_lists`,
        // `complete_events`, and zeroed `PJRT_ExecuteOptions` remain valid across `exec_fn`; output
        // buffers and completion event are immediately wrapped in owning Rust types.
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

    pub fn execute_on_device(&self, inputs: &[&Buffer], device_idx: usize) -> Result<Vec<Buffer>> {
        let devs = self.client.addressable_devices()?;
        let dev = *devs.get(device_idx).ok_or_else(|| {
            Error::msg(format!(
                "device index {} out of range ({} addressable devices)",
                device_idx,
                devs.len()
            ))
        })?;
        let num_outputs = self.num_outputs;
        let arg_ptrs: Vec<*mut PJRT_Buffer> = inputs.iter().map(|b| b.ptr).collect();
        let arg_lists: [*const *mut PJRT_Buffer; 1] = [arg_ptrs.as_ptr()];
        let mut out_ptrs: Vec<*mut PJRT_Buffer> = vec![ptr::null_mut(); num_outputs];
        let out_lists: [*mut *mut PJRT_Buffer; 1] = [out_ptrs.as_mut_ptr()];
        let mut complete_events: [*mut PJRT_Event; 1] = [ptr::null_mut()];

        // SAFETY: `self.ptr`, `dev`, and all input `PJRT_Buffer` handles are live; pointer arrays
        // and zeroed `PJRT_ExecuteOptions` outlive `exec_fn`; the completion event is awaited and
        // every output buffer is wrapped in an owning `Buffer`.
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
                execute_device: dev,
            };
            self.client.api().check_err(exec_fn(&mut args))?;
            if !complete_events[0].is_null() {
                self.client.api().await_event(complete_events[0])?;
            }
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
                return Err(Error::msg("PJRT execution returned null output buffer"));
            }
            Ok(buffers)
        }
    }

    pub fn execute_multi(&self, per_device_inputs: &[Vec<&Buffer>]) -> Result<Vec<Vec<Buffer>>> {
        let (outputs, events) = self.execute_multi_async(per_device_inputs)?;
        for ev in events {
            ev.wait()?;
        }
        Ok(outputs)
    }

    /// Queues the computation on every device and returns its outputs at once, with one
    /// completion event per device. The outputs' buffers become ready when the computation is
    /// done: another computation that reads them is queued behind it, and copying one to the host
    /// waits for it.
    pub fn execute_multi_async(
        &self,
        per_device_inputs: &[Vec<&Buffer>],
    ) -> Result<(Vec<Vec<Buffer>>, Vec<PendingEvent>)> {
        let num_devices = per_device_inputs.len();
        if num_devices == 0 {
            return Ok((Vec::new(), Vec::new()));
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

        // SAFETY: `self.ptr` and all per-device `PJRT_Buffer` handles are live; pointer arrays and
        // zeroed `PJRT_ExecuteOptions` outlive `exec_fn`; every completion event is wrapped in an
        // owning `PendingEvent` and every output buffer in an owning `Buffer`.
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

            let events: Vec<PendingEvent> = complete_events
                .into_iter()
                .filter(|ev| !ev.is_null())
                .map(|ptr| PendingEvent {
                    api: self.client.api(),
                    ptr,
                })
                .collect();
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
            Ok((all_out, events))
        }
    }
}

pub struct Buffer {
    pub(super) client: Client,
    pub(super) ptr: *mut PJRT_Buffer,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is an owned `PJRT_Buffer` destroyed once on drop while `self.client`
        // keeps the parent `PJRT_Client` alive.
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
        // SAFETY: `self.ptr` is a live `PJRT_Buffer` owned by `self`.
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
        // SAFETY: `self.ptr` is a live `PJRT_Buffer`; on success `args.dims` points to `args.num_dims`
        // readable `i64` dimensions owned by the buffer for its lifetime.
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
        // SAFETY: `self.ptr` is a live `PJRT_Buffer` owned by `self`.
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
        // SAFETY: `self.ptr` is a live `PJRT_Buffer`; `args.event` (if non-null) is owned and
        // immediately awaited and destroyed by `await_event`.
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
        // SAFETY: `self.ptr` is a live `PJRT_Buffer` and `dst_dev` is a live `PJRT_Device` from
        // `addressable_devices()`; any non-null `args.dst_buffer` is wrapped in an owning `Buffer`.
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
        // SAFETY: `raw_api.struct_size` is checked before reading the external-reference/data-pointer
        // function slots; `self.ptr` is a live ready `PJRT_Buffer`, and the external refcount is
        // decremented on error.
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
        // SAFETY: `raw_api.struct_size` is checked before reading `PJRT_Buffer_DecreaseExternalReferenceCount`,
        // and `self.ptr` is a live `PJRT_Buffer` with a matching prior external reference increment.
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

    pub fn host_byte_size(&self) -> Result<usize> {
        // SAFETY: `self.ptr` is a live `PJRT_Buffer`; querying with `dst = null` fills `dst_size`.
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
            Ok(args.dst_size)
        }
    }

    pub fn to_host_into(&self, dst: &mut [u8]) -> Result<()> {
        // SAFETY: `self.ptr` is a live `PJRT_Buffer`, `dst` is writable for `dst.len()` bytes,
        // and `await_event` completes before returning so PJRT finishes writing before `dst` moves.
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
                dst: dst.as_mut_ptr() as *mut c_void,
                dst_size: dst.len(),
                event: ptr::null_mut(),
            };
            self.client.api().check_err(f(&mut args))?;
            self.client.api().await_event(args.event)?;
            Ok(())
        }
    }

    pub fn to_host_bytes(&self) -> Result<(BufferType, Vec<usize>, Vec<u8>)> {
        let ty = self.element_type()?;
        let dims = self.dims()?;
        let size = self.host_byte_size()?;
        let mut buf = vec![0u8; size];
        self.to_host_into(&mut buf)?;
        Ok((ty, dims, buf))
    }
}
