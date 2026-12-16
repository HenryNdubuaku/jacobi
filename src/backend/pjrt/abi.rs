use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;
use std::slice;
use std::sync::{Mutex, OnceLock};

use crate::backend::distributed::{KvError, KvStoreClient};

#[repr(C)]
pub(super) struct PJRT_Extension_Base {
    pub(super) struct_size: usize,
    pub(super) type_: c_uint,
    pub(super) next: *mut PJRT_Extension_Base,
}

pub(super) const PJRT_EXTENSION_TYPE_FFI: c_uint = 5;

#[repr(C)]
pub(super) struct PJRT_FFI_Register_Handler_Args {
    pub(super) struct_size: usize,
    pub(super) target_name: *const c_char,
    pub(super) target_name_size: usize,
    pub(super) handler: *mut c_void,
    pub(super) platform_name: *const c_char,
    pub(super) platform_name_size: usize,
    pub(super) traits: c_uint,
}

#[repr(C)]
pub(super) struct PJRT_FFI_Extension {
    pub(super) base: PJRT_Extension_Base,
    pub(super) type_register: *const c_void,
    pub(super) user_data_add: *const c_void,
    pub(super) register_handler:
        Option<unsafe extern "C" fn(*mut PJRT_FFI_Register_Handler_Args) -> *mut PJRT_Error>,
}

#[repr(C)]
pub(super) struct PJRT_Error {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Event {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Client {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Device {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Memory {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Executable {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_LoadedExecutable {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_SerializedExecutable {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Buffer {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Buffer_MemoryLayout {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) enum PJRT_NamedValue_Type {
    String = 0,
    Int64 = 1,
    Int64List = 2,
    Float = 3,
    Bool = 4,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) union PJRT_NamedValue_Union {
    pub(super) string_value: *const c_char,
    pub(super) int64_value: i64,
    pub(super) int64_array_value: *const i64,
    pub(super) float_value: f32,
    pub(super) bool_value: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PJRT_NamedValue {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) name: *const c_char,
    pub(super) name_size: usize,
    pub(super) ty: PJRT_NamedValue_Type,
    pub(super) val: PJRT_NamedValue_Union,
    pub(super) value_size: usize,
}

#[repr(C)]
pub(super) struct PJRT_ExecuteContext {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_SendCallbackInfo {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_RecvCallbackInfo {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct PJRT_Api_Version {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) major_version: c_int,
    pub(super) minor_version: c_int,
}

#[repr(C)]
pub(super) struct PJRT_Plugin_Initialize_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
}

#[repr(C)]
pub(super) struct PJRT_Error_Destroy_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) error: *mut PJRT_Error,
}

#[repr(C)]
pub(super) struct PJRT_Error_Message_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) error: *const PJRT_Error,
    pub(super) message: *const c_char,
    pub(super) message_size: usize,
}

#[repr(C)]
pub(super) struct PJRT_Event_Destroy_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) event: *mut PJRT_Event,
}

#[repr(C)]
pub(super) struct PJRT_Event_IsReady_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) event: *mut PJRT_Event,
    pub(super) is_ready: bool,
}

#[repr(C)]
pub(super) struct PJRT_Event_Error_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) event: *mut PJRT_Event,
}

#[repr(C)]
pub(super) struct PJRT_Event_Await_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) event: *mut PJRT_Event,
}

pub(super) const PJRT_ERROR_CODE_DEADLINE_EXCEEDED: c_uint = 4;
pub(super) const PJRT_ERROR_CODE_NOT_FOUND: c_uint = 5;
pub(super) const PJRT_ERROR_CODE_INTERNAL: c_uint = 13;

pub(super) type PJRT_CallbackError =
    unsafe extern "C" fn(c_uint, *const c_char, usize) -> *mut PJRT_Error;
pub(super) type PJRT_KeyValueValueDeleter = unsafe extern "C" fn(*mut c_char);

#[repr(C)]
pub(super) struct PJRT_KeyValueGetCallback_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) key: *const c_char,
    pub(super) key_size: usize,
    pub(super) timeout_in_ms: c_int,
    pub(super) callback_error: *const PJRT_CallbackError,
    pub(super) user_arg: *mut c_void,
    pub(super) value: *mut c_char,
    pub(super) value_size: usize,
    pub(super) value_deleter_callback: Option<PJRT_KeyValueValueDeleter>,
}

#[repr(C)]
pub(super) struct PJRT_KeyValueTryGetCallback_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) key: *const c_char,
    pub(super) key_size: usize,
    pub(super) callback_error: *const PJRT_CallbackError,
    pub(super) user_arg: *mut c_void,
    pub(super) value: *mut c_char,
    pub(super) value_size: usize,
    pub(super) value_deleter_callback: Option<PJRT_KeyValueValueDeleter>,
}

#[repr(C)]
pub(super) struct PJRT_KeyValuePutCallback_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) key: *const c_char,
    pub(super) key_size: usize,
    pub(super) value: *const c_char,
    pub(super) value_size: usize,
    pub(super) callback_error: *const PJRT_CallbackError,
    pub(super) user_arg: *mut c_void,
}

#[repr(C)]
pub(super) struct PJRT_Client_ProcessIndex_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
    pub(super) process_index: c_int,
}

#[repr(C)]
pub(super) struct PJRT_Client_Devices_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
    pub(super) devices: *const *mut PJRT_Device,
    pub(super) num_devices: usize,
}

#[repr(C)]
pub(super) struct PJRT_Client_Create_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) create_options: *const PJRT_NamedValue,
    pub(super) num_options: usize,
    pub(super) kv_get_callback: *const c_void,
    pub(super) kv_get_user_arg: *mut c_void,
    pub(super) kv_put_callback: *const c_void,
    pub(super) kv_put_user_arg: *mut c_void,
    pub(super) client: *mut PJRT_Client,
    pub(super) kv_try_get_callback: *const c_void,
    pub(super) kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
pub(super) struct PJRT_Client_Destroy_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
}

#[repr(C)]
pub(super) struct PJRT_DeviceDescription {
    pub(super) _opaque: [u8; 0],
}

#[repr(C)]
pub(super) struct PJRT_Device_GetDescription_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device: *mut PJRT_Device,
    pub(super) device_description: *mut PJRT_DeviceDescription,
}

#[repr(C)]
pub(super) struct PJRT_DeviceDescription_Id_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device_description: *mut PJRT_DeviceDescription,
    pub(super) id: c_int,
}

#[repr(C)]
pub(super) struct PJRT_DeviceDescription_ProcessIndex_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device_description: *mut PJRT_DeviceDescription,
    pub(super) process_index: c_int,
}

#[repr(C)]
pub(super) struct PJRT_DeviceDescription_Kind_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device_description: *mut PJRT_DeviceDescription,
    pub(super) device_kind: *const c_char,
    pub(super) device_kind_size: usize,
}

#[repr(C)]
pub(super) struct PJRT_DeviceDescription_DebugString_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device_description: *mut PJRT_DeviceDescription,
    pub(super) debug_string: *const c_char,
    pub(super) debug_string_size: usize,
}

#[repr(C)]
pub(super) struct PJRT_Device_LocalHardwareId_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device: *mut PJRT_Device,
    pub(super) local_hardware_id: c_int,
}

#[repr(C)]
pub(super) struct PJRT_Device_MemoryStats_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) device: *mut PJRT_Device,
    pub(super) bytes_in_use: i64,
    pub(super) peak_bytes_in_use: i64,
    pub(super) peak_bytes_in_use_is_set: bool,
    pub(super) num_allocs: i64,
    pub(super) num_allocs_is_set: bool,
    pub(super) largest_alloc_size: i64,
    pub(super) largest_alloc_size_is_set: bool,
    pub(super) bytes_limit: i64,
    pub(super) bytes_limit_is_set: bool,
    pub(super) bytes_reserved: i64,
    pub(super) bytes_reserved_is_set: bool,
    pub(super) peak_bytes_reserved: i64,
    pub(super) peak_bytes_reserved_is_set: bool,
    pub(super) bytes_reservable_limit: i64,
    pub(super) bytes_reservable_limit_is_set: bool,
    pub(super) largest_free_block_bytes: i64,
    pub(super) largest_free_block_bytes_is_set: bool,
    pub(super) pool_bytes: i64,
    pub(super) pool_bytes_is_set: bool,
    pub(super) peak_pool_bytes: i64,
    pub(super) peak_pool_bytes_is_set: bool,
    pub(super) peak_allocated_bytes: i64,
    pub(super) peak_allocated_bytes_is_set: bool,
}

#[repr(C)]
pub(super) struct PJRT_Client_AddressableDevices_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
    pub(super) addressable_devices: *const *mut PJRT_Device,
    pub(super) num_addressable_devices: usize,
}

#[repr(C)]
pub(super) struct PJRT_Program {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) code: *mut c_char,
    pub(super) code_size: usize,
    pub(super) format: *const c_char,
    pub(super) format_size: usize,
}

#[repr(C)]
pub(super) struct PJRT_Client_Compile_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
    pub(super) program: *const PJRT_Program,
    pub(super) compile_options: *const c_char,
    pub(super) compile_options_size: usize,
    pub(super) executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
pub(super) struct PJRT_Client_BufferFromHostBuffer_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
    pub(super) data: *const c_void,
    pub(super) type_: c_uint,
    pub(super) dims: *const i64,
    pub(super) num_dims: usize,
    pub(super) byte_strides: *const i64,
    pub(super) num_byte_strides: usize,
    pub(super) host_buffer_semantics: c_uint,
    pub(super) device: *mut PJRT_Device,
    pub(super) memory: *mut PJRT_Memory,
    pub(super) device_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(super) done_with_host_buffer: *mut PJRT_Event,
    pub(super) buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub(super) struct PJRT_Executable_Destroy_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) executable: *mut PJRT_Executable,
}

#[repr(C)]
pub(super) struct PJRT_Executable_NumOutputs_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) executable: *mut PJRT_Executable,
    pub(super) num_outputs: usize,
}

#[repr(C)]
pub(super) struct PJRT_Executable_Serialize_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) executable: *const PJRT_Executable,
    pub(super) serialized_bytes: *const c_char,
    pub(super) serialized_bytes_size: usize,
    pub(super) serialized_executable: *mut PJRT_SerializedExecutable,
    pub(super) serialized_executable_deleter:
        Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>,
}

#[repr(C)]
pub(super) struct PJRT_Executable_DeserializeAndLoad_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) client: *mut PJRT_Client,
    pub(super) serialized_executable: *const c_char,
    pub(super) serialized_executable_size: usize,
    pub(super) loaded_executable: *mut PJRT_LoadedExecutable,
    pub(super) overridden_serialized_compile_options: *const c_char,
    pub(super) overridden_serialized_compile_options_size: usize,
}

#[repr(C)]
pub(super) struct PJRT_LoadedExecutable_Destroy_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
pub(super) struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) loaded_executable: *mut PJRT_LoadedExecutable,
    pub(super) executable: *mut PJRT_Executable,
}

#[repr(C)]
pub(super) struct PJRT_ExecuteOptions {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) send_callbacks: *mut *mut PJRT_SendCallbackInfo,
    pub(super) recv_callbacks: *mut *mut PJRT_RecvCallbackInfo,
    pub(super) num_send_ops: usize,
    pub(super) num_recv_ops: usize,
    pub(super) launch_id: c_int,
    pub(super) non_donatable_input_indices: *const i64,
    pub(super) num_non_donatable_input_indices: usize,
    pub(super) context: *mut PJRT_ExecuteContext,
    pub(super) call_location: *const c_char,
    pub(super) num_tasks: usize,
    pub(super) task_ids: *mut c_int,
    pub(super) incarnation_ids: *mut i64,
}

#[repr(C)]
pub(super) struct PJRT_LoadedExecutable_Execute_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) executable: *mut PJRT_LoadedExecutable,
    pub(super) options: *mut PJRT_ExecuteOptions,
    pub(super) argument_lists: *const *const *mut PJRT_Buffer,
    pub(super) num_devices: usize,
    pub(super) num_args: usize,
    pub(super) output_lists: *const *mut *mut PJRT_Buffer,
    pub(super) device_complete_events: *mut *mut PJRT_Event,
    pub(super) execute_device: *mut PJRT_Device,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_Destroy_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_ElementType_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
    pub(super) type_: c_uint,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_Dimensions_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
    pub(super) dims: *const i64,
    pub(super) num_dims: usize,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_Device_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
    pub(super) device: *mut PJRT_Device,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_CopyToDevice_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
    pub(super) dst_device: *mut PJRT_Device,
    pub(super) dst_buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_ToHostBuffer_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) src: *mut PJRT_Buffer,
    pub(super) host_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(super) dst: *mut c_void,
    pub(super) dst_size: usize,
    pub(super) event: *mut PJRT_Event,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_ReadyEvent_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
    pub(super) event: *mut PJRT_Event,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_IncreaseExternalReferenceCount_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_DecreaseExternalReferenceCount_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
}

#[repr(C)]
pub(super) struct PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) buffer: *mut PJRT_Buffer,
    pub(super) device_memory_ptr: *mut c_void,
}

#[repr(C)]
pub(super) struct PJRT_Api {
    pub(super) struct_size: usize,
    pub(super) extension_start: *mut PJRT_Extension_Base,
    pub(super) pjrt_api_version: PJRT_Api_Version,
    pub(super) PJRT_Error_Destroy: Option<unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args)>,
    pub(super) PJRT_Error_Message: Option<unsafe extern "C" fn(*mut PJRT_Error_Message_Args)>,
    pub(super) _error_get_code: *const c_void,
    pub(super) PJRT_Plugin_Initialize:
        Option<unsafe extern "C" fn(*mut PJRT_Plugin_Initialize_Args) -> *mut PJRT_Error>,
    pub(super) _plugin_attributes: *const c_void,
    pub(super) PJRT_Event_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Event_IsReady:
        Option<unsafe extern "C" fn(*mut PJRT_Event_IsReady_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Event_Error:
        Option<unsafe extern "C" fn(*mut PJRT_Event_Error_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Event_Await:
        Option<unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error>,
    pub(super) _event_on_ready: *const c_void,
    pub(super) PJRT_Client_Create:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Client_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error>,
    pub(super) _client_platform_name: *const c_void,
    pub(super) PJRT_Client_ProcessIndex:
        Option<unsafe extern "C" fn(*mut PJRT_Client_ProcessIndex_Args) -> *mut PJRT_Error>,
    pub(super) _client_platform_version: *const c_void,
    pub(super) PJRT_Client_Devices:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Devices_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Client_AddressableDevices:
        Option<unsafe extern "C" fn(*mut PJRT_Client_AddressableDevices_Args) -> *mut PJRT_Error>,
    pub(super) _client_lookup_device: *const c_void,
    pub(super) _client_lookup_addressable_device: *const c_void,
    pub(super) _client_addressable_memories: *const c_void,
    pub(super) PJRT_Client_Compile:
        Option<unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error>,
    pub(super) _client_default_device_assignment: *const c_void,
    pub(super) PJRT_Client_BufferFromHostBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Client_BufferFromHostBuffer_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_DeviceDescription_Id:
        Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Id_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_DeviceDescription_ProcessIndex: Option<
        unsafe extern "C" fn(*mut PJRT_DeviceDescription_ProcessIndex_Args) -> *mut PJRT_Error,
    >,
    pub(super) _device_description_attributes: *const c_void,
    pub(super) PJRT_DeviceDescription_Kind:
        Option<unsafe extern "C" fn(*mut PJRT_DeviceDescription_Kind_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_DeviceDescription_DebugString: Option<
        unsafe extern "C" fn(*mut PJRT_DeviceDescription_DebugString_Args) -> *mut PJRT_Error,
    >,
    pub(super) _device_description_to_string: *const c_void,
    pub(super) PJRT_Device_GetDescription:
        Option<unsafe extern "C" fn(*mut PJRT_Device_GetDescription_Args) -> *mut PJRT_Error>,
    pub(super) _device_is_addressable: *const c_void,
    pub(super) PJRT_Device_LocalHardwareId:
        Option<unsafe extern "C" fn(*mut PJRT_Device_LocalHardwareId_Args) -> *mut PJRT_Error>,
    pub(super) _device_addressable_memories: *const c_void,
    pub(super) _device_default_memory: *const c_void,
    pub(super) PJRT_Device_MemoryStats:
        Option<unsafe extern "C" fn(*mut PJRT_Device_MemoryStats_Args) -> *mut PJRT_Error>,
    pub(super) _memory_id: *const c_void,
    pub(super) _memory_kind: *const c_void,
    pub(super) _memory_debug_string: *const c_void,
    pub(super) _memory_to_string: *const c_void,
    pub(super) _memory_addressable_by_devices: *const c_void,
    pub(super) PJRT_Executable_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error>,
    pub(super) _executable_name: *const c_void,
    pub(super) _executable_num_replicas: *const c_void,
    pub(super) _executable_num_partitions: *const c_void,
    pub(super) PJRT_Executable_NumOutputs:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error>,
    pub(super) _executable_size_of_generated_code: *const c_void,
    pub(super) _executable_get_cost_analysis: *const c_void,
    pub(super) _executable_output_memory_kinds: *const c_void,
    pub(super) _executable_optimized_program: *const c_void,
    pub(super) PJRT_Executable_Serialize:
        Option<unsafe extern "C" fn(*mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_LoadedExecutable_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_LoadedExecutable_GetExecutable: Option<
        unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error,
    >,
    pub(super) _loaded_executable_addressable_devices: *const c_void,
    pub(super) _loaded_executable_delete: *const c_void,
    pub(super) _loaded_executable_is_deleted: *const c_void,
    pub(super) PJRT_LoadedExecutable_Execute:
        Option<unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Executable_DeserializeAndLoad: Option<
        unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error,
    >,
    pub(super) _loaded_executable_fingerprint: *const c_void,
    pub(super) PJRT_Buffer_Destroy:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Buffer_ElementType:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ElementType_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Buffer_Dimensions:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Dimensions_Args) -> *mut PJRT_Error>,
    pub(super) _buffer_unpadded_dimensions: *const c_void,
    pub(super) _buffer_dynamic_dimension_indices: *const c_void,
    pub(super) _buffer_get_memory_layout: *const c_void,
    pub(super) _buffer_on_device_size: *const c_void,
    pub(super) PJRT_Buffer_Device:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_Device_Args) -> *mut PJRT_Error>,
    pub(super) _buffer_memory: *const c_void,
    pub(super) _buffer_delete: *const c_void,
    pub(super) _buffer_is_deleted: *const c_void,
    pub(super) PJRT_Buffer_CopyToDevice:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_CopyToDevice_Args) -> *mut PJRT_Error>,
    pub(super) PJRT_Buffer_ToHostBuffer:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut PJRT_Error>,
    pub(super) _buffer_is_on_cpu: *const c_void,
    pub(super) PJRT_Buffer_ReadyEvent:
        Option<unsafe extern "C" fn(*mut PJRT_Buffer_ReadyEvent_Args) -> *mut PJRT_Error>,
    pub(super) _buffer_unsafe_pointer: *const c_void,
    pub(super) PJRT_Buffer_IncreaseExternalReferenceCount: Option<
        unsafe extern "C" fn(
            *mut PJRT_Buffer_IncreaseExternalReferenceCount_Args,
        ) -> *mut PJRT_Error,
    >,
    pub(super) PJRT_Buffer_DecreaseExternalReferenceCount: Option<
        unsafe extern "C" fn(
            *mut PJRT_Buffer_DecreaseExternalReferenceCount_Args,
        ) -> *mut PJRT_Error,
    >,
    pub(super) PJRT_Buffer_OpaqueDeviceMemoryDataPointer: Option<
        unsafe extern "C" fn(
            *mut PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args,
        ) -> *mut PJRT_Error,
    >,
}

pub(super) const PJRT_BUFFER_ELEMENT_TYPE_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Buffer_ElementType_Args, type_) + std::mem::size_of::<c_uint>();
pub(super) const PJRT_EVENT_IS_READY_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Event_IsReady_Args, is_ready) + std::mem::size_of::<bool>();
pub(super) const PJRT_DEVICE_DESC_ID_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_DeviceDescription_Id_Args, id) + std::mem::size_of::<c_int>();
pub(super) const PJRT_DEVICE_DESC_PROC_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_DeviceDescription_ProcessIndex_Args, process_index)
        + std::mem::size_of::<c_int>();
pub(super) const PJRT_DEVICE_LOCAL_HW_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Device_LocalHardwareId_Args, local_hardware_id)
        + std::mem::size_of::<c_int>();
pub(super) const PJRT_FFI_REGISTER_HANDLER_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_FFI_Register_Handler_Args, traits) + std::mem::size_of::<c_uint>();
pub(super) const PJRT_DEVICE_MEMORY_STATS_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Device_MemoryStats_Args, peak_allocated_bytes_is_set)
        + std::mem::size_of::<bool>();
pub(super) const PJRT_CLIENT_PROCESS_INDEX_ARGS_STRUCT_SIZE: usize =
    std::mem::offset_of!(PJRT_Client_ProcessIndex_Args, process_index)
        + std::mem::size_of::<c_int>();

pub(super) static KV_ALLOCS: OnceLock<Mutex<HashMap<usize, Vec<u8>>>> = OnceLock::new();

// SAFETY: PJRT invokes this callback at most once with a pointer returned by `alloc_kv_output`.
pub(super) unsafe extern "C" fn kv_value_deleter(ptr: *mut c_char) {
    if !ptr.is_null() {
        if let Some(map) = KV_ALLOCS.get() {
            if let Ok(mut g) = map.lock() {
                g.remove(&(ptr as usize));
            }
        }
    }
}

pub(super) fn alloc_kv_output(mut val: Vec<u8>) -> (*mut c_char, usize) {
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

// SAFETY: Caller must pass either null or a valid PJRT `PJRT_CallbackError` function pointer.
unsafe fn make_cb_error(
    cb_err: *const PJRT_CallbackError,
    code: c_uint,
    msg: &str,
) -> *mut PJRT_Error {
    if cb_err.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Caller guarantees `cb_err` is a valid non-null PJRT callback error constructor
    // provided in the KV callback args; `msg` bytes remain valid for the duration of the call.
    unsafe { (*cb_err)(code, msg.as_ptr() as *const c_char, msg.len()) }
}

// SAFETY: PJRT invokes this C callback with a valid `PJRT_KeyValueGetCallback_Args` pointer and
// the `KvStoreClient` pointer registered during client creation.
pub(super) unsafe extern "C" fn pjrt_kv_get_cb(
    args: *mut PJRT_KeyValueGetCallback_Args,
) -> *mut PJRT_Error {
    if args.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: PJRT passes a valid mutable `PJRT_KeyValueGetCallback_Args` with `key`/`key_size`
    // pointing to readable bytes and `user_arg` pointing to the `KvStoreClient` boxed in `ClientRaw`,
    // which outlives the PJRT client.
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

// SAFETY: PJRT invokes this C callback with a valid `PJRT_KeyValueTryGetCallback_Args` pointer and
// the `KvStoreClient` pointer registered during client creation.
pub(super) unsafe extern "C" fn pjrt_kv_try_get_cb(
    args: *mut PJRT_KeyValueTryGetCallback_Args,
) -> *mut PJRT_Error {
    if args.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: PJRT passes a valid mutable `PJRT_KeyValueTryGetCallback_Args` with `key`/`key_size`
    // pointing to readable bytes and `user_arg` pointing to the `KvStoreClient` boxed in `ClientRaw`.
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

// SAFETY: PJRT invokes this C callback with a valid `PJRT_KeyValuePutCallback_Args` pointer and
// the `KvStoreClient` pointer registered during client creation.
pub(super) unsafe extern "C" fn pjrt_kv_put_cb(
    args: *mut PJRT_KeyValuePutCallback_Args,
) -> *mut PJRT_Error {
    if args.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: PJRT passes a valid `PJRT_KeyValuePutCallback_Args` with readable `key`/`value`
    // byte buffers and `user_arg` pointing to the `KvStoreClient` boxed in `ClientRaw`.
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

/// `PJRT_HostBufferSemantics_kImmutableOnlyDuringCall`: the plugin copies the host data before
/// the call returns, so the transfer itself can finish later.
pub(super) const HOST_BUFFER_IMMUTABLE_ONLY_DURING_CALL: c_uint = 0;
pub(super) const HOST_BUFFER_IMMUTABLE_UNTIL_TRANSFER_COMPLETES: c_uint = 1;

pub(super) fn pb_write_varint(out: &mut Vec<u8>, mut v: u64) {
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

pub(super) fn encode_compile_options(
    num_replicas: usize,
    num_partitions: usize,
    use_spmd: bool,
) -> Vec<u8> {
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
