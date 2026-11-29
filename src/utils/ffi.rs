use std::ffi::c_void;

use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, OpKind};
use crate::ir::trace::{find_engine, is_tracing, trace_or_eager, with_active_trace};
use crate::module::Module;
use crate::runtime::{Engine, default_engine};
use crate::tensor::Tensor;
use crate::transform::custom_vjp;

pub const FFI_TRAITS_COMMAND_BUFFER_COMPATIBLE: u32 = 1 << 0;

pub const XLA_FFI_STAGE_INSTANTIATE: i32 = 0;
pub const XLA_FFI_STAGE_PREPARE: i32 = 1;
pub const XLA_FFI_STAGE_INITIALIZE: i32 = 2;
pub const XLA_FFI_STAGE_EXECUTE: i32 = 3;

#[repr(C)]
pub struct XlaFfiBuffer {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub dtype: i32,
    pub data: *mut c_void,
    pub rank: i64,
    pub dims: *const i64,
}

impl XlaFfiBuffer {
    /// Returns the total number of elements described by `self.dims` and `self.rank`.
    ///
    /// # Safety
    ///
    /// If `self.rank > 0` and `self.dims` is non-null, `self.dims` must point to at least
    /// `self.rank` readable, initialized `i64` dimension values valid for the duration of this call.
    pub unsafe fn numel(&self) -> usize {
        if self.rank <= 0 || self.dims.is_null() {
            return 1;
        }
        // SAFETY: Caller guarantees `self.dims` points to `self.rank` valid `i64` elements.
        let slice = unsafe { std::slice::from_raw_parts(self.dims, self.rank as usize) };
        slice.iter().map(|&d| d as usize).product()
    }
}

#[repr(C)]
pub struct XlaFfiArgs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub size: i64,
    pub types: *const i32,
    pub args: *const *mut c_void,
}

#[repr(C)]
pub struct XlaFfiRets {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub size: i64,
    pub types: *const i32,
    pub rets: *const *mut c_void,
}

#[repr(C)]
pub struct XlaFfiAttrs {
    pub struct_size: usize,
    pub extension_start: *mut c_void,
    pub size: i64,
    pub types: *const i32,
    pub names: *const *mut c_void,
    pub attrs: *const *mut c_void,
}

#[repr(C)]
pub struct XlaFfiInternalExtension {
    pub struct_size: usize,
    pub ext_type: i32,
    pub next: *mut XlaFfiInternalExtension,
}

#[repr(C)]
pub struct XlaFfiApiVersion {
    pub struct_size: usize,
    pub extension_start: *mut XlaFfiInternalExtension,
    pub major_version: i32,
    pub minor_version: i32,
}

#[repr(C)]
pub struct XlaFfiMetadata {
    pub struct_size: usize,
    pub api_version: XlaFfiApiVersion,
    pub traits: u32,
    pub state_type_id: i64,
}

#[repr(C)]
pub struct XlaFfiMetadataExtension {
    pub extension_base: XlaFfiInternalExtension,
    pub metadata: *mut XlaFfiMetadata,
}

#[repr(C)]
pub struct XlaFfiCallFrame {
    pub struct_size: usize,
    pub extension_start: *mut XlaFfiInternalExtension,
    pub api: *const c_void,
    pub ctx: *mut c_void,
    pub stage: i32,
    pub args: XlaFfiArgs,
    pub rets: XlaFfiRets,
    pub attrs: XlaFfiAttrs,
    pub future: *mut c_void,
}

impl XlaFfiCallFrame {
    /// Handles an XLA FFI metadata query extension if present in `self.extension_start`,
    /// populating the API version and handler `traits`.
    ///
    /// Returns `true` if a metadata extension was found and handled.
    ///
    /// # Safety
    ///
    /// `self.extension_start` and every `next` pointer in the extension linked list must be either
    /// null or valid for reads as `XlaFfiInternalExtension`. Any node with `ext_type == 1` must be
    /// a valid `XlaFfiMetadataExtension` whose non-null `metadata` field is valid for mutable
    /// writes as `XlaFfiMetadata`.
    pub unsafe fn handle_metadata(&mut self, traits: u32) -> bool {
        let mut ext = self.extension_start;
        while !ext.is_null() {
            // SAFETY: Caller guarantees `ext` is a valid node in the XLA FFI extension chain,
            // and nodes with `ext_type == 1` are `XlaFfiMetadataExtension` with writable `metadata`.
            unsafe {
                if (*ext).ext_type == 1 {
                    let meta_ext = ext as *mut XlaFfiMetadataExtension;
                    if !(*meta_ext).metadata.is_null() {
                        let meta = &mut *(*meta_ext).metadata;
                        meta.api_version.major_version = 0;
                        meta.api_version.minor_version = 1;
                        meta.traits = traits;
                    }
                    return true;
                }
                ext = (*ext).next;
            }
        }
        false
    }
}

pub type XlaFfiHandler = unsafe extern "C" fn(*mut XlaFfiCallFrame) -> *mut c_void;

pub fn register_ffi_handler(target_name: &str, handler: XlaFfiHandler) -> Result<()> {
    default_engine()?.register_ffi_handler(target_name, handler as *mut c_void)
}

pub fn register_ffi_handler_on(
    engine: &Engine,
    target_name: &str,
    platform_name: &str,
    handler: *mut c_void,
    traits: u32,
) -> Result<()> {
    engine.register_ffi_handler_for_platform(target_name, platform_name, handler, traits)
}

pub fn ffi_call(
    target: &str,
    inputs: &[&Tensor],
    output_specs: &[(&[usize], Dtype)],
    backend_config: &str,
) -> Vec<Tensor> {
    custom_call(target, inputs, output_specs, backend_config, 4, false)
}

pub fn ffi_call_one(
    target: &str,
    inputs: &[&Tensor],
    out_shape: &[usize],
    out_dtype: Dtype,
    backend_config: &str,
) -> Tensor {
    let mut outs = ffi_call(target, inputs, &[(out_shape, out_dtype)], backend_config);
    outs.pop()
        .unwrap_or_else(|| Tensor::from_error(Error::msg("ffi_call_one produced no outputs")))
}

pub fn custom_call(
    target: &str,
    inputs: &[&Tensor],
    output_specs: &[(&[usize], Dtype)],
    backend_config: &str,
    api_version: i32,
    has_side_effect: bool,
) -> Vec<Tensor> {
    custom_call_with_layouts(
        target,
        inputs,
        output_specs,
        backend_config,
        api_version,
        has_side_effect,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn custom_call_with_layouts(
    target: &str,
    inputs: &[&Tensor],
    output_specs: &[(&[usize], Dtype)],
    backend_config: &str,
    api_version: i32,
    has_side_effect: bool,
    operand_layouts: Option<Vec<Vec<i64>>>,
    result_layouts: Option<Vec<Vec<i64>>>,
) -> Vec<Tensor> {
    if output_specs.is_empty() {
        return Vec::new();
    }
    let result_types: Vec<(Vec<usize>, Dtype)> = output_specs
        .iter()
        .map(|&(sh, dt)| (sh.to_vec(), dt))
        .collect();

    if is_tracing() {
        return with_active_trace(|tr| {
            let mut in_ids = Vec::with_capacity(inputs.len());
            let mut bdims = 0usize;
            for &t in inputs {
                match tr.lift(t) {
                    Ok(bv) => {
                        if bv.bdims > 0 {
                            bdims = bdims.max(bv.bdims);
                        }
                        in_ids.push(bv.val.id);
                    }
                    Err(e) => {
                        tr.record_error(e);
                        return result_types
                            .iter()
                            .map(|_| {
                                let d = tr.dummy();
                                tr.wrap(d)
                            })
                            .collect();
                    }
                }
            }
            if bdims > 0 {
                tr.record_error(Error::msg(
                    "custom_call / ffi_call inside vmap is not supported directly",
                ));
                return result_types
                    .iter()
                    .map(|_| {
                        let d = tr.dummy();
                        tr.wrap(d)
                    })
                    .collect();
            }
            let (first_shape, first_dtype) = result_types[0].clone();
            let call_val = tr.graph.emit(
                OpKind::CustomCall {
                    target: target.to_string(),
                    backend_config: backend_config.to_string(),
                    api_version,
                    has_side_effect,
                    result_types: result_types.clone(),
                    operand_layouts: operand_layouts.clone(),
                    result_layouts: result_layouts.clone(),
                },
                in_ids,
                first_shape,
                first_dtype,
            );
            if result_types.len() == 1 {
                vec![tr.wrap(BVal {
                    val: call_val,
                    bdims: 0,
                })]
            } else {
                result_types
                    .iter()
                    .enumerate()
                    .map(|(k, (sh, dt))| {
                        let proj =
                            tr.graph
                                .emit(OpKind::Proj(k), vec![call_val.id], sh.clone(), *dt);
                        tr.wrap(BVal {
                            val: proj,
                            bdims: 0,
                        })
                    })
                    .collect()
            }
        })
        .unwrap();
    }

    let engine = match find_engine(inputs) {
        Ok(Some(e)) => Some(e),
        Ok(None) => None,
        Err(e) => return vec![Tensor::from_error(e); result_types.len()],
    };
    if result_types.len() == 1 {
        let (sh, dt) = &result_types[0];
        let t = trace_or_eager(engine.as_ref(), |tr| {
            let mut in_ids = Vec::with_capacity(inputs.len());
            for &inp in inputs {
                in_ids.push(tr.lift(inp)?.val.id);
            }
            let val = tr.graph.emit(
                OpKind::CustomCall {
                    target: target.to_string(),
                    backend_config: backend_config.to_string(),
                    api_version,
                    has_side_effect,
                    result_types: result_types.clone(),
                    operand_layouts: operand_layouts.clone(),
                    result_layouts: result_layouts.clone(),
                },
                in_ids,
                sh.clone(),
                *dt,
            );
            Ok(BVal { val, bdims: 0 })
        });
        return vec![t];
    }

    match crate::transform::eval(|| {
        custom_call_with_layouts(
            target,
            inputs,
            output_specs,
            backend_config,
            api_version,
            has_side_effect,
            operand_layouts.clone(),
            result_layouts.clone(),
        )
    }) {
        Ok(v) => v,
        Err(e) => vec![Tensor::from_error(e); result_types.len()],
    }
}

pub fn ffi_call_with_vjp<I, O, R>(
    input: &I,
    fwd: impl Fn(I) -> (O, R),
    bwd: impl Fn(R, O) -> I,
) -> O
where
    I: Module,
    O: Module,
    R: Module,
{
    custom_vjp(input, fwd, bwd)
}
