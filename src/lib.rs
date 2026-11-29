//! # Jacobi
//!
//! A machine learning framework for Rust compiled via XLA and PJRT to CPUs, GPUs
//! (CUDA, Metal, ROCm), and TPUs.
//!
//! - Zero runtime setup. PJRT plugins download automatically on first use with no
//!   `protoc` or `libclang` required.
//! - Composable transforms including [`jit`], [`grad`], [`vmap`], [`for_loop`], and
//!   [`scan`], with buffer donation, async dispatch, and mixed-precision autocast.
//! - PyTorch-style ergonomics via `#[module]`, [`nn`] layers, stateful [`optim`]
//!   optimizers, and implicit device-resident RNG.
//! - Native Hugging Face integration (`tokenizers`, `safetensors`, `hf-hub`, Datasets)
//!   plus memory-mapped `.safetensors`/`.npy`, ONNX export, StableHLO export, and HTTP serving.

extern crate self as jacobi;

pub(crate) mod backend;
pub(crate) mod ir;

pub mod error;
pub mod ffi;
#[cfg(feature = "hf")]
pub mod hub;
pub mod io;
pub mod module;
pub mod nn;
pub mod optim;
pub mod rng;
pub mod runtime;
pub mod tensor;
pub mod transform;

pub use error::{Error, Result};
pub use ffi::{
    XlaFfiArgs, XlaFfiAttrs, XlaFfiBuffer, XlaFfiCallFrame, XlaFfiHandler, XlaFfiRets, custom_call,
    ffi_call, ffi_call_one, ffi_call_with_vjp, register_ffi_handler,
};
pub use io::dlpack::{
    DLDataType, DLDevice, DLManagedTensor, DLTensor, DlPackCapsule, from_dlpack, from_dlpack_ptr,
    to_dlpack,
};
pub use io::safetensors::{HfExporter, WeightLoader};
pub use io::text::SentencePiece;
#[cfg(feature = "hf")]
pub use io::text::Tokenizer;
pub use ir::graph::{Dtype, Precision};
pub use ir::trace::{
    debug_nans_enabled, debug_print, flush_lazy_graph as sync, lazy_flush_count, set_debug_nans,
    set_default_precision, with_autocast, with_debug_nans, with_debug_print_capture,
    with_precision,
};
pub use jacobi_macros::{Module, module};
pub use module::{
    Module, Unravel, leaves, module_map, module_zip_map, named_leaves, ravel_module, unflatten,
};
pub use rng::{
    bernoulli, kaiming_normal, kaiming_uniform, manual_seed, rand, rand_uniform, randint, randn,
    randperm, sample_top_k, sample_top_p, set_seed, truncated_normal,
};
pub use runtime::{
    Backend, DataLoader, Dataset, DeviceInfo, Engine, EngineConfig, HostData, HostTensor,
    MemoryStats, Prefetcher, all_memory_stats, backend_name, default_engine, devices,
    init_distributed, installed_accelerator, memory_stats, memory_stats_on, num_devices,
    num_global_devices, num_processes, process_index, set_engine, use_backend,
};
pub use tensor::{Tensor, einsum, einsum_in};
pub use transform::{
    EfficientGrad, EfficientGradConfig, FactoredTensor, JitFn, Mesh, NamedSharding, PartitionSpec,
    PendingCall, PmapFn, ShardMapFn, TensorSpec, all_gather, all_gather_axis, all_to_all_axis,
    axis_index, barrier, barrier_on, checkpoint, cond, custom_vjp, efficient_grad,
    efficient_grad_with, eval, eval_shape, for_loop, gather_shards, grad, hessian, hvp, jacfwd,
    jacobian, jit, jit_autocast, jit_on, jvp, pmap, pmap_on, pmax, pmax_axis, pmean, pmean_axis,
    pmin, pmin_axis, psum, psum_axis, remat, replica_id, replicate, replicate_n, scan, shard_batch,
    shard_batch_n, shard_map, shard_map_on, switch, unreplicate, value_and_efficient_grad,
    value_and_efficient_grad_warm, value_and_efficient_grad_with, value_and_grad, vmap, while_loop,
    with_sharding_constraint,
};

pub mod prelude {
    pub use crate::error::{Error, Result};
    pub use crate::ffi::{
        custom_call, ffi_call, ffi_call_one, ffi_call_with_vjp, register_ffi_handler,
    };
    #[cfg(feature = "hf")]
    pub use crate::hub;
    pub use crate::io::dlpack::{DlPackCapsule, from_dlpack, to_dlpack};
    pub use crate::io::safetensors::{HfExporter, WeightLoader};
    pub use crate::io::text::SentencePiece;
    #[cfg(feature = "hf")]
    pub use crate::io::text::Tokenizer;
    pub use crate::ir::graph::{Dtype, Precision};
    pub use crate::ir::trace::{
        debug_nans_enabled, debug_print, flush_lazy_graph as sync, set_debug_nans,
        set_default_precision, with_autocast, with_debug_nans, with_debug_print_capture,
        with_precision,
    };
    pub use crate::module::{Module, Unravel, ravel_module};
    pub use crate::nn::{
        self, BatchNorm2d, BatchNormStats, Conv1d, Conv2d, Conv3d, ConvTranspose1d,
        ConvTranspose2d, Dropout, Embedding, GroupNorm, KvCache, Layer, LayerNorm, Linear,
        LoraLinear, MoeDispatchConfig, MultiheadAttention, RmsNorm, RoPE, Sequential,
        chunked_cross_entropy, chunked_lm_head_loss, moe_swiglu_dispatch,
        moe_swiglu_dispatch_all_to_all, moe_swiglu_dispatch_local,
    };
    pub use crate::optim::{self, Adam, AdamW, EfficientAdamW, Ema, Muon, RMSprop, Sgd};
    pub use crate::rng::{
        bernoulli, kaiming_normal, kaiming_uniform, manual_seed, rand, rand_uniform, randint,
        randn, randperm, sample_top_k, sample_top_p, set_seed, truncated_normal,
    };
    pub use crate::runtime::{
        Backend, DataLoader, Dataset, DeviceInfo, HostTensor, MemoryStats, Prefetcher,
        all_memory_stats, backend_name, devices, init_distributed, memory_stats, memory_stats_on,
        num_devices, num_global_devices, num_processes, process_index, use_backend,
    };
    pub use crate::tensor::{Tensor, einsum, einsum_in};
    pub use crate::transform::{
        EfficientGrad, EfficientGradConfig, FactoredTensor, JitFn, Mesh, NamedSharding,
        PartitionSpec, PendingCall, PmapFn, ShardMapFn, TensorSpec, all_gather, all_gather_axis,
        all_to_all_axis, axis_index, barrier, barrier_on, checkpoint, cond, custom_vjp,
        efficient_grad, efficient_grad_with, eval, eval_shape, for_loop, gather_shards, grad,
        hessian, hvp, jacfwd, jacobian, jit, jit_autocast, jit_on, jvp, pmap, pmap_on, pmax,
        pmax_axis, pmean, pmean_axis, pmin, pmin_axis, psum, psum_axis, remat, replica_id,
        replicate, replicate_n, scan, shard_batch, shard_batch_n, shard_map, shard_map_on, switch,
        unreplicate, value_and_efficient_grad, value_and_efficient_grad_warm,
        value_and_efficient_grad_with, value_and_grad, vmap, while_loop, with_sharding_constraint,
    };
    pub use jacobi_macros::module;
}
