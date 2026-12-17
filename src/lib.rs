//! A machine learning framework for Rust compiled via XLA/PJRT to CPUs, GPUs (CUDA, ROCm),
//! and TPUs, with native AMX/SME2 and Metal acceleration on Apple Silicon.
//!
//! # Architecture
//!
//! - [`tensor`]: Core N-dimensional [`Tensor`] type with lazy/traced execution, linear algebra,
//!   reductions, and [`einsum`].
//! - [`transform`]: Composable program transformations including [`jit`], [`grad`],
//!   [`value_and_grad`], [`vmap`], [`pmap`], [`shard_map`], [`scan`], and [`efficient_grad`].
//! - [`nn`]: Neural network layers, RoPE/KV-cache attention, FlashAttention, Mixture-of-Experts,
//!   quantized linear ops, and domain modules ([`nn::audio`], [`nn::diffusion`], [`nn::rl`]).
//! - [`optim`]: Stateful optimizers ([`optim::AdamW`], [`optim::Muon`], [`optim::Sgd`], etc.),
//!   gradient clipping, EMA, and learning-rate schedules.
//! - [`runtime`]: Backend selection, [`Engine`] lifecycle, device/memory queries, and data loading.
//! - [`io`]: Safetensors checkpoints, DLPack zero-copy interop, memory-mapped files, and tokenizers.
//! - [`utils`]: [`Module`] pytree traversal, PRNG utilities, XLA FFI registration, and Hub downloads.
//!
//! Import [`prelude`] for quick access to the most frequently used items.

extern crate self as jacobi;

pub(crate) mod backend;
pub(crate) mod ir;

/// Serialization, safetensors weight loading/export, DLPack interop, and text tokenizers.
pub mod io;
/// Neural network layers, attention kernels, losses, and domain modules.
pub mod nn;
/// Optimizers and learning-rate schedules.
pub mod optim;
/// Error types, [`Module`] trait utilities, XLA FFI registration, RNG, and Hub helpers.
pub mod utils;

#[cfg(feature = "hf")]
pub use utils::hub;
pub use utils::{error, ffi, module, rng};
/// Execution engines, backend selection, device/memory queries, and data loading.
pub mod runtime;
/// Core [`Tensor`] type and einsum / linear-algebra / elementwise operations.
pub mod tensor;
/// Composable program transformations: JIT compilation, autodiff, vectorization, and sharding.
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
    Module, Unravel, leaves, module_map, module_zip_map, named_leaves, ravel_module, to_device,
    unflatten,
};
pub use rng::{
    bernoulli, kaiming_normal, kaiming_uniform, manual_seed, rand, rand_uniform, randint, randn,
    randperm, sample_top_k, sample_top_p, set_seed, truncated_normal,
};
pub use runtime::{
    Backend, DataLoader, Dataset, DeviceInfo, Engine, EngineConfig, HostData, HostTensor,
    MemoryStats, Prefetcher, StageFactory, StageStream, all_memory_stats, backend_name,
    default_engine, deterministic, devices, init_distributed, installed_accelerator, memory_stats,
    memory_stats_on, num_devices, num_global_devices, num_processes, on_device, process_index,
    recycled_bf16, set_deterministic, set_engine, upload_device, use_backend,
};
pub use tensor::{Tensor, einsum, einsum_in};
pub use transform::{
    CallCompletion, EfficientGrad, EfficientGradConfig, FactoredTensor, JitFn, Mesh, NamedSharding,
    PartitionSpec, PendingCall, PmapFn, ShardMapFn, Sharded, TensorSpec, all_gather,
    all_gather_axis, all_to_all_axis, auto_ckpt_steps, axis_index, barrier, barrier_on, checkpoint,
    cond, custom_vjp, efficient_grad, efficient_grad_with, eval, eval_shape, for_loop,
    for_loop_auto, for_loop_selective, gather_shards, grad, hessian, hvp, jacfwd, jacobian, jit,
    jit_autocast, jit_on, jvp, map_chunks, pmap, pmap_on, pmax, pmax_axis, pmean, pmean_axis, pmin,
    pmin_axis, psum, psum_axis, remat, replica_id, replicate, replicate_n, scan, scan_auto,
    scan_selective, shard_batch, shard_batch_n, shard_map, shard_map_on, switch, unreplicate,
    value_and_efficient_grad, value_and_efficient_grad_warm, value_and_efficient_grad_with,
    value_and_grad, vmap, while_loop, with_sharding_constraint,
};

/// Convenience re-exports of the most commonly used Jacobi types, layers, optimizers, and transforms.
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
    pub use crate::module::{Module, Unravel, ravel_module, to_device};
    pub use crate::nn::{
        self, BatchNorm2d, BatchNormStats, CausalConv1d, ConformerConvModule, Conv1d, Conv2d,
        Conv3d, ConvTranspose1d, ConvTranspose2d, Dropout, Embedding, GroupNorm, KvCache, Layer,
        LayerNorm, Linear, LoraLinear, MoeDispatchConfig, MultiheadAttention, NoiseSchedule,
        RmsNorm, RoPE, RolloutConfig, RolloutKvCache, Sequential, batch_fused_apply,
        chunked_cross_entropy, chunked_cross_entropy_indexed, chunked_cross_entropy_indexed_tn,
        chunked_cross_entropy_tn, chunked_cross_entropy_with_softcap, chunked_lm_head_loss,
        chunked_lm_head_loss_tn, moe_swiglu_dispatch, moe_swiglu_dispatch_all_to_all,
        moe_swiglu_dispatch_all_to_all_fused_tn, moe_swiglu_dispatch_local,
    };
    pub use crate::optim::{
        self, Adam, AdamW, EfficientAdamW, Ema, Fp8UpdateMode, Muon, RMSprop, Sgd, stochastic_round,
    };
    pub use crate::rng::{
        bernoulli, kaiming_normal, kaiming_uniform, manual_seed, rand, rand_uniform, randint,
        randn, randperm, sample_top_k, sample_top_p, set_seed, truncated_normal,
    };
    pub use crate::runtime::{
        Backend, DataLoader, Dataset, DeviceInfo, HostTensor, MemoryStats, Prefetcher,
        StageFactory, StageStream, all_memory_stats, backend_name, devices, init_distributed,
        memory_stats, memory_stats_on, num_devices, num_global_devices, num_processes, on_device,
        process_index, set_deterministic, upload_device, use_backend,
    };
    pub use crate::tensor::{Tensor, einsum, einsum_in};
    pub use crate::transform::{
        CallCompletion, EfficientGrad, EfficientGradConfig, FactoredTensor, JitFn, Mesh,
        NamedSharding, PartitionSpec, PendingCall, PmapFn, ShardMapFn, Sharded, TensorSpec,
        all_gather, all_gather_axis, all_to_all_axis, auto_ckpt_steps, axis_index, barrier,
        barrier_on, checkpoint, cond, custom_vjp, efficient_grad, efficient_grad_with, eval,
        eval_shape, for_loop, for_loop_auto, for_loop_selective, gather_shards, grad, hessian, hvp,
        jacfwd, jacobian, jit, jit_autocast, jit_on, jvp, map_chunks, pmap, pmap_on, pmax,
        pmax_axis, pmean, pmean_axis, pmin, pmin_axis, psum, psum_axis, remat, replica_id,
        replicate, replicate_n, scan, scan_auto, scan_selective, shard_batch, shard_batch_n,
        shard_map, shard_map_on, switch, unreplicate, value_and_efficient_grad,
        value_and_efficient_grad_warm, value_and_efficient_grad_with, value_and_grad, vmap,
        while_loop, with_sharding_constraint,
    };
    pub use jacobi_macros::module;
}
