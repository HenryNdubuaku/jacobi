//! Execution runtime, backend selection, device/memory inspection, and data loading.
//!
//! Provides the [`Engine`] abstraction over PJRT and native accelerator backends, host tensor
//! staging via [`HostTensor`], and batched dataset iteration with [`DataLoader`] and
//! [`Prefetcher`].

mod data;
mod engine;
mod host;

pub use data::{DataLoader, Dataset, Prefetcher, StageFactory, StageStream};
pub use engine::{
    Backend, DeviceInfo, Engine, EngineConfig, MemoryStats, all_memory_stats, backend_name,
    default_engine, devices, fnv64, init_distributed, installed_accelerator, memory_stats,
    memory_stats_on, num_devices, num_global_devices, num_processes, process_index, set_engine,
    use_backend,
};
pub(crate) use host::slice_as_bytes;
pub use host::{HostData, HostTensor, bf16_to_f32, f32_to_bf16};
