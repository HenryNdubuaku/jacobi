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
    memory_stats_on, num_devices, num_global_devices, num_processes, on_device, process_index,
    set_engine, upload_device, use_backend,
};
pub(crate) use host::slice_as_bytes;
pub use host::{HostData, HostTensor, bf16_to_f32, f32_to_bf16, recycled_bf16};

static DETERMINISTIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Deterministic mode, for parity tests and debugging: functions traced while it is on choose
/// bitwise-reproducible kernels over faster ones that are not (attention then runs as masked
/// attention instead of cuDNN's flash attention, whose backward accumulates in a nondeterministic
/// order). Off by default. It applies to functions compiled after it is set; it is part of no
/// compilation cache key, so set it before the first step.
pub fn set_deterministic(on: bool) {
    DETERMINISTIC.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_deterministic`] is on.
pub fn deterministic() -> bool {
    DETERMINISTIC.load(std::sync::atomic::Ordering::Relaxed)
}
