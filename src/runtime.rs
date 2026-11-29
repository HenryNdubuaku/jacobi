use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::SystemTime;

pub use crate::backend::pjrt::{DeviceInfo, MemoryStats};
pub use crate::backend::setup::installed_accelerator;
use crate::error::{Error, Result};
use crate::ir::graph::Dtype;

use crate::backend::pjrt::{Api, Buffer, BufferType, Client, LoadedExecutable, PendingEvent};
use crate::backend::setup::{
    backend_path, detect_backends, install_backend, jacobi_home, missing_libs,
};

static METAL_COMPILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static METAL_TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Cpu,
    Cuda,
    Metal,
    Tpu,
    Rocm,
    OneApi,
    PluginPath(PathBuf),
}

impl Backend {
    pub fn name(&self) -> &str {
        match self {
            Backend::Auto => "auto",
            Backend::Cpu => "cpu",
            Backend::Cuda => "cuda",
            Backend::Metal => "metal",
            Backend::Tpu => "tpu",
            Backend::Rocm => "rocm",
            Backend::OneApi => "oneapi",
            Backend::PluginPath(_) => "custom",
        }
    }
}

const DEFAULT_EXEC_CACHE_MAX: usize = 256;
const DEFAULT_DISK_CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;

fn default_exec_cache_max() -> usize {
    std::env::var("JACOBI_EXEC_CACHE_MAX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_EXEC_CACHE_MAX)
}

fn default_disk_cache_max_bytes() -> u64 {
    std::env::var("JACOBI_DISK_CACHE_MAX_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(DEFAULT_DISK_CACHE_MAX_BYTES)
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub backend: Backend,
    pub cache_dir: Option<PathBuf>,
    pub enable_disk_cache: bool,
    pub auto_download: bool,
    pub max_cached_executables: usize,
    pub max_disk_cache_bytes: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            cache_dir: None,
            enable_disk_cache: true,
            auto_download: std::env::var_os("JACOBI_OFFLINE").is_none()
                && std::env::var_os("VECTOR_OFFLINE").is_none(),
            max_cached_executables: default_exec_cache_max(),
            max_disk_cache_bytes: default_disk_cache_max_bytes(),
        }
    }
}

impl EngineConfig {
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    pub fn cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(path.into());
        self
    }

    pub fn disk_cache(mut self, enabled: bool) -> Self {
        self.enable_disk_cache = enabled;
        self
    }

    pub fn auto_download(mut self, enabled: bool) -> Self {
        self.auto_download = enabled;
        self
    }

    /// Cap the number of compiled executables held in memory by this engine (LRU eviction).
    pub fn max_cached_executables(mut self, max: usize) -> Self {
        self.max_cached_executables = max;
        self
    }

    /// Cap the total size in bytes of the on-disk compiled executable cache (oldest-first eviction).
    pub fn max_disk_cache_bytes(mut self, max_bytes: u64) -> Self {
        self.max_disk_cache_bytes = max_bytes;
        self
    }
}

thread_local! {
    static DEFAULT_ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

/// Return the active thread-local default engine, lazily initializing (and auto-downloading
/// the appropriate PJRT plugin on first use if needed).
pub fn default_engine() -> Result<Engine> {
    if let Some(eng) = DEFAULT_ENGINE.with(|cell| cell.borrow().clone()) {
        return Ok(eng);
    }
    let eng = Engine::new()?;
    DEFAULT_ENGINE.with(|cell| {
        *cell.borrow_mut() = Some(eng.clone());
    });
    Ok(eng)
}

/// Select a specific backend (`Backend::Cpu`, `Backend::Cuda`, `Backend::Metal`, `Backend::Tpu`,
/// etc.) as the active default for the current thread.
pub fn use_backend(backend: Backend) -> Result<Engine> {
    let eng = Engine::for_backend(backend)?;
    set_engine(eng.clone());
    Ok(eng)
}

/// Set an explicitly configured `Engine` as the active default for the current thread.
pub fn set_engine(engine: Engine) {
    crate::ir::trace::flush_lazy_graph();
    DEFAULT_ENGINE.with(|cell| {
        *cell.borrow_mut() = Some(engine);
    });
}

/// Return the name of the active default backend (initializing it if needed).
pub fn backend_name() -> Result<String> {
    Ok(default_engine()?.backend_name().to_string())
}

/// Configure multi-node PJRT distributed execution before initializing the engine.
///
/// Process `0` automatically hosts the lightweight TCP rendezvous store at `coordinator_addr`
/// (`host:port`), while all processes connect to exchange PJRT/NCCL bootstrap metadata.
/// Equivalent to setting `JACOBI_COORDINATOR_ADDR`, `JACOBI_NUM_PROCESSES`, and
/// `JACOBI_PROCESS_ID`.
pub fn init_distributed(
    coordinator_addr: impl Into<String>,
    num_processes: usize,
    process_id: usize,
) -> Result<()> {
    let addr = coordinator_addr.into();
    if num_processes == 0 {
        return Err(Error::msg("num_processes must be >= 1"));
    }
    if process_id >= num_processes {
        return Err(Error::msg(format!(
            "process_id ({}) must be < num_processes ({})",
            process_id, num_processes
        )));
    }
    if num_processes > 1 && addr.trim().is_empty() {
        return Err(Error::msg(
            "coordinator_addr (host:port) must be non-empty for multi-process execution",
        ));
    }
    crate::backend::distributed::set_distributed_config(
        crate::backend::distributed::DistributedConfig {
            coordinator_addr: addr,
            num_processes,
            process_id,
        },
    );
    Ok(())
}

/// Return the total number of global PJRT devices across all distributed processes.
pub fn num_global_devices() -> Result<usize> {
    default_engine()?.num_global_devices()
}

/// Return the 0-based index of this process in a distributed multi-node run (`0` on single-node).
pub fn process_index() -> Result<usize> {
    Ok(default_engine()?.process_index())
}

/// Return the total number of processes participating in this run (`1` on single-node).
pub fn num_processes() -> Result<usize> {
    Ok(default_engine()?.num_processes())
}

/// List all addressable PJRT devices on the active default backend.
pub fn devices() -> Result<Vec<DeviceInfo>> {
    default_engine()?.devices()
}

/// Return the number of addressable PJRT devices on the active default backend.
pub fn num_devices() -> Result<usize> {
    default_engine()?.num_devices()
}

/// Query device allocator memory statistics (`PJRT_Device_MemoryStats`) for device `0` on the
/// active default backend.
pub fn memory_stats() -> Result<MemoryStats> {
    default_engine()?.memory_stats(0)
}

/// Query device allocator memory statistics (`PJRT_Device_MemoryStats`) for addressable device
/// `device_idx` on the active default backend.
pub fn memory_stats_on(device_idx: usize) -> Result<MemoryStats> {
    default_engine()?.memory_stats(device_idx)
}

/// Query device allocator memory statistics for all addressable devices on the active backend.
pub fn all_memory_stats() -> Result<Vec<MemoryStats>> {
    default_engine()?.all_memory_stats()
}

struct ExecCache {
    max_entries: usize,
    tick: u64,
    entries: HashMap<u64, (u64, Rc<LoadedExecutable>)>,
}

impl ExecCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    fn get(&mut self, key: u64) -> Option<Rc<LoadedExecutable>> {
        if let Some((last_used, exec)) = self.entries.get_mut(&key) {
            self.tick = self.tick.wrapping_add(1);
            *last_used = self.tick;
            return Some(exec.clone());
        }
        None
    }

    fn insert(&mut self, key: u64, exec: Rc<LoadedExecutable>) {
        if self.max_entries == 0 {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            if let Some((&oldest_key, _)) = self.entries.iter().min_by_key(|(_, (t, _))| *t) {
                self.entries.remove(&oldest_key);
            }
        }
        self.entries.insert(key, (self.tick, exec));
    }

    fn clear(&mut self) {
        self.entries.clear();
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

struct EngineInner {
    plugin_path: String,
    backend_name: String,
    cache_dir: Option<PathBuf>,
    max_disk_cache_bytes: u64,
    api: Api,
    client: RefCell<Client>,
    exec_cache: RefCell<ExecCache>,
    compile_count: Cell<u64>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        self.exec_cache.borrow_mut().clear();
    }
}

/// Handle to an initialized XLA/PJRT device runtime.
///
/// Cloning an `Engine` is cheap (`Rc` increment) and shares the same PJRT client
/// and compiled executable cache.
#[derive(Clone)]
pub struct Engine {
    inner: Rc<EngineInner>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("backend", &self.inner.backend_name)
            .field("plugin_path", &self.inner.plugin_path)
            .finish()
    }
}

impl PartialEq for Engine {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }
}

fn ensure_backend_plugin(name: &str, auto_download: bool) -> Result<String> {
    let path = backend_path(name)?;
    if fs::metadata(&path).is_ok() {
        return Ok(path);
    }
    if !auto_download {
        return Err(Error::msg(format!(
            "no {} PJRT plugin at {} (auto-download disabled via JACOBI_OFFLINE or EngineConfig)",
            name, path
        )));
    }
    eprintln!("jacobi: downloading {} PJRT plugin into {}...", name, path);
    install_backend(name)
}

fn load_client(plugin_path: &str) -> Result<(Api, Client)> {
    let api = Api::load(plugin_path).map_err(|e| {
        Error::msg(format!(
            "cannot load PJRT plugin at {}: {}{}",
            plugin_path,
            e,
            missing_libs(plugin_path)
        ))
    })?;
    let client = api
        .create_client()
        .map_err(|e| Error::msg(format!("cannot create PJRT client: {}", e)))?;
    Ok((api, client))
}

fn resolve_and_load(config: &EngineConfig) -> Result<(String, String, Api, Client)> {
    let auto_dl = config.auto_download;
    match &config.backend {
        Backend::PluginPath(p) => {
            let s = p.to_string_lossy().into_owned();
            let name = if s.contains("metal") {
                "metal"
            } else if s.contains("cuda") {
                "cuda"
            } else if s.contains("tpu") {
                "tpu"
            } else if s.contains("rocm") {
                "rocm"
            } else if s.contains("oneapi") {
                "oneapi"
            } else {
                "cpu"
            };
            let (api, client) = load_client(&s)?;
            Ok((s, name.to_string(), api, client))
        }
        Backend::Auto => {
            if let Ok(p) = std::env::var("PJRT_PLUGIN_PATH") {
                let mut custom = config.clone();
                custom.backend = Backend::PluginPath(PathBuf::from(p));
                return resolve_and_load(&custom);
            }
            if let Ok(b) =
                std::env::var("JACOBI_BACKEND").or_else(|_| std::env::var("VECTOR_BACKEND"))
            {
                let path = ensure_backend_plugin(&b, auto_dl)?;
                let (api, client) = load_client(&path)?;
                return Ok((path, b, api, client));
            }
            // Prefer an already-installed accelerator, or auto-detect hardware (falling back to CPU).
            let candidate_accel = installed_accelerator()
                .or_else(|| detect_backends().into_iter().find(|&b| b != "cpu"));
            if let Some(accel) = candidate_accel {
                match ensure_backend_plugin(accel, auto_dl).and_then(|p| {
                    let (api, client) = load_client(&p)?;
                    Ok((p, api, client))
                }) {
                    Ok((path, api, client)) => return Ok((path, accel.to_string(), api, client)),
                    Err(e) => {
                        eprintln!(
                            "jacobi: {} backend unavailable ({}), falling back to cpu",
                            accel, e
                        );
                    }
                }
            }
            let cpu_path = ensure_backend_plugin("cpu", auto_dl)?;
            let (api, client) = load_client(&cpu_path)?;
            Ok((cpu_path, "cpu".to_string(), api, client))
        }
        other => {
            let name = other.name();
            let path = ensure_backend_plugin(name, auto_dl)?;
            let (api, client) = load_client(&path)?;
            Ok((path, name.to_string(), api, client))
        }
    }
}

impl Engine {
    /// Create an engine using the best available backend (env overrides, then accelerator, then CPU).
    pub fn new() -> Result<Self> {
        Self::with_config(EngineConfig::default())
    }

    /// Create an engine pinned to the CPU PJRT plugin.
    pub fn cpu() -> Result<Self> {
        Self::with_config(EngineConfig::default().backend(Backend::Cpu))
    }

    /// Create an engine for a specific backend.
    pub fn for_backend(backend: Backend) -> Result<Self> {
        Self::with_config(EngineConfig::default().backend(backend))
    }

    /// Create an engine from an explicit PJRT plugin dynamic library path.
    pub fn with_plugin_path(path: impl Into<PathBuf>) -> Result<Self> {
        Self::with_config(EngineConfig::default().backend(Backend::PluginPath(path.into())))
    }

    /// Create an engine with custom configuration.
    pub fn with_config(config: EngineConfig) -> Result<Self> {
        if std::env::var_os("JACOBI_LOGS").is_none()
            && std::env::var_os("VECTOR_LOGS").is_none()
            && std::env::var_os("TF_CPP_MIN_LOG_LEVEL").is_none()
        {
            unsafe { std::env::set_var("TF_CPP_MIN_LOG_LEVEL", "2") };
        }
        let (plugin_path, backend_name, api, client) = resolve_and_load(&config)?;

        let cache_dir = if config.enable_disk_cache && !plugin_path.contains("metal") {
            match config.cache_dir {
                Some(d) => Some(d),
                None => jacobi_home().ok().map(|h| PathBuf::from(h).join("cache")),
            }
        } else {
            None
        };

        let engine = Self {
            inner: Rc::new(EngineInner {
                plugin_path,
                backend_name,
                cache_dir,
                max_disk_cache_bytes: config.max_disk_cache_bytes,
                api,
                client: RefCell::new(client),
                exec_cache: RefCell::new(ExecCache::new(config.max_cached_executables)),
                compile_count: Cell::new(0),
            }),
        };
        if engine.backend_name() == "cpu" {
            let _ = crate::backend::accel_cpu::register(&engine);
        }
        Ok(engine)
    }

    /// Unique pointer-based identifier for this engine instance.
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    /// Number of compiled executables currently resident in this engine's bounded LRU memory cache.
    pub fn exec_cache_len(&self) -> usize {
        self.inner.exec_cache.borrow().len()
    }

    /// Total number of XLA compilations performed by this engine (excludes memory and disk cache hits).
    pub fn compile_count(&self) -> u64 {
        self.inner.compile_count.get()
    }

    pub fn backend_name(&self) -> &str {
        &self.inner.backend_name
    }

    pub fn plugin_path(&self) -> &str {
        &self.inner.plugin_path
    }

    pub fn is_metal(&self) -> bool {
        self.inner.plugin_path.contains("metal")
    }

    pub(crate) fn emit_target(&self) -> crate::ir::emit::EmitTarget {
        if self.inner.backend_name == "cpu" {
            if crate::backend::accel_cpu::enabled() && self.has_ffi() {
                crate::ir::emit::EmitTarget::MacOsAccelCpu
            } else {
                crate::ir::emit::EmitTarget::Cpu
            }
        } else {
            crate::ir::emit::EmitTarget::Accelerator
        }
    }

    /// List all addressable PJRT devices managed by this engine.
    pub fn devices(&self) -> Result<Vec<DeviceInfo>> {
        self.inner.client.borrow().devices()
    }

    /// Return the number of addressable PJRT devices managed by this engine.
    pub fn num_devices(&self) -> Result<usize> {
        self.inner.client.borrow().num_devices()
    }

    /// Return the total number of global PJRT devices across all distributed processes.
    pub fn num_global_devices(&self) -> Result<usize> {
        self.inner.client.borrow().num_global_devices()
    }

    /// Return the 0-based process index in a multi-node distributed run (`0` on single-node).
    pub fn process_index(&self) -> usize {
        self.inner.client.borrow().process_index()
    }

    /// Return the total number of processes participating in this run (`1` on single-node).
    pub fn num_processes(&self) -> usize {
        self.inner.client.borrow().num_processes()
    }

    /// Query `PJRT_Device_MemoryStats` for addressable device `device_idx`.
    pub fn memory_stats(&self, device_idx: usize) -> Result<MemoryStats> {
        self.inner.client.borrow().memory_stats(device_idx)
    }

    /// Query `PJRT_Device_MemoryStats` for every addressable device managed by this engine.
    pub fn all_memory_stats(&self) -> Result<Vec<MemoryStats>> {
        let n = self.num_devices()?;
        let mut out = Vec::with_capacity(n);
        for d in 0..n {
            out.push(self.memory_stats(d)?);
        }
        Ok(out)
    }

    /// Return whether the loaded PJRT plugin supports `PJRT_FFI_Extension` custom kernel registration.
    pub fn has_ffi(&self) -> bool {
        self.inner.api.has_ffi_extension()
    }

    /// Register a typed XLA FFI handler (`XLA_FFI_Handler*`) on this engine's active platform
    /// (`"Host"` for CPU, `"CUDA"` for CUDA, `"ROCM"` for ROCm).
    pub fn register_ffi_handler(
        &self,
        target_name: &str,
        handler: *mut std::ffi::c_void,
    ) -> Result<()> {
        let platform = match self.inner.backend_name.as_str() {
            "cpu" => "Host",
            "cuda" => "CUDA",
            "rocm" => "ROCM",
            "tpu" => "TPU",
            "metal" => "METAL",
            other => other,
        };
        self.register_ffi_handler_for_platform(target_name, platform, handler, 0)
    }

    /// Register a typed XLA FFI handler for an explicit XLA platform name and trait bitmask.
    pub fn register_ffi_handler_for_platform(
        &self,
        target_name: &str,
        platform_name: &str,
        handler: *mut std::ffi::c_void,
        traits: u32,
    ) -> Result<()> {
        self.inner
            .api
            .register_ffi_handler(target_name, platform_name, handler, traits)
    }

    pub fn compile(&self, mlir: &str) -> Result<Rc<LoadedExecutable>> {
        self.compile_inner(mlir, 1, 1, false, true)
    }

    /// Compile a StableHLO MLIR module using only the bounded in-memory LRU cache (skipping the
    /// on-disk cache). Used by lazy-eager flushes so transient graphs do not bloat `~/.jacobi/cache`.
    pub fn compile_ephemeral(&self, mlir: &str) -> Result<Rc<LoadedExecutable>> {
        self.compile_inner(mlir, 1, 1, false, false)
    }

    /// Compile a StableHLO MLIR module with explicit replica, partition, and SPMD options.
    pub fn compile_with_options(
        &self,
        mlir: &str,
        num_replicas: usize,
        num_partitions: usize,
        use_spmd: bool,
    ) -> Result<Rc<LoadedExecutable>> {
        self.compile_inner(mlir, num_replicas, num_partitions, use_spmd, true)
    }

    fn compile_inner(
        &self,
        mlir: &str,
        num_replicas: usize,
        num_partitions: usize,
        use_spmd: bool,
        use_disk_cache: bool,
    ) -> Result<Rc<LoadedExecutable>> {
        let flags = std::env::var("XLA_FLAGS").unwrap_or_default();
        let keyed = format!(
            "{}\n{:?}\n{}\nr={}p={}s={}\n{}",
            self.inner.plugin_path,
            self.inner.api.version(),
            flags,
            num_replicas,
            num_partitions,
            use_spmd as u8,
            mlir
        );
        let hash = fnv64(keyed.as_bytes());
        if let Some(exec) = self.inner.exec_cache.borrow_mut().get(hash) {
            return Ok(exec);
        }

        if use_disk_cache && self.inner.max_disk_cache_bytes > 0 {
            if let Some(dir) = &self.inner.cache_dir {
                let client = self.inner.client.borrow().clone();
                if let Some(exec) = load_cached(&client, dir, hash, &keyed) {
                    let rc = Rc::new(exec);
                    self.inner.exec_cache.borrow_mut().insert(hash, rc.clone());
                    return Ok(rc);
                }
            }
        }

        let executable = if self.is_metal() {
            // Apple's jax-metal PJRT plugin can corrupt internal MPSGraph/LLVM state across
            // rapid sequential compiles in one client. Serialize compiles, read from a unique
            // fresh buffer, and recover automatically by recreating the Metal client if needed.
            let _lock = METAL_COMPILE_LOCK
                .get_or_init(|| Mutex::new(()))
                .lock()
                .map_err(|_| Error::msg("Metal compile lock poisoned"))?;
            let seq = METAL_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "jacobi_metal_{}_{}.mlir",
                std::process::id(),
                seq
            ));
            fs::write(&path, mlir)?;
            let owned = fs::read_to_string(&path)?;
            let _ = fs::remove_file(&path);

            let client = self.inner.client.borrow().clone();
            let mut built = client.compile_mlir_with_options(
                owned.as_bytes(),
                num_replicas,
                num_partitions,
                use_spmd,
            );
            for _ in 0..2 {
                if built.is_ok() {
                    break;
                }
                built = client.compile_mlir_with_options(
                    owned.as_bytes(),
                    num_replicas,
                    num_partitions,
                    use_spmd,
                );
            }
            if built.is_err() {
                if let Ok(fresh) = self.inner.api.create_client() {
                    let retry = fresh.compile_mlir_with_options(
                        owned.as_bytes(),
                        num_replicas,
                        num_partitions,
                        use_spmd,
                    );
                    if retry.is_ok() {
                        self.inner.exec_cache.borrow_mut().clear();
                        *self.inner.client.borrow_mut() = fresh;
                        built = retry;
                    }
                }
            }
            built.map_err(|e| Error::msg(format!("XLA Metal compilation failed: {}", e)))?
        } else {
            let client = self.inner.client.borrow().clone();
            client
                .compile_mlir_with_options(mlir.as_bytes(), num_replicas, num_partitions, use_spmd)
                .map_err(|e| Error::msg(format!("XLA compilation failed: {}", e)))?
        };
        self.inner
            .compile_count
            .set(self.inner.compile_count.get() + 1);

        if use_disk_cache && self.inner.max_disk_cache_bytes > 0 {
            if let Some(dir) = &self.inner.cache_dir {
                store_cache(
                    &executable,
                    dir,
                    hash,
                    &keyed,
                    self.inner.max_disk_cache_bytes,
                );
            }
        }

        let rc = Rc::new(executable);
        self.inner.exec_cache.borrow_mut().insert(hash, rc.clone());
        Ok(rc)
    }

    pub fn upload(&self, host: &HostTensor) -> Result<Buffer> {
        self.upload_on_device(host, 0)
    }

    pub fn upload_on_device(&self, host: &HostTensor, device_idx: usize) -> Result<Buffer> {
        let dims: Vec<i64> = host.shape().iter().map(|&d| d as i64).collect();
        let client = self.inner.client.borrow().clone();
        let (ty, bytes) = match host.data() {
            HostData::F32(v) => (BufferType::F32, slice_as_bytes(v)),
            HostData::F64(v) => (BufferType::F64, slice_as_bytes(v)),
            HostData::I8(v) => (BufferType::S8, slice_as_bytes(v)),
            HostData::I16(v) => (BufferType::S16, slice_as_bytes(v)),
            HostData::I32(v) => (BufferType::S32, slice_as_bytes(v)),
            HostData::I64(v) => (BufferType::S64, slice_as_bytes(v)),
            HostData::U8(v) => (BufferType::U8, slice_as_bytes(v)),
            HostData::U32(v) => (BufferType::U32, slice_as_bytes(v)),
            HostData::Bool(v) => {
                let raw: Vec<u8> = v.iter().map(|&b| b as u8).collect();
                return client
                    .buffer_from_host_on_device(&raw, BufferType::Pred, &dims, device_idx)
                    .map_err(|e| Error::msg(format!("host-to-device transfer failed: {}", e)));
            }
        };
        client
            .buffer_from_host_on_device(bytes, ty, &dims, device_idx)
            .map_err(|e| Error::msg(format!("host-to-device transfer failed: {}", e)))
    }

    /// Upload raw native-endian bytes (for example from a memory-mapped `.safetensors` or `.npy`
    /// file) directly into a PJRT device buffer with zero intermediate heap allocation.
    pub fn upload_raw(&self, bytes: &[u8], shape: &[usize], dtype: Dtype) -> Result<Buffer> {
        self.upload_raw_on_device(bytes, shape, dtype, 0)
    }

    pub fn upload_raw_on_device(
        &self,
        bytes: &[u8],
        shape: &[usize],
        dtype: Dtype,
        device_idx: usize,
    ) -> Result<Buffer> {
        let count: usize = shape.iter().product();
        let expected = count * dtype.byte_size();
        if bytes.len() != expected {
            return Err(Error::msg(format!(
                "raw buffer size mismatch for {:?}:{}: got {} bytes, expected {}",
                shape,
                dtype,
                bytes.len(),
                expected
            )));
        }
        let ty = match dtype {
            Dtype::F32 => BufferType::F32,
            Dtype::F64 => BufferType::F64,
            Dtype::BF16 => BufferType::BF16,
            Dtype::F16 => BufferType::F16,
            Dtype::F8E4M3FN => BufferType::F8E4M3FN,
            Dtype::F8E5M2 => BufferType::F8E5M2,
            Dtype::F4E2M1FN => BufferType::F4E2M1FN,
            Dtype::I1 => BufferType::Pred,
            Dtype::I8 => BufferType::S8,
            Dtype::I16 => BufferType::S16,
            Dtype::I32 => BufferType::S32,
            Dtype::I64 => BufferType::S64,
            Dtype::U8 => BufferType::U8,
            Dtype::U32 => BufferType::U32,
        };
        let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let client = self.inner.client.borrow().clone();
        client
            .buffer_from_host_on_device(bytes, ty, &dims, device_idx)
            .map_err(|e| Error::msg(format!("raw host-to-device transfer failed: {}", e)))
    }

    pub fn copy_to_device(&self, buffer: &Buffer, device_idx: usize) -> Result<Buffer> {
        buffer.copy_to_device(device_idx).map_err(|e| {
            Error::msg(format!(
                "cannot copy device buffer to device {}: {}",
                device_idx, e
            ))
        })
    }

    pub fn duplicate(&self, buffer: &Buffer) -> Result<Buffer> {
        buffer
            .duplicate()
            .map_err(|e| Error::msg(format!("cannot duplicate device buffer: {}", e)))
    }

    /// Download raw native-endian bytes from a PJRT device buffer without dtype conversion
    /// (preserves exact `BF16`, `F16`, `FP8`, `I16`, `I8`, etc. bit representations).
    pub fn download_raw(&self, buffer: &Buffer) -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
        let (ty, shape, raw) = buffer
            .to_host_bytes()
            .map_err(|e| Error::msg(format!("device-to-host transfer failed: {}", e)))?;
        let dtype = match ty {
            BufferType::F32 => Dtype::F32,
            BufferType::F64 => Dtype::F64,
            BufferType::BF16 => Dtype::BF16,
            BufferType::F16 => Dtype::F16,
            BufferType::F8E4M3FN => Dtype::F8E4M3FN,
            BufferType::F8E5M2 => Dtype::F8E5M2,
            BufferType::F4E2M1FN => Dtype::F4E2M1FN,
            BufferType::Pred => Dtype::I1,
            BufferType::S8 => Dtype::I8,
            BufferType::S16 => Dtype::I16,
            BufferType::S32 => Dtype::I32,
            BufferType::S64 => Dtype::I64,
            BufferType::U8 => Dtype::U8,
            BufferType::U32 => Dtype::U32,
        };
        Ok((dtype, shape, raw))
    }

    pub fn download(&self, buffer: &Buffer) -> Result<HostTensor> {
        let (ty, shape, raw) = buffer
            .to_host_bytes()
            .map_err(|e| Error::msg(format!("device-to-host transfer failed: {}", e)))?;
        match ty {
            BufferType::F32 => {
                let vals: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                HostTensor::from_f32(vals, shape)
            }
            BufferType::F64 => {
                let vals: Vec<f64> = raw
                    .chunks_exact(8)
                    .map(|c| f64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect();
                HostTensor::from_f64(vals, shape)
            }
            BufferType::S8 => {
                let vals: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
                HostTensor::from_i8(vals, shape)
            }
            BufferType::S16 => {
                let vals: Vec<i16> = raw
                    .chunks_exact(2)
                    .map(|c| i16::from_ne_bytes([c[0], c[1]]))
                    .collect();
                HostTensor::from_i16(vals, shape)
            }
            BufferType::S32 => {
                let vals: Vec<i32> = raw
                    .chunks_exact(4)
                    .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                HostTensor::from_i32(vals, shape)
            }
            BufferType::S64 => {
                let vals: Vec<i64> = raw
                    .chunks_exact(8)
                    .map(|c| i64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect();
                HostTensor::from_i64(vals, shape)
            }
            BufferType::U8 => HostTensor::from_u8(raw, shape),
            BufferType::U32 => {
                let vals: Vec<u32> = raw
                    .chunks_exact(4)
                    .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                HostTensor::from_u32(vals, shape)
            }
            BufferType::Pred => {
                let bools: Vec<bool> = raw.into_iter().map(|b| b != 0).collect();
                HostTensor::from_bool(bools, shape)
            }
            BufferType::BF16 => {
                let vals: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = u16::from_ne_bytes([c[0], c[1]]);
                        f32::from_bits((bits as u32) << 16)
                    })
                    .collect();
                HostTensor::from_f32(vals, shape)
            }
            BufferType::F16 => {
                let vals: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_ne_bytes([c[0], c[1]])))
                    .collect();
                HostTensor::from_f32(vals, shape)
            }
            BufferType::F8E4M3FN => {
                let vals: Vec<f32> = raw.into_iter().map(f8e4m3fn_to_f32).collect();
                HostTensor::from_f32(vals, shape)
            }
            BufferType::F8E5M2 => {
                let vals: Vec<f32> = raw
                    .into_iter()
                    .map(|b| f16_to_f32((b as u16) << 8))
                    .collect();
                HostTensor::from_f32(vals, shape)
            }
            BufferType::F4E2M1FN => {
                let count: usize = shape.iter().product();
                let vals: Vec<f32> = if raw.len() >= count {
                    raw.into_iter().take(count).map(f4e2m1fn_to_f32).collect()
                } else {
                    let mut out = Vec::with_capacity(count);
                    for b in raw {
                        if out.len() < count {
                            out.push(f4e2m1fn_to_f32(b & 0x0f));
                        }
                        if out.len() < count {
                            out.push(f4e2m1fn_to_f32(b >> 4));
                        }
                    }
                    out
                };
                HostTensor::from_f32(vals, shape)
            }
        }
    }

    /// Dispatch execution asynchronously on the PJRT device, returning output buffers and
    /// an optional completion event so host preprocessing or prefetching can overlap with execution.
    pub(crate) fn run_buffers_async(
        &self,
        executable: &LoadedExecutable,
        inputs: &[&Buffer],
    ) -> Result<(Vec<Buffer>, Option<PendingEvent>)> {
        executable
            .execute_async(inputs)
            .map_err(|e| Error::msg(format!("XLA async execution failed: {}", e)))
    }

    pub(crate) fn run_buffer_refs(
        &self,
        executable: &LoadedExecutable,
        inputs: &[&Buffer],
    ) -> Result<Vec<Buffer>> {
        executable
            .execute(inputs)
            .map_err(|e| Error::msg(format!("XLA execution failed: {}", e)))
    }

    pub(crate) fn run_multi(
        &self,
        executable: &LoadedExecutable,
        per_device_inputs: &[Vec<&Buffer>],
    ) -> Result<Vec<Vec<Buffer>>> {
        executable
            .execute_multi(per_device_inputs)
            .map_err(|e| Error::msg(format!("XLA multi-device execution failed: {}", e)))
    }

    pub fn run_buffers(
        &self,
        executable: &LoadedExecutable,
        inputs: Vec<Buffer>,
    ) -> Result<Vec<Buffer>> {
        let refs: Vec<&Buffer> = inputs.iter().collect();
        self.run_buffer_refs(executable, &refs)
    }

    pub fn run_host(
        &self,
        executable: &LoadedExecutable,
        feeds: &[HostTensor],
    ) -> Result<Vec<HostTensor>> {
        let mut buffers = Vec::with_capacity(feeds.len());
        for feed in feeds {
            buffers.push(self.upload(feed)?);
        }
        let outputs = self.run_buffers(executable, buffers)?;
        outputs.iter().map(|b| self.download(b)).collect()
    }
}

/// Background host-side prefetcher backed by a bounded channel so data loading and
/// host preprocessing overlap with asynchronous device execution (`JitFn::call_async`).
pub struct Prefetcher<T> {
    rx: Receiver<T>,
    handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Prefetcher<T> {
    /// Spawn a background worker that stays up to `depth` items ahead of the consumer.
    pub fn new<I>(iter: I, depth: usize) -> Self
    where
        I: IntoIterator<Item = T> + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel(depth.max(1));
        let handle = thread::spawn(move || {
            for item in iter {
                if tx.send(item).is_err() {
                    break;
                }
            }
        });
        Self {
            rx,
            handle: Some(handle),
        }
    }
}

impl<T> Iterator for Prefetcher<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.rx.recv().ok()
    }
}

impl<T> Drop for Prefetcher<T> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Random-access dataset trait for batched, prefetched host data loading with [`DataLoader`].
pub trait Dataset: Send + Sync {
    type Item: Send + 'static;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Self::Item;
}

impl<T: Clone + Send + Sync + 'static> Dataset for Vec<T> {
    type Item = T;

    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn get(&self, index: usize) -> T {
        self[index].clone()
    }
}

/// Batched, deterministically shuffled, background-prefetched data loader built over [`Prefetcher`].
pub struct DataLoader<D, B, C> {
    dataset: Arc<D>,
    collate: Arc<C>,
    batch_size: usize,
    shuffle: bool,
    drop_last: bool,
    prefetch: usize,
    seed: u64,
    _batch: std::marker::PhantomData<fn() -> B>,
}

impl<D, B, C> DataLoader<D, B, C>
where
    D: Dataset + 'static,
    B: Send + 'static,
    C: Fn(Vec<D::Item>) -> B + Send + Sync + 'static,
{
    /// Create a data loader yielding batches produced by `collate`.
    pub fn new(dataset: Arc<D>, batch_size: usize, collate: C) -> Self {
        Self {
            dataset,
            collate: Arc::new(collate),
            batch_size: batch_size.max(1),
            shuffle: false,
            drop_last: false,
            prefetch: 2,
            seed: 0x243F6A8885A308D3,
            _batch: std::marker::PhantomData,
        }
    }

    pub fn shuffle(mut self, enabled: bool) -> Self {
        self.shuffle = enabled;
        self
    }

    pub fn drop_last(mut self, enabled: bool) -> Self {
        self.drop_last = enabled;
        self
    }

    pub fn prefetch(mut self, depth: usize) -> Self {
        self.prefetch = depth.max(1);
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Number of batches yielded per epoch.
    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    /// Start a background-prefetched iterator over one epoch (with deterministic per-epoch shuffle).
    pub fn iter_epoch(&self, epoch: usize) -> Prefetcher<B> {
        let n = self.dataset.len();
        let mut indices: Vec<usize> = (0..n).collect();
        if self.shuffle && n > 1 {
            let mut state = self
                .seed
                .wrapping_add((epoch as u64).wrapping_mul(0x9E3779B97F4A7C15));
            for i in (1..n).rev() {
                state = state.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z ^= z >> 31;
                let j = (z as usize) % (i + 1);
                indices.swap(i, j);
            }
        }
        let batch_size = self.batch_size;
        let drop_last = self.drop_last;
        let dataset = Arc::clone(&self.dataset);
        let collate = Arc::clone(&self.collate);
        let batches: Vec<Vec<usize>> = indices
            .chunks(batch_size)
            .filter(|chunk| !drop_last || chunk.len() == batch_size)
            .map(|chunk| chunk.to_vec())
            .collect();
        let iter = batches.into_iter().map(move |batch_idx| {
            let items: Vec<D::Item> = batch_idx.into_iter().map(|i| dataset.get(i)).collect();
            collate(items)
        });
        Prefetcher::new(iter, self.prefetch)
    }

    /// Convenience alias for `iter_epoch(0)`.
    pub fn iter(&self) -> Prefetcher<B> {
        self.iter_epoch(0)
    }
}

fn slice_as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

fn f8e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

fn f4e2m1fn_to_f32(nibble: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nibble & 0x0f) as usize]
}

pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn load_cached(client: &Client, dir: &Path, hash: u64, keyed: &str) -> Option<LoadedExecutable> {
    let mlir_path = dir.join(format!("{:016x}.mlir", hash));
    let exec_path = dir.join(format!("{:016x}.exec", hash));
    if fs::read_to_string(&mlir_path).ok()? != keyed {
        return None;
    }
    let bytes = fs::read(&exec_path).ok()?;
    client.deserialize_and_load(&bytes).ok()
}

fn store_cache(
    executable: &LoadedExecutable,
    dir: &Path,
    hash: u64,
    keyed: &str,
    max_bytes: u64,
) {
    let Ok(serialized) = executable.serialize() else {
        return;
    };
    if fs::create_dir_all(dir).is_err() {
        return;
    }
    let stem = format!("{:016x}", hash);
    let mlir_path = dir.join(format!("{}.mlir", stem));
    let exec_path = dir.join(format!("{}.exec", stem));
    if fs::write(&exec_path, serialized).is_ok() {
        let _ = fs::write(&mlir_path, keyed);
        evict_disk_cache(dir, max_bytes, &stem);
    }
}

fn evict_disk_cache(dir: &Path, max_bytes: u64, keep_stem: &str) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut pairs: Vec<(String, u64, SystemTime)> = Vec::new();
    let mut total_bytes: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("exec") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(exec_meta) = fs::metadata(&path) else {
            continue;
        };
        let mlir_size = fs::metadata(dir.join(format!("{}.mlir", stem)))
            .map(|m| m.len())
            .unwrap_or(0);
        let size = exec_meta.len().saturating_add(mlir_size);
        let mtime = exec_meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        total_bytes = total_bytes.saturating_add(size);
        pairs.push((stem.to_string(), size, mtime));
    }
    if total_bytes <= max_bytes {
        return;
    }
    pairs.sort_by_key(|(_, _, mtime)| *mtime);
    for (stem, size, _) in pairs {
        if total_bytes <= max_bytes {
            break;
        }
        if stem == keep_stem {
            continue;
        }
        let _ = fs::remove_file(dir.join(format!("{}.exec", stem)));
        let _ = fs::remove_file(dir.join(format!("{}.mlir", stem)));
        total_bytes = total_bytes.saturating_sub(size);
    }
}

/// Owned host-side tensor data (`Send + Sync`).
#[derive(Debug, Clone, PartialEq)]
pub enum HostData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U32(Vec<u32>),
    Bool(Vec<bool>),
}

/// Materialized tensor in host memory.
#[derive(Debug, Clone, PartialEq)]
pub struct HostTensor {
    data: HostData,
    shape: Vec<usize>,
}

impl HostTensor {
    pub fn from_f32(data: Vec<f32>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::F32(data),
            shape,
        })
    }

    pub fn from_f64(data: Vec<f64>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::F64(data),
            shape,
        })
    }

    pub fn from_i8(data: Vec<i8>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I8(data),
            shape,
        })
    }

    pub fn from_i16(data: Vec<i16>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I16(data),
            shape,
        })
    }

    pub fn from_i32(data: Vec<i32>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I32(data),
            shape,
        })
    }

    pub fn from_i64(data: Vec<i64>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::I64(data),
            shape,
        })
    }

    pub fn from_u8(data: Vec<u8>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::U8(data),
            shape,
        })
    }

    pub fn from_u32(data: Vec<u32>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::U32(data),
            shape,
        })
    }

    pub fn from_bool(data: Vec<bool>, shape: Vec<usize>) -> Result<Self> {
        check_len(data.len(), &shape)?;
        Ok(Self {
            data: HostData::Bool(data),
            shape,
        })
    }

    pub fn scalar_f32(v: f32) -> Self {
        Self {
            data: HostData::F32(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_f64(v: f64) -> Self {
        Self {
            data: HostData::F64(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_i32(v: i32) -> Self {
        Self {
            data: HostData::I32(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_i64(v: i64) -> Self {
        Self {
            data: HostData::I64(vec![v]),
            shape: vec![],
        }
    }

    pub fn scalar_u32(v: u32) -> Self {
        Self {
            data: HostData::U32(vec![v]),
            shape: vec![],
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product::<usize>().max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.shape.contains(&0)
    }

    pub fn dtype(&self) -> Dtype {
        match &self.data {
            HostData::F32(_) => Dtype::F32,
            HostData::F64(_) => Dtype::F64,
            HostData::I8(_) => Dtype::I8,
            HostData::I16(_) => Dtype::I16,
            HostData::I32(_) => Dtype::I32,
            HostData::I64(_) => Dtype::I64,
            HostData::U8(_) => Dtype::U8,
            HostData::U32(_) => Dtype::U32,
            HostData::Bool(_) => Dtype::I1,
        }
    }

    pub fn data(&self) -> &HostData {
        &self.data
    }

    pub fn as_i8(&self) -> Result<&[i8]> {
        match &self.data {
            HostData::I8(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i8 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i16(&self) -> Result<&[i16]> {
        match &self.data {
            HostData::I16(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i16 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_u8(&self) -> Result<&[u8]> {
        match &self.data {
            HostData::U8(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected u8 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_f32(&self) -> Result<&[f32]> {
        match &self.data {
            HostData::F32(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected f32 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_f64(&self) -> Result<&[f64]> {
        match &self.data {
            HostData::F64(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected f64 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i32(&self) -> Result<&[i32]> {
        match &self.data {
            HostData::I32(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i32 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn as_i64(&self) -> Result<&[i64]> {
        match &self.data {
            HostData::I64(v) => Ok(v),
            _ => Err(Error::msg(format!(
                "expected i64 tensor, got {}",
                self.dtype()
            ))),
        }
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        match &self.data {
            HostData::F32(v) => v.clone(),
            HostData::F64(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I8(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I16(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I32(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::I64(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::U8(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::U32(v) => v.iter().map(|&x| x as f32).collect(),
            HostData::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    pub fn to_vec_f64(&self) -> Vec<f64> {
        match &self.data {
            HostData::F32(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::F64(v) => v.clone(),
            HostData::I8(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::I16(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::I32(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::I64(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::U8(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::U32(v) => v.iter().map(|&x| x as f64).collect(),
            HostData::Bool(v) => v.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
        }
    }

    pub fn item_f32(&self) -> Result<f32> {
        let vals = self.to_vec_f32();
        if vals.len() != 1 {
            return Err(Error::msg(format!(
                "item_f32 requires a 1-element tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok(vals[0])
    }

    pub fn item_f64(&self) -> Result<f64> {
        let vals = self.to_vec_f64();
        if vals.len() != 1 {
            return Err(Error::msg(format!(
                "item_f64 requires a 1-element tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok(vals[0])
    }

    pub fn le_bytes(&self) -> Vec<u8> {
        match &self.data {
            HostData::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::F64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::I8(v) => v.iter().map(|&x| x as u8).collect(),
            HostData::I16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::I64(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::U8(v) => v.clone(),
            HostData::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            HostData::Bool(v) => v.iter().map(|&x| x as u8).collect(),
        }
    }
}

fn check_len(len: usize, shape: &[usize]) -> Result<()> {
    let expected: usize = shape.iter().product();
    if len != expected {
        return Err(Error::msg(format!(
            "data length {} does not match shape {:?} ({} elements)",
            len, shape, expected
        )));
    }
    Ok(())
}

fn format_typed<T: fmt::Display>(data: &[T], shape: &[usize]) -> String {
    fn rec<T: fmt::Display>(data: &[T], shape: &[usize]) -> String {
        if shape.is_empty() {
            return format!("{}", &data[0]);
        }
        let inner: usize = shape[1..].iter().product::<usize>().max(1);
        let parts: Vec<String> = (0..shape[0])
            .map(|i| rec(&data[i * inner..(i + 1) * inner], &shape[1..]))
            .collect();
        format!("[{}]", parts.join(", "))
    }
    rec(data, shape)
}

impl fmt::Display for HostTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let values = match &self.data {
            HostData::F32(v) => format_typed(v, &self.shape),
            HostData::F64(v) => format_typed(v, &self.shape),
            HostData::I8(v) => format_typed(v, &self.shape),
            HostData::I16(v) => format_typed(v, &self.shape),
            HostData::I32(v) => format_typed(v, &self.shape),
            HostData::I64(v) => format_typed(v, &self.shape),
            HostData::U8(v) => format_typed(v, &self.shape),
            HostData::U32(v) => format_typed(v, &self.shape),
            HostData::Bool(v) => format_typed(v, &self.shape),
        };
        write!(f, "{} : {}", values, self.dtype())
    }
}
