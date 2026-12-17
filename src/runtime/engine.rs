use super::host::{
    HostData, HostTensor, f4e2m1fn_to_f32, f8e4m3fn_to_f32, f8e8m0fnu_to_f32, f16_to_f32,
    slice_as_bytes, slice_as_bytes_mut,
};
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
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
            cache_dir: std::env::var_os("JACOBI_CACHE_DIR").map(PathBuf::from),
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

    pub fn max_cached_executables(mut self, max: usize) -> Self {
        self.max_cached_executables = max;
        self
    }

    pub fn max_disk_cache_bytes(mut self, max_bytes: u64) -> Self {
        self.max_disk_cache_bytes = max_bytes;
        self
    }
}

thread_local! {
    static DEFAULT_ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
    static UPLOAD_DEVICE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The device that host constructors which name none (`Tensor::from_f32`, `from_i32`,
/// `from_bool`, `scalar`, `from_bf16`, `from_raw_bytes`, ...) upload to on this thread: device 0,
/// or the device of the innermost [`on_device`].
pub fn upload_device() -> usize {
    UPLOAD_DEVICE.with(|d| d.get())
}

/// Runs `f` with this thread's host constructors that name no device (`Tensor::from_f32`,
/// `from_i32`, `from_bool`, `scalar`, ...) uploading to device `device_idx` instead of device 0,
/// and returns its result; the previous device is restored when `f` returns or panics.
///
/// A structure built from host data for one device, such as an attention layout
/// ([`crate::nn::Documents`]) or a mask, then lands on that device directly. Built on device 0
/// and copied over (`to_device`), it costs a second transfer, and with several devices in one
/// process the copy is ordered behind the work already queued on device 0, so the caller can wait
/// for a whole running step before it returns.
///
/// Eager operations run on device 0, so tensors made on another device are inputs to compiled
/// calls placed there ([`crate::ShardMapFn::call_sharded`], `pmap`) or are read back to the host.
///
/// ```no_run
/// let ids = jacobi::on_device(1, || jacobi::Tensor::from_i32(&[1, 2, 3], &[3]));
/// assert_eq!(ids.device_index().unwrap(), 1);
/// ```
pub fn on_device<R>(device_idx: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            UPLOAD_DEVICE.with(|d| d.set(self.0));
        }
    }
    let _restore = Restore(UPLOAD_DEVICE.with(|d| d.replace(device_idx)));
    f()
}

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

pub fn use_backend(backend: Backend) -> Result<Engine> {
    let eng = Engine::for_backend(backend)?;
    set_engine(eng.clone());
    Ok(eng)
}

pub fn set_engine(engine: Engine) {
    crate::ir::trace::flush_lazy_graph();
    DEFAULT_ENGINE.with(|cell| {
        *cell.borrow_mut() = Some(engine);
    });
}

pub fn backend_name() -> Result<String> {
    Ok(default_engine()?.backend_name().to_string())
}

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

pub fn num_global_devices() -> Result<usize> {
    default_engine()?.num_global_devices()
}

pub fn process_index() -> Result<usize> {
    Ok(default_engine()?.process_index())
}

pub fn num_processes() -> Result<usize> {
    Ok(default_engine()?.num_processes())
}

pub fn devices() -> Result<Vec<DeviceInfo>> {
    default_engine()?.devices()
}

pub fn num_devices() -> Result<usize> {
    default_engine()?.num_devices()
}

pub fn memory_stats() -> Result<MemoryStats> {
    default_engine()?.memory_stats(0)
}

pub fn memory_stats_on(device_idx: usize) -> Result<MemoryStats> {
    default_engine()?.memory_stats(device_idx)
}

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
    /// Calls still running on the devices, oldest first (see [`Engine::hold_until_done`]).
    in_flight: RefCell<VecDeque<InFlight>>,
    /// Host data of uploads still being read, oldest first (see
    /// [`Engine::upload_owned_on_device`]).
    uploads: RefCell<VecDeque<InFlight>>,
    client: RefCell<Client>,
    exec_cache: RefCell<ExecCache>,
    compile_count: Cell<u64>,
}

impl Drop for EngineInner {
    fn drop(&mut self) {
        // Wait for the calls and uploads still running before anything they use is released.
        self.in_flight.borrow_mut().clear();
        self.uploads.borrow_mut().clear();
        self.exec_cache.borrow_mut().clear();
    }
}

/// A call queued on the devices: its completion events, then what it reads (its input buffers),
/// held until the events are ready. Dropping it waits for the events first.
struct InFlight {
    events: Vec<PendingEvent>,
    _hold: Box<dyn Any>,
}

impl InFlight {
    fn is_done(&self) -> bool {
        self.events.iter().all(|e| e.is_ready().unwrap_or(true))
    }
}

/// The most calls [`Engine::hold_until_done`] keeps in flight. Queuing one more waits for the
/// oldest to finish, so a loop that never reads a result cannot queue work (and the memory its
/// outputs take) without bound.
const MAX_IN_FLIGHT: usize = 16;

/// `host`'s buffer type and bytes, as uploads read them.
fn host_bytes(host: &HostTensor) -> (BufferType, &[u8]) {
    match host.data() {
        HostData::F32(v) => (BufferType::F32, slice_as_bytes(v)),
        HostData::F64(v) => (BufferType::F64, slice_as_bytes(v)),
        HostData::BF16(v) => (BufferType::BF16, slice_as_bytes(v)),
        HostData::F16(v) => (BufferType::F16, slice_as_bytes(v)),
        HostData::I8(v) => (BufferType::S8, slice_as_bytes(v)),
        HostData::I16(v) => (BufferType::S16, slice_as_bytes(v)),
        HostData::I32(v) => (BufferType::S32, slice_as_bytes(v)),
        HostData::I64(v) => (BufferType::S64, slice_as_bytes(v)),
        HostData::U8(v) => (BufferType::U8, slice_as_bytes(v)),
        HostData::U32(v) => (BufferType::U32, slice_as_bytes(v)),
        HostData::Bool(v) => (BufferType::Pred, slice_as_bytes(v)),
    }
}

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

fn load_client(plugin_path: &str, backend_name: &str) -> Result<(Api, Client)> {
    let api = Api::load(plugin_path).map_err(|e| {
        Error::msg(format!(
            "cannot load PJRT plugin at {}: {}{}",
            plugin_path,
            e,
            missing_libs(plugin_path)
        ))
    })?;
    let client = api
        .create_client_for_backend(backend_name)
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
            let (api, client) = load_client(&s, name)?;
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
                let (api, client) = load_client(&path, &b)?;
                return Ok((path, b, api, client));
            }

            let candidate_accel = installed_accelerator()
                .or_else(|| detect_backends().into_iter().find(|&b| b != "cpu"));
            if let Some(accel) = candidate_accel {
                match ensure_backend_plugin(accel, auto_dl).and_then(|p| {
                    let (api, client) = load_client(&p, accel)?;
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
            let (api, client) = load_client(&cpu_path, "cpu")?;
            Ok((cpu_path, "cpu".to_string(), api, client))
        }
        other => {
            let name = other.name();
            if let Ok(p) = std::env::var("PJRT_PLUGIN_PATH") {
                if p.contains(name) || matches!(other, Backend::Cuda if p.contains("cuda")) {
                    let (api, client) = load_client(&p, name)?;
                    return Ok((p, name.to_string(), api, client));
                }
            }
            let path = ensure_backend_plugin(name, auto_dl)?;
            let (api, client) = load_client(&path, name)?;
            Ok((path, name.to_string(), api, client))
        }
    }
}

impl Engine {
    pub fn new() -> Result<Self> {
        Self::with_config(EngineConfig::default())
    }

    pub fn cpu() -> Result<Self> {
        Self::with_config(EngineConfig::default().backend(Backend::Cpu))
    }

    pub fn for_backend(backend: Backend) -> Result<Self> {
        Self::with_config(EngineConfig::default().backend(backend))
    }

    pub fn with_plugin_path(path: impl Into<PathBuf>) -> Result<Self> {
        Self::with_config(EngineConfig::default().backend(Backend::PluginPath(path.into())))
    }

    pub fn with_config(config: EngineConfig) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            if Path::new("/usr/local/cuda").exists() {
                let existing = std::env::var("XLA_FLAGS").unwrap_or_default();
                if !existing.contains("--xla_gpu_cuda_data_dir") {
                    let next = if existing.trim().is_empty() {
                        "--xla_gpu_cuda_data_dir=/usr/local/cuda".to_string()
                    } else {
                        format!("{existing} --xla_gpu_cuda_data_dir=/usr/local/cuda")
                    };
                    // SAFETY: Called during engine initialization before loading the PJRT plugin.
                    unsafe { std::env::set_var("XLA_FLAGS", next) };
                }
            }
        }
        if !crate::backend::pjrt::native_logs_enabled() {
            for (key, val) in [
                ("TF_CPP_MIN_LOG_LEVEL", "3"),
                ("ABSL_MIN_LOG_LEVEL", "3"),
                ("GLOG_minloglevel", "3"),
                ("TF_CPP_MAX_VLOG_LEVEL", "0"),
            ] {
                if std::env::var_os(key).is_none() {
                    // SAFETY: Called during engine initialization before loading the PJRT plugin
                    // to configure default native log levels; callers must not concurrently mutate
                    // process environment variables during engine startup.
                    unsafe { std::env::set_var(key, val) };
                }
            }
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
                in_flight: RefCell::new(VecDeque::new()),
                uploads: RefCell::new(VecDeque::new()),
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

    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    pub fn exec_cache_len(&self) -> usize {
        self.inner.exec_cache.borrow().len()
    }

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

    pub fn devices(&self) -> Result<Vec<DeviceInfo>> {
        self.inner.client.borrow().devices()
    }

    pub fn num_devices(&self) -> Result<usize> {
        self.inner.client.borrow().num_devices()
    }

    pub fn num_global_devices(&self) -> Result<usize> {
        self.inner.client.borrow().num_global_devices()
    }

    pub fn process_index(&self) -> usize {
        self.inner.client.borrow().process_index()
    }

    pub fn num_processes(&self) -> usize {
        self.inner.client.borrow().num_processes()
    }

    pub fn memory_stats(&self, device_idx: usize) -> Result<MemoryStats> {
        self.inner.client.borrow().memory_stats(device_idx)
    }

    pub fn all_memory_stats(&self) -> Result<Vec<MemoryStats>> {
        let n = self.num_devices()?;
        let mut out = Vec::with_capacity(n);
        for d in 0..n {
            out.push(self.memory_stats(d)?);
        }
        Ok(out)
    }

    pub fn has_ffi(&self) -> bool {
        self.inner.api.has_ffi_extension()
    }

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

    pub fn compile_ephemeral(&self, mlir: &str) -> Result<Rc<LoadedExecutable>> {
        self.compile_inner(mlir, 1, 1, false, false)
    }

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
        if std::env::var_os("JACOBI_DUMP_MLIR").is_some() {
            for (ln, line) in mlir.lines().enumerate() {
                eprintln!("{:4}: {}", ln + 1, line);
            }
        }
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
        let (ty, bytes) = host_bytes(host);
        client
            .buffer_from_host_on_device(bytes, ty, &dims, device_idx)
            .map_err(|e| Error::msg(format!("host-to-device transfer failed: {}", e)))
    }

    /// Uploads `host` to device `device_idx` without copying it on the host or waiting for the
    /// transfer: the transfer reads `host`'s bytes in place, in order with the work already
    /// queued on the device, and the engine keeps `host` until it is done. The way to upload
    /// large inputs while the device is busy (a training step's next batches): the call costs
    /// next to nothing on the host, whatever the size.
    pub fn upload_owned_on_device(&self, host: HostTensor, device_idx: usize) -> Result<Buffer> {
        let dims: Vec<i64> = host.shape().iter().map(|&d| d as i64).collect();
        let client = self.inner.client.borrow().clone();
        let (ty, bytes) = host_bytes(&host);
        // SAFETY: `host` owns `bytes` (its heap data does not move with it) and is held below
        // until `done` is ready.
        let (buf, done) = unsafe { client.buffer_from_host_in_place(bytes, ty, &dims, device_idx) }
            .map_err(|e| Error::msg(format!("host-to-device transfer failed: {}", e)))?;
        let mut finished = Vec::new();
        {
            let mut q = self.inner.uploads.borrow_mut();
            while q.front().is_some_and(InFlight::is_done) {
                finished.extend(q.pop_front());
            }
            q.push_back(InFlight {
                events: vec![done],
                _hold: Box::new(host),
            });
        }
        // finished uploads' buffers go back to `recycled_bf16` when it is in use
        for InFlight { _hold, .. } in finished {
            if let Ok(host) = _hold.downcast::<HostTensor>() {
                super::host::recycle(*host);
            }
        }

        Ok(buf)
    }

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
            Dtype::F8E8M0FNU => BufferType::F8E8M0FNU,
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
        if !self.is_metal() {
            if let Ok(dup) = self.duplicate_on_device(buffer) {
                return Ok(dup);
            }
        }
        buffer
            .duplicate()
            .map_err(|e| Error::msg(format!("cannot duplicate device buffer: {}", e)))
    }

    fn duplicate_on_device(&self, buffer: &Buffer) -> Result<Buffer> {
        let ty = buffer.element_type()?;
        let dims = buffer.dims()?;
        let dev_idx = buffer.device_index()?;
        let mlir_ty = match ty {
            BufferType::F32 => "f32",
            BufferType::F64 => "f64",
            BufferType::BF16 => "bf16",
            BufferType::F16 => "f16",
            BufferType::F8E4M3FN => "f8E4M3FN",
            BufferType::F8E5M2 => "f8E5M2",
            BufferType::F4E2M1FN => "f4E2M1FN",
            BufferType::F8E8M0FNU => "f8E8M0FNU",
            BufferType::Pred => "i1",
            BufferType::S8 => "i8",
            BufferType::S16 => "i16",
            BufferType::S32 => "i32",
            BufferType::S64 => "i64",
            BufferType::U8 => "ui8",
            BufferType::U32 => "ui32",
        };
        let tensor_ty = if dims.is_empty() {
            format!("tensor<{}>", mlir_ty)
        } else {
            let dstr: Vec<String> = dims.iter().map(|d| d.to_string()).collect();
            format!("tensor<{}x{}>", dstr.join("x"), mlir_ty)
        };
        let mlir = format!(
            "module {{\n  func.func @main(%arg0: {t}) -> ({t}) {{\n    %0 = stablehlo.optimization_barrier %arg0 : {t}\n    return %0 : {t}\n  }}\n}}\n",
            t = tensor_ty
        );
        let exec = self.compile_ephemeral(&mlir)?;
        let mut outs = exec.execute_on_device(&[buffer], dev_idx)?;
        outs.pop()
            .ok_or_else(|| Error::msg("on-device duplicate returned no output buffer"))
    }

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
            BufferType::F8E8M0FNU => Dtype::F8E8M0FNU,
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
        let ty = buffer
            .element_type()
            .map_err(|e| Error::msg(format!("device-to-host transfer failed: {}", e)))?;
        let shape = buffer
            .dims()
            .map_err(|e| Error::msg(format!("device-to-host transfer failed: {}", e)))?;
        let nbytes = buffer
            .host_byte_size()
            .map_err(|e| Error::msg(format!("device-to-host transfer failed: {}", e)))?;
        let count: usize = shape.iter().product();

        macro_rules! download_typed {
            ($elem:ty, $ctor:ident) => {{
                if nbytes == count * std::mem::size_of::<$elem>() {
                    let mut vals = vec![0 as $elem; count];
                    buffer
                        .to_host_into(slice_as_bytes_mut(&mut vals))
                        .map_err(|e| {
                            Error::msg(format!("device-to-host transfer failed: {}", e))
                        })?;
                    return HostTensor::$ctor(vals, shape);
                }
            }};
        }

        match ty {
            BufferType::F32 => download_typed!(f32, from_f32),
            BufferType::F64 => download_typed!(f64, from_f64),
            BufferType::S8 => download_typed!(i8, from_i8),
            BufferType::S16 => download_typed!(i16, from_i16),
            BufferType::S32 => download_typed!(i32, from_i32),
            BufferType::S64 => download_typed!(i64, from_i64),
            BufferType::U8 => download_typed!(u8, from_u8),
            BufferType::U32 => download_typed!(u32, from_u32),
            _ => {}
        }

        let mut raw = vec![0u8; nbytes];
        buffer
            .to_host_into(&mut raw)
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
            BufferType::F8E8M0FNU => {
                let vals: Vec<f32> = raw.into_iter().map(f8e8m0fnu_to_f32).collect();
                HostTensor::from_f32(vals, shape)
            }
            BufferType::F4E2M1FN => {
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

    /// [`Engine::run_multi`] without waiting: the outputs at once, with one completion event per
    /// device.
    pub(crate) fn run_multi_async(
        &self,
        executable: &LoadedExecutable,
        per_device_inputs: &[Vec<&Buffer>],
    ) -> Result<(Vec<Vec<Buffer>>, Vec<PendingEvent>)> {
        executable
            .execute_multi_async(per_device_inputs)
            .map_err(|e| Error::msg(format!("XLA multi-device execution failed: {}", e)))
    }

    /// Keeps `hold` (a queued call's input buffers) alive until every event in `events` is
    /// ready, without waiting for them: a call can return its outputs while it still runs. Calls
    /// found finished are released here, oldest first; past [`MAX_IN_FLIGHT`] calls, this waits
    /// for the oldest.
    pub(crate) fn hold_until_done(
        &self,
        events: Vec<PendingEvent>,
        hold: Box<dyn Any>,
    ) -> Result<()> {
        let mut done = Vec::new();
        let mut oldest = None;
        {
            let mut q = self.inner.in_flight.borrow_mut();
            while q.front().is_some_and(InFlight::is_done) {
                done.extend(q.pop_front());
            }
            q.push_back(InFlight {
                events,
                _hold: hold,
            });
            if q.len() > MAX_IN_FLIGHT {
                oldest = q.pop_front();
            }
        }
        // Released outside the borrow: dropping a buffer may run plugin callbacks.
        drop(done);
        if let Some(call) = oldest {
            let InFlight { events, _hold } = call;
            for e in events {
                e.wait()?;
            }
        }
        Ok(())
    }

    /// Waits for every call queued on this engine's devices to finish (calls return their
    /// outputs while they still run; reading an output waits only for the call that wrote it).
    pub fn synchronize(&self) -> Result<()> {
        let mut calls: Vec<InFlight> = self.inner.in_flight.borrow_mut().drain(..).collect();
        calls.extend(self.inner.uploads.borrow_mut().drain(..));
        let mut first_err = None;
        for InFlight { events, _hold } in calls {
            for e in events {
                if let Err(err) = e.wait() {
                    first_err.get_or_insert(err);
                }
            }
        }
        first_err.map_or(Ok(()), Err)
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

fn store_cache(executable: &LoadedExecutable, dir: &Path, hash: u64, keyed: &str, max_bytes: u64) {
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
