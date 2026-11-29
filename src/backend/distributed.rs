use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};

const OP_PUT: u8 = 1;
const OP_GET: u8 = 2;
const OP_TRY_GET: u8 = 3;

const STATUS_OK: u8 = 0;
const STATUS_DEADLINE_EXCEEDED: u8 = 1;
const STATUS_NOT_FOUND: u8 = 2;
const STATUS_INTERNAL: u8 = 3;

#[derive(Debug, Clone)]
pub(crate) struct DistributedConfig {
    pub coordinator_addr: String,
    pub num_processes: usize,
    pub process_id: usize,
}

static PROGRAMMATIC_CONFIG: OnceLock<Mutex<Option<DistributedConfig>>> = OnceLock::new();

pub(crate) fn set_distributed_config(cfg: DistributedConfig) {
    let cell = PROGRAMMATIC_CONFIG.get_or_init(|| Mutex::new(None));
    if let Ok(mut g) = cell.lock() {
        *g = Some(cfg);
    }
}

impl DistributedConfig {
    pub(crate) fn from_env_or_config() -> Result<Option<Self>> {
        if let Some(cell) = PROGRAMMATIC_CONFIG.get() {
            if let Ok(g) = cell.lock() {
                if let Some(cfg) = g.clone() {
                    if cfg.num_processes > 1 {
                        return Ok(Some(cfg));
                    }
                    return Ok(None);
                }
            }
        }
        let num_str = match std::env::var("JACOBI_NUM_PROCESSES") {
            Ok(v) if !v.trim().is_empty() => v,
            _ => return Self::from_slurm_env(),
        };
        let num_processes: usize = num_str.trim().parse().map_err(|_| {
            Error::msg(format!(
                "invalid JACOBI_NUM_PROCESSES '{}': expected positive integer",
                num_str
            ))
        })?;
        if num_processes <= 1 {
            return Ok(None);
        }
        let proc_str = std::env::var("JACOBI_PROCESS_ID").map_err(|_| {
            Error::msg("JACOBI_PROCESS_ID must be set when JACOBI_NUM_PROCESSES > 1")
        })?;
        let process_id: usize = proc_str.trim().parse().map_err(|_| {
            Error::msg(format!(
                "invalid JACOBI_PROCESS_ID '{}': expected integer in 0..{}",
                proc_str, num_processes
            ))
        })?;
        if process_id >= num_processes {
            return Err(Error::msg(format!(
                "JACOBI_PROCESS_ID ({}) must be < JACOBI_NUM_PROCESSES ({})",
                process_id, num_processes
            )));
        }
        let coordinator_addr = std::env::var("JACOBI_COORDINATOR_ADDR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::msg(
                    "JACOBI_COORDINATOR_ADDR (host:port) must be set when JACOBI_NUM_PROCESSES > 1",
                )
            })?;
        Ok(Some(Self {
            coordinator_addr,
            num_processes,
            process_id,
        }))
    }

    fn from_slurm_env() -> Result<Option<Self>> {
        let ntasks: usize = match std::env::var("SLURM_NTASKS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            Some(n) if n > 1 => n,
            _ => return Ok(None),
        };
        let proc_id: usize = std::env::var("SLURM_PROCID")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .ok_or_else(|| Error::msg("SLURM_PROCID must be set when SLURM_NTASKS > 1"))?;
        if proc_id >= ntasks {
            return Err(Error::msg(format!(
                "SLURM_PROCID ({}) must be < SLURM_NTASKS ({})",
                proc_id, ntasks
            )));
        }
        let coordinator_addr = if let Ok(addr) = std::env::var("JACOBI_COORDINATOR_ADDR") {
            if !addr.trim().is_empty() {
                addr.trim().to_string()
            } else {
                resolve_slurm_coordinator()?
            }
        } else {
            resolve_slurm_coordinator()?
        };
        Ok(Some(Self {
            coordinator_addr,
            num_processes: ntasks,
            process_id: proc_id,
        }))
    }
}

fn resolve_slurm_coordinator() -> Result<String> {
    let port = std::env::var("MASTER_PORT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("SLURM_JOB_ID")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|id| (20000 + (id % 10000)).to_string())
        })
        .unwrap_or_else(|| "29500".to_string());
    if let Ok(master) = std::env::var("MASTER_ADDR") {
        let m = master.trim();
        if !m.is_empty() {
            if m.contains(':') {
                return Ok(m.to_string());
            }
            return Ok(format!("{m}:{port}"));
        }
    }
    let nodelist = std::env::var("SLURM_STEP_NODELIST")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("SLURM_JOB_NODELIST")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .ok_or_else(|| {
            Error::msg(
                "SLURM_STEP_NODELIST, SLURM_JOB_NODELIST, or MASTER_ADDR must be set when SLURM_NTASKS > 1",
            )
        })?;
    let host = first_slurm_host(&nodelist);
    Ok(format!("{host}:{port}"))
}

fn first_slurm_host(nodelist: &str) -> String {
    if let Ok(out) = std::process::Command::new("scontrol")
        .args(["show", "hostnames", nodelist])
        .output()
    {
        if out.status.success() {
            if let Ok(text) = String::from_utf8(out.stdout) {
                if let Some(first) = text.lines().map(str::trim).find(|l| !l.is_empty()) {
                    return first.to_string();
                }
            }
        }
    }
    let first_part = nodelist.split(',').next().unwrap_or(nodelist).trim();
    if let Some(open) = first_part.find('[') {
        let prefix = &first_part[..open];
        let rest = &first_part[open + 1..];
        let inner = rest.split(']').next().unwrap_or("");
        let first_range = inner.split(',').next().unwrap_or("");
        let first_num = first_range.split('-').next().unwrap_or("");
        return format!("{prefix}{first_num}");
    }
    first_part.to_string()
}

#[derive(Debug)]
pub(crate) enum KvError {
    NotFound,
    DeadlineExceeded(String),
    Internal(String),
}

struct ServerState {
    map: Mutex<HashMap<Vec<u8>, Vec<u8>>>,
    cvar: Condvar,
}

fn read_u32_be(stream: &mut TcpStream) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    stream.read_exact(&mut buf)?;
    Ok(u32::from_be_bytes(buf))
}

fn read_i32_be(stream: &mut TcpStream) -> std::io::Result<i32> {
    let mut buf = [0u8; 4];
    stream.read_exact(&mut buf)?;
    Ok(i32::from_be_bytes(buf))
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_nodelay(true);
    let mut op_buf = [0u8; 1];
    if stream.read_exact(&mut op_buf).is_err() {
        return;
    }
    let op = op_buf[0];
    let timeout_ms = match read_i32_be(&mut stream) {
        Ok(v) => v,
        Err(_) => return,
    };
    let key_len = match read_u32_be(&mut stream) {
        Ok(v) => v as usize,
        Err(_) => return,
    };
    let mut key = vec![0u8; key_len];
    if stream.read_exact(&mut key).is_err() {
        return;
    }

    match op {
        OP_PUT => {
            let val_len = match read_u32_be(&mut stream) {
                Ok(v) => v as usize,
                Err(_) => return,
            };
            let mut val = vec![0u8; val_len];
            if stream.read_exact(&mut val).is_err() {
                return;
            }
            if let Ok(mut map) = state.map.lock() {
                map.insert(key, val);
                state.cvar.notify_all();
                let _ = stream.write_all(&[STATUS_OK]);
            } else {
                let _ = stream.write_all(&[STATUS_INTERNAL]);
            }
        }
        OP_TRY_GET => {
            if let Ok(map) = state.map.lock() {
                if let Some(val) = map.get(&key) {
                    let len = (val.len() as u32).to_be_bytes();
                    let _ = stream.write_all(&[STATUS_OK]);
                    let _ = stream.write_all(&len);
                    let _ = stream.write_all(val);
                } else {
                    let _ = stream.write_all(&[STATUS_NOT_FOUND]);
                }
            } else {
                let _ = stream.write_all(&[STATUS_INTERNAL]);
            }
        }
        OP_GET => {
            let deadline = if timeout_ms <= 0 {
                None
            } else {
                Some(Instant::now() + Duration::from_millis(timeout_ms as u64))
            };
            let mut map = match state.map.lock() {
                Ok(g) => g,
                Err(_) => {
                    let _ = stream.write_all(&[STATUS_INTERNAL]);
                    return;
                }
            };
            loop {
                if let Some(val) = map.get(&key) {
                    let out = val.clone();
                    drop(map);
                    let len = (out.len() as u32).to_be_bytes();
                    let _ = stream.write_all(&[STATUS_OK]);
                    let _ = stream.write_all(&len);
                    let _ = stream.write_all(&out);
                    return;
                }
                if let Some(dl) = deadline {
                    let now = Instant::now();
                    if now >= dl {
                        drop(map);
                        let _ = stream.write_all(&[STATUS_DEADLINE_EXCEEDED]);
                        return;
                    }
                    let wait = dl - now;
                    match state.cvar.wait_timeout(map, wait) {
                        Ok((g, _)) => map = g,
                        Err(_) => {
                            let _ = stream.write_all(&[STATUS_INTERNAL]);
                            return;
                        }
                    }
                } else {
                    match state.cvar.wait(map) {
                        Ok(g) => map = g,
                        Err(_) => {
                            let _ = stream.write_all(&[STATUS_INTERNAL]);
                            return;
                        }
                    }
                }
            }
        }
        _ => {
            let _ = stream.write_all(&[STATUS_INTERNAL]);
        }
    }
}

fn spawn_coordinator_server(coordinator_addr: &str) -> Result<()> {
    let port: u16 = coordinator_addr
        .rsplit_once(':')
        .and_then(|(_, p)| p.parse::<u16>().ok())
        .ok_or_else(|| {
            Error::msg(format!(
                "invalid JACOBI_COORDINATOR_ADDR '{}': expected host:port",
                coordinator_addr
            ))
        })?;
    let listener = TcpListener::bind(("0.0.0.0", port)).map_err(|e| {
        Error::msg(format!(
            "failed to bind distributed coordinator on 0.0.0.0:{}: {}",
            port, e
        ))
    })?;
    let state = Arc::new(ServerState {
        map: Mutex::new(HashMap::new()),
        cvar: Condvar::new(),
    });
    thread::Builder::new()
        .name("jacobi-kv-coordinator".to_string())
        .spawn(move || {
            for conn in listener.incoming().flatten() {
                let st = Arc::clone(&state);
                let _ = thread::Builder::new()
                    .name("jacobi-kv-conn".to_string())
                    .spawn(move || handle_client(conn, st));
            }
        })
        .map_err(|e| Error::msg(format!("failed to spawn coordinator thread: {}", e)))?;
    Ok(())
}

pub(crate) struct KvStoreClient {
    coordinator_addr: String,
}

impl KvStoreClient {
    pub(crate) fn start(cfg: &DistributedConfig) -> Result<Self> {
        if cfg.process_id == 0 {
            spawn_coordinator_server(&cfg.coordinator_addr)?;
        }
        let client = Self {
            coordinator_addr: cfg.coordinator_addr.clone(),
        };

        let _ = client
            .connect_with_retry(Duration::from_secs(60))
            .map_err(|e| {
                Error::msg(format!("distributed coordinator handshake failed: {:?}", e))
            })?;
        Ok(client)
    }

    fn connect_with_retry(&self, max_wait: Duration) -> std::result::Result<TcpStream, KvError> {
        let deadline = Instant::now() + max_wait;
        loop {
            match TcpStream::connect(&self.coordinator_addr) {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    return Ok(stream);
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        return Err(KvError::Internal(format!(
                            "cannot connect to coordinator at {}: {}",
                            self.coordinator_addr, e
                        )));
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }

    pub(crate) fn put(&self, key: &[u8], value: &[u8]) -> std::result::Result<(), KvError> {
        let mut stream = self.connect_with_retry(Duration::from_secs(30))?;
        let mut req = Vec::with_capacity(1 + 4 + 4 + key.len() + 4 + value.len());
        req.push(OP_PUT);
        req.extend_from_slice(&0i32.to_be_bytes());
        req.extend_from_slice(&(key.len() as u32).to_be_bytes());
        req.extend_from_slice(key);
        req.extend_from_slice(&(value.len() as u32).to_be_bytes());
        req.extend_from_slice(value);
        stream
            .write_all(&req)
            .map_err(|e| KvError::Internal(format!("kv put write failed: {}", e)))?;
        let mut status = [0u8; 1];
        stream
            .read_exact(&mut status)
            .map_err(|e| KvError::Internal(format!("kv put read failed: {}", e)))?;
        if status[0] == STATUS_OK {
            Ok(())
        } else {
            Err(KvError::Internal(format!(
                "kv put server returned status {}",
                status[0]
            )))
        }
    }

    pub(crate) fn get(&self, key: &[u8], timeout_ms: i32) -> std::result::Result<Vec<u8>, KvError> {
        let mut stream = self.connect_with_retry(Duration::from_secs(30))?;
        if timeout_ms > 0 {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(
                (timeout_ms as u64).saturating_add(5_000),
            )));
        }
        let mut req = Vec::with_capacity(1 + 4 + 4 + key.len());
        req.push(OP_GET);
        req.extend_from_slice(&timeout_ms.to_be_bytes());
        req.extend_from_slice(&(key.len() as u32).to_be_bytes());
        req.extend_from_slice(key);
        stream
            .write_all(&req)
            .map_err(|e| KvError::Internal(format!("kv get write failed: {}", e)))?;
        let mut status = [0u8; 1];
        stream
            .read_exact(&mut status)
            .map_err(|e| KvError::Internal(format!("kv get read failed: {}", e)))?;
        match status[0] {
            STATUS_OK => {
                let len = read_u32_be(&mut stream)
                    .map_err(|e| KvError::Internal(format!("kv get len read failed: {}", e)))?
                    as usize;
                let mut val = vec![0u8; len];
                stream
                    .read_exact(&mut val)
                    .map_err(|e| KvError::Internal(format!("kv get val read failed: {}", e)))?;
                Ok(val)
            }
            STATUS_DEADLINE_EXCEEDED => Err(KvError::DeadlineExceeded(format!(
                "timed out after {}ms waiting for key '{}'",
                timeout_ms,
                String::from_utf8_lossy(key)
            ))),
            STATUS_NOT_FOUND => Err(KvError::NotFound),
            other => Err(KvError::Internal(format!(
                "kv get server returned status {}",
                other
            ))),
        }
    }

    pub(crate) fn try_get(&self, key: &[u8]) -> std::result::Result<Option<Vec<u8>>, KvError> {
        let mut stream = self.connect_with_retry(Duration::from_secs(30))?;
        let mut req = Vec::with_capacity(1 + 4 + 4 + key.len());
        req.push(OP_TRY_GET);
        req.extend_from_slice(&0i32.to_be_bytes());
        req.extend_from_slice(&(key.len() as u32).to_be_bytes());
        req.extend_from_slice(key);
        stream
            .write_all(&req)
            .map_err(|e| KvError::Internal(format!("kv try_get write failed: {}", e)))?;
        let mut status = [0u8; 1];
        stream
            .read_exact(&mut status)
            .map_err(|e| KvError::Internal(format!("kv try_get read failed: {}", e)))?;
        match status[0] {
            STATUS_OK => {
                let len = read_u32_be(&mut stream)
                    .map_err(|e| KvError::Internal(format!("kv try_get len read failed: {}", e)))?
                    as usize;
                let mut val = vec![0u8; len];
                stream
                    .read_exact(&mut val)
                    .map_err(|e| KvError::Internal(format!("kv try_get val read failed: {}", e)))?;
                Ok(Some(val))
            }
            STATUS_NOT_FOUND => Ok(None),
            other => Err(KvError::Internal(format!(
                "kv try_get server returned status {}",
                other
            ))),
        }
    }
}
