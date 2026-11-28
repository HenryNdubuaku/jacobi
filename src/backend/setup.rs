use std::env;
use std::fs;
use std::process::Command;

use crate::error::{Error, Result};

pub const CUDA_RECIPE: &str = "install and expose them with:
  sudo apt install -y cuda-libraries-13-1 cuda-cupti-13-1 libcudnn9-cuda-13 cuda-nvcc-13-1
  export LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64:/usr/local/cuda-13.1/extras/CUPTI/lib64
  export XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/cuda-13.1";

pub fn home_dir() -> Result<String> {
    env::var("HOME").map_err(|_| Error::msg("HOME environment variable is not set"))
}

pub fn jacobi_home() -> Result<String> {
    Ok(format!("{}/.jacobi", home_dir()?))
}

pub fn plugin_filename(backend: &str) -> String {
    let ext = if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    format!("libpjrt_{}.{}", backend, ext)
}

/// Resolve the path where a PJRT plugin is stored (reusing `~/.vector/` if already cached there).
pub fn backend_path(backend: &str) -> Result<String> {
    let primary = format!("{}/{}", jacobi_home()?, plugin_filename(backend));
    if fs::metadata(&primary).is_ok() {
        return Ok(primary);
    }
    let legacy = format!("{}/.vector/{}", home_dir()?, plugin_filename(backend));
    if fs::metadata(&legacy).is_ok() {
        return Ok(legacy);
    }
    Ok(primary)
}

pub fn installed_accelerator() -> Option<&'static str> {
    ["tpu", "cuda", "rocm", "oneapi", "metal"]
        .into_iter()
        .find(|b| {
            backend_path(b)
                .map(|p| fs::metadata(p).is_ok())
                .unwrap_or(false)
        })
}

pub fn detect_backends() -> Vec<&'static str> {
    let mut backends = vec!["cpu"];
    match env::consts::OS {
        "macos" => backends.push("metal"),
        "linux" => {
            if fs::metadata("/dev/nvidia0").is_ok() || fs::metadata("/proc/driver/nvidia").is_ok() {
                backends.push("cuda");
            } else if fs::metadata("/dev/kfd").is_ok() {
                backends.push("rocm");
            }
            if fs::metadata("/dev/accel0").is_ok() || google_pci_device() {
                backends.push("tpu");
            }
        }
        _ => {}
    }
    backends
}

fn google_pci_device() -> bool {
    let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") else {
        return false;
    };
    entries.flatten().any(|e| {
        fs::read_to_string(e.path().join("vendor"))
            .map(|v| v.trim() == "0x1ae0")
            .unwrap_or(false)
    })
}

pub fn missing_libs(plugin_path: &str) -> String {
    if !cfg!(target_os = "linux") {
        return String::new();
    }
    let Ok(out) = Command::new("ldd").arg(plugin_path).output() else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let missing: Vec<&str> = text
        .lines()
        .filter(|l| l.contains("not found"))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    if missing.is_empty() {
        return String::new();
    }
    let hint = if plugin_path.contains("cuda") {
        CUDA_RECIPE
    } else {
        "install them and make them visible with LD_LIBRARY_PATH"
    };
    format!("\nmissing libraries: {}\n{}", missing.join(", "), hint)
}

pub fn install_backend(backend: &str) -> Result<String> {
    if !matches!(
        backend,
        "cpu" | "cuda" | "rocm" | "oneapi" | "tpu" | "metal"
    ) {
        return Err(Error::msg(format!(
            "unknown backend: {} (expected cpu, cuda, rocm, oneapi, tpu, or metal)",
            backend
        )));
    }
    if backend == "metal" {
        if env::consts::OS != "macos" {
            return Err(Error::msg("the metal backend requires macOS"));
        }
    } else if backend != "cpu" && env::consts::OS != "linux" {
        return Err(Error::msg(format!(
            "the {} backend requires Linux; only cpu is available on {}",
            backend,
            env::consts::OS
        )));
    }
    let platform = match (env::consts::OS, env::consts::ARCH) {
        ("macos", "aarch64") => "darwin-arm64",
        ("macos", "x86_64") => "darwin-amd64",
        ("linux", "aarch64") => "linux-arm64",
        ("linux", "x86_64") => "linux-amd64",
        (os, arch) => {
            return Err(Error::msg(format!(
                "no prebuilt PJRT plugin for {}-{}",
                os, arch
            )));
        }
    };
    if matches!(backend, "rocm" | "oneapi" | "tpu") && platform != "linux-amd64" {
        return Err(Error::msg(format!(
            "the {} plugin is only published for linux-amd64",
            backend
        )));
    }
    let dir = jacobi_home()?;
    fs::create_dir_all(&dir)?;
    let cmd = if backend == "tpu" {
        format!(
            "command -v unzip >/dev/null || {{ echo 'jacobi: tpu plugin download needs unzip' >&2; exit 1; }}; \
             url=$(curl -fsSL https://pypi.org/simple/libtpu/ | grep -o 'https://[^\"#]*manylinux[^\"#]*x86_64\\.whl' | tail -1); \
             [ -n \"$url\" ] || {{ echo 'no libtpu wheel found on pypi' >&2; exit 1; }}; \
             curl -fL --progress-bar \"$url\" -o {dir}/libtpu.whl && \
             unzip -p {dir}/libtpu.whl libtpu/libtpu.so > {dir}/libpjrt_tpu.so && \
             rm {dir}/libtpu.whl",
            dir = dir
        )
    } else if backend == "metal" {
        let tag = if env::consts::ARCH == "aarch64" {
            "arm64"
        } else {
            "x86_64"
        };
        format!(
            "command -v unzip >/dev/null || {{ echo 'jacobi: metal plugin download needs unzip' >&2; exit 1; }}; \
             url=$(curl -fsSL https://pypi.org/simple/jax-metal/ | grep -o 'https://[^\"#]*{tag}\\.whl' | tail -1); \
             [ -n \"$url\" ] || {{ echo 'no jax-metal wheel found on pypi' >&2; exit 1; }}; \
             curl -fL --progress-bar \"$url\" -o {dir}/jaxmetal.whl && \
             unzip -p {dir}/jaxmetal.whl 'jax_plugins/metal_plugin/*.dylib' > {dir}/libpjrt_metal.dylib && \
             rm {dir}/jaxmetal.whl",
            tag = tag,
            dir = dir
        )
    } else {
        let url = format!(
            "https://github.com/zml/pjrt-artifacts/releases/latest/download/pjrt-{}_{}.tar.gz",
            backend, platform
        );
        format!("curl -fL --progress-bar {} | tar xz -C {}", url, dir)
    };
    let status = Command::new("sh").arg("-c").arg(cmd).status()?;
    if !status.success() {
        return Err(Error::msg("PJRT plugin download failed"));
    }
    let path = format!("{}/{}", dir, plugin_filename(backend));
    if fs::metadata(&path).is_err() {
        return Err(Error::msg(format!(
            "download completed but {} is missing",
            path
        )));
    }
    Ok(path)
}
