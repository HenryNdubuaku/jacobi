use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::Command;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArtifactKind {
    TarGz,
    Wheel { inner_path: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PluginArtifact {
    url: &'static str,
    sha256: &'static str,
    kind: ArtifactKind,
}

fn pinned_artifact(backend: &str, platform: &str) -> Result<PluginArtifact> {
    let artifact = match (backend, platform) {
        ("cpu", "darwin-amd64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-cpu_darwin-amd64.tar.gz",
            sha256: "e1087583a941a80f7bd65bff2341bb1ed4469a841e3c90d0c12c0e2032e5fbef",
            kind: ArtifactKind::TarGz,
        },
        ("cpu", "darwin-arm64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-cpu_darwin-arm64.tar.gz",
            sha256: "264a45cbdff9b006b6f22741a3037f8787487933c74147fc90ebcd83ee3cade3",
            kind: ArtifactKind::TarGz,
        },
        ("cpu", "linux-amd64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-cpu_linux-amd64.tar.gz",
            sha256: "f99324db6146208672f5b1d420333d0ea26e3968d7abfa83a802b40276f855d3",
            kind: ArtifactKind::TarGz,
        },
        ("cpu", "linux-arm64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-cpu_linux-arm64.tar.gz",
            sha256: "06884bda9f029999a58fb5f9cbe207c436c39ecaf7ef904600f6b3e92aba2926",
            kind: ArtifactKind::TarGz,
        },
        ("cuda", "linux-amd64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-cuda_linux-amd64.tar.gz",
            sha256: "e86ee894daeeeb83c95347bcda89df4317185d5e9ef9ff9290afa471f57a135a",
            kind: ArtifactKind::TarGz,
        },
        ("cuda", "linux-arm64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-cuda_linux-arm64.tar.gz",
            sha256: "60aae4b73193d980a04d478f85038f4c6069f2dd9559a6549a8f14c420e0d857",
            kind: ArtifactKind::TarGz,
        },
        ("rocm", "linux-amd64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-rocm_linux-amd64.tar.gz",
            sha256: "dedd0d89868249ce306a8146c817224b14d44fce2b0f23269369960e3f065162",
            kind: ArtifactKind::TarGz,
        },
        ("oneapi", "linux-amd64") => PluginArtifact {
            url: "https://github.com/zml/pjrt-artifacts/releases/download/manual-2026-09-08T13-23-00Z/pjrt-oneapi_linux-amd64.tar.gz",
            sha256: "c0c429f435a31207cb976636a9fa2d11b420ddc65bdde325e0ae736afb47a9b7",
            kind: ArtifactKind::TarGz,
        },
        ("metal", "darwin-arm64") => PluginArtifact {
            url: "https://files.pythonhosted.org/packages/09/dc/6d8fbfc29d902251cf333414cf7dcfaf4b252a9920c881354584ed36270d/jax_metal-0.1.1-py3-none-macosx_13_0_arm64.whl",
            sha256: "f1dbfecb298cdd3ba6da3ad6dc9a2adb63d71741f8b8ece28c296b32d608b6c8",
            kind: ArtifactKind::Wheel {
                inner_path: "jax_plugins/metal_plugin/*.dylib",
            },
        },
        ("metal", "darwin-amd64") => PluginArtifact {
            url: "https://files.pythonhosted.org/packages/87/ec/9bb7f7f0ffd06c3fb89813126b2f698636ac7a4263ed7bdd1ff7d7c94f8f/jax_metal-0.1.1-py3-none-macosx_10_14_x86_64.whl",
            sha256: "d918a78443cb808c9491a24a5c2a94cc4eabfd0461d5bcda29a8f332dfbe9b7e",
            kind: ArtifactKind::Wheel {
                inner_path: "jax_plugins/metal_plugin/*.dylib",
            },
        },
        ("tpu", "linux-amd64") => PluginArtifact {
            url: "https://files.pythonhosted.org/packages/98/7a/42895cc5868e06952d06f617ac148f2ea78e8bc72ef7655965ff028ee0d8/libtpu-0.0.53.2-cp311-cp311-manylinux_2_31_x86_64.whl",
            sha256: "446c6018f6a48b3aaabd0aa24aa428069006de60edcab4bbaa61271c36229db4",
            kind: ArtifactKind::Wheel {
                inner_path: "libtpu/libtpu.so",
            },
        },
        _ => {
            return Err(Error::msg(format!(
                "no pinned prebuilt PJRT plugin for {} on {}",
                backend, platform
            )));
        }
    };
    Ok(artifact)
}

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
            if fs::metadata("/dev/nvidiactl").is_ok()
                || fs::metadata("/dev/nvidia0").is_ok()
                || fs::metadata("/proc/driver/nvidia").is_ok()
            {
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
    let artifact = pinned_artifact(backend, platform)?;
    let dir = jacobi_home()?;
    fs::create_dir_all(&dir)?;

    let ext = match artifact.kind {
        ArtifactKind::TarGz => "tar.gz",
        ArtifactKind::Wheel { .. } => "whl",
    };
    let tmp_archive = format!(
        "{}/.download_{}_{}_{}.{}",
        dir,
        backend,
        platform,
        std::process::id(),
        ext
    );
    let _ = fs::remove_file(&tmp_archive);

    let status = Command::new("curl")
        .args(["-fL", "--progress-bar", artifact.url, "-o", &tmp_archive])
        .status()
        .map_err(|e| Error::msg(format!("failed to launch curl for PJRT download: {}", e)))?;
    if !status.success() {
        let _ = fs::remove_file(&tmp_archive);
        return Err(Error::msg(format!(
            "PJRT plugin download failed from {}",
            artifact.url
        )));
    }

    if env::var("JACOBI_SKIP_PLUGIN_CHECKSUM").ok().as_deref() != Some("1") {
        let actual = sha256_file(Path::new(&tmp_archive))?;
        if actual != artifact.sha256 {
            let _ = fs::remove_file(&tmp_archive);
            return Err(Error::msg(format!(
                "PJRT plugin checksum mismatch for {} ({}): expected {}, got {}",
                backend, platform, artifact.sha256, actual
            )));
        }
    }

    let path = format!("{}/{}", dir, plugin_filename(backend));
    let extract_res = match artifact.kind {
        ArtifactKind::TarGz => {
            let st = Command::new("tar")
                .args(["xzf", &tmp_archive, "-C", &dir])
                .status()
                .map_err(|e| Error::msg(format!("failed to launch tar: {}", e)))?;
            if !st.success() {
                Err(Error::msg("failed to extract PJRT plugin tarball"))
            } else {
                Ok(())
            }
        }
        ArtifactKind::Wheel { inner_path } => {
            let out = Command::new("unzip")
                .args(["-p", &tmp_archive, inner_path])
                .output()
                .map_err(|e| {
                    Error::msg(format!(
                        "jacobi: {} plugin extraction requires unzip: {}",
                        backend, e
                    ))
                })?;
            if !out.status.success() || out.stdout.is_empty() {
                Err(Error::msg(format!(
                    "failed to extract {} from PJRT wheel",
                    inner_path
                )))
            } else {
                fs::write(&path, &out.stdout)?;
                Ok(())
            }
        }
    };
    let _ = fs::remove_file(&tmp_archive);
    extract_res?;

    if fs::metadata(&path).is_err() {
        return Err(Error::msg(format!(
            "download completed but {} is missing",
            path
        )));
    }
    Ok(path)
}

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
            *slot = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (&k, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let vals = [a, b, c, d, e, f, g, h];
        for (s, v) in state.iter_mut().zip(vals) {
            *s = s.wrapping_add(v);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finish_hex(mut self) -> String {
        let bit_len = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut hex = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{:08x}", word);
        }
        hex
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        hasher.update(&chunk[..n]);
    }
    Ok(hasher.finish_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_hex(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finish_hex()
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn all_pinned_artifacts_have_immutable_urls_and_sha256() {
        let pairs = [
            ("cpu", "darwin-amd64"),
            ("cpu", "darwin-arm64"),
            ("cpu", "linux-amd64"),
            ("cpu", "linux-arm64"),
            ("cuda", "linux-amd64"),
            ("cuda", "linux-arm64"),
            ("rocm", "linux-amd64"),
            ("oneapi", "linux-amd64"),
            ("metal", "darwin-arm64"),
            ("metal", "darwin-amd64"),
            ("tpu", "linux-amd64"),
        ];
        for (backend, platform) in pairs {
            let a = pinned_artifact(backend, platform).expect("pinned artifact");
            assert!(a.url.starts_with("https://"), "non-HTTPS URL: {}", a.url);
            assert!(
                !a.url.contains("/latest/"),
                "unpinned latest URL: {}",
                a.url
            );
            assert_eq!(
                a.sha256.len(),
                64,
                "bad sha256 length for {backend}/{platform}"
            );
            assert!(
                a.sha256.chars().all(|c| c.is_ascii_hexdigit()),
                "non-hex sha256 for {backend}/{platform}"
            );
        }
    }
}
