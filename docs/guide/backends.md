# Hardware Backends

Jacobi compiles graphs through XLA and PJRT. On first run it checks your hardware, downloads the matching PJRT plugin into `~/.jacobi/`, and caches compiled executables in `~/.jacobi/cache/`.

## Selecting a Backend

By default, Jacobi picks the best available accelerator (CUDA, Metal, ROCm, or TPU) and falls back to CPU if none is available.

You can override the backend in Rust before running your workload.

```rust
use jacobi::prelude::*;

fn main() -> Result<()> {
    use_backend(Backend::Cpu)?;
    println!("active backend {}", backend_name()?);
    Ok(())
}
```

Available variants are `Backend::Auto`, `Backend::Cpu`, `Backend::Cuda`, `Backend::Metal`, `Backend::Tpu`, `Backend::Rocm`, `Backend::OneApi`, and `Backend::PluginPath(path)`.

## Custom Engine Configuration

Use `EngineConfig` when you want custom cache locations, offline execution, or an explicit plugin path.

```rust
use jacobi::runtime::{Backend, Engine, EngineConfig, set_engine};

let engine = Engine::with_config(
    EngineConfig::default()
        .backend(Backend::Cuda)
        .cache_dir("/tmp/jacobi-cache")
        .auto_download(false),
)?;
set_engine(engine);
```

## Environment Variables

| Variable | Effect |
| --- | --- |
| `JACOBI_BACKEND` | Force `cpu`, `cuda`, `metal`, `tpu`, `rocm`, or `oneapi` |
| `PJRT_PLUGIN_PATH` | Load a specific PJRT `.so` or `.dylib` file directly |
| `JACOBI_OFFLINE=1` | Disable automatic PJRT plugin downloads |
| `JACOBI_SEED` | Set the initial default RNG seed |
| `JACOBI_LOGS=1` | Show verbose XLA runtime logs |
| `JACOBI_DEBUG_NANS=1` | Fail immediately when any floating-point output contains `NaN` or `Inf` |
| `JACOBI_CUDNN_FMHA=1` | Lower `nn::flash_attention` on CUDA directly to cuDNN `__cudnn$fmha` |
| `HF_TOKEN` | Authenticate with gated Hugging Face repositories and datasets |
