use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(jacobi_apple_sme2)");
    println!("cargo::rustc-check-cfg=cfg(jacobi_apple_metal4)");
    println!("cargo::rerun-if-changed=csrc/sme2_sgemm.c");
    println!("cargo::rerun-if-changed=csrc/metal_nax.mm");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_os != "macos" || target_arch != "aarch64" {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));

    // 1. Optional ARM SME2 FP32 FMOPA SGEMM microkernel (runtime-checked on M4/M5+ Apple Silicon).
    let sme_obj = out_dir.join("sme2_sgemm.o");
    let sme_lib = out_dir.join("libjacobi_sme2.a");
    let sme_ok = Command::new("clang")
        .args([
            "-O3",
            "-mmacosx-version-min=11.0",
            "-march=armv8.7-a+sme2",
            "-c",
            "csrc/sme2_sgemm.c",
            "-o",
        ])
        .arg(&sme_obj)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
        && Command::new("ar")
            .arg("rcs")
            .arg(&sme_lib)
            .arg(&sme_obj)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

    if sme_ok {
        if let Ok(out) = Command::new("clang")
            .arg("--print-libgcc-file-name")
            .output()
        {
            if out.status.success() {
                let rt_path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
                if let (Some(dir), Some(file)) = (rt_path.parent(), rt_path.file_stem()) {
                    if let Some(lib_name) = file.to_str().and_then(|s| s.strip_prefix("lib")) {
                        println!("cargo::rustc-link-search=native={}", dir.display());
                        println!("cargo::rustc-link-lib=static={}", lib_name);
                    }
                }
            }
        }
        println!("cargo::rustc-cfg=jacobi_apple_sme2");
        println!("cargo::rustc-link-search=native={}", out_dir.display());
        println!("cargo::rustc-link-lib=static=jacobi_sme2");
    }

    // 2. Optional Metal 4 NAX native compute executor (runtime-checked on macOS 26+ / Apple M5+).
    let mtl_obj = out_dir.join("metal_nax.o");
    let mtl_lib = out_dir.join("libjacobi_metal_nax.a");
    let mtl_ok = Command::new("clang++")
        .args([
            "-O3",
            "-std=c++17",
            "-ObjC++",
            "-fobjc-arc",
            "-c",
            "csrc/metal_nax.mm",
            "-o",
        ])
        .arg(&mtl_obj)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
        && Command::new("ar")
            .arg("rcs")
            .arg(&mtl_lib)
            .arg(&mtl_obj)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

    if mtl_ok {
        println!("cargo::rustc-cfg=jacobi_apple_metal4");
        println!("cargo::rustc-link-search=native={}", out_dir.display());
        println!("cargo::rustc-link-lib=static=jacobi_metal_nax");
        println!("cargo::rustc-link-lib=c++");
        println!("cargo::rustc-link-lib=framework=Foundation");
        println!("cargo::rustc-link-lib=framework=Metal");
    }
}
