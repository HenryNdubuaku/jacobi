#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use std::ffi::{c_int, c_long, c_void};

    use crate::ffi::{XlaFfiBuffer, XlaFfiCallFrame};
    use crate::runtime::Engine;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;
    const QOS_CLASS_USER_INTERACTIVE: c_long = 0x21;

    // SAFETY: Links Apple Accelerate's CBLAS `cblas_sgemm` (`$NEWLAPACK` ABI) on macOS arm64.
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        #[link_name = "cblas_sgemm$NEWLAPACK"]
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
    }

    // SAFETY: Standard libdispatch C entry points present in macOS libSystem.
    unsafe extern "C" {
        fn dispatch_get_global_queue(identifier: c_long, flags: usize) -> *mut c_void;
        fn dispatch_apply_f(
            iterations: usize,
            queue: *mut c_void,
            context: *mut c_void,
            work: unsafe extern "C" fn(*mut c_void, usize),
        );
    }

    struct GemmTask {
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        lda: usize,
        ldb: usize,
        ldc: usize,
        trans_a: bool,
        trans_b: bool,
        split_m: bool,
        chunks: usize,
    }

    // SAFETY: Called by `dispatch_apply_f` or `run_sgemm` with `ctx` pointing to a live `GemmTask`
    // and `idx < chunks`, each worker operating on a disjoint output slice.
    unsafe extern "C" fn gemm_worker(ctx: *mut c_void, idx: usize) {
        // SAFETY: `ctx` points to a live `GemmTask` stack-allocated in `run_sgemm` while
        // `dispatch_apply_f` synchronously joins all workers; each `idx < t.chunks` writes to
        // a disjoint row or column slice of `t.c` and reads valid bounds of `t.a` and `t.b`.
        unsafe {
            let t = &*(ctx as *const GemmTask);
            let op_a = if t.trans_a {
                CBLAS_TRANS
            } else {
                CBLAS_NO_TRANS
            };
            let op_b = if t.trans_b {
                CBLAS_TRANS
            } else {
                CBLAS_NO_TRANS
            };
            if t.split_m {
                let base = t.m / t.chunks;
                let rem = t.m % t.chunks;
                let start = idx * base + idx.min(rem);
                let len = base + usize::from(idx < rem);
                if len == 0 {
                    return;
                }
                let a_ptr = if t.trans_a {
                    t.a.add(start)
                } else {
                    t.a.add(start * t.lda)
                };
                let c_ptr = t.c.add(start * t.ldc);
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    op_a,
                    op_b,
                    len as c_int,
                    t.n as c_int,
                    t.k as c_int,
                    1.0,
                    a_ptr,
                    t.lda as c_int,
                    t.b,
                    t.ldb as c_int,
                    0.0,
                    c_ptr,
                    t.ldc as c_int,
                );
            } else {
                let base = t.n / t.chunks;
                let rem = t.n % t.chunks;
                let start = idx * base + idx.min(rem);
                let len = base + usize::from(idx < rem);
                if len == 0 {
                    return;
                }
                let b_ptr = if t.trans_b {
                    t.b.add(start * t.ldb)
                } else {
                    t.b.add(start)
                };
                let c_ptr = t.c.add(start);
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    op_a,
                    op_b,
                    t.m as c_int,
                    len as c_int,
                    t.k as c_int,
                    1.0,
                    t.a,
                    t.lda as c_int,
                    b_ptr,
                    t.ldb as c_int,
                    0.0,
                    c_ptr,
                    t.ldc as c_int,
                );
            }
        }
    }

    // SAFETY: Links the crate-compiled Apple SME2 SGEMM helper object built when `jacobi_apple_sme2` is enabled.
    #[cfg(jacobi_apple_sme2)]
    unsafe extern "C" {
        fn jacobi_sme2_sgemm(
            trans_a: c_int,
            trans_b: c_int,
            m: usize,
            n: usize,
            k: usize,
            a: *const f32,
            lda: usize,
            b: *const f32,
            ldb: usize,
            c: *mut f32,
            ldc: usize,
        ) -> c_int;
    }

    // SAFETY: Caller must pass a valid XLA FFI call frame for a 2D f32 GEMM (`a`, `b` -> `c`).
    unsafe fn run_sgemm(frame: *mut XlaFfiCallFrame, trans_a: bool, trans_b: bool) -> *mut c_void {
        // SAFETY: XLA invokes this registered FFI handler with a valid `XlaFfiCallFrame` containing
        // two 2D f32 input buffers (`a`, `b`) and one 2D f32 output buffer (`c`) with matching GEMM
        // dimensions; `dispatch_apply_f` blocks until all workers finish accessing `task`.
        unsafe {
            let f = &mut *frame;
            if f.handle_metadata(0) {
                return std::ptr::null_mut();
            }
            let a_buf = &*(*f.args.args.add(0) as *const XlaFfiBuffer);
            let b_buf = &*(*f.args.args.add(1) as *const XlaFfiBuffer);
            let c_buf = &*(*f.rets.rets.add(0) as *const XlaFfiBuffer);

            let a_dims = std::slice::from_raw_parts(a_buf.dims, a_buf.rank as usize);
            let b_dims = std::slice::from_raw_parts(b_buf.dims, b_buf.rank as usize);
            let c_dims = std::slice::from_raw_parts(c_buf.dims, c_buf.rank as usize);

            let m = c_dims[0] as usize;
            let n = c_dims[1] as usize;
            let k = if trans_a { a_dims[0] } else { a_dims[1] } as usize;
            let lda = a_dims[1] as usize;
            let ldb = b_dims[1] as usize;
            let ldc = c_dims[1] as usize;

            #[cfg(jacobi_apple_sme2)]
            {
                if jacobi_sme2_sgemm(
                    c_int::from(trans_a),
                    c_int::from(trans_b),
                    m,
                    n,
                    k,
                    a_buf.data as *const f32,
                    lda,
                    b_buf.data as *const f32,
                    ldb,
                    c_buf.data as *mut f32,
                    ldc,
                ) != 0
                {
                    return std::ptr::null_mut();
                }
            }

            let split_m = m >= n;
            let split_dim = if split_m { m } else { n };
            let chunks = (split_dim / 128).clamp(1, 8);

            let mut task = GemmTask {
                a: a_buf.data as *const f32,
                b: b_buf.data as *const f32,
                c: c_buf.data as *mut f32,
                m,
                n,
                k,
                lda,
                ldb,
                ldc,
                trans_a,
                trans_b,
                split_m,
                chunks,
            };

            if chunks <= 1 {
                gemm_worker(&mut task as *mut GemmTask as *mut c_void, 0);
            } else {
                let q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                dispatch_apply_f(
                    chunks,
                    q,
                    &mut task as *mut GemmTask as *mut c_void,
                    gemm_worker,
                );
            }
            std::ptr::null_mut()
        }
    }

    // SAFETY: Registered XLA FFI Host handler; XLA passes a valid `XlaFfiCallFrame`.
    unsafe extern "C" fn sgemm_nn(frame: *mut XlaFfiCallFrame) -> *mut c_void {
        // SAFETY: XLA passes a valid `XlaFfiCallFrame` conforming to the registered handler signature.
        unsafe { run_sgemm(frame, false, false) }
    }
    // SAFETY: Registered XLA FFI Host handler; XLA passes a valid `XlaFfiCallFrame`.
    unsafe extern "C" fn sgemm_nt(frame: *mut XlaFfiCallFrame) -> *mut c_void {
        // SAFETY: XLA passes a valid `XlaFfiCallFrame` conforming to the registered handler signature.
        unsafe { run_sgemm(frame, false, true) }
    }
    // SAFETY: Registered XLA FFI Host handler; XLA passes a valid `XlaFfiCallFrame`.
    unsafe extern "C" fn sgemm_tn(frame: *mut XlaFfiCallFrame) -> *mut c_void {
        // SAFETY: XLA passes a valid `XlaFfiCallFrame` conforming to the registered handler signature.
        unsafe { run_sgemm(frame, true, false) }
    }
    // SAFETY: Registered XLA FFI Host handler; XLA passes a valid `XlaFfiCallFrame`.
    unsafe extern "C" fn sgemm_tt(frame: *mut XlaFfiCallFrame) -> *mut c_void {
        // SAFETY: XLA passes a valid `XlaFfiCallFrame` conforming to the registered handler signature.
        unsafe { run_sgemm(frame, true, true) }
    }

    pub(crate) fn enabled() -> bool {
        !matches!(
            std::env::var("JACOBI_MACOS_ACCELERATE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    }

    pub(crate) fn register(engine: &Engine) -> bool {
        if !enabled() || !engine.has_ffi() {
            return false;
        }
        engine
            .register_ffi_handler_for_platform(
                "jacobi$sgemm_nn",
                "Host",
                sgemm_nn as *mut c_void,
                0,
            )
            .is_ok()
            && engine
                .register_ffi_handler_for_platform(
                    "jacobi$sgemm_nt",
                    "Host",
                    sgemm_nt as *mut c_void,
                    0,
                )
                .is_ok()
            && engine
                .register_ffi_handler_for_platform(
                    "jacobi$sgemm_tn",
                    "Host",
                    sgemm_tn as *mut c_void,
                    0,
                )
                .is_ok()
            && engine
                .register_ffi_handler_for_platform(
                    "jacobi$sgemm_tt",
                    "Host",
                    sgemm_tt as *mut c_void,
                    0,
                )
                .is_ok()
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod imp {
    use crate::runtime::Engine;

    pub(crate) fn enabled() -> bool {
        false
    }

    pub(crate) fn register(_engine: &Engine) -> bool {
        false
    }
}

pub(crate) use imp::{enabled, register};
