//! Native Metal 4 NAX fast-path compiler and single-command-buffer executor for Apple Silicon.
//!
//! When running on macOS arm64 with Metal 4 support (`MTLLanguageVersion4_0` +
//! `mpp::tensor_ops::matmul2d` Neural Accelerators), eligible SSA graphs are compiled directly
//! into fused Metal Shading Language 4.0 kernels and executed in a single `MTLCommandBuffer`
//! with zero intermediate host synchronization. Any graph using unsupported ops, dtypes, or
//! `Precision::Highest` seamlessly falls back to the PJRT Metal backend.

#[cfg(jacobi_apple_metal4)]
mod imp {
    use std::collections::{HashMap, HashSet};
    use std::ffi::{CString, c_char, c_int, c_void};

    use crate::backend::pjrt::Buffer;
    use crate::error::{Error, Result};
    use crate::ir::graph::{Dtype, Node, OpKind, Precision, Val};
    use crate::runtime::Engine;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct JacobiMetalDispatch {
        fn_idx: u32,
        num_bufs: u32,
        buf_indices: [u32; 16],
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
        params: [u32; 8],
        num_params: u32,
    }

    impl JacobiMetalDispatch {
        fn new(fn_idx: u32) -> Self {
            Self {
                fn_idx,
                num_bufs: 0,
                buf_indices: [0; 16],
                grid_x: 1,
                grid_y: 1,
                grid_z: 1,
                tg_x: 1,
                tg_y: 1,
                tg_z: 1,
                params: [0; 8],
                num_params: 0,
            }
        }
    }

    unsafe extern "C" {
        fn jacobi_metal4_available() -> c_int;
        fn jacobi_metal_compile(
            msl_src: *const c_char,
            fn_names: *const *const c_char,
            num_fns: u32,
            buf_sizes: *const usize,
            num_bufs: u32,
        ) -> *mut c_void;
        fn jacobi_metal_buf_ptr(prog: *mut c_void, buf_idx: u32) -> *mut c_void;
        fn jacobi_metal_execute(
            prog: *mut c_void,
            ops: *const JacobiMetalDispatch,
            num_ops: usize,
        ) -> c_int;
        fn jacobi_metal_free(prog: *mut c_void);
    }

    // Built-in kernel indices (always first in fn_names).
    const FN_NAX_NN: u32 = 0;
    const FN_NAX_NT: u32 = 1;
    const FN_NAX_TN: u32 = 2;
    const FN_NAX_TT: u32 = 3;
    const FN_SMALL_GEMV: u32 = 4;
    const FN_SMALL_GEMM2D: u32 = 5;
    const FN_REDUCE_OUTER_ADD: u32 = 6;
    const FN_REDUCE_INNER_ADD: u32 = 7;
    const FN_REDUCE_ALL_ADD: u32 = 8;
    const FN_REDUCE_ALL_MAX: u32 = 9;
    const FN_REDUCE_ALL_MIN: u32 = 10;
    const FN_COPY_U32: u32 = 11;
    const FN_GEMV_TN_COL: u32 = 12;
    const FN_GEMV_TN_ROW: u32 = 13;
    const FN_GEMV_NN_COL4: u32 = 14;
    const BUILTIN_FN_NAMES: [&str; 15] = [
        "nax_nn",
        "nax_nt",
        "nax_tn",
        "nax_tt",
        "small_gemv_f32",
        "small_gemm2d_f32",
        "reduce_outer_add_f32",
        "reduce_inner_add_f32",
        "reduce_all_add_f32",
        "reduce_all_max_f32",
        "reduce_all_min_f32",
        "copy_u32",
        "gemv_tn_col_f32",
        "gemv_tn_row_f32",
        "gemv_nn_col4_f32",
    ];

    const MSL_PRELUDE: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct GemmDims { uint M; uint N; uint K; uint lda; uint ldb; uint ldc; uint ta; uint tb; };

template<bool TA, bool TB>
inline void nax_direct_impl(
    device float* A, device float* B, device float* C,
    constant GemmDims& d, uint2 tgid)
{
    constexpr int BM = 128, BN = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, TA, TB, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A, dextents<int32_t, 2>(d.lda, TA ? d.K : d.M));
    auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B, dextents<int32_t, 2>(d.ldb, TB ? d.N : d.K));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C, dextents<int32_t, 2>(d.ldc, d.M));

    auto sA = tA.slice(TA ? int(tgid.y * BM) : 0, TA ? 0 : int(tgid.y * BM));
    auto sB = tB.slice(TB ? 0 : int(tgid.x * BN), TB ? int(tgid.x * BN) : 0);
    auto sC = tC.slice(int(tgid.x * BN), int(tgid.y * BM));

    auto cT = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, cT);
    cT.store(sC);
}

kernel void nax_nn(
    device float* A [[buffer(0)]], device float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]])
{
    nax_direct_impl<false, false>(A, B, C, d, g);
}

kernel void nax_nt(
    device float* A [[buffer(0)]], device float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]])
{
    nax_direct_impl<false, true>(A, B, C, d, g);
}

kernel void nax_tn(
    device float* A [[buffer(0)]], device float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]])
{
    nax_direct_impl<true, false>(A, B, C, d, g);
}

kernel void nax_tt(
    device float* A [[buffer(0)]], device float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]])
{
    nax_direct_impl<true, true>(A, B, C, d, g);
}

// One simdgroup (32 threads) per output (r, c) for skinny K-heavy GEMVs/GEMMs.
kernel void small_gemv_f32(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid.y, c = tgid.x;
    if (r >= d.M || c >= d.N) return;
    float acc = 0.0f;
    for (uint k = lane; k < d.K; k += 32) {
        float va = d.ta ? A[k * d.lda + r] : A[r * d.lda + k];
        float vb = d.tb ? B[c * d.ldb + k] : B[k * d.ldb + c];
        acc += va * vb;
    }
    acc = simd_sum(acc);
    if (lane == 0) C[r * d.ldc + c] = acc;
}

kernel void small_gemm2d_f32(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x, r = gid.y;
    if (r >= d.M || c >= d.N) return;
    float acc = 0.0f;
    for (uint k = 0; k < d.K; k++) {
        float va = d.ta ? A[k * d.lda + r] : A[r * d.lda + k];
        float vb = d.tb ? B[c * d.ldb + k] : B[k * d.ldb + c];
        acc += va * vb;
    }
    C[r * d.ldc + c] = acc;
}

// Coalesced outer-axis sum reduction: [R, C] -> [C] (tg = (32, 16, 1), grid = ((C+31)/32, 1, 1)).
kernel void reduce_outer_add_f32(
    device const float* X [[buffer(0)]], device const float* Init [[buffer(1)]],
    device float* Out [[buffer(2)]], constant uint2& rc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]])
{
    uint col = tgid.x * 32 + lid.x;
    uint R = rc.x, C = rc.y;
    float acc = 0.0f;
    if (col < C) {
        uint r = lid.y;
        for (; r + 48 < R; r += 64) {
            acc += X[r * C + col] + X[(r + 16) * C + col] + X[(r + 32) * C + col] + X[(r + 48) * C + col];
        }
        for (; r < R; r += 16) {
            acc += X[r * C + col];
        }
    }
    threadgroup float sh[16][32];
    sh[lid.y][lid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0 && col < C) {
        float s = Init[0];
        for (uint i = 0; i < 16; i++) s += sh[i][lid.x];
        Out[col] = s;
    }
}

// Coalesced inner-axis sum reduction: [M, K] -> [M] (tg = (256, 1, 1), grid = (M, 1, 1)).
kernel void reduce_inner_add_f32(
    device const float* X [[buffer(0)]], device const float* Init [[buffer(1)]],
    device float* Out [[buffer(2)]], constant uint2& mk [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid;
    uint M = mk.x, K = mk.y;
    if (row >= M) return;
    float acc = 0.0f;
    uint base = row * K;
    for (uint k = tid; k < K; k += 256) acc += X[base + k];
    acc = simd_sum(acc);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = Init[0];
        for (uint i = 0; i < 8; i++) s += sh[i];
        Out[row] = s;
    }
}

// Full-tensor scalar reductions (tg = (256, 1, 1), grid = (1, 1, 1)).
kernel void reduce_all_add_f32(
    device const float* X [[buffer(0)]], device const float* Init [[buffer(1)]],
    device float* Out [[buffer(2)]], constant uint& N [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float acc = 0.0f;
    for (uint i = tid; i < N; i += 256) acc += X[i];
    acc = simd_sum(acc);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = Init[0];
        for (uint i = 0; i < 8; i++) s += sh[i];
        Out[0] = s;
    }
}

kernel void reduce_all_max_f32(
    device const float* X [[buffer(0)]], device const float* Init [[buffer(1)]],
    device float* Out [[buffer(2)]], constant uint& N [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float acc = Init[0];
    for (uint i = tid; i < N; i += 256) acc = max(acc, X[i]);
    acc = simd_max(acc);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = Init[0];
        for (uint i = 0; i < 8; i++) s = max(s, sh[i]);
        Out[0] = s;
    }
}

kernel void reduce_all_min_f32(
    device const float* X [[buffer(0)]], device const float* Init [[buffer(1)]],
    device float* Out [[buffer(2)]], constant uint& N [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float acc = Init[0];
    for (uint i = tid; i < N; i += 256) acc = min(acc, X[i]);
    acc = simd_min(acc);
    threadgroup float sh[8];
    if (lane == 0) sh[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = Init[0];
        for (uint i = 0; i < 8; i++) s = min(s, sh[i]);
        Out[0] = s;
    }
}

kernel void copy_u32(
    device const uint* Src [[buffer(0)]], device uint* Dst [[buffer(1)]],
    constant uint& N [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (gid < N) Dst[gid] = Src[gid];
}

// Coalesced A^T @ b where A is [K, M], b is [K, 1], out is [M, 1].
// tg = (32, 16, 1), grid = ((M + 31) / 32, 1, 1).
kernel void gemv_tn_col_f32(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]])
{
    uint m = tgid.x * 32 + lid.x;
    float acc = 0.0f;
    if (m < d.M) {
        for (uint k = lid.y; k < d.K; k += 16) {
            acc += A[k * d.lda + m] * B[k];
        }
    }
    threadgroup float sh[16][32];
    sh[lid.y][lid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0 && m < d.M) {
        float s = 0.0f;
        for (uint i = 0; i < 16; i++) s += sh[i][lid.x];
        C[m] = s;
    }
}

// Coalesced a^T @ B where a is [K, 1], B is [K, N], out is [1, N].
// tg = (32, 16, 1), grid = ((N + 31) / 32, 1, 1).
kernel void gemv_tn_row_f32(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]])
{
    uint n = tgid.x * 32 + lid.x;
    float acc = 0.0f;
    if (n < d.N) {
        for (uint k = lid.y; k < d.K; k += 16) {
            acc += A[k] * B[k * d.ldb + n];
        }
    }
    threadgroup float sh[16][32];
    sh[lid.y][lid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0 && n < d.N) {
        float s = 0.0f;
        for (uint i = 0; i < 16; i++) s += sh[i][lid.x];
        C[n] = s;
    }
}

// Vectorized float4 A @ b where A is [M, K] (K % 4 == 0), b is [K, 1], out is [M, 1].
// 1 simdgroup (32 threads) per row, grid = (1, M, 1), tg = (32, 1, 1).
kernel void gemv_nn_col4_f32(
    device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]], constant GemmDims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid.y;
    if (r >= d.M) return;
    uint k4 = d.K >> 2;
    device const float4* a4 = (device const float4*)(A + r * d.lda);
    device const float4* b4 = (device const float4*)B;
    float4 acc = float4(0.0f);
    for (uint k = lane; k < k4; k += 32) {
        acc = fma(a4[k], b4[k], acc);
    }
    float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (lane == 0) C[r] = s;
}
"#;

    pub(crate) struct MetalExecutable {
        prog: *mut c_void,
        ops: Vec<JacobiMetalDispatch>,
        param_bufs: Vec<(u32, usize, Dtype)>,
        out_bufs: Vec<(u32, Vec<usize>, Dtype)>,
    }

    impl Drop for MetalExecutable {
        fn drop(&mut self) {
            if !self.prog.is_null() {
                unsafe { jacobi_metal_free(self.prog) };
                self.prog = std::ptr::null_mut();
            }
        }
    }

    fn numel(shape: &[usize]) -> usize {
        shape.iter().product::<usize>().max(1)
    }

    fn byte_len(shape: &[usize], dtype: Dtype) -> usize {
        numel(shape) * dtype.byte_size()
    }

    fn msl_type(dtype: Dtype) -> Option<&'static str> {
        match dtype {
            Dtype::F32 => Some("float"),
            Dtype::I32 => Some("int"),
            Dtype::I64 => Some("long"),
            Dtype::I1 => Some("uchar"),
            _ => None,
        }
    }

    fn msl_literal(v: f64, dtype: Dtype) -> String {
        match dtype {
            Dtype::F32 => {
                let f = v as f32;
                if f.is_infinite() {
                    if f.is_sign_positive() {
                        "INFINITY".into()
                    } else {
                        "(-INFINITY)".into()
                    }
                } else if f.is_nan() {
                    "NAN".into()
                } else {
                    format!("as_type<float>(0x{:08x}u)", f.to_bits())
                }
            }
            Dtype::I32 => format!("({})", v as i32),
            Dtype::I64 => format!("({}L)", v as i64),
            Dtype::I1 => format!("uchar({})", if v != 0.0 { 1 } else { 0 }),
            _ => unreachable!(),
        }
    }

    fn resolve_alias(mut id: usize, nodes: &[Node]) -> usize {
        loop {
            match &nodes[id].kind {
                OpKind::Barrier | OpKind::OptBarrier | OpKind::StopGrad => {
                    id = nodes[id].inputs[0];
                }
                _ => return id,
            }
        }
    }

    fn compute_live(nodes: &[Node], outputs: &[Val]) -> Vec<bool> {
        let mut live = vec![false; nodes.len()];
        let mut stack: Vec<usize> = outputs.iter().map(|v| v.id).collect();
        while let Some(id) = stack.pop() {
            if id >= nodes.len() || live[id] {
                continue;
            }
            live[id] = true;
            let node = &nodes[id];
            for &inp in &node.inputs {
                stack.push(inp);
            }
            if let OpKind::While {
                iter_args,
                results,
                limit,
                cond,
                ..
            } = &node.kind
            {
                for &ia in iter_args {
                    stack.push(ia);
                }
                for &r in results {
                    stack.push(r);
                }
                if let Some((_, cv)) = cond {
                    stack.push(*cv);
                } else {
                    stack.push(*limit);
                }
            }
        }
        live
    }

    fn is_supported_dtype(dt: Dtype) -> bool {
        matches!(dt, Dtype::F32 | Dtype::I32 | Dtype::I64 | Dtype::I1)
    }

    fn is_supported_ewise(name: &str) -> bool {
        matches!(
            name,
            "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum" | "power"
        )
    }

    fn is_supported_unary(name: &str) -> bool {
        matches!(
            name,
            "tanh"
                | "sine"
                | "cosine"
                | "exponential"
                | "log"
                | "negate"
                | "sqrt"
                | "rsqrt"
                | "abs"
                | "logistic"
                | "floor"
                | "ceil"
        )
    }

    fn is_supported_compare(dir: &str) -> bool {
        matches!(dir, "EQ" | "NE" | "LT" | "LE" | "GT" | "GE")
    }

    fn extract_fixed_loop_trips(node: &Node, nodes: &[Node]) -> Option<(i64, usize, Dtype)> {
        let OpKind::While {
            iter_args,
            results,
            limit,
            cond,
            ..
        } = &node.kind
        else {
            return None;
        };
        if cond.is_some() || iter_args.is_empty() || node.inputs.len() != iter_args.len() {
            return None;
        }
        let init_c = resolve_alias(node.inputs[0], nodes);
        let lim_c = resolve_alias(*limit, nodes);
        let (OpKind::Constant(start_f), OpKind::Constant(end_f)) =
            (&nodes[init_c].kind, &nodes[lim_c].kind)
        else {
            return None;
        };
        let ctr_dt = nodes[iter_args[0]].dtype;
        if !matches!(ctr_dt, Dtype::I32 | Dtype::I64) || !nodes[iter_args[0]].shape.is_empty() {
            return None;
        }
        // Verify results[0] is iter_args[0] + 1.
        let r0 = resolve_alias(results[0], nodes);
        let OpKind::Ewise(op) = &nodes[r0].kind else {
            return None;
        };
        if op != "add" {
            return None;
        }
        let a = resolve_alias(nodes[r0].inputs[0], nodes);
        let b = resolve_alias(nodes[r0].inputs[1], nodes);
        let ok_inc = (a == iter_args[0]
            && matches!(nodes[b].kind, OpKind::Constant(v) if (v - 1.0).abs() < 1e-9))
            || (b == iter_args[0]
                && matches!(nodes[a].kind, OpKind::Constant(v) if (v - 1.0).abs() < 1e-9));
        if !ok_inc {
            return None;
        }
        let start = *start_f as i64;
        let end = *end_f as i64;
        let trips = (end - start).max(0) as usize;
        // Cap unrolled dispatch table to avoid gigantic command buffers.
        if trips > 5000 {
            return None;
        }
        Some((start, trips, ctr_dt))
    }

    fn check_supported_reduce(node: &Node, nodes: &[Node]) -> bool {
        let OpKind::Reduce(reducer, axes) = &node.kind else {
            return false;
        };
        let x = &nodes[resolve_alias(node.inputs[0], nodes)];
        if x.dtype != Dtype::F32 || node.dtype != Dtype::F32 {
            return false;
        }
        let rank = x.shape.len();
        if axes.len() == rank && matches!(reducer.as_str(), "add" | "maximum" | "minimum") {
            return true;
        }
        if reducer == "add" && rank == 2 && axes.len() == 1 && (axes[0] == 0 || axes[0] == 1) {
            return true;
        }
        false
    }

    fn check_graph_eligible(nodes: &[Node], live: &[bool]) -> bool {
        let log = std::env::var_os("JACOBI_LOGS").is_some();
        for (id, node) in nodes.iter().enumerate() {
            if !live[id] {
                continue;
            }
            if !matches!(node.kind, OpKind::While { .. }) && !is_supported_dtype(node.dtype) {
                if log {
                    eprintln!("metal4 reject node {id}: dtype {:?}", node.dtype);
                }
                return false;
            }
            match &node.kind {
                OpKind::Input
                | OpKind::IterArg
                | OpKind::Proj(_)
                | OpKind::Barrier
                | OpKind::OptBarrier
                | OpKind::StopGrad
                | OpKind::Constant(_)
                | OpKind::Iota
                | OpKind::Broadcast(_)
                | OpKind::Reshape
                | OpKind::Transpose(_)
                | OpKind::Convert
                | OpKind::Select => {}
                OpKind::DenseConst(_) => {
                    if !is_supported_dtype(node.dtype) {
                        return false;
                    }
                }
                OpKind::Ewise(name) => {
                    if !is_supported_ewise(name) {
                        if log {
                            eprintln!("metal4 reject node {id}: ewise {name}");
                        }
                        return false;
                    }
                }
                OpKind::Unary(name) => {
                    if !is_supported_unary(name) || node.dtype != Dtype::F32 {
                        if log {
                            eprintln!("metal4 reject node {id}: unary {name}");
                        }
                        return false;
                    }
                }
                OpKind::Compare(dir) => {
                    if !is_supported_compare(dir) {
                        return false;
                    }
                }
                OpKind::Reduce(_, _) => {
                    if !check_supported_reduce(node, nodes) {
                        if log {
                            eprintln!(
                                "metal4 reject node {id}: reduce {:?} on {:?}",
                                node.kind, nodes[node.inputs[0]].shape
                            );
                        }
                        return false;
                    }
                }
                OpKind::Dot(lb, rb, lc, rc, prec) => {
                    if *prec == Precision::Highest {
                        return false;
                    }
                    let lhs = &nodes[resolve_alias(node.inputs[0], nodes)];
                    let rhs = &nodes[resolve_alias(node.inputs[1], nodes)];
                    if !lb.is_empty()
                        || !rb.is_empty()
                        || lc.len() != 1
                        || rc.len() != 1
                        || lhs.shape.len() != 2
                        || rhs.shape.len() != 2
                        || node.shape.len() != 2
                        || lhs.dtype != Dtype::F32
                        || rhs.dtype != Dtype::F32
                        || node.dtype != Dtype::F32
                    {
                        if log {
                            eprintln!(
                                "metal4 reject node {id}: dot {:?} x {:?}",
                                lhs.shape, rhs.shape
                            );
                        }
                        return false;
                    }
                }
                OpKind::While { .. } => {
                    if extract_fixed_loop_trips(node, nodes).is_none() {
                        if log {
                            eprintln!("metal4 reject node {id}: while");
                        }
                        return false;
                    }
                }
                other => {
                    if log {
                        eprintln!("metal4 reject node {id}: {:?}", other);
                    }
                    return false;
                }
            }
        }
        true
    }

    fn is_fusible_op(node: &Node) -> bool {
        matches!(
            node.kind,
            OpKind::Constant(_)
                | OpKind::Iota
                | OpKind::Broadcast(_)
                | OpKind::Reshape
                | OpKind::Transpose(_)
                | OpKind::Ewise(_)
                | OpKind::Unary(_)
                | OpKind::Convert
                | OpKind::Compare(_)
                | OpKind::Select
        )
    }

    fn is_cheap_view(node: &Node) -> bool {
        matches!(
            node.kind,
            OpKind::Constant(_) | OpKind::Broadcast(_) | OpKind::Reshape | OpKind::Iota
        )
    }

    struct Builder<'a> {
        nodes: &'a [Node],
        live: &'a [bool],
        buf_sizes: Vec<usize>,
        init_bytes: Vec<(u32, Vec<u8>)>,
        fn_names: Vec<String>,
        kernel_src: String,
        kernel_dedup: HashMap<String, u32>,
        ops: Vec<JacobiMetalDispatch>,
    }

    impl<'a> Builder<'a> {
        fn new(nodes: &'a [Node], live: &'a [bool]) -> Self {
            Self {
                nodes,
                live,
                buf_sizes: Vec::new(),
                init_bytes: Vec::new(),
                fn_names: BUILTIN_FN_NAMES.iter().map(|s| (*s).to_string()).collect(),
                kernel_src: MSL_PRELUDE.to_string(),
                kernel_dedup: HashMap::new(),
                ops: Vec::new(),
            }
        }

        fn alloc_buf(&mut self, bytes: usize) -> u32 {
            let idx = self.buf_sizes.len() as u32;
            self.buf_sizes.push(bytes.max(16));
            idx
        }

        fn alloc_const_buf(&mut self, data: Vec<u8>) -> u32 {
            let idx = self.alloc_buf(data.len());
            self.init_bytes.push((idx, data));
            idx
        }

        fn emit_copy(&mut self, src: u32, dst: u32, bytes: usize) {
            if src == dst {
                return;
            }
            let words = bytes.div_ceil(4);
            let mut d = JacobiMetalDispatch::new(FN_COPY_U32);
            d.num_bufs = 2;
            d.buf_indices[0] = src;
            d.buf_indices[1] = dst;
            d.num_params = 1;
            d.params[0] = words as u32;
            d.tg_x = 256;
            d.grid_x = words.div_ceil(256).max(1) as u32;
            self.ops.push(d);
        }

        fn emit_dot(&mut self, id: usize, lhs_buf: u32, rhs_buf: u32, out_buf: u32) {
            let node = &self.nodes[id];
            let OpKind::Dot(_, _, lc, rc, _) = &node.kind else {
                unreachable!()
            };
            let lhs = &self.nodes[resolve_alias(node.inputs[0], self.nodes)];
            let rhs = &self.nodes[resolve_alias(node.inputs[1], self.nodes)];
            let m = node.shape[0];
            let n = node.shape[1];
            let k = lhs.shape[lc[0]];
            let ta = lc[0] == 0;
            let tb = rc[0] == 1;
            let lda = lhs.shape[1];
            let ldb = rhs.shape[1];
            let ldc = n;

            let use_nax = m >= 64 && n >= 64 && k >= 32;
            let mut d = if use_nax {
                let fn_idx = match (ta, tb) {
                    (false, false) => FN_NAX_NN,
                    (false, true) => FN_NAX_NT,
                    (true, false) => FN_NAX_TN,
                    (true, true) => FN_NAX_TT,
                };
                let mut d = JacobiMetalDispatch::new(fn_idx);
                d.grid_x = n.div_ceil(64) as u32;
                d.grid_y = m.div_ceil(128) as u32;
                d.tg_x = 128;
                d
            } else if ta && !tb && n == 1 && k >= 32 {
                let mut d = JacobiMetalDispatch::new(FN_GEMV_TN_COL);
                d.grid_x = m.div_ceil(32).max(1) as u32;
                d.tg_x = 32;
                d.tg_y = 16;
                d
            } else if ta && !tb && m == 1 && k >= 32 {
                let mut d = JacobiMetalDispatch::new(FN_GEMV_TN_ROW);
                d.grid_x = n.div_ceil(32).max(1) as u32;
                d.tg_x = 32;
                d.tg_y = 16;
                d
            } else if !ta && !tb && n == 1 && k >= 64 && (k & 3) == 0 && (lda & 3) == 0 {
                let mut d = JacobiMetalDispatch::new(FN_GEMV_NN_COL4);
                d.grid_x = 1;
                d.grid_y = m as u32;
                d.tg_x = 32;
                d
            } else if k >= 64 && (m <= 16 || n <= 16) {
                let mut d = JacobiMetalDispatch::new(FN_SMALL_GEMV);
                d.grid_x = n as u32;
                d.grid_y = m as u32;
                d.tg_x = 32;
                d
            } else {
                let mut d = JacobiMetalDispatch::new(FN_SMALL_GEMM2D);
                d.grid_x = n.div_ceil(16).max(1) as u32;
                d.grid_y = m.div_ceil(16).max(1) as u32;
                d.tg_x = 16;
                d.tg_y = 16;
                d
            };
            d.num_bufs = 3;
            d.buf_indices[0] = lhs_buf;
            d.buf_indices[1] = rhs_buf;
            d.buf_indices[2] = out_buf;
            d.num_params = 8;
            d.params = [
                m as u32,
                n as u32,
                k as u32,
                lda as u32,
                ldb as u32,
                ldc as u32,
                u32::from(ta),
                u32::from(tb),
            ];
            self.ops.push(d);
        }

        fn emit_reduce(&mut self, id: usize, x_buf: u32, init_buf: u32, out_buf: u32) {
            let node = &self.nodes[id];
            let OpKind::Reduce(reducer, axes) = &node.kind else {
                unreachable!()
            };
            let x = &self.nodes[resolve_alias(node.inputs[0], self.nodes)];
            let rank = x.shape.len();
            if axes.len() == rank {
                let fn_idx = match reducer.as_str() {
                    "add" => FN_REDUCE_ALL_ADD,
                    "maximum" => FN_REDUCE_ALL_MAX,
                    "minimum" => FN_REDUCE_ALL_MIN,
                    _ => unreachable!(),
                };
                let mut d = JacobiMetalDispatch::new(fn_idx);
                d.num_bufs = 3;
                d.buf_indices[0] = x_buf;
                d.buf_indices[1] = init_buf;
                d.buf_indices[2] = out_buf;
                d.num_params = 1;
                d.params[0] = numel(&x.shape) as u32;
                d.grid_x = 1;
                d.tg_x = 256;
                self.ops.push(d);
            } else if rank == 2 && axes == &[0] {
                let r = x.shape[0];
                let c = x.shape[1];
                let mut d = JacobiMetalDispatch::new(FN_REDUCE_OUTER_ADD);
                d.num_bufs = 3;
                d.buf_indices[0] = x_buf;
                d.buf_indices[1] = init_buf;
                d.buf_indices[2] = out_buf;
                d.num_params = 2;
                d.params[0] = r as u32;
                d.params[1] = c as u32;
                d.grid_x = c.div_ceil(32).max(1) as u32;
                d.tg_x = 32;
                d.tg_y = 16;
                self.ops.push(d);
            } else if rank == 2 && axes == &[1] {
                let m = x.shape[0];
                let k = x.shape[1];
                let mut d = JacobiMetalDispatch::new(FN_REDUCE_INNER_ADD);
                d.num_bufs = 3;
                d.buf_indices[0] = x_buf;
                d.buf_indices[1] = init_buf;
                d.buf_indices[2] = out_buf;
                d.num_params = 2;
                d.params[0] = m as u32;
                d.params[1] = k as u32;
                d.grid_x = m.max(1) as u32;
                d.tg_x = 256;
                self.ops.push(d);
            }
        }

        /// Emit a single fused MSL elementwise kernel for `root_id`, reading any already-materialized
        /// buffers in `node_bufs` and inlining all upstream non-materialized fusible ops.
        fn emit_fused_ewise(
            &mut self,
            root_id: usize,
            node_bufs: &HashMap<usize, u32>,
            out_buf: u32,
        ) -> Option<()> {
            let root = &self.nodes[root_id];
            let out_n = numel(&root.shape);
            let out_ty = msl_type(root.dtype)?;

            let mut input_nodes: Vec<usize> = Vec::new();
            let mut input_slot: HashMap<usize, usize> = HashMap::new();
            let mut stmts = String::new();
            let mut memo: HashMap<(usize, String), String> = HashMap::new();
            let mut tmp_counter: usize = 0;

            fn strides(shape: &[usize]) -> Vec<usize> {
                let mut st = vec![1usize; shape.len()];
                for i in (0..shape.len().saturating_sub(1)).rev() {
                    st[i] = st[i + 1] * shape[i + 1];
                }
                st
            }

            #[allow(clippy::too_many_arguments)]
            fn emit_val(
                nid: usize,
                idx_expr: &str,
                is_root: bool,
                nodes: &[Node],
                node_bufs: &HashMap<usize, u32>,
                input_nodes: &mut Vec<usize>,
                input_slot: &mut HashMap<usize, usize>,
                stmts: &mut String,
                memo: &mut HashMap<(usize, String), String>,
                tmp_counter: &mut usize,
            ) -> Option<String> {
                let id = resolve_alias(nid, nodes);
                let key = (id, idx_expr.to_string());
                if let Some(v) = memo.get(&key) {
                    return Some(v.clone());
                }
                let node = &nodes[id];
                let ty = msl_type(node.dtype)?;

                // If materialized (and not the root being computed), read from its input buffer!
                if !is_root && node_bufs.contains_key(&id) {
                    let slot = if let Some(&s) = input_slot.get(&id) {
                        s
                    } else {
                        if input_nodes.len() >= 14 {
                            return None;
                        }
                        let s = input_nodes.len();
                        input_nodes.push(id);
                        input_slot.insert(id, s);
                        s
                    };
                    let var = format!("v{}", *tmp_counter);
                    *tmp_counter += 1;
                    let read_idx = if numel(&node.shape) == 1 {
                        "0u"
                    } else {
                        idx_expr
                    };
                    stmts.push_str(&format!("    {ty} {var} = in{slot}[{read_idx}];\n"));
                    memo.insert(key, var.clone());
                    return Some(var);
                }

                let expr = match &node.kind {
                    OpKind::Constant(c) => msl_literal(*c, node.dtype),
                    OpKind::Iota => {
                        let st = strides(&node.shape);
                        let c0 = if st.is_empty() || st[0] == 1 {
                            idx_expr.to_string()
                        } else {
                            format!("(({idx_expr}) / {}u)", st[0])
                        };
                        format!("{ty}({c0})")
                    }
                    OpKind::Reshape => {
                        let src = resolve_alias(node.inputs[0], nodes);
                        let v = emit_val(
                            src,
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        memo.insert(key, v.clone());
                        return Some(v);
                    }
                    OpKind::Broadcast(dims) => {
                        let src = resolve_alias(node.inputs[0], nodes);
                        let src_shape = &nodes[src].shape;
                        let src_idx = if numel(src_shape) == 1 {
                            "0u".to_string()
                        } else if dims.len() == 1
                            && node.shape.len() == 2
                            && dims[0] == 1
                            && src_shape[0] == node.shape[1]
                        {
                            format!("(({idx_expr}) % {}u)", node.shape[1])
                        } else if dims.len() == 1
                            && node.shape.len() == 2
                            && dims[0] == 0
                            && src_shape[0] == node.shape[0]
                        {
                            format!("(({idx_expr}) / {}u)", node.shape[1])
                        } else {
                            let ost = strides(&node.shape);
                            let ist = strides(src_shape);
                            let mut parts = Vec::new();
                            for (j, &od) in dims.iter().enumerate() {
                                if src_shape[j] > 1 {
                                    let coord = format!(
                                        "((({idx_expr}) / {}u) % {}u)",
                                        ost[od], node.shape[od]
                                    );
                                    if ist[j] == 1 {
                                        parts.push(coord);
                                    } else {
                                        parts.push(format!("({coord} * {}u)", ist[j]));
                                    }
                                }
                            }
                            if parts.is_empty() {
                                "0u".to_string()
                            } else {
                                let iv = format!("i{}", *tmp_counter);
                                *tmp_counter += 1;
                                stmts
                                    .push_str(&format!("    uint {iv} = {};\n", parts.join(" + ")));
                                iv
                            }
                        };
                        let v = emit_val(
                            src,
                            &src_idx,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        memo.insert(key, v.clone());
                        return Some(v);
                    }
                    OpKind::Transpose(perm) => {
                        let src = resolve_alias(node.inputs[0], nodes);
                        let src_shape = &nodes[src].shape;
                        let ost = strides(&node.shape);
                        let ist = strides(src_shape);
                        let mut parts = Vec::new();
                        for (o, &in_axis) in perm.iter().enumerate() {
                            if node.shape[o] > 1 {
                                let coord =
                                    format!("((({idx_expr}) / {}u) % {}u)", ost[o], node.shape[o]);
                                if ist[in_axis] == 1 {
                                    parts.push(coord);
                                } else {
                                    parts.push(format!("({coord} * {}u)", ist[in_axis]));
                                }
                            }
                        }
                        let src_idx = if parts.is_empty() {
                            "0u".to_string()
                        } else {
                            let iv = format!("i{}", *tmp_counter);
                            *tmp_counter += 1;
                            stmts.push_str(&format!("    uint {iv} = {};\n", parts.join(" + ")));
                            iv
                        };
                        let v = emit_val(
                            src,
                            &src_idx,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        memo.insert(key, v.clone());
                        return Some(v);
                    }
                    OpKind::Ewise(name) => {
                        let a = emit_val(
                            node.inputs[0],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        let b = emit_val(
                            node.inputs[1],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        match name.as_str() {
                            "add" => format!("({a} + {b})"),
                            "subtract" => format!("({a} - {b})"),
                            "multiply" => format!("({a} * {b})"),
                            "divide" => format!("({a} / {b})"),
                            "maximum" => format!("max({a}, {b})"),
                            "minimum" => format!("min({a}, {b})"),
                            "power" => format!("pow({a}, {b})"),
                            _ => return None,
                        }
                    }
                    OpKind::Unary(name) => {
                        let a = emit_val(
                            node.inputs[0],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        match name.as_str() {
                            "tanh" => format!("tanh({a})"),
                            "sine" => format!("sin({a})"),
                            "cosine" => format!("cos({a})"),
                            "exponential" => format!("exp({a})"),
                            "log" => format!("log({a})"),
                            "negate" => format!("(-{a})"),
                            "sqrt" => format!("sqrt({a})"),
                            "rsqrt" => format!("rsqrt({a})"),
                            "abs" => format!("abs({a})"),
                            "logistic" => format!("(0.5f * tanh(0.5f * {a}) + 0.5f)"),
                            "floor" => format!("floor({a})"),
                            "ceil" => format!("ceil({a})"),
                            _ => return None,
                        }
                    }
                    OpKind::Convert => {
                        let a = emit_val(
                            node.inputs[0],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        match node.dtype {
                            Dtype::I1 => format!("uchar({a} != 0)"),
                            _ => format!("{ty}({a})"),
                        }
                    }
                    OpKind::Compare(dir) => {
                        let a = emit_val(
                            node.inputs[0],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        let b = emit_val(
                            node.inputs[1],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        let op = match dir.as_str() {
                            "EQ" => "==",
                            "NE" => "!=",
                            "LT" => "<",
                            "LE" => "<=",
                            "GT" => ">",
                            "GE" => ">=",
                            _ => return None,
                        };
                        format!("uchar(({a}) {op} ({b}))")
                    }
                    OpKind::Select => {
                        let p = emit_val(
                            node.inputs[0],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        let t = emit_val(
                            node.inputs[1],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        let f = emit_val(
                            node.inputs[2],
                            idx_expr,
                            false,
                            nodes,
                            node_bufs,
                            input_nodes,
                            input_slot,
                            stmts,
                            memo,
                            tmp_counter,
                        )?;
                        format!("(({p} != 0) ? {t} : {f})")
                    }
                    _ => return None,
                };
                let var = format!("v{}", *tmp_counter);
                *tmp_counter += 1;
                stmts.push_str(&format!("    {ty} {var} = {expr};\n"));
                memo.insert(key, var.clone());
                Some(var)
            }

            let vec4 = out_n >= 4096;
            let res_var = emit_val(
                root_id,
                if vec4 { "elem_idx" } else { "gid" },
                true,
                self.nodes,
                node_bufs,
                &mut input_nodes,
                &mut input_slot,
                &mut stmts,
                &mut memo,
                &mut tmp_counter,
            )?;

            // Build signature + body (deduplicated by exact kernel text).
            let mut sig_args = Vec::with_capacity(input_nodes.len() + 2);
            for (slot, &nid) in input_nodes.iter().enumerate() {
                let it = msl_type(self.nodes[nid].dtype)?;
                sig_args.push(format!("device const {it}* in{slot} [[buffer({slot})]]"));
            }
            let out_slot = input_nodes.len();
            sig_args.push(format!("device {out_ty}* out [[buffer({out_slot})]]"));
            sig_args.push("uint gid [[thread_position_in_grid]]".to_string());

            let body = if vec4 {
                format!(
                    "({})\n{{\n    uint base = gid * 4u;\n    if (base >= {out_n}u) return;\n    uint lim = min(base + 4u, {out_n}u);\n    for (uint elem_idx = base; elem_idx < lim; elem_idx++) {{\n{stmts}        out[elem_idx] = {res_var};\n    }}\n}}\n",
                    sig_args.join(", ")
                )
            } else {
                format!(
                    "({})\n{{\n    if (gid >= {out_n}u) return;\n{stmts}    out[gid] = {res_var};\n}}\n",
                    sig_args.join(", ")
                )
            };

            let fn_idx = if let Some(&idx) = self.kernel_dedup.get(&body) {
                idx
            } else {
                let idx = self.fn_names.len() as u32;
                let fname = format!("ewise_{idx}");
                self.kernel_src
                    .push_str(&format!("\nkernel void {fname}{body}"));
                self.fn_names.push(fname);
                self.kernel_dedup.insert(body, idx);
                idx
            };

            let mut d = JacobiMetalDispatch::new(fn_idx);
            d.num_bufs = (input_nodes.len() + 1) as u32;
            for (slot, &nid) in input_nodes.iter().enumerate() {
                d.buf_indices[slot] = *node_bufs.get(&nid)?;
            }
            d.buf_indices[input_nodes.len()] = out_buf;
            let threads = if vec4 { out_n.div_ceil(4) } else { out_n };
            d.tg_x = threads.clamp(1, 256) as u32;
            d.grid_x = threads.div_ceil(256).max(1) as u32;
            self.ops.push(d);
            Some(())
        }

        /// Plan and emit dispatches for a region `region_ids`, returning materialized buffers
        /// for every node needed by `required_outputs`.
        fn compile_region(
            &mut self,
            region_ids: &[usize],
            required_outputs: &[usize],
            node_bufs: &mut HashMap<usize, u32>,
            scratch_pool: &mut HashMap<usize, u32>,
            target_bufs: &HashMap<usize, u32>,
        ) -> Option<()> {
            // Count how many live consumers in this region read each node.
            let mut consumers: HashMap<usize, usize> = HashMap::new();
            let mut must_materialize: HashSet<usize> = HashSet::new();

            for &req in required_outputs {
                must_materialize.insert(resolve_alias(req, self.nodes));
            }
            for &id in region_ids {
                if !self.live[id] {
                    continue;
                }
                let node = &self.nodes[id];
                match &node.kind {
                    OpKind::Dot(..) | OpKind::Reduce(..) | OpKind::While { .. } => {
                        must_materialize.insert(id);
                        for &inp in &node.inputs {
                            must_materialize.insert(resolve_alias(inp, self.nodes));
                        }
                    }
                    OpKind::DenseConst(_) => {
                        must_materialize.insert(id);
                    }
                    _ => {
                        for &inp in &node.inputs {
                            let r = resolve_alias(inp, self.nodes);
                            *consumers.entry(r).or_insert(0) += 1;
                        }
                    }
                }
            }
            for (&nid, &cnt) in &consumers {
                if cnt > 1 && is_fusible_op(&self.nodes[nid]) && !is_cheap_view(&self.nodes[nid]) {
                    must_materialize.insert(nid);
                }
            }

            let alloc_out = |builder: &mut Self,
                             pool: &mut HashMap<usize, u32>,
                             id: usize,
                             node: &Node|
             -> u32 {
                if let Some(&tb) = target_bufs.get(&id) {
                    tb
                } else {
                    *pool
                        .entry(id)
                        .or_insert_with(|| builder.alloc_buf(byte_len(&node.shape, node.dtype)))
                }
            };

            for &id in region_ids {
                if !self.live[id] {
                    continue;
                }
                let node = &self.nodes[id];
                match &node.kind {
                    OpKind::Input
                    | OpKind::IterArg
                    | OpKind::Proj(_)
                    | OpKind::Barrier
                    | OpKind::OptBarrier
                    | OpKind::StopGrad => {}
                    OpKind::Constant(c)
                        if must_materialize.contains(&id) && target_bufs.get(&id).is_none() =>
                    {
                        // Static constant buffer (allocated once, zero GPU kernel dispatches!).
                        let b = *scratch_pool.entry(id).or_insert_with(|| {
                            let n = numel(&node.shape);
                            let mut bytes = Vec::with_capacity(n * node.dtype.byte_size());
                            match node.dtype {
                                Dtype::F32 => {
                                    let raw = (*c as f32).to_ne_bytes();
                                    for _ in 0..n {
                                        bytes.extend_from_slice(&raw);
                                    }
                                }
                                Dtype::I32 => {
                                    let raw = (*c as i32).to_ne_bytes();
                                    for _ in 0..n {
                                        bytes.extend_from_slice(&raw);
                                    }
                                }
                                Dtype::I64 => {
                                    let raw = (*c as i64).to_ne_bytes();
                                    for _ in 0..n {
                                        bytes.extend_from_slice(&raw);
                                    }
                                }
                                Dtype::I1 => {
                                    bytes.resize(n, u8::from(*c != 0.0));
                                }
                                _ => {}
                            }
                            self.alloc_const_buf(bytes)
                        });
                        node_bufs.insert(id, b);
                    }
                    OpKind::DenseConst(vals) => {
                        if let std::collections::hash_map::Entry::Vacant(e) = node_bufs.entry(id) {
                            let mut bytes = Vec::with_capacity(byte_len(&node.shape, node.dtype));
                            match node.dtype {
                                Dtype::F32 => {
                                    for &v in vals {
                                        bytes.extend_from_slice(&(v as f32).to_ne_bytes());
                                    }
                                }
                                Dtype::I32 => {
                                    for &v in vals {
                                        bytes.extend_from_slice(&(v as i32).to_ne_bytes());
                                    }
                                }
                                Dtype::I64 => {
                                    for &v in vals {
                                        bytes.extend_from_slice(&(v as i64).to_ne_bytes());
                                    }
                                }
                                Dtype::I1 => {
                                    for &v in vals {
                                        bytes.push(u8::from(v != 0.0));
                                    }
                                }
                                _ => return None,
                            }
                            let b = self.alloc_const_buf(bytes);
                            e.insert(b);
                        }
                    }
                    OpKind::Dot(..) => {
                        let lhs = resolve_alias(node.inputs[0], self.nodes);
                        let rhs = resolve_alias(node.inputs[1], self.nodes);
                        let lb = *node_bufs.get(&lhs)?;
                        let rb = *node_bufs.get(&rhs)?;
                        let ob = alloc_out(self, scratch_pool, id, node);
                        self.emit_dot(id, lb, rb, ob);
                        node_bufs.insert(id, ob);
                    }
                    OpKind::Reduce(..) => {
                        let x = resolve_alias(node.inputs[0], self.nodes);
                        let init = resolve_alias(node.inputs[1], self.nodes);
                        let xb = *node_bufs.get(&x)?;
                        let ib = *node_bufs.get(&init)?;
                        let ob = alloc_out(self, scratch_pool, id, node);
                        self.emit_reduce(id, xb, ib, ob);
                        node_bufs.insert(id, ob);
                    }
                    OpKind::While {
                        iter_args,
                        results,
                        body,
                        ..
                    } => {
                        let (start, trips, ctr_dt) = extract_fixed_loop_trips(node, self.nodes)?;
                        let encode_ctr = |val: i64| -> Vec<u8> {
                            if ctr_dt == Dtype::I64 {
                                val.to_ne_bytes().to_vec()
                            } else {
                                (val as i32).to_ne_bytes().to_vec()
                            }
                        };
                        let n_carry = iter_args.len();
                        let mut carry_a = vec![0u32; n_carry];
                        let mut carry_b = vec![0u32; n_carry];
                        let mut invariant = vec![false; n_carry];

                        // Allocate ping-pong buffers for each carried state (skip for loop-invariant inputs!).
                        for k in 0..n_carry {
                            let ia = iter_args[k];
                            let init_id = resolve_alias(node.inputs[k], self.nodes);
                            let res_id = resolve_alias(results[k], self.nodes);
                            let init_buf = *node_bufs.get(&init_id)?;
                            if res_id == ia {
                                invariant[k] = true;
                                carry_a[k] = init_buf;
                                carry_b[k] = init_buf;
                            } else {
                                let sz = byte_len(&self.nodes[ia].shape, self.nodes[ia].dtype);
                                carry_a[k] = self.alloc_buf(sz);
                                carry_b[k] = self.alloc_buf(sz);
                                self.emit_copy(init_buf, carry_a[k], sz);
                            }
                        }

                        // Pre-allocate shared scratch buffers reused across all loop iterations.
                        let mut body_scratch: HashMap<usize, u32> = HashMap::new();
                        // Pre-allocate counter constant buffers only if iter_args[0] is actually read in body.
                        let body_reads_counter = body.iter().any(|&bid| {
                            self.live[bid]
                                && bid != resolve_alias(results[0], self.nodes)
                                && self.nodes[bid]
                                    .inputs
                                    .iter()
                                    .any(|&i| resolve_alias(i, self.nodes) == iter_args[0])
                        });

                        let mut live_body_results = Vec::new();
                        for (k, &r) in results.iter().enumerate() {
                            if k == 0 && !body_reads_counter {
                                continue;
                            }
                            if !invariant[k] {
                                live_body_results.push(r);
                            }
                        }

                        for step in 0..trips {
                            let (src_carry, dst_carry) = if step % 2 == 0 {
                                (&carry_a, &carry_b)
                            } else {
                                (&carry_b, &carry_a)
                            };
                            let mut iter_bufs = node_bufs.clone();
                            for k in 0..n_carry {
                                iter_bufs.insert(iter_args[k], src_carry[k]);
                            }
                            if body_reads_counter {
                                let cb = self.alloc_const_buf(encode_ctr(start + step as i64));
                                iter_bufs.insert(iter_args[0], cb);
                            }

                            // Write body results directly into dst_carry[k] when unique (zero copy_u32!).
                            let mut body_targets: HashMap<usize, u32> = HashMap::new();
                            let mut seen_res: HashSet<usize> = HashSet::new();
                            let mut dup_res: HashSet<usize> = HashSet::new();
                            for (k, &r) in results.iter().enumerate() {
                                if invariant[k] || (k == 0 && !body_reads_counter) {
                                    continue;
                                }
                                let rid = resolve_alias(r, self.nodes);
                                if !seen_res.insert(rid) {
                                    dup_res.insert(rid);
                                }
                            }
                            for (k, &r) in results.iter().enumerate() {
                                if invariant[k] || (k == 0 && !body_reads_counter) {
                                    continue;
                                }
                                let rid = resolve_alias(r, self.nodes);
                                if !dup_res.contains(&rid) && !iter_bufs.contains_key(&rid) {
                                    body_targets.insert(rid, dst_carry[k]);
                                }
                            }

                            self.compile_region(
                                body,
                                &live_body_results,
                                &mut iter_bufs,
                                &mut body_scratch,
                                &body_targets,
                            )?;

                            // Copy only if a body result was not written directly into dst_carry[k].
                            for k in 0..n_carry {
                                if invariant[k] || (k == 0 && !body_reads_counter) {
                                    continue;
                                }
                                let r_id = resolve_alias(results[k], self.nodes);
                                let rb = *iter_bufs.get(&r_id)?;
                                if rb != dst_carry[k] {
                                    let sz = byte_len(
                                        &self.nodes[iter_args[k]].shape,
                                        self.nodes[iter_args[k]].dtype,
                                    );
                                    self.emit_copy(rb, dst_carry[k], sz);
                                }
                            }
                        }

                        // Bind Proj(k) results of this While node to final carry buffers.
                        let final_carry = if trips % 2 == 0 { &carry_a } else { &carry_b };
                        let final_counter_buf = if !body_reads_counter {
                            Some(self.alloc_const_buf(encode_ctr(start + trips as i64)))
                        } else {
                            None
                        };
                        for (pid, pnode) in self.nodes.iter().enumerate() {
                            if let OpKind::Proj(k) = pnode.kind {
                                if pnode.inputs.first().copied() == Some(id) && self.live[pid] {
                                    let b = if k == 0 {
                                        final_counter_buf.unwrap_or(final_carry[0])
                                    } else {
                                        final_carry[k]
                                    };
                                    node_bufs.insert(pid, b);
                                }
                            }
                        }
                    }
                    _ if is_fusible_op(node) => {
                        if must_materialize.contains(&id) {
                            let ob = alloc_out(self, scratch_pool, id, node);
                            self.emit_fused_ewise(id, node_bufs, ob)?;
                            node_bufs.insert(id, ob);
                        }
                    }
                    _ => return None,
                }
            }
            Some(())
        }
    }

    pub(crate) fn try_compile(
        nodes: &[Node],
        params: &[usize],
        outputs: &[Val],
    ) -> Option<MetalExecutable> {
        if unsafe { jacobi_metal4_available() } == 0 {
            return None;
        }
        let live = compute_live(nodes, outputs);
        if !check_graph_eligible(nodes, &live) {
            return None;
        }

        // Identify top-level nodes (not inside any While body).
        let mut inside_while = vec![false; nodes.len()];
        for n in nodes {
            if let OpKind::While {
                iter_args, body, ..
            } = &n.kind
            {
                for &ia in iter_args {
                    inside_while[ia] = true;
                }
                for &b in body {
                    inside_while[b] = true;
                }
            }
        }
        let top_ids: Vec<usize> = (0..nodes.len()).filter(|&i| !inside_while[i]).collect();

        let mut builder = Builder::new(nodes, &live);
        let mut node_bufs: HashMap<usize, u32> = HashMap::new();
        let mut param_bufs = Vec::with_capacity(params.len());
        for &pid in params {
            let pnode = &nodes[pid];
            let sz = byte_len(&pnode.shape, pnode.dtype);
            let b = builder.alloc_buf(sz);
            node_bufs.insert(pid, b);
            param_bufs.push((b, sz, pnode.dtype));
        }

        let req_outs: Vec<usize> = outputs.iter().map(|v| v.id).collect();
        let mut top_scratch = HashMap::new();
        let no_targets = HashMap::new();
        builder.compile_region(
            &top_ids,
            &req_outs,
            &mut node_bufs,
            &mut top_scratch,
            &no_targets,
        )?;

        let mut out_bufs = Vec::with_capacity(outputs.len());
        for v in outputs {
            let rid = resolve_alias(v.id, nodes);
            let b = *node_bufs.get(&rid)?;
            out_bufs.push((b, v.shape.clone(), v.dtype));
        }

        // Compile MSL 4.0 shader + allocate all Metal shared buffers once.
        let c_src = CString::new(builder.kernel_src.as_str()).ok()?;
        let c_names: Vec<CString> = builder
            .fn_names
            .iter()
            .map(|n| CString::new(n.as_str()).ok())
            .collect::<Option<Vec<_>>>()?;
        let name_ptrs: Vec<*const c_char> = c_names.iter().map(|s| s.as_ptr()).collect();

        let prog = unsafe {
            jacobi_metal_compile(
                c_src.as_ptr(),
                name_ptrs.as_ptr(),
                name_ptrs.len() as u32,
                builder.buf_sizes.as_ptr(),
                builder.buf_sizes.len() as u32,
            )
        };
        if prog.is_null() {
            return None;
        }

        // Populate static constant buffers (DenseConst & loop counters).
        for (bidx, data) in &builder.init_bytes {
            let ptr = unsafe { jacobi_metal_buf_ptr(prog, *bidx) } as *mut u8;
            if ptr.is_null() {
                unsafe { jacobi_metal_free(prog) };
                return None;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            }
        }

        if std::env::var_os("JACOBI_LOGS").is_some() {
            let mut counts: HashMap<u32, usize> = HashMap::new();
            for op in &builder.ops {
                *counts.entry(op.fn_idx).or_insert(0) += 1;
            }
            let mut summary: Vec<String> = counts
                .into_iter()
                .map(|(f, c)| format!("{}:{}", builder.fn_names[f as usize], c))
                .collect();
            summary.sort();
            eprintln!(
                "jacobi metal4: compiled {} kernels, {} dispatches, {} buffers -> {}",
                builder.fn_names.len(),
                builder.ops.len(),
                builder.buf_sizes.len(),
                summary.join(", ")
            );
            if std::env::var_os("JACOBI_METAL_DUMP").is_some() {
                eprintln!("{}", &builder.kernel_src[MSL_PRELUDE.len()..]);
            }
        }
        Some(MetalExecutable {
            prog,
            ops: builder.ops,
            param_bufs,
            out_bufs,
        })
    }

    impl MetalExecutable {
        pub(crate) fn execute(&self, engine: &Engine, inputs: &[&Buffer]) -> Result<Vec<Buffer>> {
            if inputs.len() != self.param_bufs.len() {
                return Err(Error::msg(format!(
                    "metal4 input count mismatch: got {}, expected {}",
                    inputs.len(),
                    self.param_bufs.len()
                )));
            }
            // Copy input PJRT buffers into unified-memory MTLBuffers.
            for (buf, &(bidx, expected_bytes, _)) in inputs.iter().zip(&self.param_bufs) {
                let (_, _, raw) = engine.download_raw(buf)?;
                if raw.len() != expected_bytes {
                    return Err(Error::msg(format!(
                        "metal4 input size mismatch: got {} bytes, expected {}",
                        raw.len(),
                        expected_bytes
                    )));
                }
                let dst = unsafe { jacobi_metal_buf_ptr(self.prog, bidx) } as *mut u8;
                if dst.is_null() {
                    return Err(Error::msg("metal4 null input buffer pointer"));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, raw.len());
                }
            }

            let ok = unsafe { jacobi_metal_execute(self.prog, self.ops.as_ptr(), self.ops.len()) };
            if ok == 0 {
                return Err(Error::msg("Metal 4 NAX command buffer execution failed"));
            }

            // Copy outputs back into PJRT Buffers for seamless interoperability.
            let mut out = Vec::with_capacity(self.out_bufs.len());
            for (bidx, shape, dtype) in &self.out_bufs {
                let len = byte_len(shape, *dtype);
                let src = unsafe { jacobi_metal_buf_ptr(self.prog, *bidx) } as *const u8;
                if src.is_null() {
                    return Err(Error::msg("metal4 null output buffer pointer"));
                }
                let bytes = unsafe { std::slice::from_raw_parts(src, len) };
                out.push(engine.upload_raw(bytes, shape, *dtype)?);
            }
            Ok(out)
        }
    }
}

#[cfg(not(jacobi_apple_metal4))]
mod imp {
    use crate::backend::pjrt::Buffer;
    use crate::error::Result;
    use crate::ir::graph::{Node, Val};
    use crate::runtime::Engine;

    pub(crate) struct MetalExecutable;

    pub(crate) fn try_compile(
        _nodes: &[Node],
        _params: &[usize],
        _outputs: &[Val],
    ) -> Option<MetalExecutable> {
        None
    }

    impl MetalExecutable {
        pub(crate) fn execute(&self, _engine: &Engine, _inputs: &[&Buffer]) -> Result<Vec<Buffer>> {
            unreachable!()
        }
    }
}

pub(crate) use imp::{MetalExecutable, try_compile};
