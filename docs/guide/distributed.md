# Multi-Device, Custom Kernels, and Debugging

Jacobi scales across multiple accelerators over PJRT without external NCCL bindings, supports custom device kernels through XLA FFI, exchanges buffers via DLPack, and includes built-in runtime diagnostics.

## Discovering Devices

Query all addressable PJRT devices with `devices()` and `num_devices()`. Move or inspect concrete tensors with `Tensor::to_device(idx)` and `Tensor::device_index()`.

```rust
use jacobi::prelude::*;

let devs = devices()?;
println!("found {} addressable devices", devs.len());
let x = Tensor::randn(&[8, 64]).to_device(0)?;
```

To test multi-device code locally on a single CPU machine, launch your binary or tests with `XLA_FLAGS="--xla_force_host_platform_device_count=4"`.

## Data Parallelism (`pmap`)

`pmap` compiles a single program across all addressable PJRT devices and executes every device simultaneously. Use `replicate`, `shard_batch`, `unreplicate`, and `gather_shards` to keep model weights and optimizer states device-resident across steps.

Inside `pmap`, collective primitives (`psum`, `pmean`, `pmax`, `pmin`, `all_gather`, and `replica_id`) lower directly to StableHLO collectives (`stablehlo.all_reduce`, `stablehlo.all_gather`, `stablehlo.replica_id`) and compose with `grad` and `value_and_grad`.

```rust
let mut replicas = replicate(&model)?;
let step = pmap(|(m, x, y): (Linear, Tensor, Tensor)| {
    let (loss, grads) = value_and_grad(|p| nn::mse_loss(&p.forward(&x), &y), &m);
    let grads = pmean(&grads);
    let avg_loss = pmean(&loss);
    let next_m = Linear {
        w: &m.w - &grads.w * 0.01,
        b: &m.b - &grads.b * 0.01,
    };
    (next_m, avg_loss)
});

let xs = shard_batch(&x_batch)?;
let ys = shard_batch(&y_batch)?;
let inputs: Vec<_> = replicas
    .into_iter()
    .zip(xs)
    .zip(ys)
    .map(|((m, x), y)| (m, x, y))
    .collect();
let outputs = step.call(inputs)?;
replicas = outputs.into_iter().map(|(m, _)| m).collect();
let trained = unreplicate(&replicas)?;
```

## SPMD Sharding (`Mesh`, `NamedSharding`, `shard_map`, `all_to_all_axis`)

Define multi-dimensional device grids with `Mesh`, describe tensor layouts with `PartitionSpec` and `NamedSharding`, and run explicit local-shard SPMD computations with `shard_map`. Named-axis collectives (`psum_axis`, `pmean_axis`, `pmax_axis`, `pmin_axis`, `all_gather_axis`, `all_to_all_axis`, and `axis_index`) operate along any mesh dimension for FSDP, data parallelism, tensor parallelism, and token-sharded expert parallelism.

```rust
// 2D data-parallel + tensor-parallel matmul across 4 devices
let mesh = Mesh::new(&["dp", "tp"], &[2, 2])?;
let tp_dp = shard_map(
    mesh,
    vec![
        PartitionSpec::new(&[Some("dp"), Some("tp")]),
        PartitionSpec::new(&[Some("tp"), None]),
    ],
    vec![PartitionSpec::new(&[Some("dp"), None])],
    |(x_loc, w_loc): (Tensor, Tensor)| {
        let partial = x_loc.matmul(&w_loc);
        psum_axis(&partial, "tp")
    },
);

// Call on global tensors (auto-shards and gathers) or use .call_sharded(per_dev)
let y = tp_dp.call((x_global, w_global))?;
```

Annotate tensors inside traced functions with `with_sharding_constraint(&t, &named_sharding)` to emit `stablehlo.custom_call @Sharding` hints for XLA GSPMD. Call `barrier()` to synchronize all participating devices.

## Multi-Node Training and Hybrid Expert Parallelism

Initialize multi-node PJRT jobs with `init_distributed(addr, num_processes, process_id)?` (or set `JACOBI_COORDINATOR_ADDR`, `JACOBI_NUM_PROCESSES`, and `JACOBI_PROCESS_ID` in the environment). Query global topology with `num_global_devices()`, `num_processes()`, and `process_index()`.

Use `Mesh::hybrid_dp_ep()` to build a topology-aware 2D `["dp", "ep"]` mesh that keeps high-frequency MoE `all_to_all_axis` communication inside intra-node NVLink while placing data-parallel gradient synchronization across inter-node links. Combine with `nn::moe_swiglu_dispatch_all_to_all` and `EfficientAdamW::value_and_grad_hybrid` to synchronize replicated attention weights across `["ep", "dp"]` and sharded expert weights across `["dp"]` in compressed low-rank space.

```rust
// Topology-aware 2D mesh (intra-node EP + inter-node DP)
let mesh = Mesh::hybrid_dp_ep()?;
let moe_out = nn::moe_swiglu_dispatch_all_to_all(
    &x_local,
    &top_idx,
    &top_weights,
    &w_gate_local,
    &w_up_local,
    &w_down_local,
    n_experts_total,
    mesh.axis_size("ep")?,
    Some("ep"),
    MoeDispatchConfig::default(),
);

// Per-leaf hybrid low-rank gradient sync
let (loss, eff_grads) = opt.value_and_grad_hybrid(
    |p| p.loss(&tokens_local),
    &shard,
    &["ep", "dp"],
    |name| {
        if name.starts_with("w_gate") || name.starts_with("w_up") || name.starts_with("w_down") {
            vec!["dp"]
        } else {
            vec!["ep", "dp"]
        }
    },
);
```

## Ahead-of-Time Pre-Compilation (`Tensor::spec` and `compile_for`)

Pre-compile a `JitFn` or `ShardMapFn` before real data arrives using zero-allocation `Tensor::spec(&shape, dtype)` placeholders (and `Adam::spec_for`, `AdamW::spec_for`, or `EfficientAdamW::spec_for` for optimizers). Subsequent calls with matching shapes and dtypes hit the compiled executable cache immediately without double-allocating device HBM.

```rust
let f = jit(|(x, w): (Tensor, Tensor)| x.matmul(&w).relu());
let _mlir = f.compile_for(&(
    Tensor::spec(&[32, 4096], Dtype::BF16),
    Tensor::spec(&[4096, 4096], Dtype::BF16),
))?;
```

## FlashAttention and Custom Kernels (`nn::flash_attention`, `ffi_call`)

Use `nn::flash_attention(&q, &k, &v, causal, scale)` for MHA, GQA, and MQA attention and `nn::flash_attention_varlen(&q, &k, &v, &q_lens, &kv_lens, causal, scale)` for padded variable-length batches. On CUDA with `BF16` or `F16` inputs (`16 <= D <= 256` multiple of 8, `S >= 64`), `nn::flash_attention` automatically dispatches to NVIDIA cuDNN FlashAttention-2/3 (`__cudnn$fmhaSoftmax` forward and `__cudnn$fmhaSoftmaxBackward` backward via `custom_vjp`, falling back cleanly to exact analytical lower-triangular tiled FlashAttention-2 backward for `128 < D <= 256` on Blackwell; set `JACOBI_CUDNN_FMHA=0` to disable). On larger head dims (such as `D = 512`), CPU, Metal, TPU, or `F32`, it runs causal lower-triangular block-tiled FlashAttention with `remat` for `S >= 1024`.

Register custom Rust, C++, CUDA, or PTX kernels directly with the loaded PJRT plugin via `PJRT_FFI_Extension` and invoke them inside `jit` with zero host copies.

```rust
use jacobi::ffi::{XlaFfiBuffer, XlaFfiCallFrame};

unsafe extern "C" fn scale_kernel(frame: *mut XlaFfiCallFrame) -> *mut std::ffi::c_void {
    unsafe {
        let f = &mut *frame;
        if f.handle_metadata(0) {
            return std::ptr::null_mut();
        }
        let inp = &*(*f.args.args as *const XlaFfiBuffer);
        let out = &*(*f.rets.rets as *const XlaFfiBuffer);
        let n = inp.numel();
        let src = std::slice::from_raw_parts(inp.data as *const f32, n);
        let dst = std::slice::from_raw_parts_mut(out.data as *mut f32, n);
        for i in 0..n {
            dst[i] = src[i] * 2.0;
        }
        std::ptr::null_mut()
    }
}

register_ffi_handler("my_scale", scale_kernel)?;
let y = ffi_call_with_vjp(
    &x,
    |a| (ffi_call_one("my_scale", &[&a], &a.shape(), a.dtype(), ""), ()),
    |(), cot| &cot * 2.0,
);
```

## DLPack Tensor Interop (`to_dlpack`, `from_dlpack`)

Share device buffers with PyTorch, NumPy, JAX, CuPy, or C/C++ libraries using standard `DLManagedTensor` capsules. When the PJRT backend exposes external buffer pointers (`PJRT_Buffer_OpaqueDeviceMemoryDataPointer`), `to_dlpack` exports zero-copy directly from device memory and releases the reference inside the DLPack deleter.

```rust
let capsule = tensor.to_dlpack()?;
let imported = Tensor::from_dlpack(capsule)?;
```

To hand ownership to an external C or Python runtime, call `capsule.into_raw()`. To import a raw pointer from another runtime, call `unsafe { Tensor::from_dlpack_ptr(ptr) }`. Strided views and non-zero `byte_offset` headers are handled automatically.

## Debugging and Memory Profiling (`debug_nans`, `debug_print`, `memory_stats`)

- `with_debug_nans(true, || ...)` or `set_debug_nans(true)` (or `JACOBI_DEBUG_NANS=1`) checks every floating-point output from eager ops, `eval`, `jit`, `pmap`, and `shard_map`, returning an error as soon as any `NaN` or `Inf` appears.
- `debug_print("label", &tensor)` and `tensor.debug_print("label")` print tensor shapes, dtypes, and values both eagerly and inside compiled `jit` and `grad` functions without breaking autodiff. Capture lines programmatically with `with_debug_print_capture`.
- `memory_stats()`, `memory_stats_on(dev_idx)`, and `all_memory_stats()` query `PJRT_Device_MemoryStats` for live allocator usage, peak bytes, allocation counts, and pool limits on GPU and TPU backends.

```rust
let (out, logs) = with_debug_print_capture(|| {
    with_debug_nans(true, || {
        let f = jit(|x: Tensor| (&x * &x).debug_print("sq").sum());
        f.call(Tensor::from_f32(&[2.0, 3.0], &[2]))
    })
});
```
