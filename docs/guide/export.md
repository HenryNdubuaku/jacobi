# Export and Serving

Jacobi supports saving weights for training restarts, exporting standalone inference graphs for deployment, and serving compiled models over HTTP.

## Safetensors Checkpoints

Every `#[module]` saves and reloads PyTorch-compatible `.safetensors` files using dotted parameter paths such as `l1.w` and `l1.b`, preserving native `BF16`, `F16`, `FP8`, `I16`, `I8`, and `F32` dtypes without upcasting.

```rust
model.save("checkpoint.safetensors")?;

let restored = model.load("checkpoint.safetensors")?;
```

To store custom `__metadata__` fields (such as step count or model config JSON), use `io::safetensors::save_with_metadata(&model, metadata, "checkpoint.safetensors")?` and inspect them later without loading tensor data via `io::safetensors::read_metadata("checkpoint.safetensors")?`.

For multi-file checkpoints, `io::safetensors::load_sharded("model.safetensors.index.json")` loads all shards into a single map, and `io::safetensors::load_from_map(&model, &map)` hydrates any `#[module]`.

## ONNX Export

Export any `#[module]` forward pass to a self-contained binary `.onnx` file (ONNX IR v9, Opset 18) with named weight initializers and no extra dependencies.

```rust
let sample_x = Tensor::randn(&[1, 4]);
model.export_onnx(&sample_x, |m, x| m.forward(&x), "model.onnx")?;
```

The exported file runs directly in ONNX Runtime, TensorRT, CoreML, OpenVINO, and ONNX Runtime Web. If you want the serialized protobuf bytes in memory instead of writing to disk, call `io::onnx::trace_export_onnx(&model, &sample_x, |m, x| m.forward(&x))?`.

## StableHLO MLIR Export

Export any traced forward pass as standalone StableHLO MLIR with weights baked into the module.

```rust
model.export(&sample_x, |m, x| m.forward(&x), "model.mlir")?;
```

To inspect or compile the MLIR text in memory, call `io::export::trace_export_mlir(&model, &sample_x, |m, x| m.forward(&x))?`.

## HTTP Inference Server

Serve any exported `.mlir` model over HTTP JSON with `io::serve::serve_mlir`.

```rust
use jacobi::io::serve;

serve::serve_mlir("model.mlir", 8080)?;
```

Send inference requests to `POST /predict` with a JSON body containing `"inputs"` arrays and shapes, or check readiness at `GET /health`.
