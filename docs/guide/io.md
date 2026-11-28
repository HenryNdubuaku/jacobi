# Hugging Face and I/O

## Hugging Face Hub, Tokenizers, and Datasets

Jacobi integrates with the official Rust `tokenizers`, `safetensors`, and `hf-hub` crates. Files are cached in `~/.cache/huggingface/hub/` and automatically respect `HF_TOKEN`.

```rust
// Load any HF tokenizer (BPE, Unigram/SentencePiece, WordPiece)
let tok = Tokenizer::from_pretrained("gpt2")?;
let ids = tok.encode_tensor("Hello from Jacobi!")?;

// Download single or sharded safetensors weights from HF Hub
let weights = hub::load_safetensors("Qwen/Qwen2.5-0.5B")?;

// Stream rows or tokenized text from any HF dataset
let ds = hub::load_dataset("roneneldan/TinyStories", "default", "train");
let tokens = ds.tokenize_column(&tok, "text", 0, 100)?;
```

You can also download individual model or dataset files with `hub::download(repo, file)` and `hub::dataset_file(repo, file)`, parse `hub::load_config(repo)`, or load Hub weights straight into a `#[module]` with `hub::load_into(&model, repo)`.

If you want a minimal core build without `tokenizers` or `hf-hub`, disable the default `hf` feature in `Cargo.toml` (`default-features = false`).

## Local Formats and Serving (`jacobi::io`)

| Module | What it handles |
| --- | --- |
| `io::safetensors` | `save`, `load_map`, `load_sharded`, `load_into`, `load_from_map` |
| `io::text` | `Tokenizer`, `load_bytes`, `decode_bytes` |
| `io::npy` | `load_npy`, `save_npy`, `load_idx_gz` (MNIST IDX) |
| `io::image` | `load_png`, `save_png` |
| `io::audio` | `load_wav`, `save_wav` |
| `io::table` | `load_csv`, `save_csv` |
| `io::plot` | `Figure` (renders SVG line, scatter, and `imshow` charts) |
| `io::export` | `export_mlir`, `trace_export_mlir` |
| `io::onnx` | `export_onnx`, `trace_export_onnx` (ONNX IR v9, Opset 18) |
| `io::serve` | `serve_mlir` (HTTP JSON inference server for exported `.mlir` models) |

## Hardware Backends and Environment Variables

Jacobi picks the best available accelerator automatically and falls back to CPU. Override it in code with `use_backend(Backend::Cpu)?` or via environment variables.

| Variable | Effect |
| --- | --- |
| `JACOBI_BACKEND` | Force `cpu`, `cuda`, `metal`, `tpu`, `rocm`, or `oneapi` |
| `PJRT_PLUGIN_PATH` | Load a specific PJRT `.so` or `.dylib` file |
| `JACOBI_OFFLINE=1` | Disable automatic PJRT plugin downloads |
| `JACOBI_SEED` | Set the initial default RNG seed |
| `JACOBI_LOGS=1` | Show verbose XLA C++ logs |
| `HF_TOKEN` | Authenticate with gated Hugging Face repos and datasets |
