# Hugging Face

Jacobi integrates directly with the official Rust `tokenizers`, `safetensors`, and `hf-hub` crates. Downloaded files are cached in `~/.cache/huggingface/hub/` and automatically use `HF_TOKEN` when set.

## Tokenizers

Load any Hugging Face tokenizer (BPE, Unigram, SentencePiece, or WordPiece) from the Hub or from a local `tokenizer.json` file.

```rust
use jacobi::prelude::*;

let tok = Tokenizer::from_pretrained("gpt2")?;
let ids = tok.encode_tensor("Hello from Jacobi!")?;
let text = tok.decode_tensor(&ids)?;
```

To load from disk instead of the Hub, call `Tokenizer::from_file("tokenizer.json")?`.

## Pretrained Weights and Configs

Download single or sharded `.safetensors` checkpoints directly from a Hub repository.

```rust
// Load all tensors into a HashMap<String, Tensor>
let weights = hub::load_safetensors("Qwen/Qwen2.5-0.5B")?;

// Or load matching weights directly into a #[module] struct
let model = hub::load_into(&model, "my-org/my-model")?;

// Parse config.json as serde_json::Value
let cfg = hub::load_config("Qwen/Qwen2.5-0.5B")?;
```

You can fetch any individual repository or dataset file with `hub::download(repo, filename)` and `hub::dataset_file(repo, filename)`.

For a complete runnable walkthrough that downloads `Qwen/Qwen2.5-0.5B`, maps all 24 layers into a `#[module]`, and runs compiled `KvCache` decoding, see the [Pretrained Qwen2.5 example](../examples/qwen.md).

## Hugging Face Datasets

Stream rows or tokenize text columns from any public or gated Hugging Face dataset without Python.

```rust
let ds = hub::load_dataset("roneneldan/TinyStories", "default", "train");

// Read JSON rows by offset and length
let rows = ds.rows(0, 10)?;

// Or tokenize a text column directly into a flat i32 token Tensor
let tokens = ds.tokenize_column(&tok, "text", 0, 100)?;
```

## Minimal Core Builds

The Hugging Face integration is enabled by default under the `hf` feature. If you want a smaller dependency tree without `tokenizers` or `hf-hub`, disable default features in `Cargo.toml`.

```toml
[dependencies]
jacobi = { version = "0.1", default-features = false }
```
