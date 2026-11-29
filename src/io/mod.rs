//! Checkpoints, tensor serialization, DLPack interop, tokenizers, media I/O, and serving helpers.

/// Audio file reading/writing helpers (WAV/PCM).
pub mod audio;
/// Zero-copy / interoperable DLPack tensor exchange.
pub mod dlpack;
/// StableHLO MLIR graph export.
pub mod export;
/// Image decoding, encoding, and tensor conversion helpers.
pub mod image;
/// Read-only memory-mapped file access ([`mmap::MmapFile`]).
pub mod mmap;
/// Lightweight HTTP/download helpers.
pub mod net;
/// NumPy `.npy` array reading and writing.
pub mod npy;
/// ONNX graph export.
pub mod onnx;
/// Terminal and SVG plotting utilities.
pub mod plot;
/// Safetensors checkpoint saving, lazy [`safetensors::WeightLoader`], and Hugging Face export.
pub mod safetensors;
/// Minimal HTTP inference server helpers.
pub mod serve;
/// Tabular CSV/JSONL data utilities.
pub mod table;
/// Text tokenization (`SentencePiece` and Hugging Face `Tokenizer`).
pub mod text;
