# Data Formats and Plotting

The `jacobi::io` module provides pure-Rust helpers for common scientific data formats and lightweight SVG charts.

## Supported Formats

| Module | Functions | Format |
| --- | --- | --- |
| `io::npy` | `load_npy`, `save_npy`, `load_idx_gz` | NumPy `.npy` arrays and gzipped MNIST IDX files |
| `io::image` | `load_png`, `save_png` | 8-bit PNG images as `NHWC` float tensors |
| `io::audio` | `load_wav`, `save_wav` | 16-bit PCM WAV waveforms |
| `io::table` | `load_csv`, `save_csv` | Numeric CSV tables |
| `io::text` | `Tokenizer`, `load_bytes`, `decode_bytes` | HF tokenizers and raw byte corpora |
| `io::safetensors` | `save`, `load_map`, `load_sharded`, `load_into`, `load_from_map` | Single and sharded safetensors checkpoints |
| `io::onnx` | `export_onnx`, `trace_export_onnx` | Standalone ONNX (IR v9, Opset 18) models |
| `io::export` | `export_mlir`, `trace_export_mlir` | Standalone StableHLO MLIR modules |
| `io::serve` | `serve_mlir` | Built-in HTTP JSON inference server |

## SVG Plotting (`io::plot`)

Generate clean, dependency-free SVG charts directly from tensors.

```rust
use jacobi::io::plot::Figure;
use jacobi::prelude::*;

let x = Tensor::linspace(0.0, 6.28, 64);
let y = x.sin();

Figure::new()
    .title("sin(x)")
    .xlabel("x")
    .ylabel("y")
    .plot(&x, &y, Some("sin"))?
    .save_svg("sin.svg")?;
```

`Figure` supports line plots (`.plot`), scatter plots (`.scatter`), and 2D heatmaps or images (`.imshow`), returning raw SVG via `.render_svg()` or writing directly with `.save_svg(path)`.
