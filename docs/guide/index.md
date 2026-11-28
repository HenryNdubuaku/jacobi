# User Guide

The guide walks through every part of Jacobi, from basic tensors and autodiff to mixed-precision training, Hugging Face integration, and model export.

<div class="grid cards jacobi-cards-3col" markdown>

-   :material-rocket-launch-outline: **[Getting Started](../getting-started.md)**

    ---

    Install the crate, run your first tensor ops, and train a compiled neural network.

-   :material-server: **[Hardware Backends](backends.md)**

    ---

    Choose between CPU, CUDA, Metal, ROCm, and TPU, and configure caching or offline mode.

-   :material-matrix: **[Tensors and Randomness](tensors.md)**

    ---

    Create tensors, use implicit device RNG, and browse the full operations table.

-   :material-function-variant: **[Transforms](transforms.md)**

    ---

    Compile graphs with `jit`, differentiate with `grad`, batch with `vmap`, and fuse loops.

-   :material-layers-outline: **[Models and Optimizers](models.md)**

    ---

    Define structs with `#[module]`, compose `nn` layers, and train with `Sgd`, `Adam`, and `AdamW`.

-   :material-chip: **[Mixed Precision](precision.md)**

    ---

    Train in `BF16`, `FP16`, `FP8`, and `FP4` with `f32` accumulation and straight-through gradients.

-   :material-hub-outline: **[Hugging Face](huggingface.md)**

    ---

    Load pretrained tokenizers, sharded safetensors weights, and datasets from the Hub.

-   :material-export-variant: **[Export and Serving](export.md)**

    ---

    Save checkpoints, export to ONNX or StableHLO MLIR, and run an HTTP inference server.

-   :material-file-chart-outline: **[Data Formats and Plotting](io.md)**

    ---

    Read and write `.npy`, `.png`, `.wav`, `.csv`, and MNIST files, and render SVG plots.

</div>
