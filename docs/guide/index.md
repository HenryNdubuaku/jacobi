# User Guide

The guide walks through every part of Jacobi, from installation and interactive notebooks to mixed-precision training, Hugging Face integration, and model export.

## Start Here

<div class="grid cards jacobi-cards-3col" markdown>

-   :material-rocket-launch-outline: **[Getting Started](../getting-started.md)**

    ---

    Install the crate, run your first tensor ops, and train a compiled neural network.

-   :material-notebook-outline: **[Notebooks](notebooks.md)**

    ---

    Run interactive Rust notebooks in VS Code or JupyterLab with inline SVG plots and tensor previews.

-   :material-server: **[Hardware Backends](backends.md)**

    ---

    Choose between CPU, CUDA, Metal, ROCm, and TPU, and configure caching or offline mode.

</div>

## Core Concepts

<div class="grid cards jacobi-cards-2col" markdown>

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

</div>

## Ecosystem and Deployment

<div class="grid cards jacobi-cards-3col" markdown>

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
