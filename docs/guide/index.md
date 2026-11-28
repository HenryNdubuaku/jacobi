# User Guide

The guide covers everything from installation and interactive notebooks to compiled transforms, mixed-precision training, Hugging Face integration, and export.

## Start Here

<ul class="jacobi-list">
  <li><a href="../getting-started/">Getting Started</a><span>Install Jacobi, run your first tensor ops, and train a compiled neural network.</span></li>
  <li><a href="notebooks/">Notebooks</a><span>Run interactive Rust notebooks in VS Code or JupyterLab with inline SVG plots and tensor previews.</span></li>
  <li><a href="backends/">Hardware Backends</a><span>Select CPU, CUDA, Metal, ROCm, or TPU and configure caching or offline mode.</span></li>
</ul>

## Core Concepts

<ul class="jacobi-list">
  <li><a href="tensors/">Tensors and Randomness</a><span>Create tensors, sample with implicit device RNG, and browse the full operations table.</span></li>
  <li><a href="transforms/">Transforms</a><span>Compile graphs with <code>jit</code>, differentiate with <code>grad</code>, vectorize with <code>vmap</code>, and use checkpointed loops.</span></li>
  <li><a href="models/">Models and Optimizers</a><span>Define structs with <code>#[module]</code>, compose layers, and train with <code>Sgd</code>, <code>Adam</code>, and <code>AdamW</code>.</span></li>
  <li><a href="precision/">Mixed Precision</a><span>Use <code>jit_autocast</code> for <code>BF16</code> and <code>FP16</code>, or train in <code>FP8</code> and <code>FP4</code> with <code>f32</code> accumulation.</span></li>
</ul>

## Ecosystem and Deployment

<ul class="jacobi-list">
  <li><a href="huggingface/">Hugging Face</a><span>Load pretrained tokenizers, sharded safetensors weights, and datasets from the Hub.</span></li>
  <li><a href="export/">Export and Serving</a><span>Save checkpoints, export to ONNX or StableHLO MLIR, and run an HTTP inference server.</span></li>
  <li><a href="io/">Data Formats and Plotting</a><span>Read and write <code>.npy</code>, <code>.png</code>, <code>.wav</code>, <code>.csv</code>, and MNIST files, and render SVG plots.</span></li>
</ul>
