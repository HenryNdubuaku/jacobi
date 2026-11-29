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
  <li><a href="tensors/">Tensors and Randomness</a><span>Create tensors, sample with implicit RNG, run linear algebra and FFT, and browse the operations table.</span></li>
  <li><a href="transforms/">Transforms</a><span>Compile with <code>jit</code>, differentiate with <code>grad</code>, <code>jvp</code>, <code>hvp</code>, <code>checkpoint</code>, and <code>custom_vjp</code>, vectorize with <code>vmap</code>, and use compiled loops and conditionals.</span></li>
  <li><a href="models/">Models and Optimizers</a><span>Define structs with <code>#[module]</code>, compose vision and transformer layers, load batches with <code>DataLoader</code>, and train with <code>Sgd</code>, <code>Adam</code>, <code>AdamW</code>, <code>RMSprop</code>, <code>Muon</code>, and <code>Ema</code>.</span></li>
  <li><a href="precision/">Mixed Precision</a><span>Use <code>jit_autocast</code> for <code>BF16</code> and <code>FP16</code>, train in <code>FP8</code> and <code>FP4</code>, or run quantized <code>INT8</code> and <code>UINT8</code> workloads.</span></li>
  <li><a href="distributed/">Distributed Training</a><span>Scale from single-node <code>pmap</code> to multi-node SPMD <code>shard_map</code> and hybrid DP x EP, AOT compile with zero HBM, run FlashAttention and XLA FFI kernels, exchange DLPack buffers, and profile with <code>debug_nans</code> and <code>memory_stats</code>.</span></li>
</ul>

## Ecosystem and Deployment

<ul class="jacobi-list">
  <li><a href="huggingface/">Hugging Face</a><span>Load pretrained tokenizers, sharded safetensors weights, and datasets from the Hub.</span></li>
  <li><a href="export/">Export and Serving</a><span>Save checkpoints, export to ONNX or StableHLO MLIR, and run an HTTP inference server.</span></li>
  <li><a href="io/">Data Formats and Plotting</a><span>Read and write <code>.npy</code>, <code>.png</code>, <code>.wav</code>, <code>.csv</code>, and MNIST files, and render SVG plots.</span></li>
</ul>
