# Examples

Every example below is a complete, runnable Rust program in [`examples/`](https://github.com/HenryNdubuaku/jacobi/tree/main/examples).

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example qwen
cargo run --release --example inkling_mini_2_26b -- --small
cargo run --release --example deepseek_v4_flash -- --small
cargo run --release --example efficient_grad
cargo run --release --example benchmark
```

Put `JACOBI_BACKEND=cpu` in front of any command to force CPU execution. Interactive versions are also available in [`notebooks/`](https://github.com/HenryNdubuaku/jacobi/tree/main/notebooks).

## Model Walkthroughs

<ul class="jacobi-list">
  <li><a href="mlp/">MLP and Fused Epochs</a><span>Fits <code>sin(x)</code> with a compiled full-epoch loop, implicit <code>randperm</code> shuffling, and <code>.safetensors</code> checkpoint export.</span></li>
  <li><a href="cnn/">CNN Image Classifier</a><span>Classifies synthetic bar images with <code>Conv2d</code>, global average pooling, <code>nn::cross_entropy</code>, <code>AdamW</code>, and <code>.safetensors</code> saving.</span></li>
  <li><a href="vit/">Vision Transformer</a><span>Builds a patch-based ViT with learnable <code>cls_token</code> and <code>pos_emb</code> tensors and multi-head attention.</span></li>
  <li><a href="gpt/">Mini GPT</a><span>Trains a causal Transformer in fused 20-step chunks, saves <code>.safetensors</code>, and runs compiled 64-token generation.</span></li>
  <li><a href="qwen/">Pretrained Qwen2.5 (HF)</a><span>Downloads real <code>Qwen/Qwen2.5-0.5B</code> weights from Hugging Face and runs compiled fixed-shape <code>KvCache</code> generation with <code>RoPE</code> and 7x GQA.</span></li>
  <li><a href="https://github.com/HenryNdubuaku/jacobi/blob/main/examples/inkling_mini_2_26b.rs">Distributed Inkling-2-Mini (26B)</a><span>Runs the 25.85B looped-core MoE architecture (48 logical layer visits, 128 experts, top-8, GQA, causal short conv) across 16 GPUs with <code>shard_map</code> expert and vocab parallelism.</span></li>
  <li><a href="https://github.com/HenryNdubuaku/jacobi/blob/main/examples/deepseek_v4_flash.rs">Distributed DeepSeek-V4-Flash (284B)</a><span>Runs the 284B mHC + low-rank MQA + 256-expert FP8 MoE architecture with AOT <code>compile_for</code>, unified TP+EP sharding, and sparse top-6 decode.</span></li>
</ul>

## Performance

<ul class="jacobi-list">
  <li><a href="benchmark/">Hardware Benchmark</a><span>Compares compile time, steady-state execution time, and loss parity between CPU and installed GPU or TPU accelerators.</span></li>
  <li><a href="https://github.com/HenryNdubuaku/jacobi/blob/main/examples/efficient_grad.rs">Low-Rank Training (efficient_grad)</a><span>Trains a 4-layer MLP and a 4-layer Transformer LM with low-rank gradients and factorized AdamW moments, saving 86% to 95% of non-weight RAM.</span></li>
</ul>
