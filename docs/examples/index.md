# Examples

Every example below is a complete, runnable Rust program in [`examples/`](https://github.com/HenryNdubuaku/jacobi/tree/main/examples).

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example qwen
cargo run --release --example diffusion
cargo run --release --example speech_to_speech
cargo run --release --example grpo
cargo run --release --example ppo
cargo run --release --example gemma4_e4b -- --small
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
</ul>

## RL, Diffusion, and Speech

<ul class="jacobi-list">
  <li><a href="diffusion/">Diffusion Transformer (Flow Matching)</a><span>Trains a 2D-RoPE AdaLN-Zero DiT with rectified flow matching (<code>nn::diffusion</code>) and runs compiled Euler ODE sampling.</span></li>
  <li><a href="speech_to_speech/">Streaming Speech-to-Speech</a><span>Combines on-device <code>log_mel_spectrogram</code>, <code>spec_augment</code>, <code>CausalConv1d</code>, <code>ConformerConvModule</code>, and differentiable <code>ctc_loss</code>.</span></li>
  <li><a href="grpo/">Batched Rollout and GRPO</a><span>Generates grouped trajectories with static-shape <code>RolloutKvCache</code> + <code>batched_rollout_loop</code> and updates policies via <code>grpo_advantages</code> and <code>grpo_loss</code>.</span></li>
  <li><a href="ppo/">Actor-Critic PPO with GAE</a><span>Computes reverse-<code>scan</code> Generalized Advantage Estimation (<code>gae_advantages</code>) and runs multi-epoch clipped surrogate updates (<code>ppo_clipped_loss</code>).</span></li>
</ul>

## Distributed and Frontier Scale

<ul class="jacobi-list">
  <li><a href="gemma4_e4b/">Gemma-4-E4B (7.4B FP8)</a><span>Trains the 42-layer 262k-vocab Gemma-4-E4B architecture in FP8 on 1x B200 with Per-Layer Embeddings, <code>nn::flash_attention</code>, <code>nn::fused_geglu_linear</code>, <code>nn::chunked_cross_entropy_tn</code>, and <code>PleIAs/SYNTH</code> streaming.</span></li>
  <li><a href="inkling_mini_2_26b/">Distributed Inkling-2-Mini (26B MoE)</a><span>Trains the 25.85B looped-core MoE architecture (48 logical visits, 128 experts, top-8, GQA, causal short conv) on 8x H200 with token-sharded FP8 <code>all_to_all_axis</code> Expert Parallelism and <code>PleIAs/SYNTH</code> streaming.</span></li>
  <li><a href="deepseek_v4_flash/">Multi-Node DeepSeek-V4-Flash (283B MoE)</a><span>Trains the 283B mHC + low-rank MQA + 256-expert FP8 MoE architecture across 2 nodes (16x H200) with <code>Mesh::hybrid_dp_ep</code>, <code>nn::moe_swiglu_dispatch_all_to_all_fused_tn</code>, and <code>EfficientAdamW::value_and_grad_hybrid</code>.</span></li>
</ul>

## Performance and Memory Efficiency

<ul class="jacobi-list">
  <li><a href="efficient_grad/">Low-Rank Training (efficient_grad)</a><span>Trains a 4-layer MLP and a 4-layer Transformer LM with low-rank gradients and factorized AdamW moments, saving 86% to 98%+ of non-weight RAM.</span></li>
  <li><a href="benchmark/">Hardware Benchmark</a><span>Compares compile time, steady-state execution time, MFU, and 1T-token cost across CPU, B200, B300, 8x H200, and 16x H200 clusters.</span></li>
</ul>
