# Examples

Every example in this section is a complete, runnable Rust program in [`examples/`](https://github.com/HenryNdubuaku/jacobi/tree/main/examples).

```sh
cargo run --release --example mlp
cargo run --release --example cnn
cargo run --release --example vit
cargo run --release --example gpt
cargo run --release --example benchmark
```

Put `JACOBI_BACKEND=cpu` in front of any command if you want to force CPU execution.

## Model Walkthroughs

<div class="grid cards jacobi-cards-2col" markdown>

-   :material-chart-bell-curve: **[MLP and Fused Epochs](mlp.md)**

    ---

    Fits `sin(x)` with a compiled full-epoch loop, implicit `randperm` shuffling, and `.safetensors` checkpoint export.

-   :material-image-filter-center-focus: **[CNN Image Classifier](cnn.md)**

    ---

    Classifies bar images with `Conv2d`, global average pooling, `nn::cross_entropy`, and `AdamW`.

-   :material-view-grid-outline: **[Vision Transformer](vit.md)**

    ---

    Builds a patch-based ViT with learnable `cls_token` and `pos_emb` tensors and multi-head attention.

-   :material-message-text-outline: **[Mini GPT](gpt.md)**

    ---

    Trains a causal Transformer on text in fused 20-step chunks and runs compiled 64-token autoregressive generation.

</div>

## Performance

<div class="grid cards" markdown>

-   :material-speedometer: **[Hardware Benchmark](benchmark.md)**

    ---

    Compares compile time, steady-state execution time, and loss parity between CPU and installed GPU or TPU accelerators.

</div>
