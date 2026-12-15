//! Neural network layers, attention kernels, Mixture-of-Experts, losses, and domain modules.
//!
//! Layers implement [`crate::Module`] so parameters participate seamlessly in [`crate::jit`],
//! [`crate::grad`], and [`crate::optim`] updates.

mod attention;
/// Audio frontends, convolutions, CTC loss, and SpecAugment utilities.
pub mod audio;
mod block_scaled;
mod conv;
/// Diffusion and flow-matching schedules, timestep embeddings, AdaLN-Zero, and 2D patching.
pub mod diffusion;
mod flash_attention;
mod functional;
mod layers;
mod moe;
mod quant;
/// Reinforcement learning losses (PPO, GRPO, DPO), GAE, and batched KV-cache rollout helpers.
pub mod rl;
mod sequential;

pub use attention::{KvCache, MultiheadAttention, RoPE};
pub use audio::{
    CausalConv1d, ConformerConvModule, ctc_loss, hann_window, log_mel_spectrogram, mel_filterbank,
    spec_augment, stft_power,
};
pub use block_scaled::{
    BlockFormat, BlockQuantized, BlockScaledRecipe, Rounding, block_dequantize, block_quantize,
    block_quantize_transposed, block_scaled_dot, block_scaled_matmul, random_hadamard_transform,
};
pub use conv::{Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d};
pub use diffusion::{
    NoiseSchedule, ada_ln_zero, flow_matching_interpolate, flow_matching_loss,
    logit_normal_timesteps, modulate, patchify_2d, rope_2d, timestep_embedding, unpatchify_2d,
};
pub use flash_attention::{
    Documents, causal_mask, cudnn_fmha_custom_call, flash_attention, flash_attention_documents,
    flash_attention_masked, flash_attention_varlen, kv_cache_mask, kv_cache_sliding_window_mask,
    sage_attention, scaled_dot_product_attention,
};
pub use functional::{
    batch_fused_apply, bce_with_logits, chunked_cross_entropy, chunked_cross_entropy_indexed,
    chunked_cross_entropy_indexed_tn, chunked_cross_entropy_tn, chunked_cross_entropy_weighted_tn,
    chunked_cross_entropy_with_softcap, chunked_lm_head_loss, chunked_lm_head_loss_tn,
    cosine_similarity, cross_entropy, cross_entropy_with_options, dropout, elu, fused_geglu_linear,
    geglu, gelu, gelu_exact, huber_loss, kl_div, l1_loss, layer_norm, leaky_relu, log_sigmoid,
    log_softmax, log_softmax_axis, mish, mse, mse_loss, relu, rms_norm, sample, sample_top_k,
    sample_top_p, sigmoid, silu, smooth_l1_loss, softcap, softmax, softplus, swiglu,
};
pub use layers::{
    BatchNorm2d, BatchNormStats, Dropout, Embedding, GroupNorm, LayerNorm, Linear, LoraLinear,
    RmsNorm,
};
pub use moe::{
    MoeDispatchConfig, moe_swiglu_dispatch, moe_swiglu_dispatch_all_to_all,
    moe_swiglu_dispatch_all_to_all_fused_tn, moe_swiglu_dispatch_local,
};
pub use quant::{
    fp4_linear, fp4_matmul, fp8_linear, fp8_matmul, quantized_linear, quantized_matmul,
    scaled_fp8_matmul,
};
pub use rl::{
    DEFAULT_KV_CACHE_DTYPE, DEFAULT_ROLLOUT_GROUP_SIZE, DEFAULT_SLIDING_WINDOW, RolloutConfig,
    RolloutKvCache, batched_rollout_loop, default_kv_cache_dtype, dpo_loss, gae_advantages,
    gather_token_log_probs, grpo_advantages, grpo_loss, kv_cache_attention,
    kv_cache_attention_with_options, ppo_clipped_loss,
};
pub use sequential::{Layer, Sequential};
