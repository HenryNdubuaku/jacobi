use jacobi_macros::module;

use super::{
    flash_attention_masked, kv_cache_mask, kv_cache_sliding_window_mask, log_sigmoid,
    log_softmax_axis, sage_attention,
};
use crate::error::Error;
use crate::ir::graph::Dtype;
use crate::tensor::Tensor;
use crate::transform::{for_loop, scan};

/// Default GRPO / batched rollout group size (`16` completions per prompt).
pub const DEFAULT_ROLLOUT_GROUP_SIZE: usize = 16;

/// Default sliding-window size (`512` tokens) for ring-buffer KV caches and rollout attention.
pub const DEFAULT_SLIDING_WINDOW: usize = 512;

/// Default KV-cache storage dtype (`Dtype::F8E4M3FN`, FP8 E4M3FN) on FP8-capable backends.
pub const DEFAULT_KV_CACHE_DTYPE: Dtype = Dtype::F8E4M3FN;

/// Returns the default KV-cache storage dtype for the active backend:
/// `Dtype::F8E4M3FN` (FP8) on CUDA, TPU, ROCm, and CPU, falling back to `Dtype::F16` on
/// Apple Metal where MPS does not natively support `f8E4M3FN`.
pub fn default_kv_cache_dtype() -> Dtype {
    let is_metal = crate::runtime::default_engine()
        .ok()
        .map(|e| e.backend_name() == "metal")
        .unwrap_or(false);
    if is_metal {
        Dtype::F16
    } else {
        DEFAULT_KV_CACHE_DTYPE
    }
}

/// Default configuration for batched RL rollouts and cached decoding.
///
/// Defaults to `group_size = 16`, SageAttention enabled (`JACOBI_SAGE_ATTN != 0`),
/// FP8 (`F8E4M3FN`) KV-cache storage (with `F16` fallback on Metal), and a `512`-token
/// sliding window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RolloutConfig {
    /// Number of completions sampled per prompt (default `16`).
    pub group_size: usize,
    /// Optional sliding attention window length (default `Some(512)`).
    pub sliding_window: Option<usize>,
    /// Storage dtype for KV cache tensors (default `Dtype::F8E4M3FN`, `F16` on Metal).
    pub kv_dtype: Dtype,
    /// Whether to use SageAttention for KV-cache attention (default `true`).
    pub use_sage_attention: bool,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            group_size: DEFAULT_ROLLOUT_GROUP_SIZE,
            sliding_window: Some(DEFAULT_SLIDING_WINDOW),
            kv_dtype: default_kv_cache_dtype(),
            use_sage_attention: super::flash_attention::sage_attention_default_enabled(),
        }
    }
}

impl RolloutConfig {
    /// Override the completions-per-prompt group size.
    pub fn group_size(mut self, group_size: usize) -> Self {
        self.group_size = group_size.max(1);
        self
    }

    /// Override the sliding attention window (`None` disables sliding window).
    pub fn sliding_window(mut self, window: Option<usize>) -> Self {
        self.sliding_window = window;
        self
    }

    /// Override the KV-cache storage dtype.
    pub fn kv_dtype(mut self, dtype: Dtype) -> Self {
        self.kv_dtype = dtype;
        self
    }

    /// Override whether SageAttention is used during cached decode.
    pub fn sage_attention(mut self, enabled: bool) -> Self {
        self.use_sage_attention = enabled;
        self
    }
}

/// Stacked static-shape multi-layer KV cache for JIT-compiled batched RL rollouts.
///
/// Stores keys and values with shape `[num_layers, batch, num_kv_heads, max_seq_len, head_dim]`
/// (or separate `qk_dim` / `v_dim` when using asymmetric heads such as MLA). Supports optional
/// ring-buffer sliding-window caching (`sliding_window`) and single-op 5D in-place
/// `dynamic_update_slice` updates without copying full layer slabs.
#[module]
#[derive(Debug, Clone)]
pub struct RolloutKvCache {
    pub k: Tensor,
    pub v: Tensor,
    pub num_layers: usize,
    pub max_seq_len: usize,
    pub sliding_window: Option<usize>,
}

impl RolloutKvCache {
    /// Allocate a rollout KV cache with Jacobi's defaults: FP8 (`F8E4M3FN`, or `F16` on Metal)
    /// storage and a `512`-token sliding-window ring buffer ([`default_kv_cache_dtype`],
    /// [`DEFAULT_SLIDING_WINDOW`]).
    pub fn default_rollout(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self::new_sliding_window(
            num_layers,
            batch,
            num_kv_heads,
            DEFAULT_SLIDING_WINDOW,
            head_dim,
            default_kv_cache_dtype(),
        )
    }

    /// Allocate an asymmetric rollout KV cache with Jacobi's defaults (`F8E4M3FN` + `512` sliding window).
    pub fn default_asymmetric(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        qk_dim: usize,
        v_dim: usize,
    ) -> Self {
        Self::new_asymmetric_sliding_window(
            num_layers,
            batch,
            num_kv_heads,
            DEFAULT_SLIDING_WINDOW,
            qk_dim,
            v_dim,
            default_kv_cache_dtype(),
        )
    }

    /// Allocate a rollout KV cache using a [`RolloutConfig`].
    ///
    /// When `config.sliding_window` is `Some(w)`, allocates a compact ring buffer of capacity
    /// `max_seq_len.min(w)` with `sliding_window = Some(w)`.
    pub fn from_config(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        config: &RolloutConfig,
    ) -> Self {
        Self::from_config_asymmetric(
            num_layers,
            batch,
            num_kv_heads,
            max_seq_len,
            head_dim,
            head_dim,
            config,
        )
    }

    /// Allocate an asymmetric rollout KV cache using a [`RolloutConfig`].
    pub fn from_config_asymmetric(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        qk_dim: usize,
        v_dim: usize,
        config: &RolloutConfig,
    ) -> Self {
        match config.sliding_window {
            Some(w) => {
                let cap = if max_seq_len == 0 {
                    w
                } else {
                    max_seq_len.min(w)
                };
                let mut c = Self::new_asymmetric(
                    num_layers,
                    batch,
                    num_kv_heads,
                    cap,
                    qk_dim,
                    v_dim,
                    config.kv_dtype,
                );
                c.sliding_window = Some(w);
                c
            }
            None => Self::new_asymmetric(
                num_layers,
                batch,
                num_kv_heads,
                max_seq_len,
                qk_dim,
                v_dim,
                config.kv_dtype,
            ),
        }
    }

    /// Allocate a zero-initialized multi-layer KV cache with symmetric key/value head dimension.
    pub fn new(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Self {
        Self::new_asymmetric(
            num_layers,
            batch,
            num_kv_heads,
            max_seq_len,
            head_dim,
            head_dim,
            dtype,
        )
    }

    /// Allocate a compact ring-buffer sliding-window KV cache of length `window_size`.
    pub fn new_sliding_window(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        window_size: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Self {
        Self::new_asymmetric_sliding_window(
            num_layers,
            batch,
            num_kv_heads,
            window_size,
            head_dim,
            head_dim,
            dtype,
        )
    }

    /// Allocate a zero-initialized multi-layer KV cache with distinct key (`qk_dim`) and value (`v_dim`) widths.
    pub fn new_asymmetric(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        qk_dim: usize,
        v_dim: usize,
        dtype: Dtype,
    ) -> Self {
        Self {
            k: Tensor::full(
                &[num_layers, batch, num_kv_heads, max_seq_len, qk_dim],
                0.0,
                dtype,
            ),
            v: Tensor::full(
                &[num_layers, batch, num_kv_heads, max_seq_len, v_dim],
                0.0,
                dtype,
            ),
            num_layers,
            max_seq_len,
            sliding_window: None,
        }
    }

    /// Allocate a ring-buffer sliding-window KV cache with distinct key (`qk_dim`) and value (`v_dim`) widths.
    pub fn new_asymmetric_sliding_window(
        num_layers: usize,
        batch: usize,
        num_kv_heads: usize,
        window_size: usize,
        qk_dim: usize,
        v_dim: usize,
        dtype: Dtype,
    ) -> Self {
        let mut c = Self::new_asymmetric(
            num_layers,
            batch,
            num_kv_heads,
            window_size,
            qk_dim,
            v_dim,
            dtype,
        );
        c.sliding_window = Some(window_size);
        c
    }

    /// Attach a sliding attention window to an existing cache.
    pub fn with_sliding_window(mut self, window_size: usize) -> Self {
        self.sliding_window = Some(window_size);
        self
    }

    /// Extract `[batch, num_kv_heads, max_seq_len, dim]` slices for `layer_idx` (scalar `I32`).
    pub fn layer_kv(&self, layer_idx: &Tensor) -> (Tensor, Tensor) {
        let k_l = self.k.dynamic_slice(layer_idx, 1).squeeze(0);
        let v_l = self.v.dynamic_slice(layer_idx, 1).squeeze(0);
        (k_l, v_l)
    }

    /// Write new keys/values `[batch, num_kv_heads, step_len, dim]` at `(layer_idx, pos)` in-place
    /// via a single 5D `dynamic_update_slice` and return the updated cache plus active layer K/V.
    pub fn update_layer(
        &self,
        layer_idx: &Tensor,
        k_new: &Tensor,
        v_new: &Tensor,
        pos: &Tensor,
    ) -> (Self, Tensor, Tensor) {
        let k_dt = self.k.dtype();
        let v_dt = self.v.dtype();
        let kn = if k_new.dtype() != k_dt {
            if k_dt.is_fp8_or_fp4() {
                let lim = k_dt.max_finite();
                k_new.to_f32().clamp(-lim, lim).cast(k_dt)
            } else {
                k_new.to_dtype(k_dt)
            }
        } else {
            k_new.clone()
        };
        let vn = if v_new.dtype() != v_dt {
            if v_dt.is_fp8_or_fp4() {
                let lim = v_dt.max_finite();
                v_new.to_f32().clamp(-lim, lim).cast(v_dt)
            } else {
                v_new.to_dtype(v_dt)
            }
        } else {
            v_new.clone()
        };

        let step_len = kn.shape().get(2).copied().unwrap_or(1);
        let (kn_w, vn_w, write_pos) = if step_len > self.max_seq_len {
            let keep_start = step_len - self.max_seq_len;
            (
                kn.slice_axis(2, keep_start, step_len),
                vn.slice_axis(2, keep_start, step_len),
                Tensor::scalar_i32(0),
            )
        } else {
            let wp = match self.sliding_window {
                Some(w) if self.max_seq_len == w && step_len == 1 => {
                    let wf = w as f64;
                    let pf = pos.to_f32();
                    let q = (&pf / wf).floor();
                    (&pf - q * wf).to_dtype(Dtype::I32)
                }
                _ => pos.to_dtype(Dtype::I32),
            };
            (kn, vn, wp)
        };
        let l_i32 = layer_idx.to_dtype(Dtype::I32);
        let zero = Tensor::scalar_i32(0);

        let next_k = self.k.dynamic_update_slice(
            &kn_w.unsqueeze(0),
            &[&l_i32, &zero, &zero, &write_pos, &zero],
        );
        let next_v = self.v.dynamic_update_slice(
            &vn_w.unsqueeze(0),
            &[&l_i32, &zero, &zero, &write_pos, &zero],
        );
        let k_upd = next_k.dynamic_slice(&l_i32, 1).squeeze(0);
        let v_upd = next_v.dynamic_slice(&l_i32, 1).squeeze(0);
        let next = Self {
            k: next_k,
            v: next_v,
            num_layers: self.num_layers,
            max_seq_len: self.max_seq_len,
            sliding_window: self.sliding_window,
        };
        (next, k_upd, v_upd)
    }

    /// Replicate each prompt's prefilled KV state `group_size` times along the batch axis for GRPO/Best-of-N rollouts.
    pub fn repeat_for_group(&self, group_size: usize) -> Self {
        if group_size <= 1 {
            return self.clone();
        }
        let ks = self.k.shape();
        let vs = self.v.shape();
        if ks.len() != 5 || vs.len() != 5 {
            return Self {
                k: if ks.len() != 5 {
                    self.k.clone()
                } else {
                    Tensor::from_error(Error::msg(format!(
                        "RolloutKvCache::repeat_for_group expects 5D k/v, got {:?} and {:?}",
                        ks, vs
                    )))
                },
                v: self.v.clone(),
                num_layers: self.num_layers,
                max_seq_len: self.max_seq_len,
                sliding_window: self.sliding_window,
            };
        }
        let (l, b, h, s, dk) = (ks[0], ks[1], ks[2], ks[3], ks[4]);
        let dv = vs[4];
        let k_rep = self
            .k
            .unsqueeze(2)
            .broadcast_to(&[l, b, group_size, h, s, dk])
            .reshape(&[l, b * group_size, h, s, dk]);
        let v_rep = self
            .v
            .unsqueeze(2)
            .broadcast_to(&[l, b, group_size, h, s, dv])
            .reshape(&[l, b * group_size, h, s, dv]);
        Self {
            k: k_rep,
            v: v_rep,
            num_layers: self.num_layers,
            max_seq_len: self.max_seq_len,
            sliding_window: self.sliding_window,
        }
    }

    /// Replicate each prompt's prefilled KV state using Jacobi's default group size
    /// ([`DEFAULT_ROLLOUT_GROUP_SIZE`] = `16`).
    pub fn repeat_default_group(&self) -> Self {
        self.repeat_for_group(DEFAULT_ROLLOUT_GROUP_SIZE)
    }

    /// Reorder or select rollout batch slots using 1D integer indices `[new_batch]`.
    pub fn gather_batch(&self, indices: &Tensor) -> Self {
        let idx = indices.to_dtype(Dtype::I32);
        let k = self
            .k
            .permute(&[1, 0, 2, 3, 4])
            .take(&idx)
            .permute(&[1, 0, 2, 3, 4]);
        let v = self
            .v
            .permute(&[1, 0, 2, 3, 4])
            .take(&idx)
            .permute(&[1, 0, 2, 3, 4]);
        Self {
            k,
            v,
            num_layers: self.num_layers,
            max_seq_len: self.max_seq_len,
            sliding_window: self.sliding_window,
        }
    }

    /// Return a zeroed cache with identical shape, dtype, and sliding-window config.
    pub fn reset(&self) -> Self {
        Self {
            k: self.k.zeros_like(),
            v: self.v.zeros_like(),
            num_layers: self.num_layers,
            max_seq_len: self.max_seq_len,
            sliding_window: self.sliding_window,
        }
    }
}

/// Scaled dot-product attention against a static-shape KV cache up to dynamic position `pos`.
///
/// Uses SageAttention (per-head K-smoothing, GQA/MQA collapse, and native FP8 `Q @ K^T` on
/// CUDA/TPU) and a `512`-token sliding window ([`DEFAULT_SLIDING_WINDOW`]) by default for fast
/// batched rollout and decoding. Use [`kv_cache_attention_with_options`] to customize the
/// sliding window or opt out of SageAttention.
pub fn kv_cache_attention(q: &Tensor, k_cache: &Tensor, v_cache: &Tensor, pos: &Tensor) -> Tensor {
    let use_sage = super::flash_attention::sage_attention_default_enabled();
    kv_cache_attention_with_options(
        q,
        k_cache,
        v_cache,
        pos,
        Some(DEFAULT_SLIDING_WINDOW),
        use_sage,
        None,
    )
}

/// KV-cache attention with optional sliding window (`sliding_window`) and SageAttention FP8 `Q @ K^T` (`use_sage`).
pub fn kv_cache_attention_with_options(
    q: &Tensor,
    k_cache: &Tensor,
    v_cache: &Tensor,
    pos: &Tensor,
    sliding_window: Option<usize>,
    use_sage: bool,
    scale: Option<f64>,
) -> Tensor {
    let qs = q.shape();
    let ks = k_cache.shape();
    if qs.len() != 4 || ks.len() != 4 {
        return Tensor::from_error(Error::msg(format!(
            "kv_cache_attention expects 4D q and k_cache, got {:?} and {:?}",
            qs, ks
        )));
    }
    let (b, h_q, t_q, d_qk) = (qs[0], qs[1], qs[2], qs[3]);
    let (h_kv, s_max) = (ks[1], ks[2]);
    let d_v = v_cache.shape()[3];
    let mask = match sliding_window {
        Some(w) => kv_cache_sliding_window_mask(s_max, t_q, pos, w),
        None => kv_cache_mask(s_max, t_q, pos),
    };
    if use_sage || k_cache.dtype().is_fp8_or_fp4() {
        return sage_attention(q, k_cache, v_cache, Some(&mask), scale);
    }
    if t_q == 1 && h_kv > 0 && h_q % h_kv == 0 {
        let n_rep = h_q / h_kv;
        let sc = scale.unwrap_or_else(|| 1.0 / (d_qk as f64).sqrt());
        let out_dt = q.dtype();
        let q_g = q.reshape(&[b, h_kv, n_rep, d_qk]);
        let k_c = if k_cache.dtype() != out_dt {
            k_cache.to_dtype(out_dt)
        } else {
            k_cache.clone()
        };
        let v_c = if v_cache.dtype() != out_dt {
            v_cache.to_dtype(out_dt)
        } else {
            v_cache.clone()
        };
        let mut scores =
            crate::tensor::einsum_in("bhgd,bhsd->bhgs", &[&q_g, &k_c], Dtype::F32) * sc;
        let m_adj = mask.reshape(&[1, 1, 1, s_max]);
        scores = scores + m_adj;
        let probs = scores.softmax().to_dtype(out_dt);
        let out = crate::tensor::einsum_in("bhgs,bhsd->bhgd", &[&probs, &v_c], out_dt);
        return out.reshape(&[b, h_q, 1, d_v]);
    }
    flash_attention_masked(q, k_cache, v_cache, Some(&mask), None, None, scale)
}

/// Extract per-token log-probabilities `log_softmax(logits)[..., token]` in `f32`.
///
/// - `logits`: `[B, T, V]` (or `[B, V]`)
/// - `tokens`: `[B, T]` (or `[B]`) integer token ids.
pub fn gather_token_log_probs(logits: &Tensor, tokens: &Tensor) -> Tensor {
    let nd = logits.ndim();
    if nd < 2 {
        return Tensor::from_error(Error::msg(format!(
            "gather_token_log_probs expects logits rank >= 2, got {:?}",
            logits.shape()
        )));
    }
    let last = nd - 1;
    let lp = log_softmax_axis(&logits.to_f32(), last);
    let idx = tokens.to_dtype(Dtype::I32).unsqueeze(last);
    lp.gather(last, &idx).squeeze(last)
}

/// Run `max_new_tokens` autoregressive rollout steps inside a single XLA `for_loop`.
///
/// `step_fn` takes `(token_ids [B, 1], pos_i32, cache)` and returns
/// `(next_token_ids [B, 1], token_log_prob [B, 1], next_cache)`.
/// Returns `(generated_tokens [B, max_new_tokens], generated_log_probs [B, max_new_tokens], final_cache)`.
pub fn batched_rollout_loop<C, F>(
    max_new_tokens: usize,
    init_token: Tensor,
    init_cache: C,
    start_pos: Tensor,
    step_fn: F,
) -> (Tensor, Tensor, C)
where
    C: crate::module::Module,
    F: Fn(&Tensor, &Tensor, C) -> (Tensor, Tensor, C),
{
    let init_shape = init_token.shape();
    if init_shape.is_empty() {
        return (init_token.clone(), init_token, init_cache);
    }
    let batch = init_shape[0];
    let tok_buf = Tensor::full(&[batch, max_new_tokens], 0.0, init_token.dtype());
    let lp_buf = Tensor::zeros(&[batch, max_new_tokens]);
    let start_pos_i32 = start_pos.to_dtype(Dtype::I32);

    let (_, toks, lps, final_cache) = for_loop(
        max_new_tokens,
        (init_token, tok_buf, lp_buf, init_cache),
        move |i, (cur_tok, t_acc, lp_acc, cache)| {
            let pos = &start_pos_i32 + &i;
            let (next_tok, next_lp, next_cache) = step_fn(&cur_tok, &pos, cache);
            let next_tok_col = if next_tok.ndim() == 1 {
                next_tok.unsqueeze(1)
            } else {
                next_tok
            };
            let next_lp_col = if next_lp.ndim() == 1 {
                next_lp.to_f32().unsqueeze(1)
            } else {
                next_lp.to_f32()
            };
            let t_upd = t_acc.dynamic_update_slice_axis(&next_tok_col, 1, &i);
            let lp_upd = lp_acc.dynamic_update_slice_axis(&next_lp_col, 1, &i);
            (next_tok_col, t_upd, lp_upd, next_cache)
        },
    );
    (toks, lps, final_cache)
}

/// Compute group-relative normalized advantages `(r - mean_g) / (std_g + eps)` for GRPO.
///
/// `rewards` has shape `[num_prompts * group_size]` or `[num_prompts, group_size]`.
/// Output preserves `rewards.shape()`.
pub fn grpo_advantages(rewards: &Tensor, group_size: usize, eps: f64) -> Tensor {
    let orig_shape = rewards.shape();
    let total = rewards.numel();
    if group_size == 0 || total % group_size != 0 {
        return Tensor::from_error(Error::msg(format!(
            "grpo_advantages: rewards numel {} is not divisible by group_size {}",
            total, group_size
        )));
    }
    let groups = total / group_size;
    let r = rewards.to_f32().reshape(&[groups, group_size]);
    let mean = r.mean_axis(1).unsqueeze(1);
    let centered = &r - &mean;
    let var = (&centered * &centered).mean_axis(1).unsqueeze(1);
    let adv = centered / (var + eps).sqrt();
    adv.reshape(&orig_shape)
}

/// Clipped PPO surrogate policy-gradient loss (scalar to minimize).
///
/// - `log_probs`, `old_log_probs`: `[B, T]` (or `[B]`)
/// - `advantages`: broadcastable to `log_probs` (e.g. `[B, T]` or `[B, 1]`)
/// - `mask`: optional `0/1` mask with same shape as `log_probs`.
pub fn ppo_clipped_loss(
    log_probs: &Tensor,
    old_log_probs: &Tensor,
    advantages: &Tensor,
    mask: Option<&Tensor>,
    clip_eps: f64,
) -> Tensor {
    let lp = log_probs.to_f32();
    let old = old_log_probs.to_f32().detach();
    let adv = advantages.to_f32().detach();
    let ratio = (&lp - &old).exp();
    let clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
    let surr1 = &ratio * &adv;
    let surr2 = &clipped * &adv;
    let obj = surr1.minimum(&surr2);
    let loss_per_tok = -&obj;
    match mask {
        Some(m) => {
            let mf = m.to_f32();
            (&loss_per_tok * &mf).sum() / mf.sum().max_scalar(1.0)
        }
        None => loss_per_tok.mean(),
    }
}

/// GRPO policy loss combining clipped PPO surrogate objective with Schulman's unbiased k3 KL penalty.
///
/// `kl_k3 = exp(ref_lp - pi_lp) - (ref_lp - pi_lp) - 1 >= 0`.
pub fn grpo_loss(
    policy_log_probs: &Tensor,
    old_log_probs: &Tensor,
    ref_log_probs: &Tensor,
    advantages: &Tensor,
    mask: Option<&Tensor>,
    clip_eps: f64,
    kl_beta: f64,
) -> Tensor {
    let pi = policy_log_probs.to_f32();
    let old = old_log_probs.to_f32().detach();
    let ref_lp = ref_log_probs.to_f32().detach();
    let adv = advantages.to_f32().detach();

    let ratio = (&pi - &old).exp();
    let clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
    let pg_loss = -(&ratio * &adv).minimum(&(&clipped * &adv));

    let log_ratio = &ref_lp - &pi;
    let kl = log_ratio.exp() - &log_ratio - 1.0;
    let per_tok = pg_loss + kl * kl_beta;

    match mask {
        Some(m) => {
            let mf = m.to_f32();
            (&per_tok * &mf).sum() / mf.sum().max_scalar(1.0)
        }
        None => per_tok.mean(),
    }
}

/// Generalized Advantage Estimation (GAE) computed via reverse `scan`.
///
/// - `rewards`: `[B, T]`
/// - `values`: `[B, T]`
/// - `dones`: `[B, T]` (`1.0` where episode terminated, `0.0` otherwise)
/// - `bootstrap_value`: `[B]` value estimate at `T` (pass zeros for terminal episodes).
///
/// Returns `(advantages [B, T], returns [B, T])`.
pub fn gae_advantages(
    rewards: &Tensor,
    values: &Tensor,
    dones: &Tensor,
    bootstrap_value: &Tensor,
    gamma: f64,
    lambda: f64,
) -> (Tensor, Tensor) {
    let r = rewards.to_f32();
    let v = values.to_f32();
    let d = dones.to_f32();
    let shape = r.shape();
    if shape.len() != 2 {
        let err = Error::msg(format!("gae_advantages expects 2D [B, T], got {:?}", shape));
        return (Tensor::from_error(err.clone()), Tensor::from_error(err));
    }
    let (b, t) = (shape[0], shape[1]);
    let next_vals = if t > 1 {
        Tensor::concat(
            &[
                &v.slice_axis(1, 1, t),
                &bootstrap_value.to_f32().reshape(&[b, 1]),
            ],
            1,
        )
    } else {
        bootstrap_value.to_f32().reshape(&[b, 1])
    };
    let not_done = 1.0 - &d;
    let deltas = &r + &next_vals * &not_done * gamma - &v;

    let deltas_rev = deltas.transpose().reverse(&[0]);
    let nd_rev = not_done.transpose().reverse(&[0]);
    let init_gae = Tensor::zeros(&[b]);
    let gl = gamma * lambda;
    let (_, adv_rev) = scan(
        &(deltas_rev, nd_rev),
        init_gae,
        move |gae, (delta_t, nd_t)| {
            let next_gae = delta_t + gae * nd_t * gl;
            (next_gae.clone(), next_gae)
        },
    );
    let advantages = adv_rev.reverse(&[0]).transpose();
    let returns = &advantages + &v;
    (advantages, returns)
}

/// Direct Preference Optimization (DPO) loss over chosen/rejected sequence log-probabilities.
pub fn dpo_loss(
    policy_chosen_lp: &Tensor,
    policy_rejected_lp: &Tensor,
    ref_chosen_lp: &Tensor,
    ref_rejected_lp: &Tensor,
    beta: f64,
) -> Tensor {
    let pi_diff = policy_chosen_lp.to_f32() - policy_rejected_lp.to_f32();
    let ref_diff = (ref_chosen_lp.to_f32() - ref_rejected_lp.to_f32()).detach();
    let logits = (pi_diff - ref_diff) * beta;
    (-log_sigmoid(&logits)).mean()
}
