use jacobi_macros::module;

use super::{Linear, kv_cache_mask, scaled_dot_product_attention};
use crate::error::Error;
use crate::ir::graph::Dtype;
use crate::rng::{InitRng, with_default_rng};
use crate::tensor::{Tensor, einsum_in};

/// Rotary Position Embeddings (RoPE, NeoX / Llama half-split convention).
///
/// Precomputes `cos` and `sin` tables of shape `[max_seq_len, head_dim / 2]` and rotates
/// queries/keys of shape `[..., seq_len, head_dim]` along the last two axes.
#[module]
#[derive(Debug)]
pub struct RoPE {
    pub cos: Tensor,
    pub sin: Tensor,
    pub head_dim: usize,
    pub max_seq_len: usize,
}

impl RoPE {
    /// Create a RoPE cache with default rotary base `10000.0`.
    pub fn new(head_dim: usize, max_seq_len: usize) -> Self {
        Self::with_base(head_dim, max_seq_len, 10000.0)
    }

    /// Create a RoPE cache with an explicit rotary base (e.g. `500_000.0` for Llama 3).
    pub fn with_base(head_dim: usize, max_seq_len: usize, base: f64) -> Self {
        assert!(
            head_dim > 0 && head_dim % 2 == 0,
            "RoPE head_dim must be a positive even integer, got {}",
            head_dim
        );
        let half = head_dim / 2;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / base.powf((2 * i) as f64 / head_dim as f64))
            .collect();
        let mut cos_vals = Vec::with_capacity(max_seq_len * half);
        let mut sin_vals = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            let p = pos as f64;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_vals.push(angle.cos() as f32);
                sin_vals.push(angle.sin() as f32);
            }
        }
        Self {
            cos: Tensor::from_f32(&cos_vals, &[max_seq_len, half]),
            sin: Tensor::from_f32(&sin_vals, &[max_seq_len, half]),
            head_dim,
            max_seq_len,
        }
    }

    /// Apply rotary embeddings to `x` (`[..., seq_len, head_dim]`) starting at position `offset`.
    pub fn apply(&self, x: &Tensor, offset: usize) -> Tensor {
        let shape = x.shape();
        if shape.len() < 2 {
            return Tensor::from_error(Error::msg(format!(
                "RoPE::apply expects rank >= 2 ([..., seq_len, head_dim]), got {:?}",
                shape
            )));
        }
        let seq_len = shape[shape.len() - 2];
        let dim = shape[shape.len() - 1];
        if dim != self.head_dim {
            return Tensor::from_error(Error::msg(format!(
                "RoPE::apply head_dim mismatch: expected {}, got {}",
                self.head_dim, dim
            )));
        }
        if offset + seq_len > self.max_seq_len {
            return Tensor::from_error(Error::msg(format!(
                "RoPE::apply range {}..{} exceeds max_seq_len {}",
                offset,
                offset + seq_len,
                self.max_seq_len
            )));
        }
        let cos = self.cos.slice_axis(0, offset, offset + seq_len);
        let sin = self.sin.slice_axis(0, offset, offset + seq_len);
        apply_rotary(x, &cos, &sin, self.head_dim)
    }

    /// Apply rotary embeddings at a dynamic scalar position `offset` (for `jit` / `for_loop` decoding).
    pub fn apply_dynamic(&self, x: &Tensor, offset: &Tensor) -> Tensor {
        let shape = x.shape();
        if shape.len() < 2 {
            return Tensor::from_error(Error::msg(format!(
                "RoPE::apply_dynamic expects rank >= 2, got {:?}",
                shape
            )));
        }
        let seq_len = shape[shape.len() - 2];
        let dim = shape[shape.len() - 1];
        if dim != self.head_dim {
            return Tensor::from_error(Error::msg(format!(
                "RoPE::apply_dynamic head_dim mismatch: expected {}, got {}",
                self.head_dim, dim
            )));
        }
        let cos = self.cos.dynamic_slice(offset, seq_len);
        let sin = self.sin.dynamic_slice(offset, seq_len);
        apply_rotary(x, &cos, &sin, self.head_dim)
    }
}

fn apply_rotary(x: &Tensor, cos: &Tensor, sin: &Tensor, head_dim: usize) -> Tensor {
    let orig_dtype = x.dtype();
    let half = head_dim / 2;
    let last = x.ndim() - 1;
    let cos = if cos.dtype() != orig_dtype {
        cos.to_dtype(orig_dtype)
    } else {
        cos.clone()
    };
    let sin = if sin.dtype() != orig_dtype {
        sin.to_dtype(orig_dtype)
    } else {
        sin.clone()
    };
    let x1 = x.slice_axis(last, 0, half);
    let x2 = x.slice_axis(last, half, head_dim);
    let out1 = &x1 * &cos - &x2 * &sin;
    let out2 = &x1 * &sin + &x2 * &cos;
    Tensor::concat(&[&out1, &out2], last)
}

/// Pre-allocated Key-Value cache (`[batch, num_kv_heads, max_seq_len, head_dim]`)
/// for autoregressive Transformer decoding.
#[module]
#[derive(Debug)]
pub struct KvCache {
    pub k: Tensor,
    pub v: Tensor,
    pub len: usize,
    pub max_seq_len: usize,
}

impl KvCache {
    /// Allocate an `f32` KV cache with static capacity `max_seq_len`.
    pub fn new(batch: usize, num_kv_heads: usize, max_seq_len: usize, head_dim: usize) -> Self {
        Self::with_dtype(batch, num_kv_heads, max_seq_len, head_dim, Dtype::F32)
    }

    /// Allocate a KV cache with an explicit element dtype (e.g. `Dtype::BF16`).
    pub fn with_dtype(
        batch: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Self {
        let shape = [batch, num_kv_heads, max_seq_len, head_dim];
        Self {
            k: Tensor::full(&shape, 0.0, dtype),
            v: Tensor::full(&shape, 0.0, dtype),
            len: 0,
            max_seq_len,
        }
    }

    /// Append `k_new` and `v_new` (`[batch, num_kv_heads, step_len, head_dim]`) into the cache
    /// and return `(k_cached, v_cached)` covering `0..self.len`.
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> (Tensor, Tensor) {
        let kshape = k_new.shape();
        if kshape.len() != 4 {
            let err = Error::msg(format!(
                "KvCache::append expects 4D [B, H_kv, T, D], got {:?}",
                kshape
            ));
            return (Tensor::from_error(err.clone()), Tensor::from_error(err));
        }
        let step_len = kshape[2];
        let next_len = self.len + step_len;
        if next_len > self.max_seq_len {
            let err = Error::msg(format!(
                "KvCache overflow: {} + {} > max_seq_len {}",
                self.len, step_len, self.max_seq_len
            ));
            return (Tensor::from_error(err.clone()), Tensor::from_error(err));
        }

        self.k = write_cache_slice(&self.k, k_new, self.len, self.max_seq_len);
        self.v = write_cache_slice(&self.v, v_new, self.len, self.max_seq_len);
        self.len = next_len;

        (
            self.k.slice_axis(2, 0, self.len),
            self.v.slice_axis(2, 0, self.len),
        )
    }

    /// Write `k_new` and `v_new` (`[batch, num_kv_heads, step_len, head_dim]`) at dynamic scalar
    /// sequence position `pos` using `stablehlo.dynamic_update_slice`, returning the full
    /// fixed-shape `(self.k, self.v)` buffers (`[batch, num_kv_heads, max_seq_len, head_dim]`).
    ///
    /// Keeps shapes static across every decode step so `jit` compiles one executable and donates
    /// `self.k` and `self.v` in place via `tf.aliasing_output`.
    pub fn update_dynamic(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        pos: &Tensor,
    ) -> (Tensor, Tensor) {
        let kshape = k_new.shape();
        if kshape.len() != 4 {
            let err = Error::msg(format!(
                "KvCache::update_dynamic expects 4D [B, H_kv, T, D], got {:?}",
                kshape
            ));
            return (Tensor::from_error(err.clone()), Tensor::from_error(err));
        }
        self.k = self.k.dynamic_update_slice_axis(k_new, 2, pos);
        self.v = self.v.dynamic_update_slice_axis(v_new, 2, pos);
        (self.k.clone(), self.v.clone())
    }

    /// Clear cached keys and values and reset sequence position to `0`.
    pub fn reset(&mut self) {
        self.k = self.k.zeros_like();
        self.v = self.v.zeros_like();
        self.len = 0;
    }
}

fn write_cache_slice(buf: &Tensor, new_slice: &Tensor, start: usize, max_len: usize) -> Tensor {
    let end = start + new_slice.shape()[2];
    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
    if start > 0 {
        parts.push(buf.slice_axis(2, 0, start));
    }
    parts.push(if new_slice.dtype() != buf.dtype() {
        new_slice.to_dtype(buf.dtype())
    } else {
        new_slice.clone()
    });
    if end < max_len {
        parts.push(buf.slice_axis(2, end, max_len));
    }
    if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::concat(&refs, 2)
    }
}

/// Multi-Head Attention supporting standard MHA, Grouped-Query Attention (GQA),
/// and Multi-Query Attention (MQA), with optional [`RoPE`] and [`KvCache`].
#[module]
#[derive(Debug)]
pub struct MultiheadAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl MultiheadAttention {
    /// Standard Multi-Head Attention (`num_kv_heads == num_heads`).
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        Self::gqa(embed_dim, num_heads, num_heads)
    }

    /// Grouped-Query Attention (`1 < num_kv_heads < num_heads`) or Multi-Query Attention (`num_kv_heads == 1`).
    pub fn gqa(embed_dim: usize, num_heads: usize, num_kv_heads: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, embed_dim, num_heads, num_kv_heads))
    }

    pub fn with_rng(
        rng: &mut InitRng,
        embed_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
    ) -> Self {
        assert!(
            num_heads > 0 && embed_dim % num_heads == 0,
            "embed_dim ({}) must be divisible by num_heads ({})",
            embed_dim,
            num_heads
        );
        assert!(
            num_kv_heads > 0 && num_heads % num_kv_heads == 0,
            "num_heads ({}) must be divisible by num_kv_heads ({})",
            num_heads,
            num_kv_heads
        );
        let head_dim = embed_dim / num_heads;
        let kv_dim = num_kv_heads * head_dim;
        Self {
            q_proj: Linear::with_rng(rng, embed_dim, embed_dim),
            k_proj: Linear::with_rng(rng, embed_dim, kv_dim),
            v_proj: Linear::with_rng(rng, embed_dim, kv_dim),
            out_proj: Linear::with_rng(rng, embed_dim, embed_dim),
            num_heads,
            num_kv_heads,
            head_dim,
        }
    }

    /// Self-attention forward pass on `x` of shape `[batch, seq_len, embed_dim]`.
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Tensor {
        self.attend(x, None, 0, None, mask)
    }

    /// Self-attention with Rotary Position Embeddings starting at position `offset`.
    pub fn forward_with_rope(
        &self,
        x: &Tensor,
        rope: &RoPE,
        offset: usize,
        mask: Option<&Tensor>,
    ) -> Tensor {
        self.attend(x, Some(rope), offset, None, mask)
    }

    /// Incremental self-attention using a pre-allocated [`KvCache`] (and optional [`RoPE`]).
    pub fn forward_with_cache(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        cache: &mut KvCache,
        mask: Option<&Tensor>,
    ) -> Tensor {
        let offset = cache.len;
        self.attend(x, rope, offset, Some(cache), mask)
    }

    /// Fixed-shape dynamic-position self-attention for single-graph `jit` decoding with in-place
    /// [`KvCache`] buffer donation. When `mask` is `None`, applies [`kv_cache_mask`] automatically.
    pub fn forward_with_dynamic_cache(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        cache: &mut KvCache,
        pos: &Tensor,
        mask: Option<&Tensor>,
    ) -> Tensor {
        let shape = x.shape();
        if shape.len() != 3 {
            return Tensor::from_error(Error::msg(format!(
                "MultiheadAttention expects 3D [batch, seq_len, embed_dim], got {:?}",
                shape
            )));
        }
        let (batch, seq_len, embed_dim) = (shape[0], shape[1], shape[2]);
        let mut q = self
            .q_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let mut k = self
            .k_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);

        if let Some(r) = rope {
            q = r.apply_dynamic(&q, pos);
            k = r.apply_dynamic(&k, pos);
        }

        let (kc, vc) = cache.update_dynamic(&k, &v, pos);
        let auto_mask;
        let eff_mask = match mask {
            Some(m) => Some(m),
            None => {
                auto_mask = kv_cache_mask(cache.max_seq_len, seq_len, pos);
                Some(&auto_mask)
            }
        };
        let ctx = gqa_sdpa(&q, &kc, &vc, self.num_heads, self.num_kv_heads, eff_mask)
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, embed_dim]);
        self.out_proj.forward(&ctx)
    }

    fn attend(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        offset: usize,
        cache: Option<&mut KvCache>,
        mask: Option<&Tensor>,
    ) -> Tensor {
        let shape = x.shape();
        if shape.len() != 3 {
            return Tensor::from_error(Error::msg(format!(
                "MultiheadAttention expects 3D [batch, seq_len, embed_dim], got {:?}",
                shape
            )));
        }
        let (batch, seq_len, embed_dim) = (shape[0], shape[1], shape[2]);
        let mut q = self
            .q_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let mut k = self
            .k_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);
        let mut v = self
            .v_proj
            .forward(x)
            .reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
            .permute(&[0, 2, 1, 3]);

        if let Some(r) = rope {
            q = r.apply(&q, offset);
            k = r.apply(&k, offset);
        }

        if let Some(kv) = cache {
            let (kc, vc) = kv.append(&k, &v);
            k = kc;
            v = vc;
        }

        let ctx = gqa_sdpa(&q, &k, &v, self.num_heads, self.num_kv_heads, mask)
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, embed_dim]);
        self.out_proj.forward(&ctx)
    }
}

/// Zero-copy GQA/MQA scaled dot-product attention avoiding `n_rep`-fold KV cache duplication.
fn gqa_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    mask: Option<&Tensor>,
) -> Tensor {
    if num_heads == num_kv_heads {
        return scaled_dot_product_attention(q, k, v, mask);
    }
    let orig_dtype = q.dtype();
    let qs = q.shape();
    let (b, _, t_q, d) = (qs[0], qs[1], qs[2], qs[3]);
    let n_rep = num_heads / num_kv_heads;
    let q5 = q.reshape(&[b, num_kv_heads, n_rep, t_q, d]);
    let scale = 1.0 / (d as f64).sqrt();
    let mut scores = if orig_dtype.is_low_precision() {
        einsum_in("bhgqd,bhkd->bhgqk", &[&q5, k], orig_dtype).to_f32() * scale
    } else {
        einsum_in("bhgqd,bhkd->bhgqk", &[&q5, k], orig_dtype) * scale
    };
    if let Some(m) = mask {
        let m_adj = if m.ndim() == 4 {
            let ms = m.shape();
            if ms[1] == num_heads {
                m.reshape(&[ms[0], num_kv_heads, n_rep, ms[2], ms[3]])
            } else {
                m.unsqueeze(2)
            }
        } else {
            m.clone()
        };
        let m_cast = if m_adj.dtype() != scores.dtype() {
            m_adj.to_dtype(scores.dtype())
        } else {
            m_adj
        };
        scores = scores + m_cast;
    }
    let probs = scores.softmax();
    let out5 = if orig_dtype.is_low_precision() {
        einsum_in(
            "bhgqk,bhkd->bhgqd",
            &[&probs.to_dtype(orig_dtype), v],
            orig_dtype,
        )
    } else {
        einsum_in("bhgqk,bhkd->bhgqd", &[&probs, v], orig_dtype)
    };
    out5.reshape(&[b, num_heads, t_q, d])
}
