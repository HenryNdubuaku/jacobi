//! Rotary Position Embeddings ([`RoPE`]), key-value caching ([`KvCache`]), and
//! [`MultiheadAttention`] with Grouped-Query Attention (GQA) support.

use jacobi_macros::module;

use super::{
    DEFAULT_KV_CACHE_DTYPE, DEFAULT_SLIDING_WINDOW, Documents, Linear, flash_attention_documents,
    kv_cache_mask, kv_cache_sliding_window_mask, sage_attention, scaled_dot_product_attention,
};
use crate::error::Error;
use crate::ir::graph::Dtype;
use crate::rng::{InitRng, with_default_rng};
use crate::tensor::{Tensor, einsum_in};

/// Precomputed Rotary Position Embedding (RoPE) cosine and sine tables.
#[module]
#[derive(Debug)]
pub struct RoPE {
    /// Precomputed cosine table `[max_seq_len, head_dim / 2]`.
    pub cos: Tensor,
    /// Precomputed sine table `[max_seq_len, head_dim / 2]`.
    pub sin: Tensor,
    /// Per-head feature dimension (must be even).
    pub head_dim: usize,
    /// Maximum supported sequence position.
    pub max_seq_len: usize,
}

impl RoPE {
    /// Creates RoPE tables with the standard base frequency `10000.0`.
    pub fn new(head_dim: usize, max_seq_len: usize) -> Self {
        Self::with_base(head_dim, max_seq_len, 10000.0)
    }

    /// Creates RoPE tables with a custom rotary frequency `base`.
    pub fn with_base(head_dim: usize, max_seq_len: usize, base: f64) -> Self {
        assert!(
            head_dim > 0 && head_dim % 2 == 0,
            "RoPE head_dim must be a positive even integer, got {}",
            head_dim
        );
        let half = head_dim / 2;
        let pos = Tensor::arange(0.0, max_seq_len as f64, 1.0).reshape(&[max_seq_len, 1]);
        let idx = Tensor::arange(0.0, half as f64, 1.0).reshape(&[1, half]);
        let inv_freq = (&idx * (-2.0 * base.ln() / head_dim as f64)).exp();
        let angles = pos.matmul(&inv_freq);
        Self {
            cos: angles.cos(),
            sin: angles.sin(),
            head_dim,
            max_seq_len,
        }
    }

    /// Applies rotary embeddings to `x` (`[..., seq_len, head_dim]`) starting at static position `offset`.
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

    /// Applies rotary embeddings starting at a dynamic scalar tensor position `offset` (JIT-friendly).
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

impl RoPE {
    /// Applies rotary embeddings to `x` (`[B, T, H, head_dim]`) at per-token positions
    /// `positions` (`[B, T]` integers), for example each token's position within its packed
    /// document ([`crate::nn::Documents::positions`]).
    pub fn apply_positions(&self, x: &Tensor, positions: &Tensor) -> Tensor {
        let shape = x.shape();
        if shape.len() != 4 || shape[3] != self.head_dim || positions.shape() != shape[..2] {
            return Tensor::from_error(Error::msg(format!(
                "RoPE::apply_positions expects x [B, T, H, {}] and positions [B, T], got {:?} and {:?}",
                self.head_dim,
                shape,
                positions.shape()
            )));
        }
        let (b, t, half) = (shape[0], shape[1], self.head_dim / 2);
        let ids = positions.to_i32();
        let cos = self.cos.take(&ids).reshape(&[b, t, 1, half]);
        let sin = self.sin.take(&ids).reshape(&[b, t, 1, half]);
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

/// Fixed-capacity key-value cache `[batch, num_kv_heads, max_seq_len, head_dim]` for autoregressive decoding.
#[module]
#[derive(Debug)]
pub struct KvCache {
    /// Cached key tensor `[batch, num_kv_heads, max_seq_len, head_dim]`.
    pub k: Tensor,
    /// Cached value tensor `[batch, num_kv_heads, max_seq_len, head_dim]`.
    pub v: Tensor,
    /// Number of valid cached sequence positions (for static [`KvCache::append`]).
    pub len: usize,
    /// Maximum sequence capacity along axis 2.
    pub max_seq_len: usize,
    /// Optional sliding attention window (defaults to `Some(512)` via [`DEFAULT_SLIDING_WINDOW`]).
    pub sliding_window: Option<usize>,
}

impl KvCache {
    /// Allocates a zero-initialized `f32` KV cache with default sliding window (`512`).
    pub fn new(batch: usize, num_kv_heads: usize, max_seq_len: usize, head_dim: usize) -> Self {
        Self::with_dtype(batch, num_kv_heads, max_seq_len, head_dim, Dtype::F32)
    }

    /// Allocates a zero-initialized FP8 (`F8E4M3FN`) KV cache with Jacobi's default sliding window (`512`).
    pub fn new_fp8(batch: usize, num_kv_heads: usize, max_seq_len: usize, head_dim: usize) -> Self {
        Self::with_dtype(
            batch,
            num_kv_heads,
            max_seq_len,
            head_dim,
            DEFAULT_KV_CACHE_DTYPE,
        )
    }

    /// Allocates a zero-initialized KV cache with explicit element `dtype` and default sliding window (`512`).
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
            sliding_window: Some(DEFAULT_SLIDING_WINDOW),
        }
    }

    /// Override the sliding attention window (`None` disables windowing).
    pub fn with_sliding_window(mut self, window: Option<usize>) -> Self {
        self.sliding_window = window;
        self
    }

    /// Appends `k_new` and `v_new` (`[B, H_kv, T, D]`) at `self.len` and returns the active prefix.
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

    /// Writes `k_new` and `v_new` at dynamic tensor offset `pos` via `dynamic_update_slice` and
    /// returns the full static-shape cache buffers (for static-shape JIT decoding).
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
        let kn = cast_cache_tensor(k_new, self.k.dtype());
        let vn = cast_cache_tensor(v_new, self.v.dtype());
        self.k = self.k.dynamic_update_slice_axis(&kn, 2, pos);
        self.v = self.v.dynamic_update_slice_axis(&vn, 2, pos);
        (self.k.clone(), self.v.clone())
    }

    /// Zeroes both cache buffers and resets `len` to `0`.
    pub fn reset(&mut self) {
        self.k = self.k.zeros_like();
        self.v = self.v.zeros_like();
        self.len = 0;
    }
}

fn cast_cache_tensor(t: &Tensor, dt: Dtype) -> Tensor {
    if t.dtype() == dt {
        t.clone()
    } else if dt.is_fp8_or_fp4() {
        let lim = dt.max_finite();
        t.to_f32().clamp(-lim, lim).cast(dt)
    } else {
        t.to_dtype(dt)
    }
}

fn write_cache_slice(buf: &Tensor, new_slice: &Tensor, start: usize, max_len: usize) -> Tensor {
    let end = start + new_slice.shape()[2];
    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
    if start > 0 {
        parts.push(buf.slice_axis(2, 0, start));
    }
    parts.push(cast_cache_tensor(new_slice, buf.dtype()));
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

/// Multi-head and Grouped-Query Attention (GQA) projection block operating on `[B, T, D]`.
#[module]
#[derive(Debug)]
pub struct MultiheadAttention {
    /// Query projection `[embed_dim, embed_dim]`.
    pub q_proj: Linear,
    /// Key projection `[embed_dim, num_kv_heads * head_dim]`.
    pub k_proj: Linear,
    /// Value projection `[embed_dim, num_kv_heads * head_dim]`.
    pub v_proj: Linear,
    /// Output projection `[embed_dim, embed_dim]`.
    pub out_proj: Linear,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value heads (`num_heads` for MHA, divisor of `num_heads` for GQA/MQA).
    pub num_kv_heads: usize,
    /// Dimension per attention head (`embed_dim / num_heads`).
    pub head_dim: usize,
}

impl MultiheadAttention {
    /// Creates a standard multi-head attention layer (`num_kv_heads == num_heads`).
    pub fn new(embed_dim: usize, num_heads: usize) -> Self {
        Self::gqa(embed_dim, num_heads, num_heads)
    }

    /// Creates a Grouped-Query Attention layer with `num_kv_heads` shared across query head groups.
    pub fn gqa(embed_dim: usize, num_heads: usize, num_kv_heads: usize) -> Self {
        with_default_rng(|rng| Self::with_rng(rng, embed_dim, num_heads, num_kv_heads))
    }

    /// Creates a multi-head or GQA layer initialized from an explicit [`InitRng`].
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

    /// Computes self-attention over `x` (`[batch, seq_len, embed_dim]`) with an optional additive `mask`.
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Tensor {
        self.attend(x, None, 0, None, mask)
    }

    /// Computes self-attention over documents packed into `x` (`[batch, seq_len, embed_dim]`):
    /// no attention across documents, a bidirectional prefix where [`Documents`] gives one, and
    /// RoPE (if given) at each token's position within its document. The query, key and value
    /// projections run as one matmul, and the attention as [`flash_attention_documents`] (cuDNN's
    /// ragged flash attention on CUDA, masked attention elsewhere).
    pub fn forward_documents(
        &self,
        x: &Tensor,
        rope: Option<&RoPE>,
        documents: &Documents,
    ) -> Tensor {
        let shape = x.shape();
        if shape.len() != 3 {
            return Tensor::from_error(Error::msg(format!(
                "MultiheadAttention expects 3D [batch, seq_len, embed_dim], got {:?}",
                shape
            )));
        }
        let (b, t, embed_dim) = (shape[0], shape[1], shape[2]);
        let (hq, hk, d) = (self.num_heads, self.num_kv_heads, self.head_dim);
        let [q, k, v] = self.project_qkv(x);
        let mut q = q.reshape(&[b, t, hq, d]);
        let mut k = k.reshape(&[b, t, hk, d]);
        let v = v.reshape(&[b, t, hk, d]);
        if let Some(r) = rope {
            q = r.apply_positions(&q, documents.positions());
            k = r.apply_positions(&k, documents.positions());
        }
        let ctx =
            flash_attention_documents(&q, &k, &v, documents, None).reshape(&[b, t, embed_dim]);
        self.out_proj.forward(&ctx)
    }

    /// Computes self-attention with [`RoPE`] applied at static position `offset`.
    pub fn forward_with_rope(
        &self,
        x: &Tensor,
        rope: &RoPE,
        offset: usize,
        mask: Option<&Tensor>,
    ) -> Tensor {
        self.attend(x, Some(rope), offset, None, mask)
    }

    /// Computes cached attention, appending new keys/values to `cache` at `cache.len`.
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

    /// Computes static-shape JIT-friendly cached attention at dynamic position `pos`.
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
                auto_mask = match cache.sliding_window {
                    Some(w) => kv_cache_sliding_window_mask(cache.max_seq_len, seq_len, pos, w),
                    None => kv_cache_mask(cache.max_seq_len, seq_len, pos),
                };
                Some(&auto_mask)
            }
        };
        let use_sage = super::flash_attention::sage_attention_default_enabled();
        let ctx_heads = if use_sage {
            sage_attention(&q, &kc, &vc, eff_mask, None)
        } else {
            gqa_sdpa(&q, &kc, &vc, self.num_heads, self.num_kv_heads, eff_mask)
        };
        let ctx = ctx_heads
            .permute(&[0, 2, 1, 3])
            .reshape(&[batch, seq_len, embed_dim]);
        self.out_proj.forward(&ctx)
    }

    /// The query, key and value projections of `x`, as one matmul.
    fn project_qkv(&self, x: &Tensor) -> [Tensor; 3] {
        let (q, k, v) = (&self.q_proj, &self.k_proj, &self.v_proj);
        let mut out = super::functional::fused_matmul(x, &[&q.w, &k.w, &v.w]).into_iter();
        let mut next = |p: &Linear| out.next().unwrap() + &p.b;
        [next(q), next(k), next(v)]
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
        let [q, k, v] = self.project_qkv(x);
        let heads = |t: Tensor, h: usize| {
            t.reshape(&[batch, seq_len, h, self.head_dim])
                .permute(&[0, 2, 1, 3])
        };
        let mut q = heads(q, self.num_heads);
        let mut k = heads(k, self.num_kv_heads);
        let mut v = heads(v, self.num_kv_heads);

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
