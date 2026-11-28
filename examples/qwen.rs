use std::time::Instant;

use jacobi::prelude::*;

#[module]
struct QwenBlock {
    in_norm: RmsNorm,
    attn: MultiheadAttention,
    post_norm: RmsNorm,
    gate_w: Tensor,
    up_w: Tensor,
    down_w: Tensor,
}

impl QwenBlock {
    fn forward(
        &self,
        x: &Tensor,
        rope: &RoPE,
        cache: &mut KvCache,
        pos: &Tensor,
        mask: &Tensor,
    ) -> Tensor {
        let h = self.in_norm.forward(x);
        let x = x + self
            .attn
            .forward_with_dynamic_cache(&h, Some(rope), cache, pos, Some(mask));
        let h2 = self.post_norm.forward(&x);
        let gate = h2.matmul(&self.gate_w);
        let up = h2.matmul(&self.up_w);
        let mlp = nn::swiglu(&gate, &up).matmul(&self.down_w);
        x + mlp
    }
}

#[module]
struct QwenModel {
    embed: Embedding,
    layers: Vec<QwenBlock>,
    norm: RmsNorm,
    lm_head_w: Option<Tensor>,
    rope: RoPE,
    num_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
}

impl QwenModel {
    fn from_hf(repo: &str, max_seq_len: usize, compute_dtype: Dtype) -> Result<(Self, u32)> {
        let cfg = hub::load_config(repo)?;
        let hidden = cfg["hidden_size"].as_u64().unwrap_or(896) as usize;
        let num_layers = cfg["num_hidden_layers"].as_u64().unwrap_or(24) as usize;
        let num_heads = cfg["num_attention_heads"].as_u64().unwrap_or(14) as usize;
        let num_kv_heads = cfg["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
        let head_dim = hidden / num_heads;
        let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6);
        let rope_theta = cfg["rope_theta"].as_f64().unwrap_or(1_000_000.0);
        let eos_id = cfg["eos_token_id"].as_u64().unwrap_or(151643) as u32;

        let weights = hub::load_safetensors(repo)?;
        let get = |name: &str| -> Result<Tensor> {
            let t = weights
                .get(name)
                .ok_or_else(|| Error::msg(format!("missing weight '{}'", name)))?;
            Ok(if t.dtype() != compute_dtype {
                t.to_dtype(compute_dtype)
            } else {
                t.clone()
            })
        };
        let get_t = |name: &str| -> Result<Tensor> {
            let t = get(name)?;
            eval(|| t.transpose())
        };

        let embed_w = get("model.embed_tokens.weight")?;
        let lm_head_w = if weights.contains_key("lm_head.weight") {
            Some(get_t("lm_head.weight")?)
        } else {
            None
        };
        let norm = RmsNorm {
            gain: get("model.norm.weight")?,
            eps,
        };

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("model.layers.{i}");
            let attn = MultiheadAttention {
                q_proj: Linear {
                    w: get_t(&format!("{p}.self_attn.q_proj.weight"))?,
                    b: get(&format!("{p}.self_attn.q_proj.bias"))?,
                },
                k_proj: Linear {
                    w: get_t(&format!("{p}.self_attn.k_proj.weight"))?,
                    b: get(&format!("{p}.self_attn.k_proj.bias"))?,
                },
                v_proj: Linear {
                    w: get_t(&format!("{p}.self_attn.v_proj.weight"))?,
                    b: get(&format!("{p}.self_attn.v_proj.bias"))?,
                },
                out_proj: Linear {
                    w: get_t(&format!("{p}.self_attn.o_proj.weight"))?,
                    b: Tensor::full(&[hidden], 0.0, compute_dtype),
                },
                num_heads,
                num_kv_heads,
                head_dim,
            };
            layers.push(QwenBlock {
                in_norm: RmsNorm {
                    gain: get(&format!("{p}.input_layernorm.weight"))?,
                    eps,
                },
                attn,
                post_norm: RmsNorm {
                    gain: get(&format!("{p}.post_attention_layernorm.weight"))?,
                    eps,
                },
                gate_w: get_t(&format!("{p}.mlp.gate_proj.weight"))?,
                up_w: get_t(&format!("{p}.mlp.up_proj.weight"))?,
                down_w: get_t(&format!("{p}.mlp.down_proj.weight"))?,
            });
        }

        let rope = RoPE::with_base(head_dim, max_seq_len, rope_theta);
        Ok((
            Self {
                embed: Embedding { w: embed_w },
                layers,
                norm,
                lm_head_w,
                rope,
                num_kv_heads,
                head_dim,
                max_seq_len,
            },
            eos_id,
        ))
    }

    fn new_caches(&self, dtype: Dtype) -> Vec<KvCache> {
        (0..self.layers.len())
            .map(|_| {
                KvCache::with_dtype(1, self.num_kv_heads, self.max_seq_len, self.head_dim, dtype)
            })
            .collect()
    }

    /// Run one prefill or decode step (`ids`: `[1, T]`) and return the next greedy token ID (`scalar i32`).
    fn forward_next_token(&self, ids: &Tensor, caches: &mut [KvCache], pos: &Tensor) -> Tensor {
        let seq_len = ids.shape()[1];
        let mask = nn::kv_cache_mask(self.max_seq_len, seq_len, pos);
        let mut h = self.embed.forward(&ids.reshape(&[seq_len])).unsqueeze(0);
        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, &self.rope, cache, pos, &mask);
        }
        let last = self
            .norm
            .forward(&h.slice_axis(1, seq_len - 1, seq_len))
            .reshape(&[self.norm.gain.shape()[0]]);
        let logits = match &self.lm_head_w {
            Some(w) => last.matmul(w),
            None => einsum("i,vi->v", &[&last, &self.embed.w]),
        };
        logits.argmax()
    }
}

fn main() -> Result<()> {
    let repo = std::env::var("JACOBI_HF_MODEL").unwrap_or_else(|_| "Qwen/Qwen2.5-0.5B".to_string());
    let prompt =
        std::env::var("JACOBI_PROMPT").unwrap_or_else(|_| "The capital of France is".to_string());
    let max_new_tokens: usize = std::env::var("JACOBI_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let max_seq_len: usize = 256;

    let backend = backend_name()?;
    let compute_dtype = match std::env::var("JACOBI_DTYPE").ok().as_deref() {
        Some("bf16") => Dtype::BF16,
        Some("f16") => Dtype::F16,
        Some("f32") => Dtype::F32,
        _ if backend == "cpu" => Dtype::F32,
        _ if backend == "metal" => Dtype::F16,
        _ => Dtype::BF16,
    };

    println!("loading {} on {} ({})...", repo, backend, compute_dtype);
    let t_load = Instant::now();
    let tok = Tokenizer::from_pretrained(&repo)?;
    let (model, eos_id) = QwenModel::from_hf(&repo, max_seq_len, compute_dtype)?;
    println!(
        "loaded {:.1}M params in {:.2}s",
        model.num_params() as f64 / 1e6,
        t_load.elapsed().as_secs_f64()
    );

    let prompt_ids = tok.encode(&prompt)?;
    let prompt_len = prompt_ids.len();
    let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&id| id as i32).collect();
    let prompt_tensor = Tensor::from_i32(&prompt_i32, &[1, prompt_len]);

    let prefill_model = model.clone();
    let prefill_fn = jit(
        move |(ids, mut caches, pos): (Tensor, Vec<KvCache>, Tensor)| {
            let next_tok = prefill_model
                .forward_next_token(&ids, &mut caches, &pos)
                .reshape(&[1, 1]);
            let next_pos = &pos + (ids.shape()[1] as f64);
            (caches, next_tok, next_pos)
        },
    );

    let decode_model = model.clone();
    let decode_fn = jit(
        move |(tok_id, mut caches, pos): (Tensor, Vec<KvCache>, Tensor)| {
            let next_tok = decode_model
                .forward_next_token(&tok_id, &mut caches, &pos)
                .reshape(&[1, 1]);
            let next_pos = &pos + 1.0;
            (caches, next_tok, next_pos)
        },
    );

    // Optional external-weight MLIR export of the fixed-shape decode step
    if std::env::var("JACOBI_EXPORT_MLIR").ok().as_deref() == Some("1") {
        let sample_caches = model.new_caches(compute_dtype);
        let sample_in = (
            Tensor::from_i32(&[0], &[1, 1]),
            sample_caches,
            Tensor::scalar_i64(0),
        );
        let (mlir, weight_names) = jacobi::io::export::trace_export_mlir_external(
            &model,
            &sample_in,
            |m, (tok, mut cs, pos)| {
                let next = m.forward_next_token(&tok, &mut cs, &pos).reshape(&[1, 1]);
                let next_pos = &pos + 1.0;
                (cs, next, next_pos)
            },
        )?;
        let out_path = std::env::temp_dir().join("qwen_decode.mlir");
        std::fs::write(&out_path, &mlir)?;
        println!(
            "exported decode StableHLO graph to {} ({:.1} KB, {} external weights)",
            out_path.display(),
            mlir.len() as f64 / 1024.0,
            weight_names.len()
        );
    }

    let mut caches = model.new_caches(compute_dtype);
    let t_prefill = Instant::now();
    let mut cur_tok;
    let mut cur_pos;
    (caches, cur_tok, cur_pos) = prefill_fn.call((prompt_tensor, caches, Tensor::scalar_i64(0)))?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

    // Warm up decode compilation on step 1, then run steady-state on-device decode with zero
    // host->device uploads per token.
    let mut generated_tensors: Vec<Tensor> = vec![cur_tok.clone()];
    let mut decode_start = None;
    let mut timed_tokens = 0usize;
    let steps = max_new_tokens.min(max_seq_len.saturating_sub(prompt_len));
    for step in 1..steps {
        if step == 2 {
            // Sync warmup token before starting steady-state timer
            let _ = cur_tok.to_host()?;
            decode_start = Some(Instant::now());
        }
        (caches, cur_tok, cur_pos) = decode_fn.call((cur_tok, caches, cur_pos))?;
        generated_tensors.push(cur_tok.clone());
        if step >= 2 {
            timed_tokens += 1;
        }
    }
    let decode_secs = decode_start.map(|t0| {
        let _ = cur_tok.to_host();
        t0.elapsed().as_secs_f64()
    });

    let mut generated: Vec<u32> = Vec::with_capacity(generated_tensors.len());
    for t in &generated_tensors {
        let id = t.to_host()?.as_i32()?[0] as u32;
        if id == eos_id {
            break;
        }
        generated.push(id);
    }

    let full_text = tok.decode(&generated)?;
    println!("\nPrompt:    {}", prompt);
    println!("Generated: {}{}", prompt, full_text);
    println!(
        "Prefill ({} tokens, incl. compile): {:.1} ms",
        prompt_len, prefill_ms
    );
    if let (Some(secs), true) = (decode_secs, timed_tokens > 0) {
        println!(
            "Decode ({} steady-state tokens): {:.2} tok/s ({:.1} ms/tok)",
            timed_tokens,
            timed_tokens as f64 / secs,
            (secs * 1e3) / timed_tokens as f64
        );
    }

    Ok(())
}
