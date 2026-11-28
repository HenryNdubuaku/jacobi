use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// Load a raw text file as a 1D `i32` tensor of byte values `0..=255`.
pub fn load_bytes(path: impl AsRef<Path>) -> Result<Tensor> {
    let bytes = fs::read(path.as_ref())?;
    if bytes.is_empty() {
        return Err(Error::msg(format!("{} is empty", path.as_ref().display())));
    }
    let vals: Vec<i32> = bytes.into_iter().map(|b| b as i32).collect();
    let t = Tensor::from_i32(&vals, &[vals.len()]);
    t.check()?;
    Ok(t)
}

/// Convert a 1D tensor of byte values `0..=255` back into a UTF-8 string.
pub fn decode_bytes(tensor: &Tensor) -> Result<String> {
    let host = tensor.to_host()?;
    let bytes: Vec<u8> = host
        .to_vec_f64()
        .iter()
        .map(|&v| v.round().clamp(0.0, 255.0) as u8)
        .collect();
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Wrapper around the official Hugging Face [`tokenizers::Tokenizer`].
///
/// Supports every Hugging Face `tokenizer.json` architecture (BPE, Unigram/SentencePiece,
/// WordPiece, Llama 3, Qwen, Gemma, Mistral, GPT-2, BERT) and integrates directly with
/// [`Tensor`] and [`crate::hub`].
#[cfg(feature = "hf")]
#[derive(Debug, Clone)]
pub struct Tokenizer(tokenizers::Tokenizer);

#[cfg(feature = "hf")]
impl Tokenizer {
    /// Load any Hugging Face `tokenizer.json` from a local path.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path.as_ref()).map_err(|e| {
            Error::msg(format!(
                "cannot load tokenizer {}: {}",
                path.as_ref().display(),
                e
            ))
        })?;
        Ok(Self(inner))
    }

    /// Load a Hugging Face `tokenizer.json` from raw UTF-8 JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_bytes(bytes)
            .map_err(|e| Error::msg(format!("cannot parse tokenizer JSON: {}", e)))?;
        Ok(Self(inner))
    }

    /// Download (or reuse cached) `tokenizer.json` from a Hugging Face Hub model repository
    /// (e.g. `"gpt2"`, `"Qwen/Qwen2.5-0.5B"`, `"meta-llama/Llama-3.2-1B"`).
    pub fn from_pretrained(repo_id: &str) -> Result<Self> {
        let path = crate::hub::download(repo_id, "tokenizer.json")?;
        Self::from_file(path)
    }

    /// Access the underlying Hugging Face [`tokenizers::Tokenizer`].
    pub fn inner(&self) -> &tokenizers::Tokenizer {
        &self.0
    }

    /// Consume this wrapper and return the underlying [`tokenizers::Tokenizer`].
    pub fn into_inner(self) -> tokenizers::Tokenizer {
        self.0
    }

    pub fn vocab_size(&self) -> usize {
        self.0.get_vocab_size(true)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }

    /// Encode text into token IDs (including any configured special tokens).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_special_tokens(text, true)
    }

    /// Encode text into token IDs with explicit control over special tokens.
    pub fn encode_with_special_tokens(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>> {
        let enc = self
            .0
            .encode(text, add_special_tokens)
            .map_err(|e| Error::msg(format!("tokenization failed: {}", e)))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode text directly into a 1D `i32` [`Tensor`] on device.
    pub fn encode_tensor(&self, text: &str) -> Result<Tensor> {
        let ids = self.encode(text)?;
        let vals: Vec<i32> = ids.into_iter().map(|id| id as i32).collect();
        let t = Tensor::from_i32(&vals, &[vals.len()]);
        t.check()?;
        Ok(t)
    }

    /// Encode a batch of strings in parallel.
    pub fn encode_batch(&self, texts: &[&str], add_special_tokens: bool) -> Result<Vec<Vec<u32>>> {
        let encs = self
            .0
            .encode_batch(texts.to_vec(), add_special_tokens)
            .map_err(|e| Error::msg(format!("batch tokenization failed: {}", e)))?;
        Ok(encs.into_iter().map(|e| e.get_ids().to_vec()).collect())
    }

    /// Decode token IDs back into a string (skipping special tokens).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.decode_with_special_tokens(ids, true)
    }

    /// Decode token IDs back into a string with explicit control over special tokens.
    pub fn decode_with_special_tokens(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String> {
        self.0
            .decode(ids, skip_special_tokens)
            .map_err(|e| Error::msg(format!("detokenization failed: {}", e)))
    }

    /// Decode a 1D integer [`Tensor`] of token IDs back into a string.
    pub fn decode_tensor(&self, tensor: &Tensor) -> Result<String> {
        let host = tensor.to_host()?;
        let ids: Vec<u32> = host
            .to_vec_f64()
            .iter()
            .map(|&v| v.round().max(0.0) as u32)
            .collect();
        self.decode(&ids)
    }
}
