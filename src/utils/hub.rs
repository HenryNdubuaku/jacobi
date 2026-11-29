//! Hugging Face Hub downloads, sharded safetensors weight loading, and dataset streaming.
//!
//! Available when the `hf` feature is enabled. Supports `HF_TOKEN` authentication for private
//! repositories and Datasets Server requests.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use hf_hub::api::sync::Api;
use hf_hub::{Repo, RepoType};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::io::safetensors::{WeightLoader, load_from_map, load_map};
use crate::io::text::Tokenizer;
use crate::module::Module;
use crate::tensor::Tensor;

fn api() -> Result<Api> {
    Api::new().map_err(|e| Error::msg(format!("cannot initialize Hugging Face Hub client: {}", e)))
}

/// Downloads `filename` from a Hugging Face model repository into the local cache.
pub fn download(repo_id: &str, filename: &str) -> Result<PathBuf> {
    api()?
        .model(repo_id.to_string())
        .get(filename)
        .map_err(|e| {
            Error::msg(format!(
                "failed to download {}/{}: {}",
                repo_id, filename, e
            ))
        })
}

/// Downloads `filename` from a specific branch, tag, or commit `revision` of a model repository.
pub fn download_revision(repo_id: &str, revision: &str, filename: &str) -> Result<PathBuf> {
    let repo = Repo::with_revision(repo_id.to_string(), RepoType::Model, revision.to_string());
    api()?.repo(repo).get(filename).map_err(|e| {
        Error::msg(format!(
            "failed to download {}@{}/{}: {}",
            repo_id, revision, filename, e
        ))
    })
}

/// Downloads `filename` from a Hugging Face dataset repository into the local cache.
pub fn dataset_file(repo_id: &str, filename: &str) -> Result<PathBuf> {
    api()?
        .dataset(repo_id.to_string())
        .get(filename)
        .map_err(|e| {
            Error::msg(format!(
                "failed to download dataset file {}/{}: {}",
                repo_id, filename, e
            ))
        })
}

/// Downloads `filename` from a specific `revision` of a Hugging Face dataset repository.
pub fn dataset_file_revision(repo_id: &str, revision: &str, filename: &str) -> Result<PathBuf> {
    let repo = Repo::with_revision(repo_id.to_string(), RepoType::Dataset, revision.to_string());
    api()?.repo(repo).get(filename).map_err(|e| {
        Error::msg(format!(
            "failed to download dataset file {}@{}/{}: {}",
            repo_id, revision, filename, e
        ))
    })
}

/// Downloads and loads a Hugging Face `tokenizer.json` for `repo_id`.
pub fn load_tokenizer(repo_id: &str) -> Result<Tokenizer> {
    Tokenizer::from_pretrained(repo_id)
}

/// Downloads and parses `config.json` from `repo_id`.
pub fn load_config(repo_id: &str) -> Result<Value> {
    let path = download(repo_id, "config.json")?;
    let raw = fs::read_to_string(&path)?;
    serde_json::from_str(&raw)
        .map_err(|e| Error::msg(format!("invalid config.json in {}: {}", repo_id, e)))
}

/// Loads all tensors from `model.safetensors` or a sharded `model.safetensors.index.json` repo.
pub fn load_safetensors(repo_id: &str) -> Result<BTreeMap<String, Tensor>> {
    let model_repo = api()?.model(repo_id.to_string());
    if let Ok(path) = model_repo.get("model.safetensors") {
        return load_map(path);
    }
    let index_path = model_repo
        .get("model.safetensors.index.json")
        .map_err(|e| {
            Error::msg(format!(
                "repo {} has neither model.safetensors nor model.safetensors.index.json: {}",
                repo_id, e
            ))
        })?;
    let raw = fs::read_to_string(&index_path)?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| Error::msg(format!("invalid safetensors index in {}: {}", repo_id, e)))?;
    let weight_map = doc
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| Error::msg("safetensors index missing 'weight_map'"))?;
    let shards: BTreeSet<&str> = weight_map.values().filter_map(|v| v.as_str()).collect();
    let mut out = BTreeMap::new();
    for shard in shards {
        let shard_path = model_repo.get(shard).map_err(|e| {
            Error::msg(format!(
                "failed to download shard {}/{}: {}",
                repo_id, shard, e
            ))
        })?;
        out.extend(load_map(shard_path)?);
    }
    Ok(out)
}

/// Opens a lazy memory-mapped [`WeightLoader`] for a single or sharded safetensors model repo.
pub fn weights(repo_id: &str) -> Result<WeightLoader> {
    weights_impl(repo_id, None)
}

/// Opens a lazy memory-mapped [`WeightLoader`] for a specific `revision` of a model repo.
pub fn weights_revision(repo_id: &str, revision: &str) -> Result<WeightLoader> {
    weights_impl(repo_id, Some(revision))
}

fn weights_impl(repo_id: &str, revision: Option<&str>) -> Result<WeightLoader> {
    let model_repo = match revision {
        Some(rev) => api()?.repo(Repo::with_revision(
            repo_id.to_string(),
            RepoType::Model,
            rev.to_string(),
        )),
        None => api()?.model(repo_id.to_string()),
    };
    if let Ok(path) = model_repo.get("model.safetensors") {
        return WeightLoader::from_file(path);
    }
    let index_path = model_repo
        .get("model.safetensors.index.json")
        .map_err(|e| {
            Error::msg(format!(
                "repo {} has neither model.safetensors nor model.safetensors.index.json: {}",
                repo_id, e
            ))
        })?;
    let raw = fs::read_to_string(&index_path)?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| Error::msg(format!("invalid safetensors index in {}: {}", repo_id, e)))?;
    let weight_map = doc
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| Error::msg("safetensors index missing 'weight_map'"))?;
    let shards: BTreeSet<&str> = weight_map.values().filter_map(|v| v.as_str()).collect();
    let mut paths = Vec::with_capacity(shards.len());
    for shard in shards {
        let shard_path = model_repo.get(shard).map_err(|e| {
            Error::msg(format!(
                "failed to download shard {}/{}: {}",
                repo_id, shard, e
            ))
        })?;
        paths.push(shard_path);
    }
    WeightLoader::from_files(&paths)
}

/// Downloads safetensors weights for `repo_id` and populates a module matching `template`.
pub fn load_into<M: Module>(template: &M, repo_id: &str) -> Result<M> {
    let map = load_safetensors(repo_id)?;
    load_from_map(template, &map)
}

/// Handle to a Hugging Face dataset split queried through the Datasets Server HTTP API.
#[derive(Debug, Clone)]
pub struct Dataset {
    /// Repository identifier (e.g., `"org/dataset"`).
    pub repo_id: String,
    /// Dataset configuration / subset name.
    pub config: String,
    /// Split name (e.g., `"train"`, `"validation"`).
    pub split: String,
}

/// Constructs a [`Dataset`] handle for `(repo_id, config, split)`.
pub fn load_dataset(
    repo_id: impl Into<String>,
    config: impl Into<String>,
    split: impl Into<String>,
) -> Dataset {
    Dataset {
        repo_id: repo_id.into(),
        config: config.into(),
        split: split.into(),
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

impl Dataset {
    /// Fetches up to `length` JSON rows starting at `offset` via the Datasets Server API.
    pub fn rows(&self, offset: usize, length: usize) -> Result<Vec<Value>> {
        let mut all = Vec::with_capacity(length);
        let mut cur = offset;
        let end = offset + length;
        let token = std::env::var("HF_TOKEN").ok();

        while cur < end {
            let chunk = (end - cur).min(100);
            let url = format!(
                "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={}&length={}",
                url_encode(&self.repo_id),
                url_encode(&self.config),
                url_encode(&self.split),
                cur,
                chunk
            );
            let mut cmd = Command::new("curl");
            cmd.args(["-fsSL", &url]);
            if let Some(ref tok) = token {
                cmd.args(["-H", &format!("Authorization: Bearer {}", tok)]);
            }
            let out = cmd.output().map_err(|e| {
                Error::msg(format!(
                    "failed to query Hugging Face Datasets Server (curl required): {}",
                    e
                ))
            })?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(Error::msg(format!(
                    "Hugging Face Datasets Server error for {} ({}/{}): {}",
                    self.repo_id,
                    self.config,
                    self.split,
                    stderr.trim()
                )));
            }
            let doc: Value = serde_json::from_slice(&out.stdout)
                .map_err(|e| Error::msg(format!("invalid dataset server JSON: {}", e)))?;
            let rows = doc
                .get("rows")
                .and_then(|v| v.as_array())
                .ok_or_else(|| Error::msg("dataset server response missing 'rows' array"))?;
            if rows.is_empty() {
                break;
            }
            for item in rows {
                if let Some(row) = item.get("row") {
                    all.push(row.clone());
                }
            }
            cur += rows.len();
            if rows.len() < chunk {
                break;
            }
        }
        Ok(all)
    }

    /// Fetches `length` string values from `column` starting at `offset`.
    pub fn column_strings(
        &self,
        column: &str,
        offset: usize,
        length: usize,
    ) -> Result<Vec<String>> {
        let rows = self.rows(offset, length)?;
        let mut out = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let s = row.get(column).and_then(|v| v.as_str()).ok_or_else(|| {
                Error::msg(format!(
                    "row {} missing string column '{}' in {}",
                    offset + i,
                    column,
                    self.repo_id
                ))
            })?;
            out.push(s.to_string());
        }
        Ok(out)
    }

    /// Fetches `length` numeric values from `column` as a 1D `f32` [`Tensor`].
    pub fn column_f32(&self, column: &str, offset: usize, length: usize) -> Result<Tensor> {
        let rows = self.rows(offset, length)?;
        let mut vals = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let n = row.get(column).and_then(|v| v.as_f64()).ok_or_else(|| {
                Error::msg(format!(
                    "row {} missing numeric column '{}' in {}",
                    offset + i,
                    column,
                    self.repo_id
                ))
            })?;
            vals.push(n as f32);
        }
        let t = Tensor::from_f32(&vals, &[vals.len()]);
        t.check()?;
        Ok(t)
    }

    /// Fetches `length` integer values from `column` as a 1D `i32` [`Tensor`].
    pub fn column_i32(&self, column: &str, offset: usize, length: usize) -> Result<Tensor> {
        let rows = self.rows(offset, length)?;
        let mut vals = Vec::with_capacity(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let n = row.get(column).and_then(|v| v.as_i64()).ok_or_else(|| {
                Error::msg(format!(
                    "row {} missing integer column '{}' in {}",
                    offset + i,
                    column,
                    self.repo_id
                ))
            })?;
            vals.push(n as i32);
        }
        let t = Tensor::from_i32(&vals, &[vals.len()]);
        t.check()?;
        Ok(t)
    }

    /// Tokenizes `length` rows of string `column` and concatenates the token IDs into a 1D `i32` tensor.
    pub fn tokenize_column(
        &self,
        tokenizer: &Tokenizer,
        column: &str,
        offset: usize,
        length: usize,
    ) -> Result<Tensor> {
        let texts = self.column_strings(column, offset, length)?;
        let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        let batches = tokenizer.encode_batch(&refs, true)?;
        let mut flat: Vec<i32> = Vec::new();
        for seq in batches {
            flat.extend(seq.into_iter().map(|id| id as i32));
        }
        if flat.is_empty() {
            return Err(Error::msg("tokenized dataset stream is empty"));
        }
        let t = Tensor::from_i32(&flat, &[flat.len()]);
        t.check()?;
        Ok(t)
    }

    /// Stream and tokenize rows from one or more string columns until `target_tokens` are collected.
    ///
    /// Joins non-empty values across `columns` (for example `["query", "synthetic_reasoning", "synthetic_answer"]`
    /// in `PleIAs/SYNTH`), encodes them with `tokenizer` (or UTF-8 byte tokens when `None`), wraps IDs into
    /// `0..vocab_size`, and stops as soon as `target_tokens` are accumulated or the split ends.
    pub fn collect_tokens(
        &self,
        columns: &[&str],
        tokenizer: Option<&Tokenizer>,
        start_offset: usize,
        target_tokens: usize,
        vocab_size: usize,
    ) -> Result<Vec<i32>> {
        let mut out: Vec<i32> = Vec::with_capacity(target_tokens.min(1 << 20));
        let mut offset = start_offset;
        let mod_v = vocab_size.max(1) as u32;
        while out.len() < target_tokens {
            let rows = self.rows(offset, 100)?;
            if rows.is_empty() {
                break;
            }
            offset += rows.len();
            let mut texts = Vec::with_capacity(rows.len());
            for row in &rows {
                let mut combined = String::new();
                for &col in columns {
                    if let Some(s) = row.get(col).and_then(|v| v.as_str()) {
                        if !s.is_empty() {
                            if !combined.is_empty() {
                                combined.push('\n');
                            }
                            combined.push_str(s);
                        }
                    }
                }
                if !combined.is_empty() {
                    texts.push(combined);
                }
            }
            if let Some(tok) = tokenizer {
                let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
                for seq in tok.encode_batch(&refs, true)? {
                    for id in seq {
                        out.push((id % mod_v) as i32);
                        if out.len() >= target_tokens {
                            return Ok(out);
                        }
                    }
                }
            } else {
                for text in &texts {
                    for &b in text.as_bytes() {
                        out.push((b as u32 % mod_v) as i32);
                        if out.len() >= target_tokens {
                            return Ok(out);
                        }
                    }
                }
            }
        }
        if out.is_empty() {
            return Err(Error::msg(format!(
                "no tokens collected from {} ({}/{})",
                self.repo_id, self.config, self.split
            )));
        }
        Ok(out)
    }
}

/// Read up to `max_tokens` little-endian `u32` token IDs from a pre-tokenized binary shard file,
/// starting at token offset `start_token` and wrapping IDs into `0..vocab_size`.
pub fn load_token_bin(
    path: impl AsRef<std::path::Path>,
    start_token: usize,
    max_tokens: usize,
    vocab_size: usize,
) -> Result<Vec<i32>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = fs::File::open(path.as_ref())?;
    let file_len = f.metadata()?.len() as usize;
    let total_tokens = file_len / 4;
    if total_tokens == 0 {
        return Err(Error::msg(format!(
            "token file {} is empty",
            path.as_ref().display()
        )));
    }
    let offset = start_token % total_tokens;
    let to_read = max_tokens.min(total_tokens - offset);
    f.seek(SeekFrom::Start((offset * 4) as u64))?;
    let mut raw = vec![0u8; to_read * 4];
    f.read_exact(&mut raw)?;
    let mod_v = vocab_size.max(1) as u32;
    let mut out = Vec::with_capacity(to_read);
    for chunk in raw.chunks_exact(4) {
        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        out.push((id % mod_v) as i32);
    }
    Ok(out)
}
