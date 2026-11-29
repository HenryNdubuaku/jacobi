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

pub fn download_revision(repo_id: &str, revision: &str, filename: &str) -> Result<PathBuf> {
    let repo = Repo::with_revision(repo_id.to_string(), RepoType::Model, revision.to_string());
    api()?.repo(repo).get(filename).map_err(|e| {
        Error::msg(format!(
            "failed to download {}@{}/{}: {}",
            repo_id, revision, filename, e
        ))
    })
}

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

pub fn dataset_file_revision(repo_id: &str, revision: &str, filename: &str) -> Result<PathBuf> {
    let repo = Repo::with_revision(repo_id.to_string(), RepoType::Dataset, revision.to_string());
    api()?.repo(repo).get(filename).map_err(|e| {
        Error::msg(format!(
            "failed to download dataset file {}@{}/{}: {}",
            repo_id, revision, filename, e
        ))
    })
}

pub fn load_tokenizer(repo_id: &str) -> Result<Tokenizer> {
    Tokenizer::from_pretrained(repo_id)
}

pub fn load_config(repo_id: &str) -> Result<Value> {
    let path = download(repo_id, "config.json")?;
    let raw = fs::read_to_string(&path)?;
    serde_json::from_str(&raw)
        .map_err(|e| Error::msg(format!("invalid config.json in {}: {}", repo_id, e)))
}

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

pub fn weights(repo_id: &str) -> Result<WeightLoader> {
    weights_impl(repo_id, None)
}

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

pub fn load_into<M: Module>(template: &M, repo_id: &str) -> Result<M> {
    let map = load_safetensors(repo_id)?;
    load_from_map(template, &map)
}

#[derive(Debug, Clone)]
pub struct Dataset {
    pub repo_id: String,
    pub config: String,
    pub split: String,
}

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
}
