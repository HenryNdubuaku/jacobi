use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};

use crate::error::{Error, Result};
use crate::io::mmap::MmapFile;
use crate::ir::graph::Dtype;
use crate::module::{Module, named_leaves, unflatten};
use crate::tensor::Tensor;

fn map_st_dtype(dt: StDtype) -> Result<Dtype> {
    match dt {
        StDtype::F32 => Ok(Dtype::F32),
        StDtype::F64 => Ok(Dtype::F64),
        StDtype::BF16 => Ok(Dtype::BF16),
        StDtype::F16 => Ok(Dtype::F16),
        StDtype::F8_E4M3 => Ok(Dtype::F8E4M3FN),
        StDtype::F8_E5M2 => Ok(Dtype::F8E5M2),
        StDtype::I8 => Ok(Dtype::I8),
        StDtype::I16 => Ok(Dtype::I16),
        StDtype::I32 => Ok(Dtype::I32),
        StDtype::I64 => Ok(Dtype::I64),
        StDtype::U8 => Ok(Dtype::U8),
        StDtype::U32 => Ok(Dtype::U32),
        StDtype::BOOL => Ok(Dtype::I1),
        other => Err(Error::msg(format!(
            "unsupported safetensors dtype {:?}",
            other
        ))),
    }
}

fn to_st_dtype(dt: Dtype) -> Result<StDtype> {
    match dt {
        Dtype::F32 => Ok(StDtype::F32),
        Dtype::F64 => Ok(StDtype::F64),
        Dtype::BF16 => Ok(StDtype::BF16),
        Dtype::F16 => Ok(StDtype::F16),
        Dtype::F8E4M3FN => Ok(StDtype::F8_E4M3),
        Dtype::F8E5M2 => Ok(StDtype::F8_E5M2),
        Dtype::I8 => Ok(StDtype::I8),
        Dtype::I16 => Ok(StDtype::I16),
        Dtype::I32 => Ok(StDtype::I32),
        Dtype::I64 => Ok(StDtype::I64),
        Dtype::U8 => Ok(StDtype::U8),
        Dtype::U32 => Ok(StDtype::U32),
        Dtype::I1 => Ok(StDtype::BOOL),
        other => Err(Error::msg(format!(
            "cannot save dtype {} to safetensors",
            other
        ))),
    }
}

/// Deserialize all tensors from raw `.safetensors` bytes (including memory-mapped slices)
/// directly onto the active PJRT device without intermediate heap copies.
pub fn load_bytes(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    let st = SafeTensors::deserialize(bytes)
        .map_err(|e| Error::msg(format!("invalid safetensors file: {}", e)))?;
    let mut out = BTreeMap::new();
    for (name, view) in st.tensors() {
        let dtype = map_st_dtype(view.dtype())?;
        let tensor = Tensor::from_raw_bytes(view.data(), view.shape(), dtype)?;
        out.insert(name, tensor);
    }
    Ok(out)
}

/// Read the `__metadata__` string map from raw `.safetensors` bytes without loading tensors.
pub fn read_metadata_bytes(bytes: &[u8]) -> Result<HashMap<String, String>> {
    let (_, meta) = SafeTensors::read_metadata(bytes)
        .map_err(|e| Error::msg(format!("invalid safetensors header: {}", e)))?;
    Ok(meta.metadata().clone().unwrap_or_default())
}

/// Read the `__metadata__` string map from a `.safetensors` file without loading tensors.
pub fn read_metadata(path: impl AsRef<Path>) -> Result<HashMap<String, String>> {
    let mapped = MmapFile::open(path.as_ref())?;
    read_metadata_bytes(&mapped)
}

/// Memory-map a `.safetensors` file and stream its tensors directly onto device memory
/// (suitable for multi-GB checkpoints without duplicating the file on the Rust heap).
pub fn load_map(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let mapped = MmapFile::open(path.as_ref())?;
    load_bytes(&mapped)
}

/// Load a sharded Hugging Face safetensors checkpoint from its `model.safetensors.index.json` file
/// using memory-mapped shard loading.
pub fn load_sharded(index_path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let index_path = index_path.as_ref();
    let dir = index_path.parent().unwrap_or_else(|| Path::new("."));
    let raw = fs::read_to_string(index_path)?;
    let doc: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        Error::msg(format!(
            "invalid safetensors index {}: {}",
            index_path.display(),
            e
        ))
    })?;
    let weight_map = doc
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| Error::msg("safetensors index missing 'weight_map' object"))?;
    let shards: BTreeSet<&str> = weight_map.values().filter_map(|v| v.as_str()).collect();
    let mut out = BTreeMap::new();
    for shard in shards {
        let shard_map = load_map(dir.join(shard))?;
        out.extend(shard_map);
    }
    Ok(out)
}

/// Load weights from a map of named tensors into any [`Module`] matching `template`'s field names.
pub fn load_from_map<M: Module>(template: &M, map: &BTreeMap<String, Tensor>) -> Result<M> {
    let named = named_leaves(template);
    let mut loaded = Vec::with_capacity(named.len());
    for (name, orig) in named {
        let t = map.get(&name).ok_or_else(|| {
            Error::msg(format!(
                "safetensors checkpoint is missing expected tensor '{}'",
                name
            ))
        })?;
        if t.shape() != orig.shape() {
            return Err(Error::msg(format!(
                "tensor '{}' shape mismatch: checkpoint has {:?}, model expects {:?}",
                name,
                t.shape(),
                orig.shape()
            )));
        }
        loaded.push(t.clone());
    }
    unflatten(template, &loaded)
}

/// Load weights from a memory-mapped `.safetensors` file directly into any [`Module`] matching
/// `template`'s field names.
pub fn load_into<M: Module>(template: &M, path: impl AsRef<Path>) -> Result<M> {
    let map = load_map(path)?;
    load_from_map(template, &map)
}

/// Save any [`Module`] (preserving native `BF16`, `F16`, `FP8`, `I16`, `I8`, `F32`, etc. dtypes)
/// to `.safetensors`.
pub fn save<M: Module>(tree: &M, path: impl AsRef<Path>) -> Result<()> {
    save_impl(tree, None, path.as_ref())
}

/// Save any [`Module`] to `.safetensors` with a custom `__metadata__` header map
/// (e.g. step count, model config JSON, or framework version).
pub fn save_with_metadata<M: Module>(
    tree: &M,
    metadata: HashMap<String, String>,
    path: impl AsRef<Path>,
) -> Result<()> {
    save_impl(tree, Some(metadata), path.as_ref())
}

fn save_impl<M: Module>(
    tree: &M,
    metadata: Option<HashMap<String, String>>,
    path: &Path,
) -> Result<()> {
    let named = named_leaves(tree);
    let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::with_capacity(named.len());
    for (name, tensor) in named {
        tensor.check()?;
        let dtype = tensor.dtype();
        let st_dtype = to_st_dtype(dtype)?;
        let raw = tensor.to_raw_bytes()?;
        owned.push((name, st_dtype, tensor.shape(), raw));
    }

    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for (name, dtype, shape, bytes) in &owned {
        let view = TensorView::new(*dtype, shape.clone(), bytes)
            .map_err(|e| Error::msg(format!("safetensors view error for '{}': {}", name, e)))?;
        views.push((name.as_str(), view));
    }

    safetensors::serialize_to_file(views, metadata, path).map_err(|e| {
        Error::msg(format!(
            "cannot write safetensors {}: {}",
            path.display(),
            e
        ))
    })?;
    Ok(())
}
