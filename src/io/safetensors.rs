use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};

use crate::error::{Error, Result};
use crate::io::mmap::MmapFile;
use crate::ir::graph::Dtype;
use crate::module::{Module, named_leaves, unflatten};
use crate::nn::{Embedding, LayerNorm, Linear, LoraLinear, RmsNorm};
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

/// Save an arbitrary `BTreeMap<String, Tensor>` to `.safetensors` (preserving native dtypes).
pub fn save_map(tensors: &BTreeMap<String, Tensor>, path: impl AsRef<Path>) -> Result<()> {
    save_map_with_metadata(tensors, None, path)
}

/// Save an arbitrary `BTreeMap<String, Tensor>` to `.safetensors` with optional `__metadata__`.
pub fn save_map_with_metadata(
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<HashMap<String, String>>,
    path: impl AsRef<Path>,
) -> Result<()> {
    let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        tensor.check()?;
        let st_dtype = to_st_dtype(tensor.dtype())?;
        let raw = tensor.to_raw_bytes()?;
        owned.push((name.clone(), st_dtype, tensor.shape(), raw));
    }
    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for (name, dtype, shape, bytes) in &owned {
        let view = TensorView::new(*dtype, shape.clone(), bytes)
            .map_err(|e| Error::msg(format!("safetensors view error for '{}': {}", name, e)))?;
        views.push((name.as_str(), view));
    }
    safetensors::serialize_to_file(views, metadata, path.as_ref()).map_err(|e| {
        Error::msg(format!(
            "cannot write safetensors {}: {}",
            path.as_ref().display(),
            e
        ))
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Scoped lazy memory-mapped WeightLoader (Candle VarBuilder-style)
// ---------------------------------------------------------------------------

struct WeightSource {
    shards: Vec<MmapFile>,
    index: BTreeMap<String, usize>,
}

/// Lazy, memory-mapped scoped weight loader for single or sharded `.safetensors` checkpoints.
///
/// Mirrors Candle's `VarBuilder` prefix navigation (`.pp("model.layers").pp(0)`) while streaming
/// only requested tensors directly onto the active PJRT device.
#[derive(Clone)]
pub struct WeightLoader {
    source: Rc<WeightSource>,
    prefix: String,
    target_dtype: Option<Dtype>,
}

impl fmt::Debug for WeightLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightLoader")
            .field("prefix", &self.prefix)
            .field("num_tensors", &self.source.index.len())
            .field("target_dtype", &self.target_dtype)
            .finish()
    }
}

impl WeightLoader {
    /// Open a single `.safetensors` file lazily via memory mapping.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_files(&[path.as_ref().to_path_buf()])
    }

    /// Open a list of `.safetensors` shard files lazily via memory mapping.
    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = BTreeMap::new();
        for (shard_idx, path) in paths.iter().enumerate() {
            let mapped = MmapFile::open(path)?;
            let (_, meta) = SafeTensors::read_metadata(&mapped).map_err(|e| {
                Error::msg(format!(
                    "invalid safetensors header in {}: {}",
                    path.display(),
                    e
                ))
            })?;
            for name in meta.tensors().keys() {
                index.insert(name.clone(), shard_idx);
            }
            shards.push(mapped);
        }
        Ok(Self {
            source: Rc::new(WeightSource { shards, index }),
            prefix: String::new(),
            target_dtype: None,
        })
    }

    /// Open a sharded Hugging Face checkpoint from `model.safetensors.index.json`.
    pub fn from_sharded(index_path: impl AsRef<Path>) -> Result<Self> {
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
        let shard_names: BTreeSet<&str> = weight_map.values().filter_map(|v| v.as_str()).collect();
        let paths: Vec<PathBuf> = shard_names.into_iter().map(|s| dir.join(s)).collect();
        Self::from_files(&paths)
    }

    /// Open a Hugging Face / Candle checkpoint directory containing either `model.safetensors` or
    /// `model.safetensors.index.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let single = dir.join("model.safetensors");
        if single.exists() {
            return Self::from_file(single);
        }
        let sharded = dir.join("model.safetensors.index.json");
        if sharded.exists() {
            return Self::from_sharded(sharded);
        }
        Err(Error::msg(format!(
            "directory {} contains neither model.safetensors nor model.safetensors.index.json",
            dir.display()
        )))
    }

    /// Return a scoped sub-loader with `segment` appended to the key prefix (e.g. `.pp("layers").pp(0)`).
    pub fn pp(&self, segment: impl fmt::Display) -> Self {
        let seg = segment.to_string();
        let prefix = if self.prefix.is_empty() {
            seg
        } else if seg.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{}", self.prefix, seg)
        };
        Self {
            source: Rc::clone(&self.source),
            prefix,
            target_dtype: self.target_dtype,
        }
    }

    /// Cast all loaded floating-point tensors to `dtype` (e.g. `Dtype::BF16` or `Dtype::F32`).
    pub fn dtype(mut self, dtype: Dtype) -> Self {
        self.target_dtype = Some(dtype);
        self
    }

    fn full_key(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_string()
        } else if name.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{}", self.prefix, name)
        }
    }

    /// Return whether a tensor exists under the current prefix.
    pub fn contains(&self, name: &str) -> bool {
        self.source.index.contains_key(&self.full_key(name))
    }

    /// Return all tensor keys in the checkpoint (or under the current prefix).
    pub fn keys(&self) -> Vec<String> {
        if self.prefix.is_empty() {
            return self.source.index.keys().cloned().collect();
        }
        let pfx = format!("{}.", self.prefix);
        self.source
            .index
            .keys()
            .filter(|k| k.starts_with(&pfx) || *k == &self.prefix)
            .cloned()
            .collect()
    }

    /// Load a single tensor by relative key name directly onto the active PJRT device.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let key = self.full_key(name);
        let &shard_idx = self.source.index.get(&key).ok_or_else(|| {
            Error::msg(format!(
                "weight '{}' not found in safetensors checkpoint",
                key
            ))
        })?;
        let st = SafeTensors::deserialize(&self.source.shards[shard_idx])
            .map_err(|e| Error::msg(format!("invalid safetensors shard: {}", e)))?;
        let view = st
            .tensor(&key)
            .map_err(|e| Error::msg(format!("failed reading tensor '{}': {}", key, e)))?;
        let src_dtype = map_st_dtype(view.dtype())?;
        let mut t = Tensor::from_raw_bytes(view.data(), view.shape(), src_dtype)?;
        if let Some(dt) = self.target_dtype {
            if src_dtype.is_float() && dt != src_dtype {
                t = t.to_dtype(dt);
            }
        }
        Ok(t)
    }

    /// Load a tensor if present, or `Ok(None)` if the key does not exist.
    pub fn tensor_or_none(&self, name: &str) -> Result<Option<Tensor>> {
        if self.contains(name) {
            Ok(Some(self.tensor(name)?))
        } else {
            Ok(None)
        }
    }

    /// Load a Hugging Face / PyTorch linear layer (`<name>.weight` in `[out, in]` transposed to
    /// Jacobi's `[in, out]`, plus `<name>.bias` if present or zero bias `[out]`).
    pub fn linear(&self, name: &str) -> Result<Linear> {
        let sub = self.pp(name);
        let w_hf = sub.tensor("weight")?;
        if w_hf.ndim() != 2 {
            return Err(Error::msg(format!(
                "linear weight '{}' expected rank 2 [out, in], got {:?}",
                sub.full_key("weight"),
                w_hf.shape()
            )));
        }
        let out_features = w_hf.shape()[0];
        let w = w_hf.transpose();
        let b = match sub.tensor_or_none("bias")? {
            Some(b) => b,
            None => Tensor::zeros(&[out_features]).to_dtype(w.dtype()),
        };
        Ok(Linear { w, b })
    }

    /// Load a Hugging Face RMSNorm layer (`<name>.weight` -> `RmsNorm::gain`).
    pub fn rms_norm(&self, name: &str, eps: f64) -> Result<RmsNorm> {
        let sub = self.pp(name);
        let gain = sub.tensor("weight")?;
        Ok(RmsNorm { gain, eps })
    }

    /// Load a Hugging Face LayerNorm layer (`<name>.weight` + optional `<name>.bias`).
    pub fn layer_norm(&self, name: &str, eps: f64) -> Result<LayerNorm> {
        let sub = self.pp(name);
        let gain = sub.tensor("weight")?;
        let bias = match sub.tensor_or_none("bias")? {
            Some(b) => b,
            None => Tensor::zeros(&gain.shape()).to_dtype(gain.dtype()),
        };
        Ok(LayerNorm { gain, bias, eps })
    }

    /// Load a Hugging Face Embedding table (`<name>.weight`).
    pub fn embedding(&self, name: &str) -> Result<Embedding> {
        let sub = self.pp(name);
        let w = sub.tensor("weight")?;
        Ok(Embedding { w })
    }
}

/// Convenience helper opening a single `.safetensors` file as a lazy [`WeightLoader`].
pub fn weights(path: impl AsRef<Path>) -> Result<WeightLoader> {
    WeightLoader::from_file(path)
}

/// Convenience helper opening a Hugging Face / Candle checkpoint directory as a [`WeightLoader`].
pub fn weights_dir(dir: impl AsRef<Path>) -> Result<WeightLoader> {
    WeightLoader::from_dir(dir)
}

// ---------------------------------------------------------------------------
// Candle / Hugging Face / vLLM Checkpoint Exporter
// ---------------------------------------------------------------------------

/// Exports trained or post-trained Jacobi layers into standard Hugging Face / PyTorch / Candle
/// `.safetensors` format (transposing `Linear` weights to `[out, in]` and copying tokenizer and
/// config files from the base Hugging Face repo when writing a model directory).
#[derive(Default)]
pub struct HfExporter {
    tensors: BTreeMap<String, Tensor>,
    metadata: HashMap<String, String>,
    out_dtype: Option<Dtype>,
}

impl HfExporter {
    pub fn new() -> Self {
        let mut metadata = HashMap::new();
        metadata.insert("format".to_string(), "pt".to_string());
        Self {
            tensors: BTreeMap::new(),
            metadata,
            out_dtype: None,
        }
    }

    /// Cast floating-point tensors to `dtype` (e.g. `Dtype::BF16` or `Dtype::F16`) on export.
    pub fn dtype(mut self, dtype: Dtype) -> Self {
        self.out_dtype = Some(dtype);
        self
    }

    /// Attach a custom `__metadata__` entry to the exported `.safetensors` header.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    fn prepare(&self, t: &Tensor) -> Tensor {
        match self.out_dtype {
            Some(dt) if t.dtype().is_float() && t.dtype() != dt => t.to_dtype(dt),
            _ => t.clone(),
        }
    }

    /// Insert a raw tensor under an exact Hugging Face key name.
    pub fn add_tensor(&mut self, key: impl Into<String>, tensor: &Tensor) -> &mut Self {
        self.tensors.insert(key.into(), self.prepare(tensor));
        self
    }

    /// Insert a Jacobi [`Linear`] layer in PyTorch / Candle layout (`<prefix>.weight` transposed
    /// to `[out, in]`, plus `<prefix>.bias` when `include_bias` is true).
    pub fn add_linear(
        &mut self,
        prefix: impl AsRef<str>,
        linear: &Linear,
        include_bias: bool,
    ) -> &mut Self {
        let p = prefix.as_ref();
        self.add_tensor(format!("{}.weight", p), &linear.w.transpose());
        if include_bias {
            self.add_tensor(format!("{}.bias", p), &linear.b);
        }
        self
    }

    /// Merge a trained [`LoraLinear`] adapter into its base weights and export in HF / Candle layout.
    pub fn add_lora_merged(
        &mut self,
        prefix: impl AsRef<str>,
        lora: &LoraLinear,
        include_bias: bool,
    ) -> &mut Self {
        let merged = lora.merge();
        self.add_linear(prefix, &merged, include_bias)
    }

    /// Insert an [`RmsNorm`] layer as `<prefix>.weight`.
    pub fn add_rms_norm(&mut self, prefix: impl AsRef<str>, norm: &RmsNorm) -> &mut Self {
        self.add_tensor(format!("{}.weight", prefix.as_ref()), &norm.gain)
    }

    /// Insert a [`LayerNorm`] layer as `<prefix>.weight` and `<prefix>.bias`.
    pub fn add_layer_norm(&mut self, prefix: impl AsRef<str>, norm: &LayerNorm) -> &mut Self {
        let p = prefix.as_ref();
        self.add_tensor(format!("{}.weight", p), &norm.gain);
        self.add_tensor(format!("{}.bias", p), &norm.bias)
    }

    /// Insert an [`Embedding`] table as `<prefix>.weight`.
    pub fn add_embedding(&mut self, prefix: impl AsRef<str>, embed: &Embedding) -> &mut Self {
        self.add_tensor(format!("{}.weight", prefix.as_ref()), &embed.w)
    }

    /// Write all collected weights to a single `.safetensors` file.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        save_map_with_metadata(&self.tensors, Some(self.metadata.clone()), path)
    }

    /// Write a complete Candle / Hugging Face / vLLM model directory (`model.safetensors` plus
    /// `config.json`, `tokenizer.json`, and related config files copied from `base_hf_repo` if set).
    pub fn save_dir(&self, out_dir: impl AsRef<Path>, base_hf_repo: Option<&str>) -> Result<()> {
        let out_dir = out_dir.as_ref();
        fs::create_dir_all(out_dir)?;
        self.save_safetensors(out_dir.join("model.safetensors"))?;
        #[cfg(feature = "hf")]
        if let Some(repo_id) = base_hf_repo {
            for fname in [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "generation_config.json",
                "vocab.json",
                "merges.txt",
            ] {
                if let Ok(src) = crate::hub::download(repo_id, fname) {
                    let _ = fs::copy(src, out_dir.join(fname));
                }
            }
        }
        #[cfg(not(feature = "hf"))]
        let _ = base_hf_repo;
        Ok(())
    }
}
