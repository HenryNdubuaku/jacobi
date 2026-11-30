use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use safetensors::tensor::{Dtype as StDtype, SafeTensors};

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

fn to_st_dtype_name(dt: Dtype) -> Result<&'static str> {
    match dt {
        Dtype::F32 => Ok("F32"),
        Dtype::F64 => Ok("F64"),
        Dtype::BF16 => Ok("BF16"),
        Dtype::F16 => Ok("F16"),
        Dtype::F8E4M3FN => Ok("F8_E4M3"),
        Dtype::F8E5M2 => Ok("F8_E5M2"),
        Dtype::I8 => Ok("I8"),
        Dtype::I16 => Ok("I16"),
        Dtype::I32 => Ok("I32"),
        Dtype::I64 => Ok("I64"),
        Dtype::U8 => Ok("U8"),
        Dtype::U32 => Ok("U32"),
        Dtype::I1 => Ok("BOOL"),
        other => Err(Error::msg(format!(
            "cannot save dtype {} to safetensors",
            other
        ))),
    }
}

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

pub fn read_metadata_bytes(bytes: &[u8]) -> Result<HashMap<String, String>> {
    let (_, meta) = SafeTensors::read_metadata(bytes)
        .map_err(|e| Error::msg(format!("invalid safetensors header: {}", e)))?;
    Ok(meta.metadata().clone().unwrap_or_default())
}

pub fn read_metadata(path: impl AsRef<Path>) -> Result<HashMap<String, String>> {
    let mapped = MmapFile::open(path.as_ref())?;
    read_metadata_bytes(&mapped)
}

pub fn load_map(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let mapped = MmapFile::open(path.as_ref())?;
    load_bytes(&mapped)
}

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

pub fn load_into<M: Module>(template: &M, path: impl AsRef<Path>) -> Result<M> {
    let map = load_map(path)?;
    load_from_map(template, &map)
}

pub fn load_from_map_grown<M: Module>(template: &M, map: &BTreeMap<String, Tensor>) -> Result<M> {
    let named = named_leaves(template);
    let mut loaded = Vec::with_capacity(named.len());
    for (name, orig) in named {
        let Some(src) = map.get(&name) else {
            loaded.push(orig);
            continue;
        };
        let src_cast = if src.dtype() != orig.dtype() {
            src.to_dtype(orig.dtype())
        } else {
            src.clone()
        };
        if src_cast.shape() == orig.shape() {
            loaded.push(src_cast);
            continue;
        }
        let s_shape = src_cast.shape();
        let t_shape = orig.shape();
        if s_shape.len() != t_shape.len() {
            loaded.push(orig);
            continue;
        }
        let mut copy_shape = Vec::with_capacity(t_shape.len());
        for (&sd, &td) in s_shape.iter().zip(&t_shape) {
            copy_shape.push(sd.min(td));
        }
        let mut cropped = src_cast;
        for (axis, (&sd, &cd)) in s_shape.iter().zip(&copy_shape).enumerate() {
            if cd < sd {
                cropped = cropped.slice_axis(axis, 0, cd);
            }
        }
        let out = if copy_shape == t_shape {
            cropped
        } else {
            let src_host = cropped.to_host()?;
            let dst_host = orig.to_host()?;
            let mut dst_f32 = dst_host.to_vec_f32();
            let src_f32 = src_host.to_vec_f32();
            copy_nd_prefix(&src_f32, &copy_shape, &mut dst_f32, &t_shape);
            Tensor::from_f32(&dst_f32, &t_shape).to_dtype(orig.dtype())
        };
        loaded.push(out);
    }
    unflatten(template, &loaded)
}

fn copy_nd_prefix(src: &[f32], src_shape: &[usize], dst: &mut [f32], dst_shape: &[usize]) {
    let rank = src_shape.len();
    if rank == 0 {
        if !src.is_empty() && !dst.is_empty() {
            dst[0] = src[0];
        }
        return;
    }
    let mut src_strides = vec![1usize; rank];
    let mut dst_strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
        dst_strides[d] = dst_strides[d + 1] * dst_shape[d + 1];
    }
    let total: usize = src_shape.iter().product();
    let mut coords = vec![0usize; rank];
    for &val in src.iter().take(total) {
        let mut dst_idx = 0usize;
        for d in 0..rank {
            dst_idx += coords[d] * dst_strides[d];
        }
        dst[dst_idx] = val;
        for d in (0..rank).rev() {
            coords[d] += 1;
            if coords[d] < src_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
}

pub fn save<M: Module>(tree: &M, path: impl AsRef<Path>) -> Result<()> {
    save_impl(tree, None, path.as_ref())
}

pub fn save_with_metadata<M: Module>(
    tree: &M,
    metadata: HashMap<String, String>,
    path: impl AsRef<Path>,
) -> Result<()> {
    save_impl(tree, Some(metadata), path.as_ref())
}

pub fn save_atomic<M: Module>(tree: &M, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let tmp = atomic_tmp_path(path);
    save_impl(tree, None, &tmp)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn save_with_metadata_atomic<M: Module>(
    tree: &M,
    metadata: HashMap<String, String>,
    path: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    let tmp = atomic_tmp_path(path);
    save_impl(tree, Some(metadata), &tmp)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn save_map_atomic(tensors: &BTreeMap<String, Tensor>, path: impl AsRef<Path>) -> Result<()> {
    save_map_with_metadata_atomic(tensors, None, path)
}

pub fn save_map_with_metadata_atomic(
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<HashMap<String, String>>,
    path: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    let tmp = atomic_tmp_path(path);
    save_map_with_metadata(tensors, metadata, &tmp)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn atomic_tmp_path(path: &Path) -> PathBuf {
    let pid = std::process::id();
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "checkpoint".into());
    name.push(format!(".tmp.{pid}"));
    path.with_file_name(name)
}

fn save_streaming<'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
    metadata: Option<HashMap<String, String>>,
    path: &Path,
) -> Result<()> {
    let items: Vec<(&'a str, &'a Tensor)> = entries.into_iter().collect();
    let mut header = serde_json::Map::with_capacity(items.len() + usize::from(metadata.is_some()));
    if let Some(meta) = metadata {
        let mut meta_map = serde_json::Map::with_capacity(meta.len());
        for (k, v) in meta {
            meta_map.insert(k, serde_json::Value::String(v));
        }
        header.insert(
            "__metadata__".to_string(),
            serde_json::Value::Object(meta_map),
        );
    }

    let mut plan: Vec<(&'a str, &'a Tensor, usize)> = Vec::with_capacity(items.len());
    let mut offset: usize = 0;
    for (name, tensor) in items {
        tensor.check()?;
        let dtype = tensor.dtype();
        let dtype_str = to_st_dtype_name(dtype)?;
        let shape = tensor.shape();
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::msg(format!("tensor '{}' shape overflow: {:?}", name, shape)))?;
        let nbytes = numel
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| Error::msg(format!("tensor '{}' byte size overflow", name)))?;
        let end = offset
            .checked_add(nbytes)
            .ok_or_else(|| Error::msg("safetensors payload size overflow"))?;

        let mut info = serde_json::Map::with_capacity(3);
        info.insert(
            "dtype".to_string(),
            serde_json::Value::String(dtype_str.to_string()),
        );
        info.insert(
            "shape".to_string(),
            serde_json::Value::Array(shape.into_iter().map(|d| (d as u64).into()).collect()),
        );
        info.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![(offset as u64).into(), (end as u64).into()]),
        );
        header.insert(name.to_string(), serde_json::Value::Object(info));
        plan.push((name, tensor, nbytes));
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|e| Error::msg(format!("failed serializing safetensors header: {}", e)))?;
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + pad, b' ');

    let file = File::create(path).map_err(|e| {
        Error::msg(format!(
            "cannot create safetensors {}: {}",
            path.display(),
            e
        ))
    })?;
    let mut writer = BufWriter::new(file);
    writer
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .and_then(|()| writer.write_all(&header_bytes))
        .map_err(|e| {
            Error::msg(format!(
                "cannot write safetensors header {}: {}",
                path.display(),
                e
            ))
        })?;

    for (name, tensor, expected_bytes) in plan {
        let raw = tensor.to_raw_bytes()?;
        if raw.len() != expected_bytes {
            return Err(Error::msg(format!(
                "safetensors byte length mismatch for '{}': got {}, expected {}",
                name,
                raw.len(),
                expected_bytes
            )));
        }
        writer.write_all(&raw).map_err(|e| {
            Error::msg(format!(
                "cannot write safetensors tensor '{}' to {}: {}",
                name,
                path.display(),
                e
            ))
        })?;
    }
    writer.flush().map_err(|e| {
        Error::msg(format!(
            "cannot flush safetensors {}: {}",
            path.display(),
            e
        ))
    })?;
    Ok(())
}

fn save_impl<M: Module>(
    tree: &M,
    metadata: Option<HashMap<String, String>>,
    path: &Path,
) -> Result<()> {
    let named = named_leaves(tree);
    save_streaming(
        named.iter().map(|(name, tensor)| (name.as_str(), tensor)),
        metadata,
        path,
    )
}

pub fn save_map(tensors: &BTreeMap<String, Tensor>, path: impl AsRef<Path>) -> Result<()> {
    save_map_with_metadata(tensors, None, path)
}

pub fn save_map_with_metadata(
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<HashMap<String, String>>,
    path: impl AsRef<Path>,
) -> Result<()> {
    save_streaming(
        tensors.iter().map(|(name, tensor)| (name.as_str(), tensor)),
        metadata,
        path.as_ref(),
    )
}

struct WeightEntry {
    shard_idx: usize,
    dtype: StDtype,
    shape: Vec<usize>,
    data_start: usize,
    data_end: usize,
}

struct WeightSource {
    shards: Vec<MmapFile>,
    index: BTreeMap<String, WeightEntry>,
}

#[derive(Clone)]
pub struct WeightLoader {
    source: Rc<WeightSource>,
    prefix: String,
    target_dtype: Option<Dtype>,
    device_idx: usize,
}

impl fmt::Debug for WeightLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightLoader")
            .field("prefix", &self.prefix)
            .field("num_tensors", &self.source.index.len())
            .field("target_dtype", &self.target_dtype)
            .field("device_idx", &self.device_idx)
            .finish()
    }
}

impl WeightLoader {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_files(&[path.as_ref().to_path_buf()])
    }

    pub fn from_files(paths: &[PathBuf]) -> Result<Self> {
        let mut shards = Vec::with_capacity(paths.len());
        let mut index = BTreeMap::new();
        for (shard_idx, path) in paths.iter().enumerate() {
            let mapped = MmapFile::open(path)?;
            let (header_size, meta) = SafeTensors::read_metadata(&mapped).map_err(|e| {
                Error::msg(format!(
                    "invalid safetensors header in {}: {}",
                    path.display(),
                    e
                ))
            })?;
            let data_base = header_size.checked_add(8).ok_or_else(|| {
                Error::msg(format!(
                    "safetensors header size overflow in {}",
                    path.display()
                ))
            })?;
            for (name, info) in meta.tensors() {
                let (rel_start, rel_end) = info.data_offsets;
                let data_start = data_base
                    .checked_add(rel_start)
                    .ok_or_else(|| Error::msg(format!("offset overflow for tensor '{}'", name)))?;
                let data_end = data_base
                    .checked_add(rel_end)
                    .ok_or_else(|| Error::msg(format!("offset overflow for tensor '{}'", name)))?;
                if data_start > data_end || data_end > mapped.len() {
                    return Err(Error::msg(format!(
                        "tensor '{}' offsets {:?} out of bounds for {} ({} bytes)",
                        name,
                        info.data_offsets,
                        path.display(),
                        mapped.len()
                    )));
                }
                index.insert(
                    name.clone(),
                    WeightEntry {
                        shard_idx,
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        data_start,
                        data_end,
                    },
                );
            }
            shards.push(mapped);
        }
        Ok(Self {
            source: Rc::new(WeightSource { shards, index }),
            prefix: String::new(),
            target_dtype: None,
            device_idx: 0,
        })
    }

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
            device_idx: self.device_idx,
        }
    }

    pub fn dtype(mut self, dtype: Dtype) -> Self {
        self.target_dtype = Some(dtype);
        self
    }

    /// Uploads loaded tensors directly to `device_idx` without bouncing through device 0.
    pub fn device(mut self, device_idx: usize) -> Self {
        self.device_idx = device_idx;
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

    pub fn contains(&self, name: &str) -> bool {
        self.source.index.contains_key(&self.full_key(name))
    }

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

    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let key = self.full_key(name);
        let entry = self.source.index.get(&key).ok_or_else(|| {
            Error::msg(format!(
                "weight '{}' not found in safetensors checkpoint",
                key
            ))
        })?;
        let src_dtype = map_st_dtype(entry.dtype)?;
        let bytes = &self.source.shards[entry.shard_idx][entry.data_start..entry.data_end];
        let mut t = Tensor::from_raw_bytes_on(bytes, &entry.shape, src_dtype, self.device_idx)?;
        if let Some(dt) = self.target_dtype {
            if src_dtype.is_float() && dt != src_dtype {
                t = t.to_dtype(dt);
                if self.device_idx != 0 {
                    t = t.to_device(self.device_idx)?;
                }
            }
        }
        Ok(t)
    }

    pub fn tensor_or_none(&self, name: &str) -> Result<Option<Tensor>> {
        if self.contains(name) {
            Ok(Some(self.tensor(name)?))
        } else {
            Ok(None)
        }
    }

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
        let mut w = w_hf.transpose();
        if self.device_idx != 0 {
            w = w.to_device(self.device_idx)?;
        }
        let b = match sub.tensor_or_none("bias")? {
            Some(b) => b,
            None => {
                let z = Tensor::zeros(&[out_features]).to_dtype(w.dtype());
                if self.device_idx != 0 {
                    z.to_device(self.device_idx)?
                } else {
                    z
                }
            }
        };
        Ok(Linear { w, b })
    }

    pub fn rms_norm(&self, name: &str, eps: f64) -> Result<RmsNorm> {
        let sub = self.pp(name);
        let gain = sub.tensor("weight")?;
        Ok(RmsNorm { gain, eps })
    }

    pub fn layer_norm(&self, name: &str, eps: f64) -> Result<LayerNorm> {
        let sub = self.pp(name);
        let gain = sub.tensor("weight")?;
        let bias = match sub.tensor_or_none("bias")? {
            Some(b) => b,
            None => {
                let z = Tensor::zeros(&gain.shape()).to_dtype(gain.dtype());
                if self.device_idx != 0 {
                    z.to_device(self.device_idx)?
                } else {
                    z
                }
            }
        };
        Ok(LayerNorm { gain, bias, eps })
    }

    pub fn embedding(&self, name: &str) -> Result<Embedding> {
        let sub = self.pp(name);
        let w = sub.tensor("weight")?;
        Ok(Embedding { w })
    }
}

pub fn weights(path: impl AsRef<Path>) -> Result<WeightLoader> {
    WeightLoader::from_file(path)
}

pub fn weights_dir(dir: impl AsRef<Path>) -> Result<WeightLoader> {
    WeightLoader::from_dir(dir)
}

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

    pub fn dtype(mut self, dtype: Dtype) -> Self {
        self.out_dtype = Some(dtype);
        self
    }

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

    pub fn add_tensor(&mut self, key: impl Into<String>, tensor: &Tensor) -> &mut Self {
        self.tensors.insert(key.into(), self.prepare(tensor));
        self
    }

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

    pub fn add_lora_merged(
        &mut self,
        prefix: impl AsRef<str>,
        lora: &LoraLinear,
        include_bias: bool,
    ) -> &mut Self {
        let merged = lora.merge();
        self.add_linear(prefix, &merged, include_bias)
    }

    pub fn add_rms_norm(&mut self, prefix: impl AsRef<str>, norm: &RmsNorm) -> &mut Self {
        self.add_tensor(format!("{}.weight", prefix.as_ref()), &norm.gain)
    }

    pub fn add_layer_norm(&mut self, prefix: impl AsRef<str>, norm: &LayerNorm) -> &mut Self {
        let p = prefix.as_ref();
        self.add_tensor(format!("{}.weight", p), &norm.gain);
        self.add_tensor(format!("{}.bias", p), &norm.bias)
    }

    pub fn add_embedding(&mut self, prefix: impl AsRef<str>, embed: &Embedding) -> &mut Self {
        self.add_tensor(format!("{}.weight", prefix.as_ref()), &embed.w)
    }

    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        save_map_with_metadata(&self.tensors, Some(self.metadata.clone()), path)
    }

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
