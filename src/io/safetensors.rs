use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use safetensors::tensor::{Dtype as StDtype, SafeTensors, TensorView};

use crate::error::{Error, Result};
use crate::graph::Dtype;
use crate::module::{named_leaves, unflatten, Module};
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | (0xff << 23) | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
    }
}

fn decode_view(view: &TensorView<'_>) -> Result<HostTensor> {
    let shape = view.shape().to_vec();
    let raw = view.data();
    match view.dtype() {
        StDtype::F32 => {
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            HostTensor::from_f32(vals, shape)
        }
        StDtype::F64 => {
            let vals: Vec<f64> = raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_f64(vals, shape)
        }
        StDtype::BF16 => {
            let vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect();
            HostTensor::from_f32(vals, shape)
        }
        StDtype::F16 => {
            let vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            HostTensor::from_f32(vals, shape)
        }
        StDtype::I32 => {
            let vals: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            HostTensor::from_i32(vals, shape)
        }
        StDtype::I64 => {
            let vals: Vec<i64> = raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_i64(vals, shape)
        }
        StDtype::U32 => {
            let vals: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            HostTensor::from_u32(vals, shape)
        }
        StDtype::BOOL => {
            let vals: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
            HostTensor::from_bool(vals, shape)
        }
        other => Err(Error::msg(format!(
            "unsupported safetensors dtype {:?}",
            other
        ))),
    }
}

/// Deserialize all tensors from raw `.safetensors` bytes into a named map.
pub fn load_bytes(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    let st = SafeTensors::deserialize(bytes)
        .map_err(|e| Error::msg(format!("invalid safetensors file: {}", e)))?;
    let mut out = BTreeMap::new();
    for (name, view) in st.tensors() {
        let host = decode_view(&view)?;
        let tensor = Tensor::from_host(&host);
        tensor.check()?;
        out.insert(name, tensor);
    }
    Ok(out)
}

/// Load all tensors from a `.safetensors` file into a named map using the official `safetensors` crate.
pub fn load_map(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let bytes = fs::read(path.as_ref())?;
    load_bytes(&bytes)
}

/// Load a sharded Hugging Face safetensors checkpoint from its `model.safetensors.index.json` file.
pub fn load_sharded(index_path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let index_path = index_path.as_ref();
    let dir = index_path.parent().unwrap_or_else(|| Path::new("."));
    let raw = fs::read_to_string(index_path)?;
    let doc: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| Error::msg(format!("invalid safetensors index {}: {}", index_path.display(), e)))?;
    let weight_map = doc
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| Error::msg("safetensors index missing 'weight_map' object"))?;
    let shards: BTreeSet<&str> = weight_map
        .values()
        .filter_map(|v| v.as_str())
        .collect();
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

/// Load weights from a `.safetensors` file directly into any [`Module`] matching `template`'s field names.
pub fn load_into<M: Module>(template: &M, path: impl AsRef<Path>) -> Result<M> {
    let map = load_map(path)?;
    load_from_map(template, &map)
}

/// Save any [`Module`] (e.g. a `#[module]` struct or `BTreeMap<String, Tensor>`) to `.safetensors`.
pub fn save<M: Module>(tree: &M, path: impl AsRef<Path>) -> Result<()> {
    let named = named_leaves(tree);
    let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::with_capacity(named.len());
    for (name, tensor) in named {
        let host = tensor.to_host()?;
        let st_dtype = match host.dtype() {
            Dtype::F32 => StDtype::F32,
            Dtype::F64 => StDtype::F64,
            Dtype::I32 => StDtype::I32,
            Dtype::I64 => StDtype::I64,
            Dtype::U32 => StDtype::U32,
            Dtype::I1 => StDtype::BOOL,
            other => {
                return Err(Error::msg(format!(
                    "cannot save dtype {} to safetensors",
                    other
                )))
            }
        };
        owned.push((name, st_dtype, host.shape().to_vec(), host.le_bytes()));
    }

    let mut views: Vec<(&str, TensorView<'_>)> = Vec::with_capacity(owned.len());
    for (name, dtype, shape, bytes) in &owned {
        let view = TensorView::new(*dtype, shape.clone(), bytes)
            .map_err(|e| Error::msg(format!("safetensors view error for '{}': {}", name, e)))?;
        views.push((name.as_str(), view));
    }

    safetensors::serialize_to_file(views, None, path.as_ref())
        .map_err(|e| Error::msg(format!("cannot write safetensors {}: {}", path.as_ref().display(), e)))?;
    Ok(())
}
