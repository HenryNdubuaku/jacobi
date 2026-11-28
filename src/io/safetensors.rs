use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::{Error, Result};
use crate::graph::Dtype;
use crate::module::{named_leaves, unflatten, Module};
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub enum Json {
    Str(String),
    Num(f64),
    Bool(bool),
    Null,
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

pub fn parse_json(bytes: &[u8], context: &str) -> Result<Json> {
    let mut p = JsonParser {
        bytes,
        pos: 0,
        context,
    };
    p.value()
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    context: &'a str,
}

impl<'a> JsonParser<'a> {
    fn fail(&self, what: &str) -> Error {
        Error::msg(format!("malformed json in {}: {}", self.context, what))
    }

    fn peek(&self) -> Result<u8> {
        self.bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| self.fail("unexpected end"))
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, b: u8) -> Result<()> {
        self.skip_ws();
        if self.peek()? != b {
            return Err(self.fail(&format!("expected '{}'", b as char)));
        }
        self.pos += 1;
        Ok(())
    }

    fn value(&mut self) -> Result<Json> {
        self.skip_ws();
        match self.peek()? {
            b'"' => Ok(Json::Str(self.string()?)),
            b'{' => self.object(),
            b'[' => self.array(),
            b't' => {
                self.literal("true")?;
                Ok(Json::Bool(true))
            }
            b'f' => {
                self.literal("false")?;
                Ok(Json::Bool(false))
            }
            b'n' => {
                self.literal("null")?;
                Ok(Json::Null)
            }
            _ => self.number(),
        }
    }

    fn literal(&mut self, word: &str) -> Result<()> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Ok(())
        } else {
            Err(self.fail("unknown literal"))
        }
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.pos;
        while matches!(
            self.bytes.get(self.pos),
            Some(b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
        ) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.fail("bad number"))?;
        let n = s.parse::<f64>().map_err(|_| self.fail("bad number"))?;
        Ok(Json::Num(n))
    }

    fn hex4(&mut self) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..4 {
            let d = (self.peek()? as char)
                .to_digit(16)
                .ok_or_else(|| self.fail("bad \\u escape"))?;
            v = v * 16 + d;
            self.pos += 1;
        }
        Ok(v)
    }

    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let b = self.peek()?;
            self.pos += 1;
            match b {
                b'"' => break,
                b'\\' => {
                    let e = self.peek()?;
                    self.pos += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let mut cp = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&cp) {
                                self.expect(b'\\')?;
                                self.expect(b'u')?;
                                let low = self.hex4()?;
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            }
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| self.fail("bad \\u escape"))?;
                            let mut buf = [0u8; 4];
                            out.extend(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(self.fail("unknown escape")),
                    }
                }
                _ => out.push(b),
            }
        }
        String::from_utf8(out).map_err(|_| self.fail("invalid utf-8"))
    }

    fn array(&mut self) -> Result<Json> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek()? == b']' {
            self.pos += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.fail("expected ',' or ']'")),
            }
        }
        Ok(Json::Arr(items))
    }

    fn object(&mut self) -> Result<Json> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut fields = Vec::new();
        if self.peek()? == b'}' {
            self.pos += 1;
            return Ok(Json::Obj(fields));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.expect(b':')?;
            fields.push((key, self.value()?));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.fail("expected ',' or '}'")),
            }
        }
        Ok(Json::Obj(fields))
    }
}

pub struct StTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

pub struct StMeta {
    pub tensors: Vec<StTensor>,
    pub metadata: Vec<(String, String)>,
    pub data_start: usize,
}

fn json_usize(v: &Json, path: &str, what: &str) -> Result<usize> {
    match v {
        Json::Num(n) if n.fract() == 0.0 && *n >= 0.0 => Ok(*n as usize),
        _ => Err(Error::msg(format!(
            "malformed safetensors header in {}: bad {}",
            path, what
        ))),
    }
}

pub fn read_meta(path: impl AsRef<Path>) -> Result<StMeta> {
    let path_str = path.as_ref().to_string_lossy();
    let mut f = fs::File::open(path.as_ref())?;
    let file_len = f.metadata()?.len() as usize;
    let mut intro = [0u8; 8];
    f.read_exact(&mut intro)?;
    let header_len = u64::from_le_bytes(intro) as usize;
    if header_len == 0 || 8 + header_len > file_len {
        return Err(Error::msg(format!(
            "{} is not a .safetensors file",
            path_str
        )));
    }
    let mut header = vec![0u8; header_len];
    f.read_exact(&mut header)?;
    let Json::Obj(entries) = parse_json(&header, &path_str)? else {
        return Err(Error::msg(format!(
            "malformed safetensors header in {}: expected an object",
            path_str
        )));
    };
    let data_start = 8 + header_len;
    let mut tensors = Vec::new();
    let mut metadata = Vec::new();
    for (key, val) in entries {
        if key == "__metadata__" {
            if let Json::Obj(kv) = val {
                for (k, v) in kv {
                    if let Json::Str(s) = v {
                        metadata.push((k, s));
                    }
                }
            }
            continue;
        }
        let Json::Obj(fields) = val else {
            return Err(Error::msg(format!(
                "malformed safetensors header in {}: bad entry '{}'",
                path_str, key
            )));
        };
        let mut dtype = None;
        let mut shape = None;
        let mut offsets = None;
        for (k, v) in &fields {
            match (k.as_str(), v) {
                ("dtype", Json::Str(s)) => {
                    dtype = Some(match s.as_str() {
                        "F32" => Dtype::F32,
                        "F64" => Dtype::F64,
                        "BF16" => Dtype::BF16,
                        "I32" => Dtype::I32,
                        "I64" => Dtype::I64,
                        "U32" => Dtype::U32,
                        other => {
                            return Err(Error::msg(format!(
                                "unsupported safetensors dtype {} in {}",
                                other, path_str
                            )))
                        }
                    });
                }
                ("shape", Json::Arr(items)) => {
                    let mut dims = Vec::with_capacity(items.len());
                    for d in items {
                        dims.push(json_usize(d, &path_str, "shape")?);
                    }
                    shape = Some(dims);
                }
                ("data_offsets", Json::Arr(two)) if two.len() == 2 => {
                    offsets = Some((
                        json_usize(&two[0], &path_str, "data_offsets")?,
                        json_usize(&two[1], &path_str, "data_offsets")?,
                    ));
                }
                _ => {}
            }
        }
        let (Some(dtype), Some(shape), Some((begin, end))) = (dtype, shape, offsets) else {
            return Err(Error::msg(format!(
                "malformed safetensors header in {}: tensor '{}' missing fields",
                path_str, key
            )));
        };
        let size = dtype.byte_size();
        let count: usize = shape.iter().product();
        if end < begin || data_start + end > file_len || end - begin != count * size {
            return Err(Error::msg(format!(
                "tensor '{}' in {} has inconsistent data_offsets",
                key, path_str
            )));
        }
        tensors.push(StTensor {
            name: key,
            dtype,
            shape,
            begin,
            end,
        });
    }
    Ok(StMeta {
        tensors,
        metadata,
        data_start,
    })
}

fn decode_st_bytes(dtype: Dtype, shape: Vec<usize>, raw: &[u8]) -> Result<HostTensor> {
    match dtype {
        Dtype::F32 => {
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_f32(vals, shape)
        }
        Dtype::F64 => {
            let vals: Vec<f64> = raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_f64(vals, shape)
        }
        Dtype::BF16 => {
            // Upcast BF16 checkpoints to F32 on load
            let vals: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect();
            HostTensor::from_f32(vals, shape)
        }
        Dtype::I32 => {
            let vals: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_i32(vals, shape)
        }
        Dtype::I64 => {
            let vals: Vec<i64> = raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_i64(vals, shape)
        }
        Dtype::U32 => {
            let vals: Vec<u32> = raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            HostTensor::from_u32(vals, shape)
        }
        other => Err(Error::msg(format!("cannot decode safetensors dtype {}", other))),
    }
}

/// Load all tensors from a `.safetensors` file into a named map.
pub fn load_map(path: impl AsRef<Path>) -> Result<BTreeMap<String, Tensor>> {
    let meta = read_meta(path.as_ref())?;
    let mut f = fs::File::open(path.as_ref())?;
    let mut out = BTreeMap::new();
    for t in meta.tensors {
        f.seek(SeekFrom::Start((meta.data_start + t.begin) as u64))?;
        let mut raw = vec![0u8; t.end - t.begin];
        f.read_exact(&mut raw)?;
        let host = decode_st_bytes(t.dtype, t.shape, &raw)?;
        let tensor = Tensor::from_host(&host);
        tensor.check()?;
        out.insert(t.name, tensor);
    }
    Ok(out)
}

/// Load weights from a `.safetensors` file directly into any [`Module`] matching `template`'s field names.
pub fn load_into<M: Module>(template: &M, path: impl AsRef<Path>) -> Result<M> {
    let map = load_map(path)?;
    let named = named_leaves(template);
    let mut loaded = Vec::with_capacity(named.len());
    for (name, orig) in named {
        let t = map.get(&name).ok_or_else(|| {
            Error::msg(format!(
                "safetensors file is missing expected tensor '{}'",
                name
            ))
        })?;
        if t.shape() != orig.shape() {
            return Err(Error::msg(format!(
                "tensor '{}' shape mismatch: file has {:?}, model expects {:?}",
                name,
                t.shape(),
                orig.shape()
            )));
        }
        loaded.push(t.clone());
    }
    unflatten(template, &loaded)
}

fn json_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Save any [`Module`] (e.g. a `#[module]` struct or `BTreeMap<String, Tensor>`) to `.safetensors`.
pub fn save<M: Module>(tree: &M, path: impl AsRef<Path>) -> Result<()> {
    let named = named_leaves(tree);
    let mut entries = Vec::with_capacity(named.len());
    let mut payload = Vec::new();
    for (name, tensor) in named {
        let host = tensor.to_host()?;
        let dtype_str = match host.dtype() {
            Dtype::F32 => "F32",
            Dtype::F64 => "F64",
            Dtype::I32 => "I32",
            Dtype::I64 => "I64",
            Dtype::U32 => "U32",
            other => {
                return Err(Error::msg(format!(
                    "cannot save dtype {} to safetensors",
                    other
                )))
            }
        };
        let bytes = host.le_bytes();
        let begin = payload.len();
        payload.extend_from_slice(&bytes);
        let end = payload.len();
        let shape_str: Vec<String> = host.shape().iter().map(|d| d.to_string()).collect();
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            json_escape(&name),
            dtype_str,
            shape_str.join(","),
            begin,
            end
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let header_bytes = header.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out)?;
    Ok(())
}
