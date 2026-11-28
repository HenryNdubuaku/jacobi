use std::collections::HashMap;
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

// ------------------------------------------------------------------
// Pure-Rust SentencePiece `.model` (ModelProto) loader with byte offsets
// ------------------------------------------------------------------

const SPIECE_UNDERLINE: char = '\u{2581}';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

#[derive(Debug, Clone)]
struct SpPiece {
    piece: String,
    score: f32,
    kind: PieceType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpModelType {
    Unigram,
    Bpe,
    Char,
}

struct NormalizedText {
    norm: String,
    norm_bytes: Vec<usize>,
    orig_spans: Vec<(usize, usize)>,
    is_dummy: Vec<bool>,
}

/// Pure-Rust SentencePiece `.model` tokenizer supporting Unigram (Viterbi DP), BPE, and Char
/// models with byte fallback and exact UTF-8 byte offsets into the original input text.
///
/// Works with zero external C++ or Hugging Face dependencies (even with `default-features = false`).
#[derive(Debug, Clone)]
pub struct SentencePiece {
    pieces: Vec<SpPiece>,
    piece_to_id: HashMap<String, u32>,
    byte_pieces: [Option<u32>; 256],
    max_piece_bytes: usize,
    model_type: SpModelType,
    unk_id: u32,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
    byte_fallback: bool,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

impl SentencePiece {
    /// Load a raw SentencePiece `.model` protobuf file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    /// Parse a raw SentencePiece `ModelProto` from protobuf wire bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut pieces = Vec::new();
        let mut model_type = SpModelType::Unigram;
        let mut unk_id: i32 = 0;
        let mut bos_id: i32 = 1;
        let mut eos_id: i32 = 2;
        let mut pad_id: i32 = -1;
        let mut byte_fallback = false;
        let mut add_dummy_prefix = true;
        let mut remove_extra_whitespaces = true;
        let mut escape_whitespaces = true;

        let mut pos = 0usize;
        while pos < bytes.len() {
            let (field, wire) = pb_read_tag(bytes, &mut pos)?;
            match (field, wire) {
                (1, 2) => {
                    let sub = pb_read_bytes(bytes, &mut pos)?;
                    pieces.push(parse_sp_piece(sub)?);
                }
                (2, 2) => {
                    let sub = pb_read_bytes(bytes, &mut pos)?;
                    parse_trainer_spec(
                        sub,
                        &mut model_type,
                        &mut byte_fallback,
                        &mut unk_id,
                        &mut bos_id,
                        &mut eos_id,
                        &mut pad_id,
                    )?;
                }
                (3, 2) => {
                    let sub = pb_read_bytes(bytes, &mut pos)?;
                    parse_normalizer_spec(
                        sub,
                        &mut add_dummy_prefix,
                        &mut remove_extra_whitespaces,
                        &mut escape_whitespaces,
                    )?;
                }
                _ => pb_skip_field(bytes, &mut pos, wire)?,
            }
        }

        if pieces.is_empty() {
            return Err(Error::msg("SentencePiece model contains no pieces"));
        }

        let mut piece_to_id = HashMap::with_capacity(pieces.len());
        let mut byte_pieces = [None; 256];
        let mut max_piece_bytes = 0usize;
        for (idx, p) in pieces.iter().enumerate() {
            let id = idx as u32;
            piece_to_id.entry(p.piece.clone()).or_insert(id);
            if matches!(p.kind, PieceType::Normal | PieceType::UserDefined) {
                max_piece_bytes = max_piece_bytes.max(p.piece.len());
            }
            if p.kind == PieceType::Byte {
                if let Some(b) = parse_byte_piece(&p.piece) {
                    byte_pieces[b as usize] = Some(id);
                    byte_fallback = true;
                }
            }
        }

        let vocab_len = pieces.len();
        let to_opt = |id: i32| {
            if id >= 0 && (id as usize) < vocab_len {
                Some(id as u32)
            } else {
                None
            }
        };

        Ok(Self {
            pieces,
            piece_to_id,
            byte_pieces,
            max_piece_bytes: max_piece_bytes.max(1),
            model_type,
            unk_id: unk_id.max(0) as u32,
            bos_id: to_opt(bos_id),
            eos_id: to_opt(eos_id),
            pad_id: to_opt(pad_id),
            byte_fallback,
            add_dummy_prefix,
            remove_extra_whitespaces,
            escape_whitespaces,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn unk_id(&self) -> u32 {
        self.unk_id
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    pub fn pad_id(&self) -> Option<u32> {
        self.pad_id
    }

    pub fn piece_to_id(&self, piece: &str) -> Option<u32> {
        self.piece_to_id.get(piece).copied()
    }

    pub fn id_to_piece(&self, id: u32) -> Option<&str> {
        self.pieces.get(id as usize).map(|p| p.piece.as_str())
    }

    /// Encode `text` into token IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_offsets(text)
            .into_iter()
            .map(|(id, _, _)| id)
            .collect()
    }

    /// Encode `text` into `(token_id, byte_start, byte_end)` tuples with exact UTF-8 byte offsets
    /// into the original `text`.
    pub fn encode_with_offsets(&self, text: &str) -> Vec<(u32, usize, usize)> {
        if text.is_empty() {
            return Vec::new();
        }
        let NormalizedText {
            norm,
            norm_bytes,
            orig_spans,
            is_dummy,
        } = self.normalize_with_offsets(text);
        if orig_spans.is_empty() {
            return Vec::new();
        }
        match self.model_type {
            SpModelType::Unigram => self.encode_unigram(&norm, &norm_bytes, &orig_spans, &is_dummy),
            SpModelType::Bpe => self.encode_bpe(&norm, &norm_bytes, &orig_spans, &is_dummy),
            SpModelType::Char => self.encode_char(&norm, &norm_bytes, &orig_spans, &is_dummy),
        }
    }

    /// Encode `text` directly into a 1D `i32` [`Tensor`] on device.
    pub fn encode_tensor(&self, text: &str) -> Result<Tensor> {
        let ids: Vec<i32> = self.encode(text).into_iter().map(|id| id as i32).collect();
        let t = Tensor::from_i32(&ids, &[ids.len()]);
        t.check()?;
        Ok(t)
    }

    /// Decode token IDs back into a UTF-8 string (handling `<0xXX>` byte pieces and `▁` spaces).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw_bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(p) = self.pieces.get(id as usize) else {
                continue;
            };
            match p.kind {
                PieceType::Control | PieceType::Unused => {}
                PieceType::Byte => {
                    if let Some(b) = parse_byte_piece(&p.piece) {
                        raw_bytes.push(b);
                    }
                }
                _ => {
                    for ch in p.piece.chars() {
                        if self.escape_whitespaces && ch == SPIECE_UNDERLINE {
                            raw_bytes.push(b' ');
                        } else {
                            let mut buf = [0u8; 4];
                            let s = ch.encode_utf8(&mut buf);
                            raw_bytes.extend_from_slice(s.as_bytes());
                        }
                    }
                }
            }
        }
        let s = String::from_utf8_lossy(&raw_bytes);
        if self.add_dummy_prefix && self.escape_whitespaces {
            s.strip_prefix(' ').unwrap_or(&s).to_string()
        } else {
            s.into_owned()
        }
    }

    /// Decode a 1D integer [`Tensor`] of token IDs back into a string.
    pub fn decode_tensor(&self, tensor: &Tensor) -> Result<String> {
        let host = tensor.to_host()?;
        let ids: Vec<u32> = host
            .to_vec_f64()
            .iter()
            .map(|&v| v.round().max(0.0) as u32)
            .collect();
        Ok(self.decode(&ids))
    }

    fn normalize_with_offsets(&self, text: &str) -> NormalizedText {
        let mut norm = String::with_capacity(text.len() + 4);
        let mut norm_bytes = Vec::new();
        let mut orig_spans = Vec::new();
        let mut is_dummy = Vec::new();

        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut start_idx = 0usize;
        let mut end_idx = chars.len();
        if self.remove_extra_whitespaces {
            while start_idx < end_idx && chars[start_idx].1.is_ascii_whitespace() {
                start_idx += 1;
            }
            while end_idx > start_idx && chars[end_idx - 1].1.is_ascii_whitespace() {
                end_idx -= 1;
            }
        }
        if start_idx >= end_idx {
            return NormalizedText {
                norm,
                norm_bytes,
                orig_spans,
                is_dummy,
            };
        }

        let first_byte = chars[start_idx].0;
        if self.add_dummy_prefix {
            norm_bytes.push(norm.len());
            norm.push(if self.escape_whitespaces {
                SPIECE_UNDERLINE
            } else {
                ' '
            });
            orig_spans.push((first_byte, first_byte));
            is_dummy.push(true);
        }

        let mut i = start_idx;
        while i < end_idx {
            let (b_start, ch) = chars[i];
            if self.remove_extra_whitespaces && ch.is_ascii_whitespace() {
                let mut j = i + 1;
                while j < end_idx && chars[j].1.is_ascii_whitespace() {
                    j += 1;
                }
                let b_end = chars[j - 1].0 + chars[j - 1].1.len_utf8();
                norm_bytes.push(norm.len());
                norm.push(if self.escape_whitespaces {
                    SPIECE_UNDERLINE
                } else {
                    ' '
                });
                orig_spans.push((b_start, b_end));
                is_dummy.push(false);
                i = j;
            } else {
                let b_end = b_start + ch.len_utf8();
                norm_bytes.push(norm.len());
                if self.escape_whitespaces && ch == ' ' {
                    norm.push(SPIECE_UNDERLINE);
                } else {
                    norm.push(ch);
                }
                orig_spans.push((b_start, b_end));
                is_dummy.push(false);
                i += 1;
            }
        }
        norm_bytes.push(norm.len());
        NormalizedText {
            norm,
            norm_bytes,
            orig_spans,
            is_dummy,
        }
    }

    fn span_for_range(
        &self,
        orig_spans: &[(usize, usize)],
        is_dummy: &[bool],
        c_start: usize,
        c_end: usize,
    ) -> (usize, usize) {
        let mut s = None;
        let mut e = 0usize;
        for idx in c_start..c_end {
            if !is_dummy[idx] {
                if s.is_none() {
                    s = Some(orig_spans[idx].0);
                }
                e = orig_spans[idx].1;
            }
        }
        match s {
            Some(start) => (start, e),
            None => orig_spans[c_start],
        }
    }

    fn emit_fallback(
        &self,
        piece_str: &str,
        span: (usize, usize),
        out: &mut Vec<(u32, usize, usize)>,
    ) {
        if self.byte_fallback {
            let mut all_bytes = true;
            for b in piece_str.as_bytes() {
                if self.byte_pieces[*b as usize].is_none() {
                    all_bytes = false;
                    break;
                }
            }
            if all_bytes {
                for b in piece_str.as_bytes() {
                    out.push((self.byte_pieces[*b as usize].unwrap(), span.0, span.1));
                }
                return;
            }
        }
        out.push((self.unk_id, span.0, span.1));
    }

    fn encode_unigram(
        &self,
        norm: &str,
        norm_bytes: &[usize],
        orig_spans: &[(usize, usize)],
        is_dummy: &[bool],
    ) -> Vec<(u32, usize, usize)> {
        let n = orig_spans.len();
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        let mut prev: Vec<(usize, Option<u32>)> = vec![(0, None); n + 1];
        best[0] = 0.0;

        for i in 0..n {
            if !best[i].is_finite() {
                continue;
            }
            let b_start = norm_bytes[i];
            let mut matched = false;
            for j in (i + 1)..=n {
                let b_end = norm_bytes[j];
                if b_end - b_start > self.max_piece_bytes {
                    break;
                }
                let sub = &norm[b_start..b_end];
                if let Some(&id) = self.piece_to_id.get(sub) {
                    let p = &self.pieces[id as usize];
                    if matches!(p.kind, PieceType::Normal | PieceType::UserDefined) {
                        matched = true;
                        let score = if p.kind == PieceType::UserDefined {
                            0.0
                        } else {
                            p.score as f64
                        };
                        let cand = best[i] + score;
                        if cand > best[j] {
                            best[j] = cand;
                            prev[j] = (i, Some(id));
                        }
                    }
                }
            }
            if !matched {
                let cand = best[i] - 100.0;
                if cand > best[i + 1] {
                    best[i + 1] = cand;
                    prev[i + 1] = (i, None);
                }
            }
        }

        let mut steps = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let (p_start, id_opt) = prev[cur];
            steps.push((p_start, cur, id_opt));
            cur = p_start;
        }
        steps.reverse();

        let mut out = Vec::with_capacity(steps.len());
        for (c_start, c_end, id_opt) in steps {
            let span = self.span_for_range(orig_spans, is_dummy, c_start, c_end);
            match id_opt {
                Some(id) => out.push((id, span.0, span.1)),
                None => {
                    let piece_str = &norm[norm_bytes[c_start]..norm_bytes[c_end]];
                    self.emit_fallback(piece_str, span, &mut out);
                }
            }
        }
        out
    }

    fn encode_bpe(
        &self,
        norm: &str,
        norm_bytes: &[usize],
        orig_spans: &[(usize, usize)],
        is_dummy: &[bool],
    ) -> Vec<(u32, usize, usize)> {
        let n = orig_spans.len();
        let mut syms: Vec<(usize, usize)> = (0..n).map(|i| (i, i + 1)).collect();
        loop {
            let mut best_pair: Option<(usize, f32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                let b_start = norm_bytes[syms[i].0];
                let b_end = norm_bytes[syms[i + 1].1];
                let merged = &norm[b_start..b_end];
                if let Some(&id) = self.piece_to_id.get(merged) {
                    let p = &self.pieces[id as usize];
                    if matches!(p.kind, PieceType::Normal | PieceType::UserDefined) {
                        let score = if p.kind == PieceType::UserDefined {
                            f32::MAX
                        } else {
                            p.score
                        };
                        if best_pair.is_none_or(|(_, best_s)| score > best_s) {
                            best_pair = Some((i, score));
                        }
                    }
                }
            }
            let Some((idx, _)) = best_pair else {
                break;
            };
            syms[idx].1 = syms[idx + 1].1;
            syms.remove(idx + 1);
        }

        let mut out = Vec::with_capacity(syms.len());
        for (c_start, c_end) in syms {
            let span = self.span_for_range(orig_spans, is_dummy, c_start, c_end);
            let piece_str = &norm[norm_bytes[c_start]..norm_bytes[c_end]];
            if let Some(&id) = self.piece_to_id.get(piece_str) {
                out.push((id, span.0, span.1));
            } else {
                self.emit_fallback(piece_str, span, &mut out);
            }
        }
        out
    }

    fn encode_char(
        &self,
        norm: &str,
        norm_bytes: &[usize],
        orig_spans: &[(usize, usize)],
        is_dummy: &[bool],
    ) -> Vec<(u32, usize, usize)> {
        let n = orig_spans.len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let span = self.span_for_range(orig_spans, is_dummy, i, i + 1);
            let piece_str = &norm[norm_bytes[i]..norm_bytes[i + 1]];
            if let Some(&id) = self.piece_to_id.get(piece_str) {
                out.push((id, span.0, span.1));
            } else {
                self.emit_fallback(piece_str, span, &mut out);
            }
        }
        out
    }
}

fn parse_byte_piece(s: &str) -> Option<u8> {
    let hex = s.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn pb_read_varint(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= bytes.len() || shift >= 64 {
            return Err(Error::msg("truncated or malformed protobuf varint"));
        }
        let b = bytes[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn pb_read_tag(bytes: &[u8], pos: &mut usize) -> Result<(u32, u8)> {
    let tag = pb_read_varint(bytes, pos)?;
    Ok(((tag >> 3) as u32, (tag & 0x7) as u8))
}

fn pb_read_bytes<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = pb_read_varint(bytes, pos)? as usize;
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::msg("protobuf length overflow"))?;
    if end > bytes.len() {
        return Err(Error::msg("truncated protobuf length-delimited field"));
    }
    let slice = &bytes[*pos..end];
    *pos = end;
    Ok(slice)
}

fn pb_skip_field(bytes: &[u8], pos: &mut usize, wire: u8) -> Result<()> {
    match wire {
        0 => {
            pb_read_varint(bytes, pos)?;
        }
        1 => {
            if *pos + 8 > bytes.len() {
                return Err(Error::msg("truncated protobuf 64-bit field"));
            }
            *pos += 8;
        }
        2 => {
            let _ = pb_read_bytes(bytes, pos)?;
        }
        5 => {
            if *pos + 4 > bytes.len() {
                return Err(Error::msg("truncated protobuf 32-bit field"));
            }
            *pos += 4;
        }
        other => {
            return Err(Error::msg(format!(
                "unsupported protobuf wire type {}",
                other
            )));
        }
    }
    Ok(())
}

fn parse_sp_piece(bytes: &[u8]) -> Result<SpPiece> {
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut kind = PieceType::Normal;
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire) = pb_read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (1, 2) => {
                let s = pb_read_bytes(bytes, &mut pos)?;
                piece = String::from_utf8_lossy(s).into_owned();
            }
            (2, 5) => {
                if pos + 4 > bytes.len() {
                    return Err(Error::msg("truncated SentencePiece score"));
                }
                score = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                pos += 4;
            }
            (3, 0) => {
                kind = match pb_read_varint(bytes, &mut pos)? {
                    2 => PieceType::Unknown,
                    3 => PieceType::Control,
                    4 => PieceType::UserDefined,
                    5 => PieceType::Unused,
                    6 => PieceType::Byte,
                    _ => PieceType::Normal,
                };
            }
            _ => pb_skip_field(bytes, &mut pos, wire)?,
        }
    }
    Ok(SpPiece { piece, score, kind })
}

fn parse_trainer_spec(
    bytes: &[u8],
    model_type: &mut SpModelType,
    byte_fallback: &mut bool,
    unk_id: &mut i32,
    bos_id: &mut i32,
    eos_id: &mut i32,
    pad_id: &mut i32,
) -> Result<()> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire) = pb_read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (3, 0) => {
                *model_type = match pb_read_varint(bytes, &mut pos)? {
                    2 => SpModelType::Bpe,
                    4 => SpModelType::Char,
                    _ => SpModelType::Unigram,
                };
            }
            (35, 0) => *byte_fallback = pb_read_varint(bytes, &mut pos)? != 0,
            (40, 0) => *unk_id = pb_read_varint(bytes, &mut pos)? as i32,
            (41, 0) => *bos_id = pb_read_varint(bytes, &mut pos)? as i32,
            (42, 0) => *eos_id = pb_read_varint(bytes, &mut pos)? as i32,
            (43, 0) => *pad_id = pb_read_varint(bytes, &mut pos)? as i32,
            _ => pb_skip_field(bytes, &mut pos, wire)?,
        }
    }
    Ok(())
}

fn parse_normalizer_spec(
    bytes: &[u8],
    add_dummy_prefix: &mut bool,
    remove_extra_whitespaces: &mut bool,
    escape_whitespaces: &mut bool,
) -> Result<()> {
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (field, wire) = pb_read_tag(bytes, &mut pos)?;
        match (field, wire) {
            (3, 0) => *add_dummy_prefix = pb_read_varint(bytes, &mut pos)? != 0,
            (4, 0) => *remove_extra_whitespaces = pb_read_varint(bytes, &mut pos)? != 0,
            (5, 0) => *escape_whitespaces = pb_read_varint(bytes, &mut pos)? != 0,
            _ => pb_skip_field(bytes, &mut pos, wire)?,
        }
    }
    Ok(())
}

// ------------------------------------------------------------------
// Hugging Face `tokenizers` wrapper (enabled under default `hf` feature)
// ------------------------------------------------------------------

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

    /// Encode text into `(token_id, byte_start, byte_end)` tuples with exact byte offsets.
    pub fn encode_with_offsets(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<(u32, usize, usize)>> {
        let enc = self
            .0
            .encode(text, add_special_tokens)
            .map_err(|e| Error::msg(format!("tokenization failed: {}", e)))?;
        Ok(enc
            .get_ids()
            .iter()
            .zip(enc.get_offsets())
            .map(|(&id, &(s, e))| (id, s, e))
            .collect())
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
