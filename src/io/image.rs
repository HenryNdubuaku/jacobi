use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

pub fn crc32(bytes: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in bytes {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB88320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in bytes {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
    path: &'a str,
}

impl<'a> Bits<'a> {
    fn bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for i in 0..n {
            if self.pos >= self.data.len() {
                return Err(Error::msg(format!("{} is truncated", self.path)));
            }
            v |= (((self.data[self.pos] >> self.bit) & 1) as u32) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.pos += 1;
            }
        }
        Ok(v)
    }

    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.pos += 1;
        }
    }
}

struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

fn huffman(lengths: &[u8]) -> Huffman {
    let mut counts = [0u16; 16];
    for &l in lengths {
        counts[l as usize] += 1;
    }
    counts[0] = 0;
    let mut offsets = [0u16; 16];
    for l in 1..16 {
        offsets[l] = offsets[l - 1] + counts[l - 1];
    }
    let mut symbols = vec![0u16; offsets[15] as usize + counts[15] as usize];
    for (sym, &l) in lengths.iter().enumerate() {
        if l > 0 {
            symbols[offsets[l as usize] as usize] = sym as u16;
            offsets[l as usize] += 1;
        }
    }
    Huffman { counts, symbols }
}

impl Huffman {
    fn decode(&self, b: &mut Bits) -> Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(Error::msg(format!(
            "{} has an invalid huffman code",
            b.path
        )))
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn inflate_block(b: &mut Bits, lit: &Huffman, dist: &Huffman, out: &mut Vec<u8>) -> Result<()> {
    loop {
        let sym = lit.decode(b)? as usize;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let idx = sym - 257;
            if idx >= 29 {
                return Err(Error::msg(format!("{} has an invalid length code", b.path)));
            }
            let len = LEN_BASE[idx] as usize + b.bits(LEN_EXTRA[idx])? as usize;
            let dsym = dist.decode(b)? as usize;
            if dsym >= 30 {
                return Err(Error::msg(format!(
                    "{} has an invalid distance code",
                    b.path
                )));
            }
            let d = DIST_BASE[dsym] as usize + b.bits(DIST_EXTRA[dsym])? as usize;
            if d > out.len() {
                return Err(Error::msg(format!(
                    "{} has an invalid back-reference",
                    b.path
                )));
            }
            let start = out.len() - d;
            for k in 0..len {
                let byte = out[start + k];
                out.push(byte);
            }
        }
    }
}

fn fixed_tables() -> (Huffman, Huffman) {
    let mut lit = [0u8; 288];
    for (i, l) in lit.iter_mut().enumerate() {
        *l = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    (huffman(&lit), huffman(&[5u8; 30]))
}

fn dynamic_tables(b: &mut Bits) -> Result<(Huffman, Huffman)> {
    let hlit = b.bits(5)? as usize + 257;
    let hdist = b.bits(5)? as usize + 1;
    let hclen = b.bits(4)? as usize + 4;
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut cl_lengths = [0u8; 19];
    for &slot in ORDER.iter().take(hclen) {
        cl_lengths[slot] = b.bits(3)? as u8;
    }
    let cl = huffman(&cl_lengths);
    let mut lengths: Vec<u8> = Vec::with_capacity(hlit + hdist);
    while lengths.len() < hlit + hdist {
        let sym = cl.decode(b)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths
                    .last()
                    .ok_or_else(|| Error::msg(format!("{} invalid code-length repeat", b.path)))?;
                for _ in 0..3 + b.bits(2)? {
                    lengths.push(prev);
                }
            }
            17 => {
                let extra = 3 + b.bits(3)? as usize;
                lengths.resize(lengths.len() + extra, 0);
            }
            _ => {
                let extra = 11 + b.bits(7)? as usize;
                lengths.resize(lengths.len() + extra, 0);
            }
        }
    }
    Ok((
        huffman(&lengths[..hlit]),
        huffman(&lengths[hlit..hlit + hdist]),
    ))
}

pub fn inflate(data: &[u8], path: &str) -> Result<Vec<u8>> {
    if data.len() < 6 || data[0] & 0x0F != 8 {
        return Err(Error::msg(format!(
            "{} has an unsupported zlib stream",
            path
        )));
    }
    inflate_from(data, 2, path)
}

pub fn gunzip(data: &[u8], path: &str) -> Result<Vec<u8>> {
    if data.len() < 18 || data[0] != 0x1F || data[1] != 0x8B || data[2] != 8 {
        return Err(Error::msg(format!("{} is not a gzip file", path)));
    }
    let flags = data[3];
    let mut pos = 10;
    if flags & 4 != 0 {
        let extra = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2 + extra;
    }
    for flag in [8, 16] {
        if flags & flag != 0 {
            while pos < data.len() && data[pos] != 0 {
                pos += 1;
            }
            pos += 1;
        }
    }
    if flags & 2 != 0 {
        pos += 2;
    }
    if pos >= data.len() {
        return Err(Error::msg(format!("{} is truncated", path)));
    }
    inflate_from(data, pos, path)
}

fn inflate_from(data: &[u8], start: usize, path: &str) -> Result<Vec<u8>> {
    let mut b = Bits {
        data,
        pos: start,
        bit: 0,
        path,
    };
    let mut out = Vec::new();
    loop {
        let last = b.bits(1)?;
        match b.bits(2)? {
            0 => {
                b.align();
                if b.pos + 4 > data.len() {
                    return Err(Error::msg(format!("{} is truncated", path)));
                }
                let len = u16::from_le_bytes([data[b.pos], data[b.pos + 1]]) as usize;
                b.pos += 4;
                if b.pos + len > data.len() {
                    return Err(Error::msg(format!("{} is truncated", path)));
                }
                out.extend(&data[b.pos..b.pos + len]);
                b.pos += len;
            }
            1 => {
                let (lit, dist) = fixed_tables();
                inflate_block(&mut b, &lit, &dist, &mut out)?;
            }
            2 => {
                let (lit, dist) = dynamic_tables(&mut b)?;
                inflate_block(&mut b, &lit, &dist, &mut out)?;
            }
            _ => return Err(Error::msg(format!("{} has an invalid deflate block", path))),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

fn deflate_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut chunks = data.chunks(65535).peekable();
    if data.is_empty() {
        out.extend([1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(chunk) = chunks.next() {
        out.push(if chunks.peek().is_none() { 1 } else { 0 });
        out.extend((chunk.len() as u16).to_le_bytes());
        out.extend((!(chunk.len() as u16)).to_le_bytes());
        out.extend(chunk);
    }
    out.extend(adler32(data).to_be_bytes());
    out
}

struct Ihdr {
    width: usize,
    height: usize,
    bit_depth: u8,
    color_type: u8,
}

fn parse_ihdr(data: &[u8], path: &str) -> Result<Ihdr> {
    if data.len() < 33 || data[0..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err(Error::msg(format!("{} is not a .png file", path)));
    }
    if &data[12..16] != b"IHDR" {
        return Err(Error::msg(format!("{} is missing its IHDR chunk", path)));
    }
    let width = u32::from_be_bytes(data[16..20].try_into().unwrap()) as usize;
    let height = u32::from_be_bytes(data[20..24].try_into().unwrap()) as usize;
    let bit_depth = data[24];
    let color_type = data[25];
    if data[28] != 0 {
        return Err(Error::msg(format!(
            "{} is interlaced; re-save without interlacing",
            path
        )));
    }
    if width == 0 || height == 0 {
        return Err(Error::msg(format!("{} has zero size", path)));
    }
    match (color_type, bit_depth) {
        (0 | 2 | 4 | 6, 8 | 16) | (3, 8) => {}
        _ => {
            return Err(Error::msg(format!(
                "{} has unsupported bit depth {} for color type {}",
                path, bit_depth, color_type
            )));
        }
    }
    Ok(Ihdr {
        width,
        height,
        bit_depth,
        color_type,
    })
}

fn raw_channels(color_type: u8) -> usize {
    match color_type {
        0 | 3 => 1,
        4 => 2,
        2 => 3,
        _ => 4,
    }
}

fn out_channels(color_type: u8) -> usize {
    if color_type == 3 {
        3
    } else {
        raw_channels(color_type)
    }
}

fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

pub fn decode_png(path: impl AsRef<Path>) -> Result<(usize, usize, usize, Vec<f32>)> {
    let path_str = path.as_ref().to_string_lossy();
    let data = fs::read(path.as_ref())?;
    let ihdr = parse_ihdr(&data, &path_str)?;
    let mut idat: Vec<u8> = Vec::new();
    let mut palette: Vec<u8> = Vec::new();
    let mut pos = 8;
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        if pos + 12 + len > data.len() {
            return Err(Error::msg(format!("{} is truncated", path_str)));
        }
        let kind = &data[pos + 4..pos + 8];
        let body = &data[pos + 8..pos + 8 + len];
        let crc = u32::from_be_bytes(data[pos + 8 + len..pos + 12 + len].try_into().unwrap());
        if crc32(&data[pos + 4..pos + 8 + len]) != crc {
            return Err(Error::msg(format!(
                "{} has a corrupt {} chunk",
                path_str,
                String::from_utf8_lossy(kind)
            )));
        }
        match kind {
            b"IDAT" => idat.extend(body),
            b"PLTE" => palette = body.to_vec(),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    if idat.is_empty() {
        return Err(Error::msg(format!("{} has no image data", path_str)));
    }
    let raw = inflate(&idat, &path_str)?;
    let channels = raw_channels(ihdr.color_type);
    let sample_bytes = if ihdr.bit_depth == 16 { 2 } else { 1 };
    let bpp = channels * sample_bytes;
    let stride = ihdr.width * bpp;
    if raw.len() < ihdr.height * (stride + 1) {
        return Err(Error::msg(format!("{} has truncated image data", path_str)));
    }
    let mut lines: Vec<u8> = vec![0; ihdr.height * stride];
    for y in 0..ihdr.height {
        let filter = raw[y * (stride + 1)];
        let row_in = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        for x in 0..stride {
            let left = if x >= bpp {
                lines[y * stride + x - bpp] as i32
            } else {
                0
            };
            let up = if y > 0 {
                lines[(y - 1) * stride + x] as i32
            } else {
                0
            };
            let corner = if x >= bpp && y > 0 {
                lines[(y - 1) * stride + x - bpp] as i32
            } else {
                0
            };
            let recon = match filter {
                0 => row_in[x] as i32,
                1 => row_in[x] as i32 + left,
                2 => row_in[x] as i32 + up,
                3 => row_in[x] as i32 + (left + up) / 2,
                4 => row_in[x] as i32 + paeth(left, up, corner),
                _ => {
                    return Err(Error::msg(format!(
                        "{} has an invalid scanline filter",
                        path_str
                    )));
                }
            };
            lines[y * stride + x] = recon as u8;
        }
    }
    let out_c = out_channels(ihdr.color_type);
    let mut vals: Vec<f32> = Vec::with_capacity(ihdr.height * ihdr.width * out_c);
    for y in 0..ihdr.height {
        for x in 0..ihdr.width {
            let base = y * stride + x * bpp;
            if ihdr.color_type == 3 {
                let idx = lines[base] as usize * 3;
                if idx + 2 >= palette.len() {
                    return Err(Error::msg(format!(
                        "{} has a palette index out of range",
                        path_str
                    )));
                }
                for k in 0..3 {
                    vals.push(palette[idx + k] as f32 / 255.0);
                }
            } else {
                for k in 0..channels {
                    let v = if sample_bytes == 2 {
                        u16::from_be_bytes([lines[base + 2 * k], lines[base + 2 * k + 1]]) as f32
                            / 65535.0
                    } else {
                        lines[base + k] as f32 / 255.0
                    };
                    vals.push(v);
                }
            }
        }
    }
    Ok((ihdr.height, ihdr.width, out_c, vals))
}

pub fn load_png(path: impl AsRef<Path>) -> Result<Tensor> {
    let (h, w, c, vals) = decode_png(path)?;
    let shape = if c == 1 { vec![h, w] } else { vec![h, w, c] };
    let t = Tensor::from_f32(&vals, &shape);
    t.check()?;
    Ok(t)
}

pub fn encode_png(width: usize, height: usize, channels: usize, pixels: &[u8]) -> Vec<u8> {
    let color_type: u8 = match channels {
        1 => 0,
        3 => 2,
        _ => 6,
    };
    let stride = width * channels;
    let mut raw = Vec::with_capacity(height * (stride + 1));
    for y in 0..height {
        raw.push(0);
        raw.extend(&pixels[y * stride..(y + 1) * stride]);
    }
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend((width as u32).to_be_bytes());
    ihdr.extend((height as u32).to_be_bytes());
    ihdr.extend([8, color_type, 0, 0, 0]);
    push_chunk(&mut out, b"IHDR", &ihdr);
    push_chunk(&mut out, b"IDAT", &deflate_stored(&raw));
    push_chunk(&mut out, b"IEND", &[]);
    out
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend((body.len() as u32).to_be_bytes());
    out.extend(kind);
    out.extend(body);
    let mut check = kind.to_vec();
    check.extend(body);
    out.extend(crc32(&check).to_be_bytes());
}

pub fn host_image_bytes(t: &HostTensor) -> Result<(usize, usize, usize, Vec<u8>)> {
    let (h, w, c) = match t.shape() {
        &[h, w] => (h, w, 1),
        &[h, w, c] if matches!(c, 1 | 3 | 4) => (h, w, c),
        other => {
            return Err(Error::msg(format!(
                "expected image shaped [h, w] or [h, w, c] (c in 1,3,4), got {:?}",
                other
            )));
        }
    };
    let pixels: Vec<u8> = t
        .to_vec_f64()
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    Ok((h, w, c, pixels))
}

pub fn save_png(tensor: &Tensor, path: impl AsRef<Path>) -> Result<()> {
    let host = tensor.to_host()?;
    let (h, w, c, pixels) = host_image_bytes(&host)?;
    fs::write(path, encode_png(w, h, c, &pixels))?;
    Ok(())
}
