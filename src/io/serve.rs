use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

use serde_json::Value;

use crate::backend::pjrt::{Buffer, LoadedExecutable};
use crate::error::{Error, Result};
use crate::ir::graph::Dtype;
use crate::runtime::{Engine, HostTensor};

struct Port {
    shape: Vec<usize>,
    dtype: Dtype,
}

fn parse_tensor_type(s: &str, path: &str) -> Result<Port> {
    let trimmed = s.trim();
    let start = trimmed
        .find("tensor<")
        .ok_or_else(|| Error::msg(format!("{} has unrecognized type {}", path, s)))?;
    let rest = &trimmed[start + 7..];
    let end = rest
        .find('>')
        .ok_or_else(|| Error::msg(format!("{} has unrecognized type {}", path, s)))?;
    let inner = &rest[..end];
    let mut parts: Vec<&str> = inner.split('x').collect();
    let dtype = match parts.pop() {
        Some("f32") => Dtype::F32,
        Some("f64") => Dtype::F64,
        Some("bf16") => Dtype::BF16,
        Some("f16") => Dtype::F16,
        Some("i1") => Dtype::I1,
        Some("i8") => Dtype::I8,
        Some("i16") => Dtype::I16,
        Some("i32") => Dtype::I32,
        Some("i64") => Dtype::I64,
        Some("ui8") => Dtype::U8,
        Some("ui32") => Dtype::U32,
        t => return Err(Error::msg(format!("{} has unservable dtype {:?}", path, t))),
    };
    let mut shape = Vec::new();
    for d in parts {
        let n = d
            .parse::<usize>()
            .map_err(|_| Error::msg(format!("{} has unrecognized type {}", path, s)))?;
        shape.push(n);
    }
    Ok(Port { shape, dtype })
}

fn parse_weight_names(mlir: &str) -> Vec<String> {
    for line in mlir.lines().take(4) {
        if let Some(rest) = line.trim().strip_prefix("// jacobi.weights:") {
            return rest
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
        }
    }
    Vec::new()
}

fn parse_signature(mlir: &str, path: &str) -> Result<(Vec<Port>, Vec<Port>)> {
    let line = mlir
        .lines()
        .find(|l| l.contains("func.func @main"))
        .ok_or_else(|| Error::msg(format!("{} has no @main function", path)))?;
    let open = line
        .find('(')
        .ok_or_else(|| Error::msg(format!("{} has a malformed signature", path)))?;
    let close = line
        .find(')')
        .ok_or_else(|| Error::msg(format!("{} has a malformed signature", path)))?;
    let mut params = Vec::new();
    for p in line[open + 1..close]
        .split(',')
        .filter(|p| !p.trim().is_empty())
    {
        let ty = p
            .split(':')
            .nth(1)
            .ok_or_else(|| Error::msg(format!("{} has a malformed signature", path)))?;
        params.push(parse_tensor_type(ty, path)?);
    }
    let mut outputs = Vec::new();
    if let Some(arrow) = line[close..].find("-> (") {
        let rest = &line[close + arrow + 4..];
        let end = rest
            .find(')')
            .ok_or_else(|| Error::msg(format!("{} has a malformed signature", path)))?;
        for t in rest[..end].split(", ") {
            outputs.push(parse_tensor_type(t, path)?);
        }
    }
    Ok((params, outputs))
}

fn port_text(p: &Port) -> String {
    let dims: Vec<String> = p.shape.iter().map(|d| d.to_string()).collect();
    let mut s = dims.join("x");
    if !s.is_empty() {
        s.push('x');
    }
    s.push_str(p.dtype.mlir_name());
    s
}

fn fill(v: &Value, shape: &[usize], out: &mut Vec<f64>) -> Result<()> {
    if shape.is_empty() {
        return match v.as_f64() {
            Some(n) => {
                out.push(n);
                Ok(())
            }
            None => Err(Error::msg(
                "request inputs must be nested arrays of numbers",
            )),
        };
    }
    let Some(items) = v.as_array() else {
        return Err(Error::msg(
            "request inputs must be nested arrays of numbers",
        ));
    };
    if items.len() != shape[0] {
        return Err(Error::msg(format!(
            "request input has {} elements where {} were expected",
            items.len(),
            shape[0]
        )));
    }
    for item in items {
        fill(item, &shape[1..], out)?;
    }
    Ok(())
}

fn feed(v: &Value, port: &Port) -> Result<HostTensor> {
    let mut vals = Vec::new();
    fill(v, &port.shape, &mut vals)?;
    let shape = port.shape.clone();
    match port.dtype {
        Dtype::F64 => HostTensor::from_f64(vals, shape),
        Dtype::I8 => HostTensor::from_i8(vals.iter().map(|&x| x as i8).collect(), shape),
        Dtype::I16 => HostTensor::from_i16(vals.iter().map(|&x| x as i16).collect(), shape),
        Dtype::I32 => HostTensor::from_i32(vals.iter().map(|&x| x as i32).collect(), shape),
        Dtype::I64 => HostTensor::from_i64(vals.iter().map(|&x| x as i64).collect(), shape),
        Dtype::U8 => HostTensor::from_u8(vals.iter().map(|&x| x as u8).collect(), shape),
        Dtype::U32 => HostTensor::from_u32(vals.iter().map(|&x| x as u32).collect(), shape),
        Dtype::I1 => HostTensor::from_bool(vals.iter().map(|&x| x != 0.0).collect(), shape),
        _ => HostTensor::from_f32(vals.iter().map(|&x| x as f32).collect(), shape),
    }
}

fn number_json(v: f64, f32ish: bool) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if f32ish {
        format!("{}", v as f32)
    } else {
        format!("{}", v)
    }
}

fn tensor_json(t: &HostTensor) -> String {
    fn rec(vals: &[f64], shape: &[usize], f32ish: bool) -> String {
        if shape.is_empty() {
            return number_json(vals[0], f32ish);
        }
        let inner: usize = shape[1..].iter().product::<usize>().max(1);
        let parts: Vec<String> = (0..shape[0])
            .map(|i| rec(&vals[i * inner..(i + 1) * inner], &shape[1..], f32ish))
            .collect();
        format!("[{}]", parts.join(","))
    }
    rec(&t.to_vec_f64(), t.shape(), t.dtype() == Dtype::F32)
}

pub struct MlirRunner {
    engine: Engine,
    executable: Rc<LoadedExecutable>,
    user_inputs: Vec<Port>,
    outputs: Vec<Port>,
    weight_buffers: Vec<Rc<Buffer>>,
}

impl MlirRunner {
    pub fn load_standalone(mlir_path: impl AsRef<Path>) -> Result<Self> {
        let engine = crate::runtime::default_engine()?;
        let path_str = mlir_path.as_ref().to_string_lossy();
        let mlir = fs::read_to_string(mlir_path.as_ref())?;
        let (inputs, outputs) = parse_signature(&mlir, &path_str)?;
        let executable = engine.compile(&mlir)?;
        Ok(Self {
            engine,
            executable,
            user_inputs: inputs,
            outputs,
            weight_buffers: Vec::new(),
        })
    }

    pub fn load_with_weights(
        mlir_path: impl AsRef<Path>,
        safetensors_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let engine = crate::runtime::default_engine()?;
        let path_str = mlir_path.as_ref().to_string_lossy();
        let mlir = fs::read_to_string(mlir_path.as_ref())?;
        let (all_inputs, outputs) = parse_signature(&mlir, &path_str)?;
        let weight_names = parse_weight_names(&mlir);
        if weight_names.len() > all_inputs.len() {
            return Err(Error::msg(format!(
                "{} lists {} external weights but @main has only {} parameters",
                path_str,
                weight_names.len(),
                all_inputs.len()
            )));
        }
        let user_count = all_inputs.len() - weight_names.len();
        let weight_map = crate::io::safetensors::load_map(safetensors_path)?;
        let mut weight_buffers = Vec::with_capacity(weight_names.len());
        for name in &weight_names {
            let t = weight_map.get(name).ok_or_else(|| {
                Error::msg(format!(
                    "safetensors file is missing weight '{}' referenced by {}",
                    name, path_str
                ))
            })?;
            weight_buffers.push(t.share_buffer(&engine)?);
        }
        let executable = engine.compile(&mlir)?;
        Ok(Self {
            engine,
            executable,
            user_inputs: all_inputs.into_iter().take(user_count).collect(),
            outputs,
            weight_buffers,
        })
    }

    pub fn run(&self, feeds: &[HostTensor]) -> Result<Vec<HostTensor>> {
        if feeds.len() != self.user_inputs.len() {
            return Err(Error::msg(format!(
                "model takes {} user inputs, got {}",
                self.user_inputs.len(),
                feeds.len()
            )));
        }
        let mut user_bufs = Vec::with_capacity(feeds.len());
        for f in feeds {
            user_bufs.push(self.engine.upload(f)?);
        }
        let mut refs: Vec<&Buffer> =
            Vec::with_capacity(user_bufs.len() + self.weight_buffers.len());
        for b in &user_bufs {
            refs.push(b);
        }
        for w in &self.weight_buffers {
            refs.push(w);
        }
        let out_bufs = self.engine.run_buffer_refs(&self.executable, &refs)?;
        out_bufs.iter().map(|b| self.engine.download(b)).collect()
    }

    fn signature_json(&self) -> String {
        let in_texts: Vec<String> = self
            .user_inputs
            .iter()
            .map(|p| format!("\"{}\"", port_text(p)))
            .collect();
        let out_texts: Vec<String> = self
            .outputs
            .iter()
            .map(|p| format!("\"{}\"", port_text(p)))
            .collect();
        format!(
            "{{\"inputs\":[{}],\"outputs\":[{}]}}",
            in_texts.join(","),
            out_texts.join(",")
        )
    }

    fn infer_json(&self, body: &[u8]) -> Result<String> {
        let root: Value = serde_json::from_slice(body)
            .map_err(|e| Error::msg(format!("invalid JSON request: {}", e)))?;
        let Some(given) = root.get("inputs").and_then(|v| v.as_array()) else {
            return Err(Error::msg(
                "request body must be a json object like {\"inputs\": [...]}",
            ));
        };
        if given.len() != self.user_inputs.len() {
            return Err(Error::msg(format!(
                "model takes {} inputs, request has {}",
                self.user_inputs.len(),
                given.len()
            )));
        }
        let mut feeds = Vec::with_capacity(self.user_inputs.len());
        for (v, p) in given.iter().zip(&self.user_inputs) {
            feeds.push(feed(v, p)?);
        }
        let results = self.run(&feeds)?;
        let outs: Vec<String> = results.iter().map(tensor_json).collect();
        Ok(format!("{{\"outputs\":[{}]}}", outs.join(",")))
    }
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        body.len(),
        body
    );
}

pub const DEFAULT_SERVE_HOST: &str = "127.0.0.1";

/// Default per-connection socket read timeout (`15s`), overrideable via `JACOBI_SERVE_READ_TIMEOUT_SECS`.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Default per-connection socket write timeout (`30s`), overrideable via `JACOBI_SERVE_WRITE_TIMEOUT_SECS`.
pub const DEFAULT_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_HEADER_LINES: usize = 128;
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;

fn default_serve_host() -> String {
    std::env::var("JACOBI_SERVE_HOST").unwrap_or_else(|_| DEFAULT_SERVE_HOST.to_string())
}

fn env_timeout_secs(var: &str, default: Duration) -> Duration {
    std::env::var(var)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&secs| secs > 0)
        .map(Duration::from_secs)
        .unwrap_or(default)
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "HTTP header line exceeds limit",
        ));
    }
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn handle(stream: &mut TcpStream, signature: &str, runner: &MlirRunner) {
    let read_timeout = env_timeout_secs("JACOBI_SERVE_READ_TIMEOUT_SECS", DEFAULT_READ_TIMEOUT);
    let write_timeout = env_timeout_secs("JACOBI_SERVE_WRITE_TIMEOUT_SECS", DEFAULT_WRITE_TIMEOUT);
    handle_with_timeouts(stream, signature, runner, read_timeout, write_timeout);
}

fn handle_with_timeouts(
    stream: &mut TcpStream,
    signature: &str,
    runner: &MlirRunner,
    read_timeout: Duration,
    write_timeout: Duration,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(read_timeout));
    let _ = stream.set_write_timeout(Some(write_timeout));
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let request_line = match read_bounded_line(&mut reader, MAX_HEADER_LINE_BYTES) {
        Ok(Some(l)) => l,
        Ok(None) => return,
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
            respond(
                stream,
                "414 URI Too Long",
                "{\"error\":\"request line exceeds 8 KiB limit\"}",
            );
            return;
        }
        Err(_) => return,
    };
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut content_length = 0usize;
    let mut header_count = 0usize;
    loop {
        let line = match read_bounded_line(&mut reader, MAX_HEADER_LINE_BYTES) {
            Ok(Some(l)) if !l.trim().is_empty() => l,
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                respond(
                    stream,
                    "431 Request Header Fields Too Large",
                    "{\"error\":\"HTTP header line exceeds 8 KiB limit\"}",
                );
                return;
            }
            Err(_) => return,
        };
        header_count += 1;
        if header_count > MAX_HEADER_LINES {
            respond(
                stream,
                "431 Request Header Fields Too Large",
                "{\"error\":\"too many HTTP headers\"}",
            );
            return;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            match v.trim().parse::<usize>() {
                Ok(n) => content_length = n,
                Err(_) => {
                    respond(
                        stream,
                        "400 Bad Request",
                        "{\"error\":\"invalid Content-Length header\"}",
                    );
                    return;
                }
            }
        }
    }
    if method == "GET" {
        if target == "/health" {
            respond(stream, "200 OK", "{\"status\":\"ok\"}");
        } else {
            respond(stream, "200 OK", signature);
        }
        return;
    }
    if method != "POST" || (target != "/" && target != "/predict") {
        respond(
            stream,
            "405 Method Not Allowed",
            "{\"error\":\"use GET /, GET /health, or POST /predict for inference\"}",
        );
        return;
    }
    if content_length > MAX_REQUEST_BODY_BYTES {
        respond(
            stream,
            "413 Payload Too Large",
            "{\"error\":\"request body exceeds 64 MiB limit\"}",
        );
        return;
    }
    let mut body = vec![0u8; content_length];
    if reader.read_exact(&mut body).is_err() {
        respond(
            stream,
            "400 Bad Request",
            "{\"error\":\"truncated request body\"}",
        );
        return;
    }
    match runner.infer_json(&body) {
        Ok(response) => respond(stream, "200 OK", &response),
        Err(e) => {
            let escaped = e.0.replace('\\', "\\\\").replace('"', "\\\"");
            respond(
                stream,
                "400 Bad Request",
                &format!("{{\"error\":\"{}\"}}", escaped),
            );
        }
    }
}

fn serve_runner(label: &str, runner: MlirRunner, host: &str, port: u16) -> Result<()> {
    let signature = runner.signature_json();
    let listener = TcpListener::bind((host, port))?;
    println!("serving {} on http://{}:{}", label, host, port);
    println!("  signature: {}", signature);
    for mut stream in listener.incoming().flatten() {
        handle(&mut stream, &signature, &runner);
    }
    Ok(())
}

pub fn serve_mlir(path: impl AsRef<Path>, port: u16) -> Result<()> {
    let host = default_serve_host();
    serve_mlir_on(path, &host, port)
}

pub fn serve_mlir_on(path: impl AsRef<Path>, host: &str, port: u16) -> Result<()> {
    let path_str = path.as_ref().to_string_lossy().into_owned();
    let runner = MlirRunner::load_standalone(path.as_ref())?;
    serve_runner(&path_str, runner, host, port)
}

pub fn serve_mlir_with_weights(
    mlir_path: impl AsRef<Path>,
    safetensors_path: impl AsRef<Path>,
    port: u16,
) -> Result<()> {
    let host = default_serve_host();
    serve_mlir_with_weights_on(mlir_path, safetensors_path, &host, port)
}

pub fn serve_mlir_with_weights_on(
    mlir_path: impl AsRef<Path>,
    safetensors_path: impl AsRef<Path>,
    host: &str,
    port: u16,
) -> Result<()> {
    let path_str = mlir_path.as_ref().to_string_lossy().into_owned();
    let runner = MlirRunner::load_with_weights(mlir_path.as_ref(), safetensors_path.as_ref())?;
    serve_runner(&path_str, runner, host, port)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_host_is_loopback() {
        assert_eq!(DEFAULT_SERVE_HOST, "127.0.0.1");
        if std::env::var_os("JACOBI_SERVE_HOST").is_none() {
            assert_eq!(default_serve_host(), "127.0.0.1");
        }
    }

    #[test]
    fn http_handler_rejects_oversized_and_invalid_content_length() -> Result<()> {
        let mlir = "module {\n  func.func @main(%0: tensor<2xf32>) -> (tensor<2xf32>) {\n    return %0 : tensor<2xf32>\n  }\n}\n";
        let tmp =
            std::env::temp_dir().join(format!("jacobi_serve_test_{}.mlir", std::process::id()));
        fs::write(&tmp, mlir)?;
        let runner = MlirRunner::load_standalone(&tmp)?;
        let _ = fs::remove_file(&tmp);

        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let sig = runner.signature_json();

        let send_raw = |req: &str| -> String {
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(req.as_bytes()).unwrap();
            let (mut server, _) = listener.accept().unwrap();
            handle(&mut server, &sig, &runner);
            drop(server);
            let mut resp = String::new();
            client.read_to_string(&mut resp).unwrap();
            resp
        };

        let too_big = send_raw(
            "POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999\r\n\r\n",
        );
        assert!(too_big.starts_with("HTTP/1.1 413"), "{too_big}");

        let bad_len = send_raw(
            "POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Length: notanumber\r\n\r\n",
        );
        assert!(bad_len.starts_with("HTTP/1.1 400"), "{bad_len}");

        let health = send_raw("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200"), "{health}");
        assert!(health.contains("\"status\":\"ok\""), "{health}");

        // Verify socket timeouts are applied and a silent stalled client does not hang the handler.
        let _silent_client = TcpStream::connect(addr)?;
        let (mut server, _) = listener.accept()?;
        let t0 = std::time::Instant::now();
        handle_with_timeouts(
            &mut server,
            &sig,
            &runner,
            Duration::from_millis(80),
            Duration::from_millis(80),
        );
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "handler did not time out on silent client"
        );
        assert_eq!(server.read_timeout()?, Some(Duration::from_millis(80)));
        assert_eq!(server.write_timeout()?, Some(Duration::from_millis(80)));
        Ok(())
    }
}
