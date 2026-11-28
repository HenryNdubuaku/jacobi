use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;

use serde_json::Value;

use crate::backend::pjrt::LoadedExecutable;
use crate::error::{Error, Result};
use crate::ir::graph::Dtype;
use crate::runtime::{Engine, HostTensor};

struct Port {
    shape: Vec<usize>,
    dtype: Dtype,
}

fn parse_tensor_type(s: &str, path: &str) -> Result<Port> {
    let inner = s
        .trim()
        .strip_prefix("tensor<")
        .and_then(|t| t.strip_suffix('>'))
        .ok_or_else(|| Error::msg(format!("{} has unrecognized type {}", path, s)))?;
    let mut parts: Vec<&str> = inner.split('x').collect();
    let dtype = match parts.pop() {
        Some("f32") => Dtype::F32,
        Some("f64") => Dtype::F64,
        Some("i32") => Dtype::I32,
        Some("i64") => Dtype::I64,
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
        Dtype::I32 => HostTensor::from_i32(vals.iter().map(|&x| x as i32).collect(), shape),
        Dtype::I64 => HostTensor::from_i64(vals.iter().map(|&x| x as i64).collect(), shape),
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

fn infer(
    body: &[u8],
    inputs: &[Port],
    engine: &Engine,
    executable: &LoadedExecutable,
) -> Result<String> {
    let root: Value = serde_json::from_slice(body)
        .map_err(|e| Error::msg(format!("invalid JSON request: {}", e)))?;
    let Some(given) = root.get("inputs").and_then(|v| v.as_array()) else {
        return Err(Error::msg(
            "request body must be a json object like {\"inputs\": [...]}",
        ));
    };
    if given.len() != inputs.len() {
        return Err(Error::msg(format!(
            "model takes {} inputs, request has {}",
            inputs.len(),
            given.len()
        )));
    }
    let mut feeds = Vec::with_capacity(inputs.len());
    for (v, p) in given.iter().zip(inputs) {
        feeds.push(feed(v, p)?);
    }
    let results = engine.run_host(executable, &feeds)?;
    let outs: Vec<String> = results.iter().map(tensor_json).collect();
    Ok(format!("{{\"outputs\":[{}]}}", outs.join(",")))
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

fn handle(
    stream: &mut TcpStream,
    signature: &str,
    inputs: &[Port],
    engine: &Engine,
    executable: &LoadedExecutable,
) {
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return;
    }
    let method = request_line
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_length = v.trim().parse().unwrap_or(0);
        }
    }
    if method == "GET" {
        respond(stream, "200 OK", signature);
        return;
    }
    if method != "POST" {
        respond(
            stream,
            "405 Method Not Allowed",
            "{\"error\":\"use GET / for the signature or POST / for inference\"}",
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
    match infer(&body, inputs, engine, executable) {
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

/// Serve an exported `.mlir` StableHLO model over HTTP JSON (`GET /` signature, `POST /` inference).
pub fn serve_mlir(path: impl AsRef<Path>, port: u16) -> Result<()> {
    let engine = crate::runtime::default_engine()?;
    let path_str = path.as_ref().to_string_lossy();
    let mlir = fs::read_to_string(path.as_ref())?;
    let (inputs, outputs) = parse_signature(&mlir, &path_str)?;
    let executable = engine.compile(&mlir)?;
    let in_texts: Vec<String> = inputs
        .iter()
        .map(|p| format!("\"{}\"", port_text(p)))
        .collect();
    let out_texts: Vec<String> = outputs
        .iter()
        .map(|p| format!("\"{}\"", port_text(p)))
        .collect();
    let signature = format!(
        "{{\"inputs\":[{}],\"outputs\":[{}]}}",
        in_texts.join(","),
        out_texts.join(",")
    );
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    println!("serving {} on http://0.0.0.0:{}", path_str, port);
    println!("  signature: {}", signature);
    for mut stream in listener.incoming().flatten() {
        handle(&mut stream, &signature, &inputs, &engine, &executable);
    }
    Ok(())
}
