//! Pure-Rust ONNX exporter (ONNX IR v9, Opset 18).
//!
//! Traces any [`Module`]'s forward pass and writes a self-contained binary `.onnx`
//! protobuf model with named initializers, shapes, and dtypes ready for ONNX Runtime,
//! TensorRT, CoreML, OpenVINO, or WebGPU/ORT-Web.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, Node, OpKind, Val};
use crate::ir::trace::{with_active_trace, with_new_trace};
use crate::module::{Module, leaves, named_leaves, unflatten};
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

/// Export a trained model's forward pass as a binary `.onnx` file (ONNX IR v9, Opset 18).
pub fn export_onnx<P, I, O>(
    model: &P,
    example_input: &I,
    forward: impl Fn(&P, I) -> O,
    path: impl AsRef<Path>,
) -> Result<()>
where
    P: Module,
    I: Module,
    O: Module,
{
    let bytes = trace_export_onnx(model, example_input, forward)?;
    fs::write(path, bytes)?;
    Ok(())
}

/// Trace a trained model's forward pass and return the serialized binary ONNX protobuf bytes.
pub fn trace_export_onnx<P, I, O>(
    model: &P,
    example_input: &I,
    forward: impl Fn(&P, I) -> O,
) -> Result<Vec<u8>>
where
    P: Module,
    I: Module,
    O: Module,
{
    let named_weights = named_leaves(model);
    let mut weight_hosts: Vec<(String, HostTensor)> = Vec::with_capacity(named_weights.len());
    for (name, w) in &named_weights {
        weight_hosts.push((name.clone(), w.to_host()?));
    }

    let in_leaves = leaves(example_input);
    for t in &in_leaves {
        t.check()?;
    }

    let (res, mut trace) = with_new_trace(|| {
        let (traced_weights, weight_holes, traced_inputs): (Vec<Tensor>, Vec<usize>, Vec<Tensor>) =
            with_active_trace(|tr| {
                let mut ws = Vec::with_capacity(weight_hosts.len());
                let mut holes = Vec::with_capacity(weight_hosts.len());
                for (_, h) in &weight_hosts {
                    let val = tr
                        .graph
                        .emit(OpKind::Input, vec![], h.shape().to_vec(), h.dtype());
                    holes.push(val.id);
                    ws.push(tr.wrap(BVal { val, bdims: 0 }));
                }
                let mut ins = Vec::with_capacity(in_leaves.len());
                for t in &in_leaves {
                    let b = tr.add_param(t.shape(), t.dtype());
                    ins.push(tr.wrap(b));
                }
                (ws, holes, ins)
            })
            .unwrap();

        let sub_model = match unflatten(model, &traced_weights) {
            Ok(m) => m,
            Err(e) => {
                with_active_trace(|tr| tr.record_error(e));
                return None;
            }
        };
        let sub_in = match unflatten(example_input, &traced_inputs) {
            Ok(i) => i,
            Err(e) => {
                with_active_trace(|tr| tr.record_error(e));
                return None;
            }
        };
        let out = forward(&sub_model, sub_in);
        Some((out, weight_holes))
    });

    if let Some(err) = trace.error {
        return Err(err);
    }
    let (out_tree, weight_holes) = res.ok_or_else(|| Error::msg("ONNX export tracing failed"))?;
    let out_leaves = leaves(&out_tree);
    let mut out_vals: Vec<Val> = Vec::with_capacity(out_leaves.len());
    for t in &out_leaves {
        let b = trace.lift(t)?;
        out_vals.push(b.val);
    }

    let mut captured_hosts: Vec<(usize, HostTensor)> = Vec::with_capacity(trace.captured.len());
    for (id, c) in &trace.captured {
        let host = c.engine.download(&c.buffer)?;
        captured_hosts.push((*id, host));
    }

    build_onnx_model(
        &trace.graph.nodes,
        &weight_holes,
        &weight_hosts,
        &captured_hosts,
        &trace.params,
        &out_vals,
    )
}

// ---------------------------------------------------------------------------
// Minimal protobuf wire encoder (zero external dependencies)
// ---------------------------------------------------------------------------

struct Pb(Vec<u8>);

impl Pb {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn varint(&mut self, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            self.0.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn tag(&mut self, field: u32, wire_type: u32) {
        self.varint(((field as u64) << 3) | (wire_type as u64));
    }

    fn int64(&mut self, field: u32, v: i64) {
        self.tag(field, 0);
        self.varint(v as u64);
    }

    fn int32(&mut self, field: u32, v: i32) {
        self.tag(field, 0);
        self.varint(v as i64 as u64);
    }

    fn bytes(&mut self, field: u32, data: &[u8]) {
        self.tag(field, 2);
        self.varint(data.len() as u64);
        self.0.extend_from_slice(data);
    }

    fn string(&mut self, field: u32, s: &str) {
        self.bytes(field, s.as_bytes());
    }

    fn message(&mut self, field: u32, build: impl FnOnce(&mut Pb)) {
        let mut sub = Pb::new();
        build(&mut sub);
        self.bytes(field, &sub.0);
    }
}

// ONNX TensorProto.DataType enum codes
fn onnx_dtype(dtype: Dtype) -> Result<i32> {
    match dtype {
        Dtype::F32 => Ok(1),
        Dtype::U8 => Ok(2),
        Dtype::I8 => Ok(3),
        Dtype::I16 => Ok(5),
        Dtype::I32 => Ok(6),
        Dtype::I64 => Ok(7),
        Dtype::I1 => Ok(9),
        Dtype::F16 => Ok(10),
        Dtype::F64 => Ok(11),
        Dtype::U32 => Ok(12),
        Dtype::BF16 => Ok(16),
        Dtype::F8E4M3FN => Ok(17),
        Dtype::F8E5M2 => Ok(19),
        Dtype::F4E2M1FN => Err(Error::msg(
            "ONNX Opset 18 does not support F4E2M1FN tensors yet",
        )),
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 1 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

fn encode_f64_slice(vals: &[f64], dtype: Dtype) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    match dtype {
        Dtype::F32 => {
            for &v in vals {
                out.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
        Dtype::F64 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Dtype::I8 => {
            for &v in vals {
                out.push((v as i8) as u8);
            }
        }
        Dtype::U8 => {
            for &v in vals {
                out.push(v as u8);
            }
        }
        Dtype::I16 => {
            for &v in vals {
                out.extend_from_slice(&(v as i16).to_le_bytes());
            }
        }
        Dtype::I32 => {
            for &v in vals {
                out.extend_from_slice(&(v as i32).to_le_bytes());
            }
        }
        Dtype::I64 => {
            for &v in vals {
                out.extend_from_slice(&(v as i64).to_le_bytes());
            }
        }
        Dtype::U32 => {
            for &v in vals {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
        }
        Dtype::I1 => {
            for &v in vals {
                out.push(if v != 0.0 { 1 } else { 0 });
            }
        }
        Dtype::BF16 => {
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_bits(v as f32).to_le_bytes());
            }
        }
        Dtype::F16 => {
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits(v as f32).to_le_bytes());
            }
        }
        other => {
            return Err(Error::msg(format!(
                "cannot encode constant of dtype {} to ONNX",
                other
            )));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// ONNX IR Builder
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum AttrVal {
    Int(i64),
    Ints(Vec<i64>),
    String(String),
}

struct OnnxNode {
    op_type: String,
    name: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: Vec<(String, AttrVal)>,
}

struct OnnxInit {
    name: String,
    dims: Vec<i64>,
    elem_type: i32,
    raw_data: Vec<u8>,
}

struct OnnxValueInfo {
    name: String,
    dims: Vec<i64>,
    elem_type: i32,
}

struct OnnxBuilder {
    nodes: Vec<OnnxNode>,
    initializers: Vec<OnnxInit>,
    inputs: Vec<OnnxValueInfo>,
    outputs: Vec<OnnxValueInfo>,
    next_tmp: usize,
}

impl OnnxBuilder {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            initializers: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            next_tmp: 0,
        }
    }

    fn tmp(&mut self, prefix: &str) -> String {
        let id = self.next_tmp;
        self.next_tmp += 1;
        format!("{}_{}", prefix, id)
    }

    fn add_init_i64(&mut self, vals: &[i64]) -> String {
        let name = self.tmp("const_i64");
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.initializers.push(OnnxInit {
            name: name.clone(),
            dims: vec![vals.len() as i64],
            elem_type: 7, // INT64
            raw_data: raw,
        });
        name
    }

    fn add_init_scalar_i64(&mut self, v: i64) -> String {
        let name = self.tmp("scalar_i64");
        self.initializers.push(OnnxInit {
            name: name.clone(),
            dims: vec![],
            elem_type: 7,
            raw_data: v.to_le_bytes().to_vec(),
        });
        name
    }

    fn add_init_raw(
        &mut self,
        name: String,
        shape: &[usize],
        dtype: Dtype,
        raw: Vec<u8>,
    ) -> Result<()> {
        self.initializers.push(OnnxInit {
            name,
            dims: shape.iter().map(|&d| d as i64).collect(),
            elem_type: onnx_dtype(dtype)?,
            raw_data: raw,
        });
        Ok(())
    }

    fn emit_node(
        &mut self,
        op_type: &str,
        inputs: Vec<String>,
        output: String,
        attrs: Vec<(&str, AttrVal)>,
    ) {
        let name = format!("{}_{}", op_type.to_lowercase(), self.nodes.len());
        self.nodes.push(OnnxNode {
            op_type: op_type.to_string(),
            name,
            inputs,
            outputs: vec![output],
            attrs: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        });
    }

    fn emit_cast(&mut self, input: String, dtype: Dtype) -> Result<String> {
        let out = self.tmp("cast");
        self.emit_node(
            "Cast",
            vec![input],
            out.clone(),
            vec![("to", AttrVal::Int(onnx_dtype(dtype)? as i64))],
        );
        Ok(out)
    }

    fn emit_transpose(&mut self, input: String, perm: &[usize]) -> String {
        let out = self.tmp("tr");
        let p: Vec<i64> = perm.iter().map(|&d| d as i64).collect();
        self.emit_node(
            "Transpose",
            vec![input],
            out.clone(),
            vec![("perm", AttrVal::Ints(p))],
        );
        out
    }

    fn emit_reshape(&mut self, input: String, shape: &[usize]) -> String {
        let shape_name = self.add_init_i64(&shape.iter().map(|&d| d as i64).collect::<Vec<_>>());
        let out = self.tmp("rs");
        self.emit_node("Reshape", vec![input, shape_name], out.clone(), vec![]);
        out
    }

    fn serialize(&self) -> Vec<u8> {
        let mut m = Pb::new();
        m.int64(1, 9); // ir_version = 9
        m.string(2, "jacobi");
        m.string(3, env!("CARGO_PKG_VERSION"));
        m.message(7, |g| {
            // GraphProto
            for node in &self.nodes {
                g.message(1, |n| {
                    for inp in &node.inputs {
                        n.string(1, inp);
                    }
                    for out in &node.outputs {
                        n.string(2, out);
                    }
                    n.string(3, &node.name);
                    n.string(4, &node.op_type);
                    for (ak, av) in &node.attrs {
                        n.message(5, |a| {
                            a.string(1, ak);
                            match av {
                                AttrVal::Int(i) => {
                                    a.int64(3, *i);
                                    a.int32(20, 2); // INT
                                }
                                AttrVal::String(s) => {
                                    a.bytes(4, s.as_bytes());
                                    a.int32(20, 3); // STRING
                                }
                                AttrVal::Ints(vs) => {
                                    for &v in vs {
                                        a.int64(8, v);
                                    }
                                    a.int32(20, 7); // INTS
                                }
                            }
                        });
                    }
                });
            }
            g.string(2, "main");
            for init in &self.initializers {
                g.message(5, |t| {
                    for &d in &init.dims {
                        t.int64(1, d);
                    }
                    t.int32(2, init.elem_type);
                    t.string(8, &init.name);
                    t.bytes(9, &init.raw_data);
                });
            }
            for vi in &self.inputs {
                g.message(11, |v| write_value_info(v, vi));
            }
            for vi in &self.outputs {
                g.message(12, |v| write_value_info(v, vi));
            }
        });
        m.message(8, |opset| {
            opset.string(1, "");
            opset.int64(2, 18); // ONNX Opset 18
        });
        m.0
    }
}

fn write_value_info(v: &mut Pb, vi: &OnnxValueInfo) {
    v.string(1, &vi.name);
    v.message(2, |tp| {
        tp.message(1, |tt| {
            tt.int32(1, vi.elem_type);
            tt.message(2, |sp| {
                for &d in &vi.dims {
                    sp.message(1, |dim| {
                        dim.int64(1, d);
                    });
                }
            });
        });
    });
}

fn resolve_name(id: usize, nodes: &[Node], names: &[String]) -> String {
    match &nodes[id].kind {
        OpKind::Barrier | OpKind::StopGrad => resolve_name(nodes[id].inputs[0], nodes, names),
        _ => names[id].clone(),
    }
}

fn build_onnx_model(
    nodes: &[Node],
    weight_holes: &[usize],
    weight_hosts: &[(String, HostTensor)],
    captured_hosts: &[(usize, HostTensor)],
    params: &[usize],
    out_vals: &[Val],
) -> Result<Vec<u8>> {
    let mut b = OnnxBuilder::new();
    let mut names: Vec<String> = (0..nodes.len()).map(|i| format!("v{}", i)).collect();

    // Reachability analysis from outputs so unused nodes/initializers are omitted
    let mut live = vec![false; nodes.len()];
    let mut stack: Vec<usize> = out_vals.iter().map(|v| v.id).collect();
    while let Some(id) = stack.pop() {
        if live[id] {
            continue;
        }
        live[id] = true;
        for &inp in &nodes[id].inputs {
            if !live[inp] {
                stack.push(inp);
            }
        }
    }

    // Name model weights cleanly using their Module field names (e.g. "l1.w", "l1.b")
    let mut weight_set = HashSet::new();
    for (&hole, (wname, host)) in weight_holes.iter().zip(weight_hosts) {
        names[hole] = wname.clone();
        weight_set.insert(hole);
        if live[hole] {
            b.add_init_raw(wname.clone(), host.shape(), host.dtype(), host.le_bytes())?;
        }
    }

    // Add captured outer concrete tensors as initializers
    let mut captured_set = HashSet::new();
    for (id, host) in captured_hosts {
        let cname = format!("captured_{}", id);
        names[*id] = cname.clone();
        captured_set.insert(*id);
        if live[*id] {
            b.add_init_raw(cname, host.shape(), host.dtype(), host.le_bytes())?;
        }
    }

    // Register graph inputs
    let mut param_set = HashSet::new();
    for (i, &pid) in params.iter().enumerate() {
        let in_name = format!("input_{}", i);
        names[pid] = in_name.clone();
        param_set.insert(pid);
        b.inputs.push(OnnxValueInfo {
            name: in_name,
            dims: nodes[pid].shape.iter().map(|&d| d as i64).collect(),
            elem_type: onnx_dtype(nodes[pid].dtype)?,
        });
    }

    // Lower every live SSA node in topological order
    for (id, node) in nodes.iter().enumerate() {
        if !live[id]
            || weight_set.contains(&id)
            || captured_set.contains(&id)
            || param_set.contains(&id)
        {
            continue;
        }
        let arg = |k: usize| resolve_name(node.inputs[k], nodes, &names);
        let out = names[id].clone();
        match &node.kind {
            OpKind::Input | OpKind::Barrier | OpKind::StopGrad => {}
            OpKind::Constant(val) => {
                let raw = encode_f64_slice(&[*val], node.dtype)?;
                b.add_init_raw(out, &[], node.dtype, raw)?;
            }
            OpKind::DenseConst(vals) => {
                let raw = encode_f64_slice(vals, node.dtype)?;
                b.add_init_raw(out, &node.shape, node.dtype, raw)?;
            }
            OpKind::Iota => {
                let n = node.shape[0] as i64;
                let start = b.add_init_scalar_i64(0);
                let limit = b.add_init_scalar_i64(n);
                let delta = b.add_init_scalar_i64(1);
                if node.dtype == Dtype::I64 {
                    b.emit_node("Range", vec![start, limit, delta], out, vec![]);
                } else {
                    let rng = b.tmp("range");
                    b.emit_node("Range", vec![start, limit, delta], rng.clone(), vec![]);
                    b.emit_node(
                        "Cast",
                        vec![rng],
                        out,
                        vec![("to", AttrVal::Int(onnx_dtype(node.dtype)? as i64))],
                    );
                }
            }
            OpKind::Ewise(op) => {
                let is_bool = node.dtype == Dtype::I1;
                let (onnx_op, attrs) = match op.as_str() {
                    "add" => ("Add", vec![]),
                    "subtract" => ("Sub", vec![]),
                    "multiply" => ("Mul", vec![]),
                    "divide" => ("Div", vec![]),
                    "maximum" => ("Max", vec![]),
                    "minimum" => ("Min", vec![]),
                    "power" => ("Pow", vec![]),
                    "remainder" => ("Mod", vec![("fmod", AttrVal::Int(1))]),
                    "and" => (if is_bool { "And" } else { "BitwiseAnd" }, vec![]),
                    "or" => (if is_bool { "Or" } else { "BitwiseOr" }, vec![]),
                    "xor" => (if is_bool { "Xor" } else { "BitwiseXor" }, vec![]),
                    other => {
                        return Err(Error::msg(format!(
                            "ONNX export does not support elementwise op '{}'",
                            other
                        )));
                    }
                };
                b.emit_node(onnx_op, vec![arg(0), arg(1)], out, attrs);
            }
            OpKind::Unary(op) => match op.as_str() {
                "rsqrt" => {
                    let sq = b.tmp("sqrt");
                    b.emit_node("Sqrt", vec![arg(0)], sq.clone(), vec![]);
                    b.emit_node("Reciprocal", vec![sq], out, vec![]);
                }
                _ => {
                    let is_bool = node.dtype == Dtype::I1;
                    let onnx_op = match op.as_str() {
                        "negate" => "Neg",
                        "abs" => "Abs",
                        "exponential" => "Exp",
                        "log" => "Log",
                        "sqrt" => "Sqrt",
                        "tanh" => "Tanh",
                        "sine" => "Sin",
                        "cosine" => "Cos",
                        "floor" => "Floor",
                        "ceil" => "Ceil",
                        "round_nearest_even" => "Round",
                        "logistic" => "Sigmoid",
                        "sign" => "Sign",
                        "not" => {
                            if is_bool {
                                "Not"
                            } else {
                                "BitwiseNot"
                            }
                        }
                        other => {
                            return Err(Error::msg(format!(
                                "ONNX export does not support unary op '{}'",
                                other
                            )));
                        }
                    };
                    b.emit_node(onnx_op, vec![arg(0)], out, vec![]);
                }
            },
            OpKind::Convert => {
                b.emit_node(
                    "Cast",
                    vec![arg(0)],
                    out,
                    vec![("to", AttrVal::Int(onnx_dtype(node.dtype)? as i64))],
                );
            }
            OpKind::Reshape => {
                let shape_name =
                    b.add_init_i64(&node.shape.iter().map(|&d| d as i64).collect::<Vec<_>>());
                b.emit_node("Reshape", vec![arg(0), shape_name], out, vec![]);
            }
            OpKind::Transpose(perm) => {
                let p: Vec<i64> = perm.iter().map(|&d| d as i64).collect();
                b.emit_node(
                    "Transpose",
                    vec![arg(0)],
                    out,
                    vec![("perm", AttrVal::Ints(p))],
                );
            }
            OpKind::Broadcast(dims) => {
                let in_node = &nodes[node.inputs[0]];
                if in_node.shape == node.shape && dims.iter().enumerate().all(|(i, &d)| i == d) {
                    b.emit_node("Identity", vec![arg(0)], out, vec![]);
                } else {
                    let mut cur = arg(0);
                    let mut cur_dims = dims.clone();
                    let mut cur_shape = in_node.shape.clone();
                    // If dims are not strictly ascending, transpose input so they are
                    if cur_dims.windows(2).any(|w| w[0] > w[1]) {
                        let mut order: Vec<usize> = (0..cur_dims.len()).collect();
                        order.sort_by_key(|&i| cur_dims[i]);
                        cur = b.emit_transpose(cur, &order);
                        cur_dims = order.iter().map(|&i| cur_dims[i]).collect();
                        cur_shape = order.iter().map(|&i| cur_shape[i]).collect();
                    }
                    // Reshape into target rank with 1s in broadcast positions
                    let mut intermediate = vec![1usize; node.shape.len()];
                    for (src_i, &dst_d) in cur_dims.iter().enumerate() {
                        intermediate[dst_d] = cur_shape[src_i];
                    }
                    if intermediate == node.shape {
                        let shape_name = b.add_init_i64(
                            &node.shape.iter().map(|&d| d as i64).collect::<Vec<_>>(),
                        );
                        b.emit_node("Reshape", vec![cur, shape_name], out, vec![]);
                    } else {
                        if intermediate != cur_shape {
                            cur = b.emit_reshape(cur, &intermediate);
                        }
                        let target = b.add_init_i64(
                            &node.shape.iter().map(|&d| d as i64).collect::<Vec<_>>(),
                        );
                        b.emit_node("Expand", vec![cur, target], out, vec![]);
                    }
                }
            }
            OpKind::Dot(lb, rb, lc, rc, _) => {
                let a = &nodes[node.inputs[0]];
                let rhs = &nodes[node.inputs[1]];
                let mut lhs_name = arg(0);
                let mut rhs_name = arg(1);
                if a.dtype != node.dtype {
                    lhs_name = b.emit_cast(lhs_name, node.dtype)?;
                }
                if rhs.dtype != node.dtype {
                    rhs_name = b.emit_cast(rhs_name, node.dtype)?;
                }

                let ar = a.shape.len();
                let br = rhs.shape.len();
                let nb = lb.len();
                let is_std_matmul = lc.len() == 1
                    && rc.len() == 1
                    && lb.iter().enumerate().all(|(i, &d)| d == i)
                    && rb.iter().enumerate().all(|(i, &d)| d == i)
                    && ((ar == 1 && br == 1 && nb == 0 && lc[0] == 0 && rc[0] == 0)
                        || (ar == 1 && br == 2 && nb == 0 && lc[0] == 0 && rc[0] == 0)
                        || (ar == 2 && br == 1 && nb == 0 && lc[0] == 1 && rc[0] == 0)
                        || (ar >= 2
                            && br >= 2
                            && ar == nb + 2
                            && br == nb + 2
                            && lc[0] == ar - 1
                            && rc[0] == br - 2));

                if is_std_matmul {
                    b.emit_node("MatMul", vec![lhs_name, rhs_name], out, vec![]);
                } else {
                    // General contraction fallback via Transpose -> Reshape -> MatMul -> Reshape
                    let a_free: Vec<usize> = (0..ar)
                        .filter(|d| !lb.contains(d) && !lc.contains(d))
                        .collect();
                    let b_free: Vec<usize> = (0..br)
                        .filter(|d| !rb.contains(d) && !rc.contains(d))
                        .collect();
                    let mut a_perm = Vec::with_capacity(ar);
                    a_perm.extend_from_slice(lb);
                    a_perm.extend_from_slice(&a_free);
                    a_perm.extend_from_slice(lc);
                    if !a_perm.iter().enumerate().all(|(i, &d)| i == d) {
                        lhs_name = b.emit_transpose(lhs_name, &a_perm);
                    }
                    let mut b_perm = Vec::with_capacity(br);
                    b_perm.extend_from_slice(rb);
                    b_perm.extend_from_slice(rc);
                    b_perm.extend_from_slice(&b_free);
                    if !b_perm.iter().enumerate().all(|(i, &d)| i == d) {
                        rhs_name = b.emit_transpose(rhs_name, &b_perm);
                    }
                    let batch_sz: usize = lb.iter().map(|&d| a.shape[d]).product();
                    let m_sz: usize = a_free.iter().map(|&d| a.shape[d]).product();
                    let k_sz: usize = lc.iter().map(|&d| a.shape[d]).product();
                    let n_sz: usize = b_free.iter().map(|&d| rhs.shape[d]).product();
                    let a_3d = b.emit_reshape(lhs_name, &[batch_sz, m_sz, k_sz]);
                    let b_3d = b.emit_reshape(rhs_name, &[batch_sz, k_sz, n_sz]);
                    let mm = b.tmp("mm");
                    b.emit_node("MatMul", vec![a_3d, b_3d], mm.clone(), vec![]);
                    let target =
                        b.add_init_i64(&node.shape.iter().map(|&d| d as i64).collect::<Vec<_>>());
                    b.emit_node("Reshape", vec![mm, target], out, vec![]);
                }
            }
            OpKind::Reduce(reducer, axes) => {
                let onnx_op = match reducer.as_str() {
                    "add" => "ReduceSum",
                    "maximum" => "ReduceMax",
                    "minimum" => "ReduceMin",
                    other => {
                        return Err(Error::msg(format!(
                            "ONNX export does not support reducer '{}'",
                            other
                        )));
                    }
                };
                let axes_i64: Vec<i64> = axes.iter().map(|&a| a as i64).collect();
                let axes_init = b.add_init_i64(&axes_i64);
                b.emit_node(
                    onnx_op,
                    vec![arg(0), axes_init],
                    out,
                    vec![("keepdims", AttrVal::Int(0))],
                );
            }
            OpKind::Compare(dir) => match dir.as_str() {
                "NE" => {
                    let eq = b.tmp("eq");
                    b.emit_node("Equal", vec![arg(0), arg(1)], eq.clone(), vec![]);
                    b.emit_node("Not", vec![eq], out, vec![]);
                }
                _ => {
                    let onnx_op = match dir.as_str() {
                        "EQ" => "Equal",
                        "LT" => "Less",
                        "LE" => "LessOrEqual",
                        "GT" => "Greater",
                        "GE" => "GreaterOrEqual",
                        other => {
                            return Err(Error::msg(format!(
                                "ONNX export does not support compare '{}'",
                                other
                            )));
                        }
                    };
                    b.emit_node(onnx_op, vec![arg(0), arg(1)], out, vec![]);
                }
            },
            OpKind::Select => {
                b.emit_node("Where", vec![arg(0), arg(1), arg(2)], out, vec![]);
            }
            OpKind::Concat(axis) => {
                let ins: Vec<String> = (0..node.inputs.len()).map(arg).collect();
                b.emit_node(
                    "Concat",
                    ins,
                    out,
                    vec![("axis", AttrVal::Int(*axis as i64))],
                );
            }
            OpKind::Slice(dim, start, limit) => {
                let starts = b.add_init_i64(&[*start as i64]);
                let ends = b.add_init_i64(&[*limit as i64]);
                let axes = b.add_init_i64(&[*dim as i64]);
                let steps = b.add_init_i64(&[1]);
                b.emit_node(
                    "Slice",
                    vec![arg(0), starts, ends, axes, steps],
                    out,
                    vec![],
                );
            }
            OpKind::Reverse(rev_axes) => {
                if rev_axes.is_empty() {
                    b.emit_node("Identity", vec![arg(0)], out, vec![]);
                } else {
                    let starts: Vec<i64> = vec![-1; rev_axes.len()];
                    let ends: Vec<i64> = rev_axes
                        .iter()
                        .map(|&ax| -(node.shape[ax] as i64) - 1)
                        .collect();
                    let axes: Vec<i64> = rev_axes.iter().map(|&ax| ax as i64).collect();
                    let steps: Vec<i64> = vec![-1; rev_axes.len()];
                    let s_init = b.add_init_i64(&starts);
                    let e_init = b.add_init_i64(&ends);
                    let a_init = b.add_init_i64(&axes);
                    let st_init = b.add_init_i64(&steps);
                    b.emit_node(
                        "Slice",
                        vec![arg(0), s_init, e_init, a_init, st_init],
                        out,
                        vec![],
                    );
                }
            }
            OpKind::Gather(window) => {
                if *window == 1 {
                    b.emit_node(
                        "Gather",
                        vec![arg(0), arg(1)],
                        out,
                        vec![("axis", AttrVal::Int(0))],
                    );
                } else {
                    let start = b.add_init_scalar_i64(0);
                    let limit = b.add_init_scalar_i64(*window as i64);
                    let delta = b.add_init_scalar_i64(1);
                    let offsets = b.tmp("win_off");
                    b.emit_node("Range", vec![start, limit, delta], offsets.clone(), vec![]);
                    let idx_node = &nodes[node.inputs[1]];
                    let mut idx_name = arg(1);
                    if idx_node.dtype != Dtype::I64 {
                        idx_name = b.emit_cast(idx_name, Dtype::I64)?;
                    }
                    let mut unsq_shape = idx_node.shape.clone();
                    unsq_shape.push(1);
                    let idx_2d = b.emit_reshape(idx_name, &unsq_shape);
                    let full_idx = b.tmp("win_idx");
                    b.emit_node("Add", vec![idx_2d, offsets], full_idx.clone(), vec![]);
                    b.emit_node(
                        "Gather",
                        vec![arg(0), full_idx],
                        out,
                        vec![("axis", AttrVal::Int(0))],
                    );
                }
            }
            OpKind::Conv {
                stride,
                pad,
                lhs_dilation,
                rhs_dilation,
                feature_group_count,
                ..
            } => {
                if lhs_dilation.iter().any(|&v| v != 1) {
                    return Err(Error::msg(
                        "ONNX export does not support transposed conv (lhs_dilation != 1)",
                    ));
                }
                let d = stride.len();
                // N..C -> NC..  and  K..IO -> OIK..
                let mut to_ncx = vec![0, d + 1];
                to_ncx.extend(1..=d);
                let mut k_to_oik = vec![d + 1, d];
                k_to_oik.extend(0..d);
                let mut back_nxc = vec![0];
                back_nxc.extend(2..d + 2);
                back_nxc.push(1);

                let x_ncx = b.emit_transpose(arg(0), &to_ncx);
                let k_oik = b.emit_transpose(arg(1), &k_to_oik);
                let y_ncx = b.tmp("conv");
                let mut onnx_pads = Vec::with_capacity(d * 2);
                for &(lo, _) in pad {
                    onnx_pads.push(lo);
                }
                for &(_, hi) in pad {
                    onnx_pads.push(hi);
                }
                b.emit_node(
                    "Conv",
                    vec![x_ncx, k_oik],
                    y_ncx.clone(),
                    vec![
                        (
                            "strides",
                            AttrVal::Ints(stride.iter().map(|&s| s as i64).collect()),
                        ),
                        ("pads", AttrVal::Ints(onnx_pads)),
                        (
                            "dilations",
                            AttrVal::Ints(rhs_dilation.iter().map(|&r| r as i64).collect()),
                        ),
                        ("group", AttrVal::Int(*feature_group_count as i64)),
                    ],
                );
                b.emit_node(
                    "Transpose",
                    vec![y_ncx],
                    out,
                    vec![(
                        "perm",
                        AttrVal::Ints(back_nxc.iter().map(|&p| p as i64).collect()),
                    )],
                );
            }
            OpKind::Pad {
                low,
                high,
                interior,
            } => {
                if interior.iter().any(|&v| v != 0) {
                    return Err(Error::msg(
                        "ONNX Pad does not support non-zero interior dilation padding",
                    ));
                }
                let mut pads = Vec::with_capacity(low.len() * 2);
                pads.extend_from_slice(low);
                pads.extend_from_slice(high);
                let pads_init = b.add_init_i64(&pads);
                b.emit_node(
                    "Pad",
                    vec![arg(0), pads_init, arg(1)],
                    out,
                    vec![("mode", AttrVal::String("constant".to_string()))],
                );
            }
            OpKind::ReduceWindow {
                reducer,
                window,
                stride,
                pad,
            } => {
                if window.len() != 4 || window[0] != 1 || window[3] != 1 {
                    return Err(Error::msg(
                        "ONNX export supports 2D spatial pooling (NHWC ReduceWindow)",
                    ));
                }
                let x_nchw = b.emit_transpose(arg(0), &[0, 3, 1, 2]);
                let pooled = b.tmp("pool");
                let attrs = vec![
                    (
                        "kernel_shape",
                        AttrVal::Ints(vec![window[1] as i64, window[2] as i64]),
                    ),
                    (
                        "strides",
                        AttrVal::Ints(vec![stride[1] as i64, stride[2] as i64]),
                    ),
                    (
                        "pads",
                        AttrVal::Ints(vec![pad[1].0, pad[2].0, pad[1].1, pad[2].1]),
                    ),
                ];
                match reducer.as_str() {
                    "maximum" => {
                        b.emit_node("MaxPool", vec![x_nchw], pooled.clone(), attrs);
                        b.emit_node(
                            "Transpose",
                            vec![pooled],
                            out,
                            vec![("perm", AttrVal::Ints(vec![0, 2, 3, 1]))],
                        );
                    }
                    "add" => {
                        let mut avg_attrs = attrs;
                        avg_attrs.push(("count_include_pad", AttrVal::Int(1)));
                        b.emit_node("AveragePool", vec![x_nchw], pooled.clone(), avg_attrs);
                        let nhwc = b.emit_transpose(pooled, &[0, 2, 3, 1]);
                        let area = (window[1] * window[2]) as f64;
                        let area_name = b.tmp("pool_area");
                        let raw = encode_f64_slice(&[area], node.dtype)?;
                        b.add_init_raw(area_name.clone(), &[], node.dtype, raw)?;
                        b.emit_node("Mul", vec![nhwc, area_name], out, vec![]);
                    }
                    other => {
                        return Err(Error::msg(format!(
                            "ONNX export does not support ReduceWindow reducer '{}'",
                            other
                        )));
                    }
                }
            }
            other => {
                return Err(Error::msg(format!(
                    "ONNX export does not support op {:?} (use export_mlir for loops/sort/scatter)",
                    other
                )));
            }
        }
    }

    // Wire graph outputs via unique Identity nodes so output names are always clean ("output_0", ...)
    for (i, ov) in out_vals.iter().enumerate() {
        let src = resolve_name(ov.id, nodes, &names);
        let out_name = format!("output_{}", i);
        b.emit_node("Identity", vec![src], out_name.clone(), vec![]);
        b.outputs.push(OnnxValueInfo {
            name: out_name,
            dims: ov.shape.iter().map(|&d| d as i64).collect(),
            elem_type: onnx_dtype(ov.dtype)?,
        });
    }

    // Drop any initializers not referenced by any emitted ONNX node (e.g. StableHLO reduce init values)
    let used_inputs: HashSet<&str> = b
        .nodes
        .iter()
        .flat_map(|n| n.inputs.iter().map(|s| s.as_str()))
        .collect();
    b.initializers
        .retain(|init| used_inputs.contains(init.name.as_str()));

    Ok(b.serialize())
}
