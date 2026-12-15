use std::collections::HashSet;

use crate::ir::graph::{Dtype, FftKind, Node, OpKind, Val};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitTarget {
    Portable,

    Cpu,

    MacOsAccelCpu,

    Accelerator,
}

pub fn tensor_type(shape: &[usize], dtype: Dtype) -> String {
    let dims: String = shape.iter().map(|d| format!("{}x", d)).collect();
    format!("tensor<{}{}>", dims, dtype.mlir_name())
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

fn mlir_float_typed(n: f64, dtype: Dtype) -> String {
    if !n.is_finite() {
        return match dtype {
            Dtype::F64 => format!("0x{:016X}", n.to_bits()),
            Dtype::F32 => format!("0x{:08X}", (n as f32).to_bits()),
            Dtype::BF16 => format!("0x{:04X}", ((n as f32).to_bits() >> 16) as u16),
            Dtype::F16 => format!("0x{:04X}", f32_to_f16_bits(n as f32)),
            _ => format!("0x{:08X}", (n as f32).to_bits()),
        };
    }
    let s = format!("{:?}", n);
    if s.contains('e') && !s.contains('.') {
        s.replace('e', ".0e")
    } else {
        s
    }
}

fn join_usize(xs: &[usize]) -> String {
    xs.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn join_i64(xs: &[i64]) -> String {
    xs.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn dense_text(vals: &[f64], shape: &[usize], dtype: Dtype) -> String {
    if shape.is_empty() {
        return match dtype {
            Dtype::I8 | Dtype::I16 | Dtype::I32 | Dtype::I64 => format!("{}", vals[0] as i64),
            Dtype::U8 | Dtype::U32 => format!("{}", vals[0] as u32),
            Dtype::I1 => {
                if vals[0] != 0.0 {
                    "true".into()
                } else {
                    "false".into()
                }
            }
            _ => mlir_float_typed(vals[0], dtype),
        };
    }
    let inner: usize = shape[1..].iter().product::<usize>().max(1);
    let parts: Vec<String> = (0..shape[0])
        .map(|i| dense_text(&vals[i * inner..(i + 1) * inner], &shape[1..], dtype))
        .collect();
    format!("[{}]", parts.join(", "))
}

fn val_name(id: usize, nodes: &[Node]) -> String {
    match &nodes[id].kind {
        OpKind::Barrier | OpKind::StopGrad => val_name(nodes[id].inputs[0], nodes),
        OpKind::OptBarrier if nodes[id].inputs.len() > 1 => format!("%{}#0", id),
        OpKind::Proj(k) => {
            let w = nodes[id].inputs[0];
            if let OpKind::Remat { results, .. } | OpKind::CustomVjp { results, .. } =
                &nodes[w].kind
            {
                return val_name(results[*k], nodes);
            }
            let count = match &nodes[w].kind {
                OpKind::While { iter_args, .. } => iter_args.len(),
                OpKind::Case { result_types, .. } => result_types.len(),
                OpKind::CustomCall { result_types, .. } => result_types.len(),
                OpKind::Sort { num, .. } => *num,
                OpKind::TopK { .. } => 2,
                OpKind::Fft { kind, .. } => match kind {
                    FftKind::Irfft => 1,
                    FftKind::Fft | FftKind::Ifft | FftKind::Rfft => 2,
                },
                _ => unreachable!("Proj of a single-result node"),
            };
            match &nodes[w].kind {
                OpKind::Fft { kind, .. } if *kind != FftKind::Irfft => {
                    if *k == 0 {
                        format!("%fft_re_{}", w)
                    } else {
                        format!("%fft_im_{}", w)
                    }
                }
                _ => {
                    if count == 1 {
                        format!("%{}", w)
                    } else {
                        format!("%{}#{}", w, k)
                    }
                }
            }
        }
        _ => format!("%{}", id),
    }
}

fn node_text(node: &Node, nodes: &[Node]) -> String {
    let t = |i: usize| tensor_type(&nodes[node.inputs[i]].shape, nodes[node.inputs[i]].dtype);
    let arg = |i: usize| val_name(node.inputs[i], nodes);
    let out = tensor_type(&node.shape, node.dtype);
    match &node.kind {
        OpKind::Input
        | OpKind::IterArg
        | OpKind::Proj(_)
        | OpKind::Barrier
        | OpKind::StopGrad
        | OpKind::Remat { .. }
        | OpKind::CustomVjp { .. }
        | OpKind::Case { .. }
        | OpKind::While { .. }
        | OpKind::Sort { .. }
        | OpKind::TopK { .. }
        | OpKind::Fft { .. }
        | OpKind::Scatter
        | OpKind::ScatterSet
        | OpKind::ReduceWindow { .. }
        | OpKind::SelectAndScatter { .. }
        | OpKind::AllReduce { .. }
        | OpKind::CustomCall { .. } => unreachable!("handled by region writer"),
        OpKind::AllGather {
            dim,
            replica_groups,
            channel_id,
        } => {
            let rg = format_replica_groups(replica_groups);
            let ch = match channel_id {
                Some(cid) => format!(
                    "channel_handle = #stablehlo.channel_handle<handle = {}, type = 1>, ",
                    cid
                ),
                None => String::new(),
            };
            let global = if channel_id.is_some() {
                ", use_global_device_ids"
            } else {
                ""
            };
            format!(
                "\"stablehlo.all_gather\"({}) {{all_gather_dim = {} : i64, {}replica_groups = {}{}}} : ({}) -> {}",
                arg(0),
                dim,
                ch,
                rg,
                global,
                t(0),
                out
            )
        }
        OpKind::AllToAll {
            split_dim,
            concat_dim,
            split_count,
            replica_groups,
            channel_id,
        } => {
            let rg = format_replica_groups(replica_groups);
            let ch = match channel_id {
                Some(cid) => format!(
                    "channel_handle = #stablehlo.channel_handle<handle = {}, type = 1>, ",
                    cid
                ),
                None => String::new(),
            };
            format!(
                "\"stablehlo.all_to_all\"({}) {{split_dimension = {} : i64, concat_dimension = {} : i64, split_count = {} : i64, {}replica_groups = {}}} : ({}) -> {}",
                arg(0),
                split_dim,
                concat_dim,
                split_count,
                ch,
                rg,
                t(0),
                out
            )
        }
        OpKind::ReplicaId { is_partition } => {
            if *is_partition {
                "\"stablehlo.partition_id\"() : () -> tensor<ui32>".to_string()
            } else {
                "\"stablehlo.replica_id\"() : () -> tensor<ui32>".to_string()
            }
        }
        OpKind::ShardingConstraint { sharding } => format!(
            "\"stablehlo.custom_call\"({}) {{call_target_name = \"Sharding\", mhlo.sharding = \"{}\"}} : ({}) -> {}",
            arg(0),
            sharding.replace('"', "\\\""),
            t(0),
            out
        ),
        OpKind::Gather(window) => {
            let operand = &nodes[node.inputs[0]].shape;
            let mut sizes = vec![*window];
            sizes.extend(&operand[1..]);
            let dims = if *window == 1 {
                let offsets = if operand.len() > 1 {
                    format!(
                        "offset_dims = [{}], ",
                        join_usize(&(1..operand.len()).collect::<Vec<_>>())
                    )
                } else {
                    String::new()
                };
                format!("{}collapsed_slice_dims = [0], ", offsets)
            } else {
                format!(
                    "offset_dims = [{}], ",
                    join_usize(&(1..node.shape.len()).collect::<Vec<_>>())
                )
            };
            format!(
                "\"stablehlo.gather\"({}, {}) {{dimension_numbers = #stablehlo.gather<{}start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: {}>}} : ({}, {}) -> {}",
                arg(0),
                arg(1),
                dims,
                join_usize(&sizes),
                t(0),
                t(1),
                out
            )
        }
        OpKind::Iota => format!("stablehlo.iota dim = 0 : {}", out),
        OpKind::Constant(n) => {
            let lit = match node.dtype {
                Dtype::I1 => {
                    if *n != 0.0 {
                        "true".into()
                    } else {
                        "false".into()
                    }
                }
                // Integer constants saturate to the type's range, so the -inf / +inf identities
                // of max / min reductions become the type's minimum / maximum.
                Dtype::I8 => format!("{}", (*n as i64).clamp(i8::MIN as i64, i8::MAX as i64)),
                Dtype::I16 => format!("{}", (*n as i64).clamp(i16::MIN as i64, i16::MAX as i64)),
                Dtype::I32 => format!("{}", (*n as i64).clamp(i32::MIN as i64, i32::MAX as i64)),
                Dtype::I64 => format!("{}", *n as i64),
                Dtype::U8 => format!("{}", (*n as u32).min(u8::MAX as u32)),
                Dtype::U32 => format!("{}", *n as u32),
                _ => mlir_float_typed(*n, node.dtype),
            };
            format!("stablehlo.constant dense<{}> : {}", lit, out)
        }
        OpKind::DenseConst(vals) => format!(
            "stablehlo.constant dense<{}> : {}",
            dense_text(vals, &node.shape, node.dtype),
            out
        ),
        OpKind::Ewise(name) => format!("stablehlo.{} {}, {} : {}", name, arg(0), arg(1), out),
        OpKind::Unary(name) => {
            if name == "erf" {
                format!("\"chlo.erf\"({}) : ({}) -> {}", arg(0), t(0), out)
            } else {
                format!("stablehlo.{} {} : {}", name, arg(0), out)
            }
        }
        OpKind::Convert => format!("stablehlo.convert {} : ({}) -> {}", arg(0), t(0), out),
        OpKind::OptBarrier => format!("stablehlo.optimization_barrier {} : {}", arg(0), out),
        OpKind::Broadcast(dims) => format!(
            "stablehlo.broadcast_in_dim {}, dims = [{}] : ({}) -> {}",
            arg(0),
            join_usize(dims),
            t(0),
            out
        ),
        OpKind::Reshape => format!("stablehlo.reshape {} : ({}) -> {}", arg(0), t(0), out),
        OpKind::Concat(dim) => {
            let operands: Vec<String> = (0..node.inputs.len()).map(arg).collect();
            let in_types: Vec<String> = (0..node.inputs.len()).map(t).collect();
            format!(
                "stablehlo.concatenate {}, dim = {} : ({}) -> {}",
                operands.join(", "),
                dim,
                in_types.join(", "),
                out
            )
        }
        OpKind::Transpose(perm) => format!(
            "stablehlo.transpose {}, dims = [{}] : ({}) -> {}",
            arg(0),
            join_usize(perm),
            t(0),
            out
        ),
        OpKind::Reduce(reducer, axes) => format!(
            "stablehlo.reduce({} init: {}) applies stablehlo.{} across dimensions = [{}] : ({}, {}) -> {}",
            arg(0),
            arg(1),
            reducer,
            join_usize(axes),
            t(0),
            t(1),
            out
        ),
        OpKind::Dot(lb, rb, lc, rc, precision) => {
            let batching = if lb.is_empty() {
                String::new()
            } else {
                format!(
                    "batching_dims = [{}] x [{}], ",
                    join_usize(lb),
                    join_usize(rb)
                )
            };
            let prec = match precision.mlir_name() {
                Some(p) => format!(", precision = [{}, {}]", p, p),
                None => String::new(),
            };
            format!(
                "stablehlo.dot_general {}, {}, {}contracting_dims = [{}] x [{}]{} : ({}, {}) -> {}",
                arg(0),
                arg(1),
                batching,
                join_usize(lc),
                join_usize(rc),
                prec,
                t(0),
                t(1),
                out
            )
        }
        OpKind::Compare(dir) => format!(
            "stablehlo.compare {}, {}, {} : ({}, {}) -> {}",
            dir,
            arg(0),
            arg(1),
            t(0),
            t(1),
            out
        ),
        OpKind::Select => format!(
            "stablehlo.select {}, {}, {} : {}, {}",
            arg(0),
            arg(1),
            arg(2),
            t(0),
            out
        ),
        OpKind::DynUpdateSlice => {
            let operands: Vec<String> = (0..node.inputs.len()).map(arg).collect();
            let in_types: Vec<String> = (0..node.inputs.len()).map(t).collect();
            format!(
                "stablehlo.dynamic_update_slice {} : ({}) -> {}",
                operands.join(", "),
                in_types.join(", "),
                out
            )
        }
        OpKind::Conv {
            stride,
            pad,
            lhs_dilation,
            rhs_dilation,
            feature_group_count,
            precision,
        } => {
            let spatial_axes: Vec<usize> = (0..stride.len()).collect();
            let sp = join_usize(&spatial_axes);
            let pad_pairs: Vec<String> = pad
                .iter()
                .map(|(lo, hi)| format!("[{}, {}]", lo, hi))
                .collect();
            let prec = match precision.mlir_name() {
                Some(p) => format!(
                    ", precision_config = [#stablehlo<precision {}>, #stablehlo<precision {}>]",
                    p, p
                ),
                None => String::new(),
            };
            format!(
                "stablehlo.convolution({}, {}) dim_numbers = [b, {sp}, f]x[{sp}, i, o]->[b, {sp}, f], window = {{stride = [{}], pad = [{}], lhs_dilate = [{}], rhs_dilate = [{}]}} {{batch_group_count = 1 : i64, feature_group_count = {} : i64{}}} : ({}, {}) -> {}",
                arg(0),
                arg(1),
                join_usize(stride),
                pad_pairs.join(", "),
                join_usize(lhs_dilation),
                join_usize(rhs_dilation),
                feature_group_count,
                prec,
                t(0),
                t(1),
                out,
            )
        }
        OpKind::Pad {
            low,
            high,
            interior,
        } => format!(
            "stablehlo.pad {}, {}, low = [{}], high = [{}], interior = [{}] : ({}, {}) -> {}",
            arg(0),
            arg(1),
            join_i64(low),
            join_i64(high),
            join_i64(interior),
            t(0),
            t(1),
            out
        ),
        OpKind::Reverse(dims) => format!(
            "stablehlo.reverse {}, dims = [{}] : {}",
            arg(0),
            join_usize(dims),
            out
        ),
        OpKind::Cholesky { lower } => format!(
            "\"stablehlo.cholesky\"({}) {{lower = {}}} : ({}) -> {}",
            arg(0),
            lower,
            t(0),
            out
        ),
        OpKind::TriangularSolve {
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
        } => {
            let tr = if *transpose_a {
                "TRANSPOSE"
            } else {
                "NO_TRANSPOSE"
            };
            format!(
                "\"stablehlo.triangular_solve\"({}, {}) {{left_side = {}, lower = {}, transpose_a = #stablehlo<transpose {}>, unit_diagonal = {}}} : ({}, {}) -> {}",
                arg(0),
                arg(1),
                left_side,
                lower,
                tr,
                unit_diagonal,
                t(0),
                t(1),
                out
            )
        }
        OpKind::Slice(dim, start, limit) => {
            let in_shape = &nodes[node.inputs[0]].shape;
            let ranges: Vec<String> = in_shape
                .iter()
                .enumerate()
                .map(|(d, &e)| {
                    if d == *dim {
                        format!("{}:{}", start, limit)
                    } else {
                        format!("0:{}", e)
                    }
                })
                .collect();
            format!(
                "stablehlo.slice {} [{}] : ({}) -> {}",
                arg(0),
                ranges.join(", "),
                t(0),
                out
            )
        }
    }
}

fn write_while(
    s: &mut String,
    id: usize,
    nodes: &[Node],
    live: &[bool],
    target: EmitTarget,
    indent: usize,
) {
    let OpKind::While {
        iter_args,
        results,
        body,
        limit,
        cond,
        ..
    } = &nodes[id].kind
    else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let binders: Vec<String> = iter_args
        .iter()
        .zip(&nodes[id].inputs)
        .map(|(&a, &i)| format!("%{} = {}", a, val_name(i, nodes)))
        .collect();
    let types: Vec<String> = iter_args
        .iter()
        .map(|&a| tensor_type(&nodes[a].shape, nodes[a].dtype))
        .collect();
    let head = if iter_args.len() == 1 {
        format!("%{}", id)
    } else {
        format!("%{}:{}", id, iter_args.len())
    };
    s.push_str(&format!(
        "{}{} = stablehlo.while({}) : {}\n",
        ind,
        head,
        binders.join(", "),
        types.join(", ")
    ));
    s.push_str(&format!("{} cond {{\n", ind));
    match cond {
        Some((cond_nodes, cond_val)) => {
            write_region(s, cond_nodes, nodes, live, target, indent + 2);
            s.push_str(&format!(
                "{}  stablehlo.return {} : tensor<i1>\n",
                ind,
                val_name(*cond_val, nodes)
            ));
        }
        None => {
            let counter = tensor_type(&nodes[iter_args[0]].shape, nodes[iter_args[0]].dtype);
            s.push_str(&format!(
                "{}  %c{} = stablehlo.compare LT, %{}, {} : ({}, {}) -> tensor<i1>\n",
                ind,
                id,
                iter_args[0],
                val_name(*limit, nodes),
                counter,
                counter
            ));
            s.push_str(&format!(
                "{}  stablehlo.return %c{} : tensor<i1>\n",
                ind, id
            ));
        }
    }
    s.push_str(&format!("{} }} do {{\n", ind));
    write_region(s, body, nodes, live, target, indent + 2);
    let rnames: Vec<String> = results.iter().map(|&r| val_name(r, nodes)).collect();
    s.push_str(&format!(
        "{}  stablehlo.return {} : {}\n",
        ind,
        rnames.join(", "),
        types.join(", ")
    ));
    s.push_str(&format!("{} }}\n", ind));
}

fn write_sort(s: &mut String, id: usize, nodes: &[Node], indent: usize) {
    let OpKind::Sort { axis, num } = &nodes[id].kind else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let args: Vec<String> = node.inputs.iter().map(|&i| val_name(i, nodes)).collect();
    let types: Vec<String> = node
        .inputs
        .iter()
        .map(|&i| tensor_type(&nodes[i].shape, nodes[i].dtype))
        .collect();
    let head = if *num == 1 {
        format!("%{}", id)
    } else {
        format!("%{}:{}", id, num)
    };
    let scalars: Vec<String> = node
        .inputs
        .iter()
        .map(|&i| tensor_type(&[], nodes[i].dtype))
        .collect();
    let params: Vec<String> = (0..num * 2)
        .map(|k| format!("%s{}_{}: {}", id, k, scalars[k / 2]))
        .collect();
    s.push_str(&format!(
        "{}{} = \"stablehlo.sort\"({}) ({{\n",
        ind,
        head,
        args.join(", ")
    ));
    s.push_str(&format!("{}^bb0({}):\n", ind, params.join(", ")));
    s.push_str(&format!(
        "{}  %c{} = stablehlo.compare LT, %s{}_0, %s{}_1 : ({}, {}) -> tensor<i1>\n",
        ind, id, id, id, scalars[0], scalars[0]
    ));
    s.push_str(&format!(
        "{}  stablehlo.return %c{} : tensor<i1>\n",
        ind, id
    ));
    s.push_str(&format!(
        "{}}}) {{dimension = {} : i64, is_stable = true}} : ({}) -> ({})\n",
        ind,
        axis,
        types.join(", "),
        types.join(", ")
    ));
}

fn write_scatter(s: &mut String, id: usize, nodes: &[Node], indent: usize, is_add: bool) {
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let args: Vec<String> = node.inputs.iter().map(|&i| val_name(i, nodes)).collect();
    let types: Vec<String> = node
        .inputs
        .iter()
        .map(|&i| tensor_type(&nodes[i].shape, nodes[i].dtype))
        .collect();
    let scalar = tensor_type(&[], node.dtype);
    let windows = if node.shape.len() > 1 {
        format!(
            "update_window_dims = [{}], ",
            join_usize(&(1..node.shape.len()).collect::<Vec<_>>())
        )
    } else {
        String::new()
    };
    s.push_str(&format!(
        "{}%{} = \"stablehlo.scatter\"({}) ({{\n",
        ind,
        id,
        args.join(", ")
    ));
    s.push_str(&format!(
        "{}^bb0(%u{}_0: {}, %u{}_1: {}):\n",
        ind, id, scalar, id, scalar
    ));
    if is_add {
        s.push_str(&format!(
            "{}  %a{} = stablehlo.add %u{}_0, %u{}_1 : {}\n",
            ind, id, id, id, scalar
        ));
        s.push_str(&format!(
            "{}  stablehlo.return %a{} : {}\n",
            ind, id, scalar
        ));
    } else {
        s.push_str(&format!(
            "{}  stablehlo.return %u{}_1 : {}\n",
            ind, id, scalar
        ));
    }
    s.push_str(&format!(
        "{}}}) {{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<{}inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}} : ({}) -> {}\n",
        ind, windows, types.join(", "), tensor_type(&node.shape, node.dtype)
    ));
}

fn write_reduce_window(s: &mut String, id: usize, nodes: &[Node], indent: usize) {
    let OpKind::ReduceWindow {
        reducer,
        window,
        stride,
        pad,
    } = &nodes[id].kind
    else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let x = val_name(node.inputs[0], nodes);
    let init = val_name(node.inputs[1], nodes);
    let xt = tensor_type(&nodes[node.inputs[0]].shape, nodes[node.inputs[0]].dtype);
    let it = tensor_type(&nodes[node.inputs[1]].shape, nodes[node.inputs[1]].dtype);
    let out = tensor_type(&node.shape, node.dtype);
    let scalar = tensor_type(&[], node.dtype);
    let pad_rows: Vec<String> = pad
        .iter()
        .map(|(lo, hi)| format!("[{}, {}]", lo, hi))
        .collect();
    s.push_str(&format!(
        "{}%{} = \"stablehlo.reduce_window\"({}, {}) ({{\n",
        ind, id, x, init
    ));
    s.push_str(&format!(
        "{}^bb0(%rw{}_0: {}, %rw{}_1: {}):\n",
        ind, id, scalar, id, scalar
    ));
    s.push_str(&format!(
        "{}  %rwo{} = stablehlo.{} %rw{}_0, %rw{}_1 : {}\n",
        ind, id, reducer, id, id, scalar
    ));
    s.push_str(&format!(
        "{}  stablehlo.return %rwo{} : {}\n",
        ind, id, scalar
    ));
    s.push_str(&format!(
        "{}}}) {{padding = dense<[{}]> : tensor<{}x2xi64>, window_dimensions = array<i64: {}>, window_strides = array<i64: {}>}} : ({}, {}) -> {}\n",
        ind,
        pad_rows.join(", "),
        pad.len(),
        join_usize(window),
        join_usize(stride),
        xt,
        it,
        out
    ));
}

fn write_select_and_scatter(s: &mut String, id: usize, nodes: &[Node], indent: usize) {
    let OpKind::SelectAndScatter {
        window,
        stride,
        pad,
    } = &nodes[id].kind
    else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let operand = val_name(node.inputs[0], nodes);
    let source = val_name(node.inputs[1], nodes);
    let init = val_name(node.inputs[2], nodes);
    let ot = tensor_type(&nodes[node.inputs[0]].shape, nodes[node.inputs[0]].dtype);
    let st = tensor_type(&nodes[node.inputs[1]].shape, nodes[node.inputs[1]].dtype);
    let it = tensor_type(&nodes[node.inputs[2]].shape, nodes[node.inputs[2]].dtype);
    let out = tensor_type(&node.shape, node.dtype);
    let scalar = tensor_type(&[], node.dtype);
    let pad_rows: Vec<String> = pad
        .iter()
        .map(|(lo, hi)| format!("[{}, {}]", lo, hi))
        .collect();
    s.push_str(&format!(
        "{}%{} = \"stablehlo.select_and_scatter\"({}, {}, {}) ({{\n",
        ind, id, operand, source, init
    ));
    s.push_str(&format!(
        "{}^bb0(%ss{}_0: {}, %ss{}_1: {}):\n",
        ind, id, scalar, id, scalar
    ));
    s.push_str(&format!(
        "{}  %ssc{} = stablehlo.compare GE, %ss{}_0, %ss{}_1 : ({}, {}) -> tensor<i1>\n",
        ind, id, id, id, scalar, scalar
    ));
    s.push_str(&format!(
        "{}  stablehlo.return %ssc{} : tensor<i1>\n",
        ind, id
    ));
    s.push_str(&format!("{}}}, {{\n", ind));
    s.push_str(&format!(
        "{}^bb0(%sa{}_0: {}, %sa{}_1: {}):\n",
        ind, id, scalar, id, scalar
    ));
    s.push_str(&format!(
        "{}  %sao{} = stablehlo.add %sa{}_0, %sa{}_1 : {}\n",
        ind, id, id, id, scalar
    ));
    s.push_str(&format!(
        "{}  stablehlo.return %sao{} : {}\n",
        ind, id, scalar
    ));
    s.push_str(&format!(
        "{}}}) {{padding = dense<[{}]> : tensor<{}x2xi64>, window_dimensions = array<i64: {}>, window_strides = array<i64: {}>}} : ({}, {}, {}) -> {}\n",
        ind,
        pad_rows.join(", "),
        pad.len(),
        join_usize(window),
        join_usize(stride),
        ot,
        st,
        it,
        out
    ));
}

fn complex_tensor_type(shape: &[usize], dtype: Dtype) -> String {
    let dims: String = shape.iter().map(|d| format!("{}x", d)).collect();
    format!("tensor<{}complex<{}>>", dims, dtype.mlir_name())
}

fn write_fft(
    s: &mut String,
    id: usize,
    kind: FftKind,
    length: usize,
    nodes: &[Node],
    indent: usize,
) {
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let dt = node.dtype;
    match kind {
        FftKind::Rfft => {
            let x = val_name(node.inputs[0], nodes);
            let xt = tensor_type(&nodes[node.inputs[0]].shape, dt);
            let ct = complex_tensor_type(&node.shape, dt);
            let rt = tensor_type(&node.shape, dt);
            s.push_str(&format!(
                "{}%fft_c_{} = stablehlo.fft {}, type = RFFT, length = [{}] : ({}) -> {}\n",
                ind, id, x, length, xt, ct
            ));
            s.push_str(&format!(
                "{}%fft_re_{} = stablehlo.real %fft_c_{} : ({}) -> {}\n",
                ind, id, id, ct, rt
            ));
            s.push_str(&format!(
                "{}%fft_im_{} = stablehlo.imag %fft_c_{} : ({}) -> {}\n",
                ind, id, id, ct, rt
            ));
        }
        FftKind::Irfft => {
            let re = val_name(node.inputs[0], nodes);
            let im = val_name(node.inputs[1], nodes);
            let in_shape = &nodes[node.inputs[0]].shape;
            let rt_in = tensor_type(in_shape, dt);
            let ct_in = complex_tensor_type(in_shape, dt);
            let rt_out = tensor_type(&node.shape, dt);
            s.push_str(&format!(
                "{}%fft_in_{} = stablehlo.complex {}, {} : ({}, {}) -> {}\n",
                ind, id, re, im, rt_in, rt_in, ct_in
            ));
            s.push_str(&format!(
                "{}%{} = stablehlo.fft %fft_in_{}, type = IRFFT, length = [{}] : ({}) -> {}\n",
                ind, id, id, length, ct_in, rt_out
            ));
        }
        FftKind::Fft | FftKind::Ifft => {
            let re = val_name(node.inputs[0], nodes);
            let im = val_name(node.inputs[1], nodes);
            let rt = tensor_type(&node.shape, dt);
            let ct = complex_tensor_type(&node.shape, dt);
            let mode = if kind == FftKind::Fft { "FFT" } else { "IFFT" };
            s.push_str(&format!(
                "{}%fft_in_{} = stablehlo.complex {}, {} : ({}, {}) -> {}\n",
                ind, id, re, im, rt, rt, ct
            ));
            s.push_str(&format!(
                "{}%fft_c_{} = stablehlo.fft %fft_in_{}, type = {}, length = [{}] : ({}) -> {}\n",
                ind, id, id, mode, length, ct, ct
            ));
            s.push_str(&format!(
                "{}%fft_re_{} = stablehlo.real %fft_c_{} : ({}) -> {}\n",
                ind, id, id, ct, rt
            ));
            s.push_str(&format!(
                "{}%fft_im_{} = stablehlo.imag %fft_c_{} : ({}) -> {}\n",
                ind, id, id, ct, rt
            ));
        }
    }
}

fn write_case(
    s: &mut String,
    id: usize,
    nodes: &[Node],
    live: &[bool],
    target: EmitTarget,
    indent: usize,
) {
    let OpKind::Case {
        is_if,
        branches,
        result_types,
    } = &nodes[id].kind
    else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let idx_name = val_name(nodes[id].inputs[0], nodes);
    let idx_ty = tensor_type(
        &nodes[nodes[id].inputs[0]].shape,
        nodes[nodes[id].inputs[0]].dtype,
    );
    let out_tys: Vec<String> = result_types
        .iter()
        .map(|(sh, dt)| tensor_type(sh, *dt))
        .collect();
    let head = if result_types.len() <= 1 {
        format!("%{}", id)
    } else {
        format!("%{}:{}", id, result_types.len())
    };
    let op = if *is_if {
        "stablehlo.if"
    } else {
        "stablehlo.case"
    };
    s.push_str(&format!("{}{} = \"{}\"({}) (", ind, head, op, idx_name));
    for (b_idx, (body, results)) in branches.iter().enumerate() {
        if b_idx > 0 {
            s.push_str(", ");
        }
        s.push_str("{\n");
        write_region(s, body, nodes, live, target, indent + 2);
        let rnames: Vec<String> = results.iter().map(|&r| val_name(r, nodes)).collect();
        if rnames.is_empty() {
            s.push_str(&format!("{}  stablehlo.return\n", ind));
        } else {
            s.push_str(&format!(
                "{}  stablehlo.return {} : {}\n",
                ind,
                rnames.join(", "),
                out_tys.join(", ")
            ));
        }
        s.push_str(&format!("{}}}", ind));
    }
    let ret_sig = if out_tys.len() == 1 {
        out_tys[0].clone()
    } else {
        format!("({})", out_tys.join(", "))
    };
    s.push_str(&format!(") : ({}) -> {}\n", idx_ty, ret_sig));
}

fn write_logistic(s: &mut String, id: usize, nodes: &[Node], indent: usize) {
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let x = val_name(node.inputs[0], nodes);
    let ty = tensor_type(&node.shape, node.dtype);
    let scalar_ty = tensor_type(&[], node.dtype);
    let half_lit = mlir_float_typed(0.5, node.dtype);
    if node.shape.is_empty() {
        s.push_str(&format!(
            "{ind}%log_h_{id} = stablehlo.constant dense<{half_lit}> : {ty}\n"
        ));
    } else {
        s.push_str(&format!(
            "{ind}%log_hs_{id} = stablehlo.constant dense<{half_lit}> : {scalar_ty}\n"
        ));
        s.push_str(&format!(
            "{ind}%log_h_{id} = stablehlo.broadcast_in_dim %log_hs_{id}, dims = [] : ({scalar_ty}) -> {ty}\n"
        ));
    }
    s.push_str(&format!(
        "{ind}%log_hx_{id} = stablehlo.multiply {x}, %log_h_{id} : {ty}\n"
    ));
    s.push_str(&format!(
        "{ind}%log_th_{id} = stablehlo.tanh %log_hx_{id} : {ty}\n"
    ));
    s.push_str(&format!(
        "{ind}%log_thh_{id} = stablehlo.multiply %log_th_{id}, %log_h_{id} : {ty}\n"
    ));
    s.push_str(&format!(
        "{ind}%{id} = stablehlo.add %log_thh_{id}, %log_h_{id} : {ty}\n"
    ));
}

fn format_replica_groups(groups: &[Vec<i64>]) -> String {
    let rows = groups.len();
    let cols = groups.first().map(|g| g.len()).unwrap_or(0);
    let inner: Vec<String> = groups
        .iter()
        .map(|g| format!("[{}]", join_i64(g)))
        .collect();
    format!(
        "dense<[{}]> : tensor<{}x{}xi64>",
        inner.join(", "),
        rows,
        cols
    )
}

fn write_all_reduce(s: &mut String, id: usize, nodes: &[Node], indent: usize) {
    let OpKind::AllReduce {
        reducer,
        replica_groups,
        channel_id,
    } = &nodes[id].kind
    else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let x = val_name(node.inputs[0], nodes);
    let ty = tensor_type(&node.shape, node.dtype);
    let scalar = tensor_type(&[], node.dtype);
    let rg = format_replica_groups(replica_groups);
    let ch = match channel_id {
        Some(cid) => format!(
            "channel_handle = #stablehlo.channel_handle<handle = {}, type = 1>, ",
            cid
        ),
        None => String::new(),
    };
    let global = if channel_id.is_some() {
        ", use_global_device_ids"
    } else {
        ""
    };
    s.push_str(&format!("{ind}%{id} = \"stablehlo.all_reduce\"({x}) ({{\n"));
    s.push_str(&format!(
        "{ind}^bb0(%ar{id}_0: {scalar}, %ar{id}_1: {scalar}):\n"
    ));
    s.push_str(&format!(
        "{ind}  %aro{id} = stablehlo.{reducer} %ar{id}_0, %ar{id}_1 : {scalar}\n"
    ));
    s.push_str(&format!("{ind}  stablehlo.return %aro{id} : {scalar}\n"));
    s.push_str(&format!(
        "{ind}}}) {{{ch}replica_groups = {rg}{global}}} : ({ty}) -> {ty}\n"
    ));
}

fn format_layouts_attr(name: &str, layouts: &[Vec<i64>]) -> String {
    let items: Vec<String> = layouts
        .iter()
        .map(|l| {
            let elems: Vec<String> = l.iter().map(|v| v.to_string()).collect();
            format!("dense<[{}]> : tensor<{}xindex>", elems.join(", "), l.len())
        })
        .collect();
    format!(", {name} = [{}]", items.join(", "))
}

fn write_custom_call(s: &mut String, id: usize, nodes: &[Node], indent: usize) {
    let OpKind::CustomCall {
        target,
        backend_config,
        api_version,
        has_side_effect,
        result_types,
        operand_layouts,
        result_layouts,
    } = &nodes[id].kind
    else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let node = &nodes[id];
    let args: Vec<String> = node.inputs.iter().map(|&i| val_name(i, nodes)).collect();
    let in_tys: Vec<String> = node
        .inputs
        .iter()
        .map(|&i| tensor_type(&nodes[i].shape, nodes[i].dtype))
        .collect();
    let out_tys: Vec<String> = result_types
        .iter()
        .map(|(sh, dt)| tensor_type(sh, *dt))
        .collect();
    let head = if out_tys.len() <= 1 {
        format!("%{}", id)
    } else {
        format!("%{}:{}", id, out_tys.len())
    };
    let ret_sig = if out_tys.len() == 1 {
        out_tys[0].clone()
    } else {
        format!("({})", out_tys.join(", "))
    };
    let bc_attr = if *api_version == 4 {
        let trimmed = backend_config.trim();
        if trimmed.is_empty() {
            "backend_config = {}".to_string()
        } else if trimmed.starts_with('{') && trimmed.ends_with('}') {
            format!("backend_config = {}", trimmed)
        } else {
            format!(
                "backend_config = {{config = \"{}\"}}",
                trimmed.replace('\\', "\\\\").replace('"', "\\\"")
            )
        }
    } else {
        format!(
            "backend_config = \"{}\"",
            backend_config.replace('\\', "\\\\").replace('"', "\\\"")
        )
    };
    let op_lay = operand_layouts
        .as_deref()
        .map(|l| format_layouts_attr("operand_layouts", l))
        .unwrap_or_default();
    let res_lay = result_layouts
        .as_deref()
        .map(|l| format_layouts_attr("result_layouts", l))
        .unwrap_or_default();
    let escaped_target = target.replace('\\', "\\\\").replace('"', "\\\"");
    s.push_str(&format!(
        "{ind}{head} = \"stablehlo.custom_call\"({}) {{api_version = {api_version} : i32, {bc_attr}, call_target_name = \"{escaped_target}\", has_side_effect = {has_side_effect}{op_lay}{res_lay}}} : ({}) -> {ret_sig}\n",
        args.join(", "),
        in_tys.join(", ")
    ));
}

fn has_side_effect(node: &Node) -> bool {
    matches!(
        &node.kind,
        OpKind::AllReduce { .. }
            | OpKind::AllGather { .. }
            | OpKind::AllToAll { .. }
            | OpKind::OptBarrier
            | OpKind::CustomCall {
                has_side_effect: true,
                ..
            }
    )
}

fn compute_live_nodes(nodes: &[Node], outputs: &[Val]) -> Vec<bool> {
    let mut live = vec![false; nodes.len()];
    let mut stack: Vec<usize> = outputs.iter().map(|v| v.id).collect();
    for (id, n) in nodes.iter().enumerate() {
        if has_side_effect(n) {
            stack.push(id);
        }
    }
    while let Some(id) = stack.pop() {
        if id >= nodes.len() || live[id] {
            continue;
        }
        live[id] = true;
        let node = &nodes[id];
        for &inp in &node.inputs {
            stack.push(inp);
        }
        match &node.kind {
            OpKind::Proj(k) => {
                let w = node.inputs[0];
                if let OpKind::Remat { results, .. } | OpKind::CustomVjp { results, .. } =
                    &nodes[w].kind
                {
                    if let Some(&r) = results.get(*k) {
                        stack.push(r);
                    }
                }
            }
            OpKind::While {
                results,
                limit,
                cond,
                ..
            } => {
                for &r in results {
                    stack.push(r);
                }
                if let Some((_, cond_val)) = cond {
                    stack.push(*cond_val);
                } else {
                    stack.push(*limit);
                }
            }
            OpKind::Case { branches, .. } => {
                for (_, results) in branches {
                    for &r in results {
                        stack.push(r);
                    }
                }
            }
            _ => {}
        }
    }
    live
}

fn write_dot(s: &mut String, id: usize, nodes: &[Node], target: EmitTarget, indent: usize) {
    let node = &nodes[id];
    let OpKind::Dot(lb, rb, lc, rc, precision) = &node.kind else {
        unreachable!()
    };
    let ind = " ".repeat(indent);
    let lhs_node = &nodes[node.inputs[0]];
    let rhs_node = &nodes[node.inputs[1]];
    let lhs_name = val_name(node.inputs[0], nodes);
    let rhs_name = val_name(node.inputs[1], nodes);
    let lt = tensor_type(&lhs_node.shape, lhs_node.dtype);
    let rt = tensor_type(&rhs_node.shape, rhs_node.dtype);
    let out = tensor_type(&node.shape, node.dtype);

    if lb.is_empty()
        && rb.is_empty()
        && lhs_node.shape.len() == 2
        && rhs_node.shape.len() == 2
        && node.shape.len() == 2
        && lc.len() == 1
        && rc.len() == 1
    {
        let m = node.shape[0];
        let n = node.shape[1];
        let k = lhs_node.shape[lc[0]];
        let flops = (m as u64) * (n as u64) * (k as u64);

        if target == EmitTarget::MacOsAccelCpu
            && node.dtype == Dtype::F32
            && lhs_node.dtype == Dtype::F32
            && rhs_node.dtype == Dtype::F32
            && m >= 256
            && n >= 256
            && k >= 256
            && flops >= 64_000_000
        {
            let target_name = match (lc[0], rc[0]) {
                (1, 0) => Some("jacobi$sgemm_nn"),
                (1, 1) => Some("jacobi$sgemm_nt"),
                (0, 0) => Some("jacobi$sgemm_tn"),
                (0, 1) => Some("jacobi$sgemm_tt"),
                _ => None,
            };
            if let Some(call_name) = target_name {
                s.push_str(&format!(
                    "{ind}%{id} = \"stablehlo.custom_call\"({lhs_name}, {rhs_name}) {{api_version = 4 : i32, backend_config = {{}}, call_target_name = \"{call_name}\", has_side_effect = false}} : ({lt}, {rt}) -> {out}\n"
                ));
                return;
            }
        }

        if target == EmitTarget::Cpu && lc[0] == 0 && rc[0] == 0 && m >= 256 && n >= 256 && k >= 256
        {
            let lt_t = tensor_type(&[lhs_node.shape[1], lhs_node.shape[0]], lhs_node.dtype);
            let prec = match precision.mlir_name() {
                Some(p) => format!(", precision = [{}, {}]", p, p),
                None => String::new(),
            };
            s.push_str(&format!(
                "{ind}%dt_{id} = stablehlo.transpose {lhs_name}, dims = [1, 0] : ({lt}) -> {lt_t}\n"
            ));
            s.push_str(&format!(
                "{ind}%db_{id} = stablehlo.optimization_barrier %dt_{id} : {lt_t}\n"
            ));
            s.push_str(&format!(
                "{ind}%{id} = stablehlo.dot_general %db_{id}, {rhs_name}, contracting_dims = [1] x [0]{prec} : ({lt_t}, {rt}) -> {out}\n"
            ));
            return;
        }
    }

    s.push_str(&format!("{ind}%{id} = {}\n", node_text(node, nodes)));
}

fn write_region(
    s: &mut String,
    ids: &[usize],
    nodes: &[Node],
    live: &[bool],
    target: EmitTarget,
    indent: usize,
) {
    for &id in ids {
        if !live[id] {
            continue;
        }
        match &nodes[id].kind {
            OpKind::Input
            | OpKind::IterArg
            | OpKind::Proj(_)
            | OpKind::Barrier
            | OpKind::StopGrad
            | OpKind::Remat { .. }
            | OpKind::CustomVjp { .. } => {}
            OpKind::Unary(name) if name == "logistic" => write_logistic(s, id, nodes, indent),
            OpKind::Dot(..) => write_dot(s, id, nodes, target, indent),
            OpKind::While { .. } => write_while(s, id, nodes, live, target, indent),
            OpKind::Case { .. } => write_case(s, id, nodes, live, target, indent),
            OpKind::Sort { .. } => write_sort(s, id, nodes, indent),
            OpKind::TopK { k } => {
                let node = &nodes[id];
                let ind = " ".repeat(indent);
                let x = val_name(node.inputs[0], nodes);
                let xt = tensor_type(&nodes[node.inputs[0]].shape, nodes[node.inputs[0]].dtype);
                let vt = tensor_type(&node.shape, node.dtype);
                let it = tensor_type(&node.shape, Dtype::I32);
                s.push_str(&format!(
                    "{}%{}:2 = \"chlo.top_k\"({}) {{k = {} : i64}} : ({}) -> ({}, {})\n",
                    ind, id, x, k, xt, vt, it
                ));
            }
            OpKind::OptBarrier if nodes[id].inputs.len() > 1 => {
                // Barrier over the value and its ordering dependencies; only result 0 is used.
                let node = &nodes[id];
                let names: Vec<String> = node.inputs.iter().map(|&i| val_name(i, nodes)).collect();
                let types: Vec<String> = node
                    .inputs
                    .iter()
                    .map(|&i| tensor_type(&nodes[i].shape, nodes[i].dtype))
                    .collect();
                s.push_str(&format!(
                    "{}%{}:{} = stablehlo.optimization_barrier {} : {}\n",
                    " ".repeat(indent),
                    id,
                    node.inputs.len(),
                    names.join(", "),
                    types.join(", ")
                ));
            }
            OpKind::Fft { kind, length } => write_fft(s, id, *kind, *length, nodes, indent),
            OpKind::Scatter => write_scatter(s, id, nodes, indent, true),
            OpKind::ScatterSet => write_scatter(s, id, nodes, indent, false),
            OpKind::ReduceWindow { .. } => write_reduce_window(s, id, nodes, indent),
            OpKind::SelectAndScatter { .. } => write_select_and_scatter(s, id, nodes, indent),
            OpKind::AllReduce { .. } => write_all_reduce(s, id, nodes, indent),
            OpKind::CustomCall { .. } => write_custom_call(s, id, nodes, indent),
            _ => {
                s.push_str(&" ".repeat(indent));
                s.push_str(&format!("%{} = {}\n", id, node_text(&nodes[id], nodes)));
            }
        }
    }
}

pub fn build_module(nodes: &[Node], params: &[usize], outputs: &[Val]) -> String {
    build_module_for_target(nodes, params, outputs, &[], &[], &[], EmitTarget::Portable)
}

#[allow(dead_code)]
pub fn build_module_with_aliasing(
    nodes: &[Node],
    params: &[usize],
    outputs: &[Val],
    aliases: &[(usize, usize)],
) -> String {
    build_module_for_target(
        nodes,
        params,
        outputs,
        aliases,
        &[],
        &[],
        EmitTarget::Portable,
    )
}

#[allow(dead_code)]
pub fn build_module_with_sharding(
    nodes: &[Node],
    params: &[usize],
    outputs: &[Val],
    aliases: &[(usize, usize)],
    param_shardings: &[Option<String>],
    out_shardings: &[Option<String>],
) -> String {
    build_module_for_target(
        nodes,
        params,
        outputs,
        aliases,
        param_shardings,
        out_shardings,
        EmitTarget::Portable,
    )
}

pub fn build_module_for_target(
    nodes: &[Node],
    params: &[usize],
    outputs: &[Val],
    aliases: &[(usize, usize)],
    param_shardings: &[Option<String>],
    out_shardings: &[Option<String>],
    target: EmitTarget,
) -> String {
    let live = compute_live_nodes(nodes, outputs);
    let types: Vec<String> = outputs
        .iter()
        .map(|v| tensor_type(&v.shape, v.dtype))
        .collect();
    let out_sig_items: Vec<String> = types
        .iter()
        .enumerate()
        .map(|(idx, ty)| {
            if let Some(Some(sh)) = out_shardings.get(idx) {
                format!("{} {{mhlo.sharding = \"{}\"}}", ty, sh.replace('"', "\\\""))
            } else {
                ty.clone()
            }
        })
        .collect();
    let names: Vec<String> = outputs.iter().map(|v| val_name(v.id, nodes)).collect();
    let signature = if out_sig_items.is_empty() {
        String::new()
    } else {
        format!(" -> ({})", out_sig_items.join(", "))
    };
    let ret = if names.is_empty() {
        "    return\n".to_string()
    } else {
        format!("    return {} : {}\n", names.join(", "), types.join(", "))
    };
    let params_str: Vec<String> = params
        .iter()
        .enumerate()
        .map(|(p_idx, &id)| {
            let ty = tensor_type(&nodes[id].shape, nodes[id].dtype);
            let mut attrs = Vec::new();
            if let Some(&(_, out_idx)) = aliases.iter().find(|&&(pi, _)| pi == p_idx) {
                attrs.push(format!("tf.aliasing_output = {} : i32", out_idx));
            }
            if let Some(Some(sh)) = param_shardings.get(p_idx) {
                attrs.push(format!("mhlo.sharding = \"{}\"", sh.replace('"', "\\\"")));
            }
            if attrs.is_empty() {
                format!("%{}: {}", id, ty)
            } else {
                format!("%{}: {} {{{}}}", id, ty, attrs.join(", "))
            }
        })
        .collect();

    let mut claimed = HashSet::new();
    for node in nodes {
        match &node.kind {
            OpKind::While { body, cond, .. } => {
                claimed.extend(body.iter().copied());
                if let Some((cond_nodes, _)) = cond {
                    claimed.extend(cond_nodes.iter().copied());
                }
            }
            OpKind::CustomVjp { bwd_body, .. } => {
                claimed.extend(bwd_body.iter().copied());
            }
            OpKind::Case { branches, .. } => {
                for (body, _) in branches {
                    claimed.extend(body.iter().copied());
                }
            }
            _ => {}
        }
    }
    let top: Vec<usize> = (0..nodes.len())
        .filter(|id| !claimed.contains(id))
        .collect();
    let mut s = String::new();
    s.push_str("module {\n");
    s.push_str(&format!(
        "  func.func @main({}){} {{\n",
        params_str.join(", "),
        signature
    ));
    write_region(&mut s, &top, nodes, &live, target, 4);
    s.push_str(&ret);
    s.push_str("  }\n}\n");
    s
}
