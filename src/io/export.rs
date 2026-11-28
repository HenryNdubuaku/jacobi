use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ir::emit::build_module;
use crate::ir::graph::{BVal, Node, OpKind, Val};
use crate::ir::trace::{with_active_trace, with_new_trace};
use crate::module::{Module, leaves, named_leaves, unflatten};
use crate::tensor::Tensor;

/// Export a trained model's forward pass as standalone StableHLO MLIR with weights baked in.
///
/// Best for small models. For large models (e.g. LLMs), use [`export_mlir_with_weights`] so
/// weights stay in binary `.safetensors` instead of ASCII MLIR constants.
pub fn export_mlir<P, I, O>(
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
    let mlir = trace_export_mlir(model, example_input, forward)?;
    fs::write(path, mlir)?;
    Ok(())
}

/// Trace a trained model's forward pass into a standalone StableHLO MLIR string with baked weights.
pub fn trace_export_mlir<P, I, O>(
    model: &P,
    example_input: &I,
    forward: impl Fn(&P, I) -> O,
) -> Result<String>
where
    P: Module,
    I: Module,
    O: Module,
{
    let weight_leaves = leaves(model);
    let mut weight_hosts = Vec::with_capacity(weight_leaves.len());
    for w in &weight_leaves {
        weight_hosts.push(w.to_host()?);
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
                for h in &weight_hosts {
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
    let (out_tree, weight_holes) = res.ok_or_else(|| Error::msg("export tracing failed"))?;
    let out_leaves = leaves(&out_tree);
    let mut out_vals: Vec<Val> = Vec::with_capacity(out_leaves.len());
    for t in &out_leaves {
        let b = trace.lift(t)?;
        out_vals.push(b.val);
    }

    // Replace weight hole nodes with DenseConst values
    for (&hole, host) in weight_holes.iter().zip(&weight_hosts) {
        let node = &mut trace.graph.nodes[hole];
        *node = Node {
            kind: OpKind::DenseConst(host.to_vec_f64()),
            inputs: vec![],
            shape: host.shape().to_vec(),
            dtype: host.dtype(),
        };
    }

    Ok(build_module(&trace.graph.nodes, &trace.params, &out_vals))
}

/// Trace a model's forward pass into a compact graph-only StableHLO MLIR module with external
/// weight parameters (no ASCII weight baking), returning `(mlir, ordered_weight_names)`.
///
/// The `@main` signature places user inputs first followed by external weights in exact
/// `ordered_weight_names` order, with a `// jacobi.weights: ...` header comment for
/// [`crate::io::serve::MlirRunner`] and [`crate::io::serve::serve_mlir_with_weights`].
pub fn trace_export_mlir_external<P, I, O>(
    model: &P,
    example_input: &I,
    forward: impl Fn(&P, I) -> O,
) -> Result<(String, Vec<String>)>
where
    P: Module,
    I: Module,
    O: Module,
{
    let named_weights = named_leaves(model);
    for (_, w) in &named_weights {
        w.check()?;
    }
    let in_leaves = leaves(example_input);
    for t in &in_leaves {
        t.check()?;
    }

    let (res, mut trace) = with_new_trace(|| {
        let (traced_inputs, traced_weights): (Vec<Tensor>, Vec<Tensor>) = with_active_trace(|tr| {
            let mut ins = Vec::with_capacity(in_leaves.len());
            for t in &in_leaves {
                let b = tr.add_param(t.shape(), t.dtype());
                ins.push(tr.wrap(b));
            }
            let mut ws = Vec::with_capacity(named_weights.len());
            for (_, w) in &named_weights {
                let b = tr.add_param(w.shape(), w.dtype());
                ws.push(tr.wrap(b));
            }
            (ins, ws)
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
        Some(forward(&sub_model, sub_in))
    });

    if let Some(err) = trace.error {
        return Err(err);
    }
    let out_tree = res.ok_or_else(|| Error::msg("external export tracing failed"))?;
    let out_leaves = leaves(&out_tree);
    let mut out_vals: Vec<Val> = Vec::with_capacity(out_leaves.len());
    for t in &out_leaves {
        let b = trace.lift(t)?;
        out_vals.push(b.val);
    }

    let weight_names: Vec<String> = named_weights.into_iter().map(|(k, _)| k).collect();
    let header = format!("// jacobi.weights: {}\n", weight_names.join(", "));
    let body = build_module(&trace.graph.nodes, &trace.params, &out_vals);
    Ok((format!("{}{}", header, body), weight_names))
}

/// Export a large model as a compact graph-only StableHLO `.mlir` file paired with a native
/// binary `.safetensors` weight file (preserving `BF16`, `F16`, `FP8`, `I16`, `I8`, `F32`).
///
/// Serve directly with [`crate::io::serve::serve_mlir_with_weights`] or run in-process via
/// [`crate::io::serve::MlirRunner::load_with_weights`].
pub fn export_mlir_with_weights<P, I, O>(
    model: &P,
    example_input: &I,
    forward: impl Fn(&P, I) -> O,
    mlir_path: impl AsRef<Path>,
    safetensors_path: impl AsRef<Path>,
) -> Result<()>
where
    P: Module,
    I: Module,
    O: Module,
{
    let (mlir, _) = trace_export_mlir_external(model, example_input, forward)?;
    fs::write(mlir_path, mlir)?;
    crate::io::safetensors::save(model, safetensors_path)?;
    Ok(())
}
