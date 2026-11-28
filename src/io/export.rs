use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::ir::emit::build_module;
use crate::ir::graph::{BVal, Node, OpKind, Val};
use crate::ir::trace::{with_active_trace, with_new_trace};
use crate::module::{Module, leaves, unflatten};
use crate::tensor::Tensor;

/// Export a trained model's forward pass as standalone StableHLO MLIR with weights baked in.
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
