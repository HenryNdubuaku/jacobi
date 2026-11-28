//! General Einstein summation (`einsum`) lowered to StableHLO `dot_general`, `transpose`,
//! `reduce`, and diagonal `gather`.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, Graph, OpKind, Val, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};
use crate::tensor::Tensor;

/// Evaluate Einstein summation notation over one or more tensors.
///
/// Supports explicit (`"ij,jk->ik"`, `"bhqd,bhkd->bhqk"`, `"...ij,...jk->...ik"`, `"ii->"`)
/// and implicit (`"ij,jk"`) subscripts, diagonals, traces, outer products, and multi-operand
/// contractions. Differentiable through `grad` and compatible with `jit`, `vmap`, and `autocast`.
#[track_caller]
pub fn einsum(subscripts: &str, operands: &[&Tensor]) -> Tensor {
    einsum_impl(subscripts, operands, None)
}

/// Evaluate Einstein summation notation with an explicit accumulation and output [`Dtype`]
/// (e.g. `BF16 x BF16 -> F32` or `I8 x I8 -> I32`).
#[track_caller]
pub fn einsum_in(subscripts: &str, operands: &[&Tensor], out_dtype: Dtype) -> Tensor {
    einsum_impl(subscripts, operands, Some(out_dtype))
}

#[track_caller]
fn einsum_impl(subscripts: &str, operands: &[&Tensor], out_dtype: Option<Dtype>) -> Tensor {
    let eng = match find_engine(operands) {
        Ok(e) => e,
        Err(e) => return Tensor::from_error(e.with_location(std::panic::Location::caller())),
    };
    trace_or_eager(eng.as_ref(), |tr| {
        if operands.is_empty() {
            return Err(Error::msg("einsum requires at least one operand"));
        }
        let mut bvals = Vec::with_capacity(operands.len());
        for &t in operands {
            bvals.push(tr.lift(t)?);
        }
        let bdims = bvals.iter().map(|b| b.bdims).max().unwrap_or(0);
        let prefix = if bdims > 0 {
            bvals.iter().find(|b| b.bdims == bdims).unwrap().val.shape[..bdims].to_vec()
        } else {
            Vec::new()
        };
        let aligned: Vec<Val> = bvals
            .into_iter()
            .map(|b| {
                let per = per_shape(&b);
                if b.bdims == bdims {
                    b.val
                } else {
                    tr.graph.align(&b, &prefix, &per)
                }
            })
            .collect();

        // Prepend synthetic internal labels (chars '\u{E000}'..) for any active vmap batch axes.
        let batch_labels: Vec<char> = (0..bdims)
            .map(|i| char::from_u32(0xE000 + i as u32).unwrap())
            .collect();

        let (raw_inputs, raw_output) = parse_subscripts(subscripts, aligned.len())?;
        let (in_labels, out_labels) =
            resolve_ellipses(&raw_inputs, raw_output, &aligned, bdims, &batch_labels)?;

        // Validate dimension sizes for shared labels.
        let mut dim_sizes: HashMap<char, usize> = HashMap::new();
        for (val, labels) in aligned.iter().zip(&in_labels) {
            if val.shape.len() != labels.len() {
                return Err(Error::msg(format!(
                    "einsum operand rank {} does not match subscript length {}",
                    val.shape.len(),
                    labels.len()
                )));
            }
            for (&ch, &sz) in labels.iter().zip(&val.shape) {
                if let Some(&prev) = dim_sizes.get(&ch) {
                    if prev != sz {
                        return Err(Error::msg(format!(
                            "einsum dimension mismatch for label '{}': {} vs {}",
                            ch, prev, sz
                        )));
                    }
                } else {
                    dim_sizes.insert(ch, sz);
                }
            }
        }

        // Collapse any repeated labels within individual operands (diagonals / traces).
        let mut cur_vals: Vec<(Val, Vec<char>)> = Vec::with_capacity(aligned.len());
        for (val, labels) in aligned.into_iter().zip(in_labels) {
            let (v, ls) = collapse_repeated(&mut tr.graph, val, labels)?;
            cur_vals.push((v, ls));
        }

        // Contract operands left-to-right.
        let (mut acc_val, mut acc_labels) = cur_vals.remove(0);
        if cur_vals.is_empty() {
            if let Some(dt) = out_dtype {
                acc_val = tr.graph.convert(&acc_val, dt);
            }
        } else {
            for idx in 0..cur_vals.len() {
                let (rhs_val, rhs_labels) = cur_vals[idx].clone();
                let mut needed_after: HashSet<char> = out_labels.iter().copied().collect();
                for (_, later_labels) in &cur_vals[idx + 1..] {
                    needed_after.extend(later_labels.iter().copied());
                }
                let (next_val, next_labels) = contract_pair(
                    &mut tr.graph,
                    &acc_val,
                    &acc_labels,
                    &rhs_val,
                    &rhs_labels,
                    &needed_after,
                    out_dtype,
                )?;
                acc_val = next_val;
                acc_labels = next_labels;
            }
        }

        // Final reduction + transpose to match exact output label order.
        let final_val = finalize_single(&mut tr.graph, acc_val, &acc_labels, &out_labels)?;
        Ok(BVal {
            val: final_val,
            bdims,
        })
    })
}

#[derive(Clone)]
struct RawSub {
    before: Vec<char>,
    after: Option<Vec<char>>,
}

fn parse_raw_sub(s: &str) -> Result<RawSub> {
    let trimmed = s.trim();
    if let Some(pos) = trimmed.find("...") {
        if trimmed[pos + 3..].contains("...") {
            return Err(Error::msg("einsum allows at most one '...' per operand"));
        }
        let before = parse_label_chars(&trimmed[..pos])?;
        let after = parse_label_chars(&trimmed[pos + 3..])?;
        Ok(RawSub {
            before,
            after: Some(after),
        })
    } else {
        Ok(RawSub {
            before: parse_label_chars(trimmed)?,
            after: None,
        })
    }
}

fn parse_label_chars(s: &str) -> Result<Vec<char>> {
    let mut out = Vec::new();
    for ch in s.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        if !ch.is_ascii_alphabetic() {
            return Err(Error::msg(format!(
                "invalid einsum subscript character '{}'",
                ch
            )));
        }
        out.push(ch);
    }
    Ok(out)
}

fn parse_subscripts(
    subscripts: &str,
    num_operands: usize,
) -> Result<(Vec<RawSub>, Option<RawSub>)> {
    let (lhs_str, rhs_opt) = match subscripts.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (subscripts, None),
    };
    let in_parts: Vec<&str> = lhs_str.split(',').collect();
    if in_parts.len() != num_operands {
        return Err(Error::msg(format!(
            "einsum expects {} operands from '{}', got {}",
            in_parts.len(),
            subscripts,
            num_operands
        )));
    }
    let mut raw_in = Vec::with_capacity(in_parts.len());
    for part in in_parts {
        raw_in.push(parse_raw_sub(part)?);
    }
    let raw_out = match rhs_opt {
        Some(r) => Some(parse_raw_sub(r)?),
        None => None,
    };
    Ok((raw_in, raw_out))
}

fn resolve_ellipses(
    raw_in: &[RawSub],
    raw_out: Option<RawSub>,
    aligned: &[Val],
    bdims: usize,
    batch_labels: &[char],
) -> Result<(Vec<Vec<char>>, Vec<char>)> {
    // Determine ellipsis rank from operands using '...'.
    let mut ell_rank: Option<usize> = None;
    for (sub, val) in raw_in.iter().zip(aligned) {
        let user_rank = val.shape.len() - bdims;
        if let Some(ref after) = sub.after {
            let fixed = sub.before.len() + after.len();
            if user_rank < fixed {
                return Err(Error::msg(format!(
                    "einsum operand rank {} is smaller than explicit subscripts {}",
                    user_rank, fixed
                )));
            }
            let r = user_rank - fixed;
            if let Some(prev) = ell_rank {
                if prev != r {
                    return Err(Error::msg(format!(
                        "einsum ellipsis rank mismatch: {} vs {}",
                        prev, r
                    )));
                }
            } else {
                ell_rank = Some(r);
            }
        }
    }
    let ell_n = ell_rank.unwrap_or(0);
    let ell_labels: Vec<char> = (0..ell_n)
        .map(|i| char::from_u32(0xE100 + i as u32).unwrap())
        .collect();

    let mut in_labels = Vec::with_capacity(raw_in.len());
    for sub in raw_in {
        let mut ls = batch_labels.to_vec();
        ls.extend_from_slice(&sub.before);
        if let Some(ref after) = sub.after {
            ls.extend_from_slice(&ell_labels);
            ls.extend_from_slice(after);
        }
        in_labels.push(ls);
    }

    let out_labels = match raw_out {
        Some(sub) => {
            let mut ls = batch_labels.to_vec();
            ls.extend_from_slice(&sub.before);
            if let Some(ref after) = sub.after {
                ls.extend_from_slice(&ell_labels);
                ls.extend_from_slice(after);
            }
            // Validate no duplicate output labels and all exist in inputs.
            let all_in: HashSet<char> = in_labels.iter().flatten().copied().collect();
            let mut seen = HashSet::new();
            for &ch in &ls {
                if !all_in.contains(&ch) {
                    return Err(Error::msg(format!(
                        "einsum output label '{}' does not appear in any input",
                        ch
                    )));
                }
                if !seen.insert(ch) {
                    return Err(Error::msg(format!(
                        "einsum output label '{}' appears more than once",
                        ch
                    )));
                }
            }
            ls
        }
        None => {
            // Implicit mode: batch labels + ellipsis + alphabetically sorted single-occurrence labels.
            let mut counts: BTreeMap<char, usize> = BTreeMap::new();
            for ls in &in_labels {
                for &ch in ls {
                    if !batch_labels.contains(&ch) && !ell_labels.contains(&ch) {
                        *counts.entry(ch).or_insert(0) += 1;
                    }
                }
            }
            let mut ls = batch_labels.to_vec();
            ls.extend_from_slice(&ell_labels);
            for (ch, count) in counts {
                if count == 1 {
                    ls.push(ch);
                }
            }
            ls
        }
    };

    Ok((in_labels, out_labels))
}

/// Extract diagonal for any label appearing more than once in the same operand.
fn collapse_repeated(
    graph: &mut Graph,
    mut val: Val,
    mut labels: Vec<char>,
) -> Result<(Val, Vec<char>)> {
    loop {
        let mut dup: Option<(usize, usize)> = None;
        'outer: for i in 0..labels.len() {
            for j in i + 1..labels.len() {
                if labels[i] == labels[j] {
                    dup = Some((i, j));
                    break 'outer;
                }
            }
        }
        let Some((i, j)) = dup else {
            return Ok((val, labels));
        };
        let n = val.shape[i];
        // Move axes (i, j) to the front, extract diagonal via flat gather, keep one copy of label.
        let rank = val.shape.len();
        let mut perm = vec![i, j];
        let mut new_labels = vec![labels[i]];
        for (ax, &ch) in labels.iter().enumerate().take(rank) {
            if ax != i && ax != j {
                perm.push(ax);
                new_labels.push(ch);
            }
        }
        let perm_shape: Vec<usize> = perm.iter().map(|&p| val.shape[p]).collect();
        let tr = if perm.iter().enumerate().all(|(a, &b)| a == b) {
            val
        } else {
            graph.emit(OpKind::Transpose(perm), vec![val.id], perm_shape, val.dtype)
        };
        let tail_shape: Vec<usize> = tr.shape[2..].to_vec();
        let mut flat_shape = vec![n * n];
        flat_shape.extend(&tail_shape);
        let flat = graph.reshape(&tr, flat_shape);

        let iota = graph.emit(OpKind::Iota, vec![], vec![n], Dtype::I32);
        let iota64 = graph.convert(&iota, Dtype::I64);
        let stride = graph.constant((n + 1) as f64, Dtype::I64);
        let diag_idx = graph.ewise("multiply", iota64, stride)?;
        let mut out_shape = vec![n];
        out_shape.extend(&tail_shape);
        val = graph.emit(
            OpKind::Gather(1),
            vec![flat.id, diag_idx.id],
            out_shape,
            flat.dtype,
        );
        labels = new_labels;
    }
}

fn contract_pair(
    graph: &mut Graph,
    lhs: &Val,
    lhs_labels: &[char],
    rhs: &Val,
    rhs_labels: &[char],
    needed_after: &HashSet<char>,
    out_dtype: Option<Dtype>,
) -> Result<(Val, Vec<char>)> {
    // Reduce away any axis that appears only in lhs (not in rhs and not needed later).
    let lhs_reduce: Vec<usize> = lhs_labels
        .iter()
        .enumerate()
        .filter(|(_, ch)| !rhs_labels.contains(ch) && !needed_after.contains(ch))
        .map(|(i, _)| i)
        .collect();
    let (lhs_v, lhs_l) = if lhs_reduce.is_empty() {
        (lhs.clone(), lhs_labels.to_vec())
    } else {
        let v = graph.reduce_sum(lhs, &lhs_reduce);
        let l: Vec<char> = lhs_labels
            .iter()
            .enumerate()
            .filter(|(i, _)| !lhs_reduce.contains(i))
            .map(|(_, &c)| c)
            .collect();
        (v, l)
    };

    let rhs_reduce: Vec<usize> = rhs_labels
        .iter()
        .enumerate()
        .filter(|(_, ch)| !lhs_l.contains(ch) && !needed_after.contains(ch))
        .map(|(i, _)| i)
        .collect();
    let (rhs_v, rhs_l) = if rhs_reduce.is_empty() {
        (rhs.clone(), rhs_labels.to_vec())
    } else {
        let v = graph.reduce_sum(rhs, &rhs_reduce);
        let l: Vec<char> = rhs_labels
            .iter()
            .enumerate()
            .filter(|(i, _)| !rhs_reduce.contains(i))
            .map(|(_, &c)| c)
            .collect();
        (v, l)
    };

    let mut lb = Vec::new();
    let mut rb = Vec::new();
    let mut lc = Vec::new();
    let mut rc = Vec::new();
    let mut out_labels = Vec::new();

    for (li, &ch) in lhs_l.iter().enumerate() {
        if let Some(ri) = rhs_l.iter().position(|&c| c == ch) {
            if needed_after.contains(&ch) {
                lb.push(li);
                rb.push(ri);
                out_labels.push(ch);
            } else {
                lc.push(li);
                rc.push(ri);
            }
        }
    }
    for (li, &ch) in lhs_l.iter().enumerate() {
        if !lb.contains(&li) && !lc.contains(&li) {
            out_labels.push(ch);
        }
    }
    for (ri, &ch) in rhs_l.iter().enumerate() {
        if !rb.contains(&ri) && !rc.contains(&ri) {
            out_labels.push(ch);
        }
    }

    let val = match out_dtype {
        Some(dt) => graph.dot_with_dtype(&lhs_v, &rhs_v, lb, rb, lc, rc, dt),
        None => graph.dot(&lhs_v, &rhs_v, lb, rb, lc, rc),
    };
    Ok((val, out_labels))
}

fn finalize_single(
    graph: &mut Graph,
    mut val: Val,
    cur_labels: &[char],
    out_labels: &[char],
) -> Result<Val> {
    let reduce_axes: Vec<usize> = cur_labels
        .iter()
        .enumerate()
        .filter(|(_, ch)| !out_labels.contains(ch))
        .map(|(i, _)| i)
        .collect();
    let kept: Vec<char> = if reduce_axes.is_empty() {
        cur_labels.to_vec()
    } else {
        val = graph.reduce_sum(&val, &reduce_axes);
        cur_labels
            .iter()
            .enumerate()
            .filter(|(i, _)| !reduce_axes.contains(i))
            .map(|(_, &c)| c)
            .collect()
    };

    if kept == out_labels {
        return Ok(val);
    }
    let perm: Vec<usize> = out_labels
        .iter()
        .map(|ch| {
            kept.iter()
                .position(|c| c == ch)
                .ok_or_else(|| Error::msg(format!("einsum missing output label '{}'", ch)))
        })
        .collect::<Result<_>>()?;
    let shape: Vec<usize> = perm.iter().map(|&p| val.shape[p]).collect();
    Ok(graph.emit(OpKind::Transpose(perm), vec![val.id], shape, val.dtype))
}
