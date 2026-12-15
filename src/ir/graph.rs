use std::collections::HashMap;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F64,
    BF16,
    F16,
    F8E4M3FN,
    F8E5M2,
    F4E2M1FN,
    /// OCP E8M0 (`float8_e8m0fnu`): an unsigned power of two, the MX formats' block scale.
    F8E8M0FNU,
    I1,
    I8,
    I16,
    I32,
    I64,
    U8,
    U32,
}

impl Dtype {
    pub fn mlir_name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
            Dtype::BF16 => "bf16",
            Dtype::F16 => "f16",
            Dtype::F8E4M3FN => "f8E4M3FN",
            Dtype::F8E5M2 => "f8E5M2",
            Dtype::F4E2M1FN => "f4E2M1FN",
            Dtype::F8E8M0FNU => "f8E8M0FNU",
            Dtype::I1 => "i1",
            Dtype::I8 => "i8",
            Dtype::I16 => "i16",
            Dtype::I32 => "i32",
            Dtype::I64 => "i64",
            Dtype::U8 => "ui8",
            Dtype::U32 => "ui32",
        }
    }

    pub fn is_float(self) -> bool {
        matches!(
            self,
            Dtype::F32
                | Dtype::F64
                | Dtype::BF16
                | Dtype::F16
                | Dtype::F8E4M3FN
                | Dtype::F8E5M2
                | Dtype::F4E2M1FN
                | Dtype::F8E8M0FNU
        )
    }

    pub fn is_low_precision(self) -> bool {
        matches!(
            self,
            Dtype::BF16 | Dtype::F16 | Dtype::F8E4M3FN | Dtype::F8E5M2 | Dtype::F4E2M1FN
        )
    }

    pub fn is_fp8_or_fp4(self) -> bool {
        matches!(self, Dtype::F8E4M3FN | Dtype::F8E5M2 | Dtype::F4E2M1FN)
    }

    pub fn is_int(self) -> bool {
        matches!(
            self,
            Dtype::I8 | Dtype::I16 | Dtype::I32 | Dtype::I64 | Dtype::U8 | Dtype::U32
        )
    }

    pub fn byte_size(self) -> usize {
        match self {
            Dtype::I1
            | Dtype::I8
            | Dtype::U8
            | Dtype::F8E4M3FN
            | Dtype::F8E5M2
            | Dtype::F4E2M1FN
            | Dtype::F8E8M0FNU => 1,
            Dtype::BF16 | Dtype::F16 | Dtype::I16 => 2,
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 4,
            Dtype::F64 | Dtype::I64 => 8,
        }
    }

    pub fn max_finite(self) -> f64 {
        match self {
            Dtype::F4E2M1FN => 6.0,
            Dtype::F8E8M0FNU => 1.701_411_834_604_692_3e38,
            Dtype::F8E4M3FN => 448.0,
            Dtype::F8E5M2 => 57344.0,
            Dtype::F16 => 65504.0,
            Dtype::BF16 => 3.389_531_39e38,
            Dtype::F32 => f32::MAX as f64,
            Dtype::F64 => f64::MAX,
            _ => 0.0,
        }
    }
}

impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.mlir_name())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Val {
    pub id: usize,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BVal {
    pub val: Val,
    pub bdims: usize,
}

pub fn per_shape(v: &BVal) -> Vec<usize> {
    v.val.shape[v.bdims..].to_vec()
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i < n - a.len() {
            1
        } else {
            a[i - (n - a.len())]
        };
        let db = if i < n - b.len() {
            1
        } else {
            b[i - (n - b.len())]
        };
        if da == db {
            out[i] = da;
        } else if da == 1 {
            out[i] = db;
        } else if db == 1 {
            out[i] = da;
        } else {
            return Err(Error::msg(format!(
                "shape mismatch: {:?} vs {:?} cannot broadcast",
                a, b
            )));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct CheckpointedLoop {
    pub steps: usize,
    pub state_count: usize,
    pub compute_body: Vec<usize>,
    pub compute_results: Vec<usize>,
    pub rng_iter_idx: Option<usize>,
    pub rng_tape_idx: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Precision {
    #[default]
    Default,
    High,
    Highest,
}

impl Precision {
    pub(crate) fn mlir_name(self) -> Option<&'static str> {
        match self {
            Precision::Default => None,
            Precision::High => Some("HIGH"),
            Precision::Highest => Some("HIGHEST"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FftKind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

#[derive(Debug, Clone)]
pub enum OpKind {
    Input,
    Iota,
    Constant(f64),
    DenseConst(Vec<f64>),
    Ewise(String),
    Unary(String),
    Convert,
    Broadcast(Vec<usize>),
    Reshape,
    Reduce(String, Vec<usize>),
    Transpose(Vec<usize>),
    Dot(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Precision),
    Compare(String),
    Select,
    Sort {
        axis: usize,
        num: usize,
    },
    TopK {
        k: usize,
    },
    Cholesky {
        lower: bool,
    },
    TriangularSolve {
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    },

    Fft {
        kind: FftKind,
        length: usize,
    },
    Gather(usize),
    Scatter,
    ScatterSet,
    Concat(usize),
    Conv {
        stride: Vec<usize>,
        pad: Vec<(i64, i64)>,
        lhs_dilation: Vec<usize>,
        rhs_dilation: Vec<usize>,
        feature_group_count: usize,
        precision: Precision,
    },
    Pad {
        low: Vec<i64>,
        high: Vec<i64>,
        interior: Vec<i64>,
    },
    ReduceWindow {
        reducer: String,
        window: Vec<usize>,
        stride: Vec<usize>,
        pad: Vec<(i64, i64)>,
    },
    SelectAndScatter {
        window: Vec<usize>,
        stride: Vec<usize>,
        pad: Vec<(i64, i64)>,
    },
    Reverse(Vec<usize>),
    Slice(usize, usize, usize),
    DynUpdateSlice,
    IterArg,
    Proj(usize),
    Barrier,
    OptBarrier,
    StopGrad,
    Remat {
        inputs: Vec<usize>,
        body: Vec<usize>,
        results: Vec<usize>,
    },
    CustomVjp {
        inputs: Vec<usize>,
        results: Vec<usize>,
        cot_args: Vec<usize>,
        bwd_body: Vec<usize>,
        bwd_results: Vec<usize>,
    },

    Case {
        is_if: bool,
        branches: Vec<(Vec<usize>, Vec<usize>)>,
        result_types: Vec<(Vec<usize>, Dtype)>,
    },

    AllReduce {
        reducer: String,
        replica_groups: Vec<Vec<i64>>,
        channel_id: Option<i64>,
    },

    AllGather {
        dim: usize,
        replica_groups: Vec<Vec<i64>>,
        channel_id: Option<i64>,
    },

    AllToAll {
        split_dim: usize,
        concat_dim: usize,
        split_count: usize,
        replica_groups: Vec<Vec<i64>>,
        channel_id: Option<i64>,
    },

    ReplicaId {
        is_partition: bool,
    },

    ShardingConstraint {
        sharding: String,
    },

    CustomCall {
        target: String,
        backend_config: String,
        api_version: i32,
        has_side_effect: bool,
        result_types: Vec<(Vec<usize>, Dtype)>,
        operand_layouts: Option<Vec<Vec<i64>>>,
        result_layouts: Option<Vec<Vec<i64>>>,
    },
    While {
        iter_args: Vec<usize>,
        results: Vec<usize>,
        body: Vec<usize>,
        limit: usize,
        cond: Option<(Vec<usize>, usize)>,
        checkpoint: Option<Box<CheckpointedLoop>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum CseOp {
    Iota,
    Constant(u64),
    Ewise(String),
    Unary(String),
    Convert,
    Broadcast(Vec<usize>),
    Reshape,
    Reduce(String, Vec<usize>),
    Transpose(Vec<usize>),
    Dot(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Precision),
    Compare(String),
    Select,
    Cholesky(bool),
    TriangularSolve(bool, bool, bool, bool),
    Gather(usize),
    Scatter,
    ScatterSet,
    Concat(usize),
    Conv {
        stride: Vec<usize>,
        pad: Vec<(i64, i64)>,
        lhs_dilation: Vec<usize>,
        rhs_dilation: Vec<usize>,
        feature_group_count: usize,
        precision: Precision,
    },
    Pad {
        low: Vec<i64>,
        high: Vec<i64>,
        interior: Vec<i64>,
    },
    ReduceWindow {
        reducer: String,
        window: Vec<usize>,
        stride: Vec<usize>,
        pad: Vec<(i64, i64)>,
    },
    SelectAndScatter {
        window: Vec<usize>,
        stride: Vec<usize>,
        pad: Vec<(i64, i64)>,
    },
    Reverse(Vec<usize>),
    Slice(usize, usize, usize),
    DynUpdateSlice,
}

impl CseOp {
    fn from_op_kind(kind: &OpKind) -> Option<Self> {
        match kind {
            OpKind::Iota => Some(Self::Iota),
            OpKind::Constant(n) => Some(Self::Constant(n.to_bits())),
            OpKind::Ewise(op) => Some(Self::Ewise(op.clone())),
            OpKind::Unary(op) => Some(Self::Unary(op.clone())),
            OpKind::Convert => Some(Self::Convert),
            OpKind::Broadcast(dims) => Some(Self::Broadcast(dims.clone())),
            OpKind::Reshape => Some(Self::Reshape),
            OpKind::Reduce(op, dims) => Some(Self::Reduce(op.clone(), dims.clone())),
            OpKind::Transpose(perm) => Some(Self::Transpose(perm.clone())),
            OpKind::Dot(lb, rb, lc, rc, prec) => Some(Self::Dot(
                lb.clone(),
                rb.clone(),
                lc.clone(),
                rc.clone(),
                *prec,
            )),
            OpKind::Compare(op) => Some(Self::Compare(op.clone())),
            OpKind::Select => Some(Self::Select),
            OpKind::Cholesky { lower } => Some(Self::Cholesky(*lower)),
            OpKind::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            } => Some(Self::TriangularSolve(
                *left_side,
                *lower,
                *transpose_a,
                *unit_diagonal,
            )),
            OpKind::Gather(axis) => Some(Self::Gather(*axis)),
            OpKind::Scatter => Some(Self::Scatter),
            OpKind::ScatterSet => Some(Self::ScatterSet),
            OpKind::Concat(axis) => Some(Self::Concat(*axis)),
            OpKind::Conv {
                stride,
                pad,
                lhs_dilation,
                rhs_dilation,
                feature_group_count,
                precision,
            } => Some(Self::Conv {
                stride: stride.clone(),
                pad: pad.clone(),
                lhs_dilation: lhs_dilation.clone(),
                rhs_dilation: rhs_dilation.clone(),
                feature_group_count: *feature_group_count,
                precision: *precision,
            }),
            OpKind::Pad {
                low,
                high,
                interior,
            } => Some(Self::Pad {
                low: low.clone(),
                high: high.clone(),
                interior: interior.clone(),
            }),
            OpKind::ReduceWindow {
                reducer,
                window,
                stride,
                pad,
            } => Some(Self::ReduceWindow {
                reducer: reducer.clone(),
                window: window.clone(),
                stride: stride.clone(),
                pad: pad.clone(),
            }),
            OpKind::SelectAndScatter {
                window,
                stride,
                pad,
            } => Some(Self::SelectAndScatter {
                window: window.clone(),
                stride: stride.clone(),
                pad: pad.clone(),
            }),
            OpKind::Reverse(axes) => Some(Self::Reverse(axes.clone())),
            OpKind::Slice(axis, start, len) => Some(Self::Slice(*axis, *start, *len)),
            OpKind::DynUpdateSlice => Some(Self::DynUpdateSlice),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CseKey {
    op: CseOp,
    inputs: Vec<usize>,
    shape: Vec<usize>,
    dtype: Dtype,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub kind: OpKind,
    pub inputs: Vec<usize>,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub claimed: std::collections::HashSet<usize>,
    pub(crate) interned: Vec<HashMap<CseKey, usize>>,
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

impl Graph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            claimed: std::collections::HashSet::new(),
            interned: vec![HashMap::new()],
        }
    }

    pub fn push_scope(&mut self) {
        self.interned.push(HashMap::new());
    }

    pub fn pop_scope(&mut self) {
        self.interned.pop();
    }

    pub fn val(&self, id: usize) -> Val {
        let node = &self.nodes[id];
        Val {
            id,
            shape: node.shape.clone(),
            dtype: node.dtype,
        }
    }

    pub fn emit(
        &mut self,
        kind: OpKind,
        inputs: Vec<usize>,
        shape: Vec<usize>,
        dtype: Dtype,
    ) -> Val {
        if let Some(cse_op) = CseOp::from_op_kind(&kind) {
            let key = CseKey {
                op: cse_op,
                inputs: inputs.clone(),
                shape: shape.clone(),
                dtype,
            };
            for frame in self.interned.iter().rev() {
                if let Some(&id) = frame.get(&key) {
                    return self.val(id);
                }
            }
            let id = self.nodes.len();
            self.nodes.push(Node {
                kind,
                inputs,
                shape: shape.clone(),
                dtype,
            });
            self.interned.last_mut().unwrap().insert(key, id);
            return Val { id, shape, dtype };
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            kind,
            inputs,
            shape: shape.clone(),
            dtype,
        });
        Val { id, shape, dtype }
    }

    pub fn constant(&mut self, n: f64, dtype: Dtype) -> Val {
        self.emit(OpKind::Constant(n), vec![], vec![], dtype)
    }

    pub fn convert(&mut self, v: &Val, dtype: Dtype) -> Val {
        if v.dtype == dtype {
            return v.clone();
        }
        self.emit(OpKind::Convert, vec![v.id], v.shape.clone(), dtype)
    }

    pub fn broadcast(&mut self, v: &Val, shape: &[usize]) -> Val {
        if v.shape == shape {
            return v.clone();
        }
        let offset = shape.len() - v.shape.len();
        let dims: Vec<usize> = (offset..shape.len()).collect();
        self.broadcast_along(v, shape, dims)
    }

    pub fn broadcast_along(&mut self, v: &Val, shape: &[usize], dims: Vec<usize>) -> Val {
        if v.shape == shape && dims == (0..shape.len()).collect::<Vec<_>>() {
            return v.clone();
        }
        self.emit(OpKind::Broadcast(dims), vec![v.id], shape.to_vec(), v.dtype)
    }

    pub fn unary(&mut self, name: &str, v: &Val) -> Val {
        self.emit(
            OpKind::Unary(name.to_string()),
            vec![v.id],
            v.shape.clone(),
            v.dtype,
        )
    }

    pub fn reshape(&mut self, v: &Val, shape: Vec<usize>) -> Val {
        if v.shape == shape {
            return v.clone();
        }
        self.emit(OpKind::Reshape, vec![v.id], shape, v.dtype)
    }

    pub fn compare(&mut self, dir: &str, a: &Val, b: &Val) -> Val {
        self.emit(
            OpKind::Compare(dir.to_string()),
            vec![a.id, b.id],
            a.shape.clone(),
            Dtype::I1,
        )
    }

    pub fn select(&mut self, pred: &Val, on_true: &Val, on_false: &Val) -> Val {
        self.emit(
            OpKind::Select,
            vec![pred.id, on_true.id, on_false.id],
            on_true.shape.clone(),
            on_true.dtype,
        )
    }

    pub fn zeros(&mut self, shape: &[usize], dtype: Dtype) -> Val {
        let zero = self.constant(0.0, dtype);
        if shape.is_empty() {
            zero
        } else {
            self.broadcast(&zero, shape)
        }
    }

    pub fn zeros_like(&mut self, v: &Val) -> Val {
        self.zeros(&v.shape.clone(), v.dtype)
    }

    pub fn dot(
        &mut self,
        a: &Val,
        b: &Val,
        lb: Vec<usize>,
        rb: Vec<usize>,
        lc: Vec<usize>,
        rc: Vec<usize>,
    ) -> Val {
        let out_dtype = if a.dtype.is_fp8_or_fp4() || b.dtype.is_fp8_or_fp4() {
            Dtype::F32
        } else {
            a.dtype
        };
        self.dot_with_dtype(a, b, lb, rb, lc, rc, out_dtype)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dot_with_dtype(
        &mut self,
        a: &Val,
        b: &Val,
        lb: Vec<usize>,
        rb: Vec<usize>,
        lc: Vec<usize>,
        rc: Vec<usize>,
        out_dtype: Dtype,
    ) -> Val {
        let precision = crate::ir::trace::active_precision();
        if a.dtype == Dtype::F32 && b.dtype == Dtype::F32 && out_dtype == Dtype::F32 {
            if let Some(low) = crate::ir::trace::active_autocast() {
                if matches!(low, Dtype::BF16 | Dtype::F16) {
                    let a_lo = self.convert(a, low);
                    let b_lo = self.convert(b, low);
                    return self.dot_with_dtype_and_precision(
                        &a_lo,
                        &b_lo,
                        lb,
                        rb,
                        lc,
                        rc,
                        Dtype::F32,
                        precision,
                    );
                }
            }
        }
        self.dot_with_dtype_and_precision(a, b, lb, rb, lc, rc, out_dtype, precision)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dot_with_dtype_and_precision(
        &mut self,
        a: &Val,
        b: &Val,
        lb: Vec<usize>,
        rb: Vec<usize>,
        lc: Vec<usize>,
        rc: Vec<usize>,
        out_dtype: Dtype,
        precision: Precision,
    ) -> Val {
        let mut shape: Vec<usize> = lb.iter().map(|&i| a.shape[i]).collect();
        shape.extend(
            a.shape
                .iter()
                .enumerate()
                .filter(|(i, _)| !lb.contains(i) && !lc.contains(i))
                .map(|(_, &d)| d),
        );
        shape.extend(
            b.shape
                .iter()
                .enumerate()
                .filter(|(i, _)| !rb.contains(i) && !rc.contains(i))
                .map(|(_, &d)| d),
        );
        self.emit(
            OpKind::Dot(lb, rb, lc, rc, precision),
            vec![a.id, b.id],
            shape,
            out_dtype,
        )
    }

    pub fn reduce(&mut self, reducer: &str, init: f64, v: &Val, axes: &[usize]) -> Val {
        if axes.is_empty() {
            return v.clone();
        }
        let init = self.constant(init, v.dtype);
        let out_shape: Vec<usize> = v
            .shape
            .iter()
            .enumerate()
            .filter(|(i, _)| !axes.contains(i))
            .map(|(_, &d)| d)
            .collect();
        self.emit(
            OpKind::Reduce(reducer.to_string(), axes.to_vec()),
            vec![v.id, init.id],
            out_shape,
            v.dtype,
        )
    }

    pub fn reduce_sum(&mut self, v: &Val, axes: &[usize]) -> Val {
        self.reduce("add", 0.0, v, axes)
    }

    pub fn iota_along(&mut self, shape: &[usize], dim: usize, dtype: Dtype) -> Val {
        let idx = self.emit(OpKind::Iota, vec![], vec![shape[dim]], Dtype::I32);
        let idx = self.convert(&idx, dtype);
        if shape.len() == 1 {
            return idx;
        }
        self.broadcast_along(&idx, shape, vec![dim])
    }

    pub fn ewise(&mut self, name: &str, a: Val, b: Val) -> Result<Val> {
        let (a, b) = if a.dtype == b.dtype {
            (a, b)
        } else if a.shape.is_empty() {
            (self.convert(&a, b.dtype), b)
        } else if b.shape.is_empty() {
            let b = self.convert(&b, a.dtype);
            (a, b)
        } else {
            return Err(Error::msg(format!(
                "dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        };
        let target = broadcast_shape(&a.shape, &b.shape)?;
        let a = self.broadcast(&a, &target);
        let b = self.broadcast(&b, &target);
        let dtype = a.dtype;
        Ok(self.emit(
            OpKind::Ewise(name.to_string()),
            vec![a.id, b.id],
            target,
            dtype,
        ))
    }

    pub fn align(&mut self, v: &BVal, prefix: &[usize], per: &[usize]) -> Val {
        let mut target = prefix.to_vec();
        target.extend(per);
        if v.val.shape == target {
            return v.val.clone();
        }
        let vper = per_shape(v);
        let offset = per.len() - vper.len();
        let mut dims: Vec<usize> = (0..v.bdims).collect();
        dims.extend(prefix.len() + offset..prefix.len() + per.len());
        self.broadcast_along(&v.val, &target, dims)
    }

    pub fn batch_prefix(a: &BVal, b: &BVal) -> Vec<usize> {
        let deep = if a.bdims >= b.bdims { a } else { b };
        deep.val.shape[..deep.bdims].to_vec()
    }

    pub fn balign(&mut self, a: BVal, b: BVal) -> Result<(Val, Val, Vec<usize>, Vec<usize>)> {
        let (a, b) = if a.val.dtype == b.val.dtype {
            (a, b)
        } else if per_shape(&a).is_empty() {
            let av = self.convert(&a.val, b.val.dtype);
            (
                BVal {
                    val: av,
                    bdims: a.bdims,
                },
                b,
            )
        } else if per_shape(&b).is_empty() {
            let bv = self.convert(&b.val, a.val.dtype);
            (
                a,
                BVal {
                    val: bv,
                    bdims: b.bdims,
                },
            )
        } else {
            return Err(Error::msg(format!(
                "dtype mismatch: {} vs {}",
                a.val.dtype, b.val.dtype
            )));
        };
        let per = broadcast_shape(&per_shape(&a), &per_shape(&b))?;
        let prefix = Self::batch_prefix(&a, &b);
        let av = self.align(&a, &prefix, &per);
        let bv = self.align(&b, &prefix, &per);
        Ok((av, bv, prefix, per))
    }

    pub fn bewise(&mut self, name: &str, a: BVal, b: BVal) -> Result<BVal> {
        if (a.val.dtype == Dtype::I1 || b.val.dtype == Dtype::I1)
            && !matches!(name, "and" | "or" | "xor")
        {
            return Err(Error::msg(format!("arithmetic on booleans: {}", name)));
        }
        let (av, bv, prefix, per) = self.balign(a, b)?;
        let mut shape = prefix.clone();
        shape.extend(&per);
        let dtype = av.dtype;
        let val = self.emit(
            OpKind::Ewise(name.to_string()),
            vec![av.id, bv.id],
            shape,
            dtype,
        );
        Ok(BVal {
            val,
            bdims: prefix.len(),
        })
    }

    pub fn bcompare(&mut self, dir: &str, a: BVal, b: BVal) -> Result<BVal> {
        if (a.val.dtype == Dtype::I1) != (b.val.dtype == Dtype::I1) {
            return Err(Error::msg("cannot compare boolean with non-boolean"));
        }
        let (av, bv, prefix, per) = self.balign(a, b)?;
        let mut shape = prefix.clone();
        shape.extend(&per);
        let val = self.emit(
            OpKind::Compare(dir.to_string()),
            vec![av.id, bv.id],
            shape,
            Dtype::I1,
        );
        Ok(BVal {
            val,
            bdims: prefix.len(),
        })
    }

    pub fn bunary(&mut self, name: &str, v: &BVal) -> BVal {
        BVal {
            val: self.unary(name, &v.val),
            bdims: v.bdims,
        }
    }

    pub fn bmatmul(&mut self, a: BVal, b: BVal) -> Result<BVal> {
        let default_out = if a.val.dtype.is_fp8_or_fp4() || b.val.dtype.is_fp8_or_fp4() {
            Dtype::F32
        } else {
            a.val.dtype
        };
        self.bmatmul_in(a, b, default_out)
    }

    pub fn bmatmul_in(&mut self, a: BVal, b: BVal, out_dtype: Dtype) -> Result<BVal> {
        let mixed_fp8 = a.val.dtype.is_fp8_or_fp4() && b.val.dtype.is_fp8_or_fp4();
        if a.val.dtype != b.val.dtype && !mixed_fp8 {
            return Err(Error::msg(format!(
                "matmul dtype mismatch: {} vs {}",
                a.val.dtype, b.val.dtype
            )));
        }
        let pa = per_shape(&a);
        let pb = per_shape(&b);
        if pa.is_empty() || pb.is_empty() {
            return Err(Error::msg(format!(
                "matmul needs rank >= 1, got {:?} vs {:?}",
                pa, pb
            )));
        }
        if pa.len() > 2 || pb.len() > 2 {
            return self.batched_matmul(a, b, pa, pb, out_dtype);
        }
        if pa[pa.len() - 1] != pb[0] {
            return Err(Error::msg(format!(
                "matmul contraction mismatch: {:?} vs {:?}",
                pa, pb
            )));
        }
        if a.bdims == 0 && b.bdims == 0 {
            let val = self.dot_with_dtype(
                &a.val,
                &b.val,
                vec![],
                vec![],
                vec![pa.len() - 1],
                vec![0],
                out_dtype,
            );
            return Ok(BVal { val, bdims: 0 });
        }
        let prefix = Self::batch_prefix(&a, &b);
        let k = prefix.len();
        let av = self.align(&a, &prefix, &pa);
        let bv = self.align(&b, &prefix, &pb);
        let batch: Vec<usize> = (0..k).collect();
        let val = self.dot_with_dtype(
            &av,
            &bv,
            batch.clone(),
            batch,
            vec![k + pa.len() - 1],
            vec![k],
            out_dtype,
        );
        Ok(BVal { val, bdims: k })
    }

    fn batched_matmul(
        &mut self,
        a: BVal,
        b: BVal,
        pa: Vec<usize>,
        pb: Vec<usize>,
        out_dtype: Dtype,
    ) -> Result<BVal> {
        if pa.len() == 1 || pb.len() == 1 {
            return Err(Error::msg(format!(
                "matmul with batch dimensions expects matrices, got {:?} vs {:?}",
                pa, pb
            )));
        }
        if pb.len() == 2 && a.bdims == 0 && b.bdims == 0 {
            // `[..., M, K] x [K, N]`: contract directly so the matrix is never broadcast over the
            // leading dimensions (XLA then runs one large GEMM instead of a batched one).
            if pa[pa.len() - 1] != pb[0] {
                return Err(Error::msg(format!(
                    "matmul contraction mismatch: {:?} vs {:?}",
                    pa, pb
                )));
            }
            let val = self.dot_with_dtype(
                &a.val,
                &b.val,
                vec![],
                vec![],
                vec![pa.len() - 1],
                vec![0],
                out_dtype,
            );
            return Ok(BVal { val, bdims: 0 });
        }
        let ba = &pa[..pa.len() - 2];
        let bb = &pb[..pb.len() - 2];
        let per_batch = broadcast_shape(ba, bb)?;
        let core_a = &pa[pa.len() - 2..];
        let core_b = &pb[pb.len() - 2..];
        if core_a[1] != core_b[0] {
            return Err(Error::msg(format!(
                "matmul contraction mismatch: {:?} vs {:?}",
                pa, pb
            )));
        }
        let prefix = Self::batch_prefix(&a, &b);
        let k = prefix.len();
        let nb = k + per_batch.len();
        let lift = |g: &mut Graph, v: &BVal, batch_part: &[usize], core: &[usize]| -> Val {
            let mut target = prefix.clone();
            target.extend(&per_batch);
            target.extend(core);
            let mut dims: Vec<usize> = (0..v.bdims).collect();
            let batch_offset = per_batch.len() - batch_part.len();
            dims.extend(k + batch_offset..nb);
            dims.extend(nb..nb + core.len());
            g.broadcast_along(&v.val, &target, dims)
        };
        let av = lift(self, &a, ba, core_a);
        let bv = lift(self, &b, bb, core_b);
        let batch: Vec<usize> = (0..nb).collect();
        let val = self.dot_with_dtype(
            &av,
            &bv,
            batch.clone(),
            batch,
            vec![nb + 1],
            vec![nb],
            out_dtype,
        );
        Ok(BVal {
            val,
            bdims: a.bdims.max(b.bdims),
        })
    }
}
