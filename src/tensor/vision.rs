use super::Tensor;
use crate::error::Error;
use crate::ir::graph::{BVal, Dtype, OpKind, Val, per_shape};
use crate::ir::trace::{find_engine, trace_or_eager};

impl Tensor {
    // ------------------------------------------------------------------
    // Vision & Sequences: 1D/2D/3D/Grouped Convolutions, Pooling, Resize, Crop
    // ------------------------------------------------------------------

    /// 1D convolution on `[L, C]` or `[B, L, C]` with kernel `[KL, C_in, C_out]`.
    #[track_caller]
    pub fn conv1d(&self, kernel: &Tensor, stride: usize, pad: (i64, i64)) -> Self {
        self.conv_nd(kernel, &[stride], &[pad], 1)
    }

    /// Grouped or depthwise 1D convolution (`kernel`: `[KL, C_in / groups, C_out]`).
    #[track_caller]
    pub fn conv1d_grouped(
        &self,
        kernel: &Tensor,
        stride: usize,
        pad: (i64, i64),
        groups: usize,
    ) -> Self {
        self.conv_nd(kernel, &[stride], &[pad], groups)
    }

    /// 2D convolution on `[H, W, C]` (or batched `[B, H, W, C]` directly or via `vmap`).
    /// Kernel shape `[KH, KW, C_in, C_out]`.
    #[track_caller]
    pub fn conv2d(&self, kernel: &Tensor, stride: [usize; 2], pad: [(i64, i64); 2]) -> Self {
        self.conv_nd(kernel, &stride, &pad, 1)
    }

    /// Grouped or depthwise 2D convolution (`kernel`: `[KH, KW, C_in / groups, C_out]`).
    #[track_caller]
    pub fn conv2d_grouped(
        &self,
        kernel: &Tensor,
        stride: [usize; 2],
        pad: [(i64, i64); 2],
        groups: usize,
    ) -> Self {
        self.conv_nd(kernel, &stride, &pad, groups)
    }

    /// 3D convolution on `[D, H, W, C]` or `[B, D, H, W, C]` with kernel `[KD, KH, KW, C_in, C_out]`.
    #[track_caller]
    pub fn conv3d(&self, kernel: &Tensor, stride: [usize; 3], pad: [(i64, i64); 3]) -> Self {
        self.conv_nd(kernel, &stride, &pad, 1)
    }

    /// Grouped or depthwise 3D convolution (`kernel`: `[KD, KH, KW, C_in / groups, C_out]`).
    pub fn conv3d_grouped(
        &self,
        kernel: &Tensor,
        stride: [usize; 3],
        pad: [(i64, i64); 3],
        groups: usize,
    ) -> Self {
        self.conv_nd(kernel, &stride, &pad, groups)
    }

    /// 1D transposed convolution on `[L, C_in]` or `[B, L, C_in]` with kernel `[KL, C_in, C_out]`.
    pub fn conv_transpose1d(
        &self,
        kernel: &Tensor,
        stride: usize,
        pad: (i64, i64),
        output_pad: usize,
    ) -> Self {
        self.conv_transpose_nd(kernel, &[stride], &[pad], &[output_pad])
    }

    /// 2D transposed convolution on `[H, W, C_in]` or `[B, H, W, C_in]` with kernel `[KH, KW, C_in, C_out]`.
    pub fn conv_transpose2d(
        &self,
        kernel: &Tensor,
        stride: [usize; 2],
        pad: [(i64, i64); 2],
        output_pad: [usize; 2],
    ) -> Self {
        self.conv_transpose_nd(kernel, &stride, &pad, &output_pad)
    }

    fn conv_transpose_nd(
        &self,
        kernel: &Tensor,
        stride: &[usize],
        pad: &[(i64, i64)],
        output_pad: &[usize],
    ) -> Self {
        let eng = match find_engine(&[self, kernel]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let d = stride.len();
            let x = tr.lift(self)?;
            let k = tr.lift(kernel)?;
            if stride.contains(&0) {
                return Err(Error::msg("conv_transpose stride must be positive"));
            }
            if k.bdims != 0 || k.val.shape.len() != d + 2 {
                return Err(Error::msg(format!(
                    "conv_transpose{}d kernel must have rank {}, got {:?}",
                    d,
                    d + 2,
                    k.val.shape
                )));
            }
            let per = per_shape(&x);
            let (has_explicit_batch, b, spatial_in, ci) = if x.bdims == 0 && per.len() == d + 1 {
                (false, 1, per[..d].to_vec(), per[d])
            } else if x.bdims == 0 && per.len() == d + 2 {
                (true, per[0], per[1..=d].to_vec(), per[d + 1])
            } else if x.bdims == 1 && per.len() == d + 1 {
                (true, x.val.shape[0], per[..d].to_vec(), per[d])
            } else {
                return Err(Error::msg(format!(
                    "conv_transpose{}d expects rank {} or {}, got {:?} (bdims={})",
                    d,
                    d + 1,
                    d + 2,
                    per,
                    x.bdims
                )));
            };
            let kci = k.val.shape[d];
            let co = k.val.shape[d + 1];
            if ci != kci {
                return Err(Error::msg(format!(
                    "conv_transpose{}d channel mismatch: input has {}, kernel expects {}",
                    d, ci, kci
                )));
            }

            let mut spatial_out = Vec::with_capacity(d);
            let mut conv_pad = Vec::with_capacity(d);
            for i in 0..d {
                let k_sz = k.val.shape[i] as i64;
                let s = stride[i] as i64;
                let op = output_pad[i] as i64;
                let out_dim = (spatial_in[i] as i64 - 1) * s - pad[i].0 - pad[i].1 + k_sz + op;
                if out_dim <= 0 {
                    return Err(Error::msg(format!(
                        "conv_transpose{}d produces non-positive output dim {} on axis {}",
                        d, out_dim, i
                    )));
                }
                spatial_out.push(out_dim as usize);
                conv_pad.push((k_sz - 1 - pad[i].0, k_sz - 1 - pad[i].1 + op));
            }

            let x_batched = if has_explicit_batch {
                x.val.clone()
            } else {
                let mut lifted_shape = vec![1];
                lifted_shape.extend_from_slice(&spatial_in);
                lifted_shape.push(ci);
                tr.graph.reshape(&x.val, lifted_shape)
            };

            // Flip spatial axes of kernel so transposed conv matches PyTorch ConvTranspose semantics.
            let spatial_axes: Vec<usize> = (0..d).collect();
            let k_rev = tr.graph.emit(
                OpKind::Reverse(spatial_axes),
                vec![k.val.id],
                k.val.shape.clone(),
                k.val.dtype,
            );

            let (lhs_val, rhs_val, out_dtype) =
                if x_batched.dtype == Dtype::F32 && k_rev.dtype == Dtype::F32 {
                    if let Some(low) = crate::ir::trace::active_autocast() {
                        if matches!(low, Dtype::BF16 | Dtype::F16) {
                            (
                                tr.graph.convert(&x_batched, low),
                                tr.graph.convert(&k_rev, low),
                                Dtype::F32,
                            )
                        } else {
                            (x_batched, k_rev, Dtype::F32)
                        }
                    } else {
                        (x_batched, k_rev, Dtype::F32)
                    }
                } else {
                    (x_batched, k_rev, x.val.dtype)
                };

            let op = OpKind::Conv {
                stride: vec![1; d],
                pad: conv_pad,
                lhs_dilation: stride.to_vec(),
                rhs_dilation: vec![1; d],
                feature_group_count: 1,
                precision: crate::ir::trace::active_precision(),
            };
            let mut batch_out_shape = vec![b];
            batch_out_shape.extend_from_slice(&spatial_out);
            batch_out_shape.push(co);
            let val = tr
                .graph
                .emit(op, vec![lhs_val.id, rhs_val.id], batch_out_shape, out_dtype);
            if has_explicit_batch {
                Ok(BVal {
                    val,
                    bdims: x.bdims,
                })
            } else {
                let mut unbatched = spatial_out;
                unbatched.push(co);
                let val = tr.graph.reshape(&val, unbatched);
                Ok(BVal { val, bdims: 0 })
            }
        })
    }

    #[track_caller]
    fn conv_nd(
        &self,
        kernel: &Tensor,
        stride: &[usize],
        pad: &[(i64, i64)],
        groups: usize,
    ) -> Self {
        let eng = match find_engine(&[self, kernel]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let d = stride.len();
            let x = tr.lift(self)?;
            let k = tr.lift(kernel)?;
            if groups == 0 {
                return Err(Error::msg("conv groups must be positive"));
            }
            if stride.contains(&0) {
                return Err(Error::msg("conv stride must be positive"));
            }
            if k.bdims != 0 || k.val.shape.len() != d + 2 {
                return Err(Error::msg(format!(
                    "conv{}d kernel must have rank {}, got {:?}",
                    d,
                    d + 2,
                    k.val.shape
                )));
            }
            let per = per_shape(&x);
            let (has_explicit_batch, b, spatial_in, ci) = if x.bdims == 0 && per.len() == d + 1 {
                (false, 1, per[..d].to_vec(), per[d])
            } else if x.bdims == 0 && per.len() == d + 2 {
                (true, per[0], per[1..=d].to_vec(), per[d + 1])
            } else if x.bdims == 1 && per.len() == d + 1 {
                (true, x.val.shape[0], per[..d].to_vec(), per[d])
            } else {
                return Err(Error::msg(format!(
                    "conv{}d expects rank {} or {}, got {:?} (bdims={})",
                    d,
                    d + 1,
                    d + 2,
                    per,
                    x.bdims
                )));
            };

            let kci = k.val.shape[d];
            let co = k.val.shape[d + 1];
            if ci % groups != 0 || co % groups != 0 || ci / groups != kci {
                return Err(Error::msg(format!(
                    "conv{}d channel mismatch: input has {}, kernel expects {} (groups={}, out={})",
                    d, ci, kci, groups, co
                )));
            }

            let mut spatial_out = Vec::with_capacity(d);
            for i in 0..d {
                let num = spatial_in[i] as i64 + pad[i].0 + pad[i].1 - k.val.shape[i] as i64;
                if num < 0 {
                    return Err(Error::msg(format!(
                        "conv{}d kernel dim {} ({}) exceeds padded input ({})",
                        d, i, k.val.shape[i], spatial_in[i]
                    )));
                }
                spatial_out.push((num as usize) / stride[i] + 1);
            }

            let x4 = if has_explicit_batch {
                x.val.clone()
            } else {
                let mut lifted_shape = vec![1];
                lifted_shape.extend_from_slice(&spatial_in);
                lifted_shape.push(ci);
                tr.graph.reshape(&x.val, lifted_shape)
            };

            // Honor active mixed-precision autocast policy (cast f32 inputs to bf16/f16 with f32 accumulation).
            let (lhs_val, rhs_val, out_dtype) =
                if x4.dtype == Dtype::F32 && k.val.dtype == Dtype::F32 {
                    if let Some(low) = crate::ir::trace::active_autocast() {
                        if matches!(low, Dtype::BF16 | Dtype::F16) {
                            (
                                tr.graph.convert(&x4, low),
                                tr.graph.convert(&k.val, low),
                                Dtype::F32,
                            )
                        } else {
                            (x4, k.val.clone(), Dtype::F32)
                        }
                    } else {
                        (x4, k.val.clone(), Dtype::F32)
                    }
                } else {
                    (x4, k.val.clone(), x.val.dtype)
                };

            let op = OpKind::Conv {
                stride: stride.to_vec(),
                pad: pad.to_vec(),
                lhs_dilation: vec![1; d],
                rhs_dilation: vec![1; d],
                feature_group_count: groups,
                precision: crate::ir::trace::active_precision(),
            };
            let mut batch_out_shape = vec![b];
            batch_out_shape.extend_from_slice(&spatial_out);
            batch_out_shape.push(co);
            let val = tr
                .graph
                .emit(op, vec![lhs_val.id, rhs_val.id], batch_out_shape, out_dtype);
            if has_explicit_batch {
                Ok(BVal {
                    val,
                    bdims: x.bdims,
                })
            } else {
                let mut unbatched = spatial_out;
                unbatched.push(co);
                let val = tr.graph.reshape(&val, unbatched);
                Ok(BVal { val, bdims: 0 })
            }
        })
    }

    /// 1D max pooling on `[L, C]` or `[B, L, C]`. Differentiable and `vmap`-safe.
    pub fn max_pool1d(&self, window: usize, stride: usize, pad: (i64, i64)) -> Self {
        self.pool1d_via_2d(true, window, stride, pad)
    }

    /// 1D average pooling on `[L, C]` or `[B, L, C]`. Differentiable and `vmap`-safe.
    pub fn avg_pool1d(&self, window: usize, stride: usize, pad: (i64, i64)) -> Self {
        self.pool1d_via_2d(false, window, stride, pad)
    }

    fn pool1d_via_2d(&self, is_max: bool, window: usize, stride: usize, pad: (i64, i64)) -> Self {
        let shape = self.shape();
        let (x4, w_axis) = match shape.as_slice() {
            [l, c] => (self.reshape(&[*l, 1, *c]), 1usize),
            [b, l, c] => (self.reshape(&[*b, *l, 1, *c]), 2usize),
            _ => {
                return Self::from_error(Error::msg(format!(
                    "pool1d expects [L, C] or [B, L, C], got {:?}",
                    shape
                )));
            }
        };
        let pooled = if is_max {
            x4.max_pool2d([window, 1], [stride, 1], [pad, (0, 0)])
        } else {
            x4.avg_pool2d([window, 1], [stride, 1], [pad, (0, 0)])
        };
        pooled.squeeze(w_axis)
    }

    pub fn max_pool2d(&self, window: [usize; 2], stride: [usize; 2], pad: [(i64, i64); 2]) -> Self {
        self.pool2d("maximum", f64::NEG_INFINITY, window, stride, pad, false)
    }

    pub fn avg_pool2d(&self, window: [usize; 2], stride: [usize; 2], pad: [(i64, i64); 2]) -> Self {
        self.pool2d("add", 0.0, window, stride, pad, true)
    }

    /// Adaptive 2D average pooling on `[H, W, C]` or `[B, H, W, C]` to target spatial size `(out_h, out_w)`.
    pub fn adaptive_avg_pool2d(&self, out_h: usize, out_w: usize) -> Self {
        if out_h == 0 || out_w == 0 {
            return Self::from_error(Error::msg(
                "adaptive_avg_pool2d output dims must be positive",
            ));
        }
        let shape = self.shape();
        let (has_batch, b, ih, iw, c) = match shape.as_slice() {
            [h, w, c] => (false, 1, *h, *w, *c),
            [b, h, w, c] => (true, *b, *h, *w, *c),
            _ => {
                return Self::from_error(Error::msg(format!(
                    "adaptive_avg_pool2d expects [H, W, C] or [B, H, W, C], got {:?}",
                    shape
                )));
            }
        };
        if out_h == 1 && out_w == 1 {
            let x4 = if has_batch {
                self.clone()
            } else {
                self.reshape(&[1, ih, iw, c])
            };
            let pooled = x4.mean_axes(&[1, 2]).reshape(&[b, 1, 1, c]);
            return if has_batch {
                pooled
            } else {
                pooled.reshape(&[1, 1, c])
            };
        }
        if ih % out_h == 0 && iw % out_w == 0 {
            let kh = ih / out_h;
            let kw = iw / out_w;
            return self.avg_pool2d([kh, kw], [kh, kw], [(0, 0), (0, 0)]);
        }
        // General adaptive average pooling via separable bin-averaging matrices.
        let dtype = self.dtype();
        let rw = adaptive_avg_matrix(out_h, ih, dtype);
        let cw = adaptive_avg_matrix(out_w, iw, dtype);
        let x4 = if has_batch {
            self.clone()
        } else {
            self.reshape(&[1, ih, iw, c])
        };
        // [B, ih, iw*C] -> [B, out_h, iw, C]
        let a = rw
            .matmul(&x4.reshape(&[b, ih, iw * c]))
            .reshape(&[b, out_h, iw, c]);
        // [B, out_h, iw, C] -> permute [0, 2, 1, 3] -> [B, iw, out_h*C] -> matmul cw -> [B, out_w, out_h, C]
        let b_out = cw
            .matmul(&a.permute(&[0, 2, 1, 3]).reshape(&[b, iw, out_h * c]))
            .reshape(&[b, out_w, out_h, c])
            .permute(&[0, 2, 1, 3]);
        if has_batch {
            b_out
        } else {
            b_out.reshape(&[out_h, out_w, c])
        }
    }

    /// Nearest-neighbor 2D upsampling / resize on `[H, W]`, `[H, W, C]`, or `[B, H, W, C]`.
    /// Differentiable via gather/scatter.
    pub fn upsample_nearest(&self, out_h: usize, out_w: usize) -> Self {
        if out_h == 0 || out_w == 0 {
            return Self::from_error(Error::msg("upsample_nearest output dims must be positive"));
        }
        let shape = self.shape();
        let (rank, b, ih, iw, c) = match shape.as_slice() {
            [h, w] => (2, 1, *h, *w, 1),
            [h, w, c] => (3, 1, *h, *w, *c),
            [b, h, w, c] => (4, *b, *h, *w, *c),
            _ => {
                return Self::from_error(Error::msg(format!(
                    "upsample_nearest expects [H, W], [H, W, C], or [B, H, W, C], got {:?}",
                    shape
                )));
            }
        };
        let h_idx: Vec<i64> = (0..out_h).map(|i| ((i * ih) / out_h) as i64).collect();
        let w_idx: Vec<i64> = (0..out_w).map(|j| ((j * iw) / out_w) as i64).collect();
        let h_t = Tensor::from_i64(&h_idx, &[out_h]);
        let w_t = Tensor::from_i64(&w_idx, &[out_w]);
        let x4 = self.reshape(&[b, ih, iw, c]);
        let y = x4
            .permute(&[1, 0, 2, 3])
            .take(&h_t)
            .permute(&[2, 1, 0, 3])
            .take(&w_t)
            .permute(&[1, 2, 0, 3]);
        match rank {
            2 => y.reshape(&[out_h, out_w]),
            3 => y.reshape(&[out_h, out_w, c]),
            _ => y,
        }
    }

    fn pool2d(
        &self,
        reducer: &str,
        init_val: f64,
        window: [usize; 2],
        stride: [usize; 2],
        pad: [(i64, i64); 2],
        average: bool,
    ) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let x = tr.lift(self)?;
            let per = per_shape(&x);
            let (has_batch, b, h, w, c) = match (x.bdims, per.as_slice()) {
                (0, &[h, w, c]) => (false, 1, h, w, c),
                (0, &[b, h, w, c]) => (true, b, h, w, c),
                (1, &[h, w, c]) => (true, x.val.shape[0], h, w, c),
                _ => {
                    return Err(Error::msg(format!(
                        "pool2d expects [h, w, c] or [b, h, w, c], got {:?}",
                        per
                    )));
                }
            };
            let oh = ((h as i64 + pad[0].0 + pad[0].1 - window[0] as i64) / stride[0] as i64 + 1)
                as usize;
            let ow = ((w as i64 + pad[1].0 + pad[1].1 - window[1] as i64) / stride[1] as i64 + 1)
                as usize;
            let x4 = if has_batch {
                x.val.clone()
            } else {
                tr.graph.reshape(&x.val, vec![1, h, w, c])
            };
            let init = tr.graph.constant(init_val, x.val.dtype);
            let pooled = tr.graph.emit(
                OpKind::ReduceWindow {
                    reducer: reducer.to_string(),
                    window: vec![1, window[0], window[1], 1],
                    stride: vec![1, stride[0], stride[1], 1],
                    pad: vec![(0, 0), pad[0], pad[1], (0, 0)],
                },
                vec![x4.id, init.id],
                vec![b, oh, ow, c],
                x.val.dtype,
            );
            let pooled = if average {
                let area = tr
                    .graph
                    .constant((window[0] * window[1]) as f64, x.val.dtype);
                tr.graph.ewise("divide", pooled, area)?
            } else {
                pooled
            };
            let out = if has_batch {
                pooled
            } else {
                tr.graph.reshape(&pooled, vec![oh, ow, c])
            };
            Ok(BVal {
                val: out,
                bdims: x.bdims,
            })
        })
    }

    /// Differentiable bilinear image resize on `[h, w]` or `[h, w, c]`.
    pub fn resize_bilinear(&self, out_h: usize, out_w: usize) -> Self {
        let eng = match find_engine(&[self]) {
            Ok(e) => e,
            Err(e) => return Self::from_error(e),
        };
        trace_or_eager(eng.as_ref(), |tr| {
            let v = tr.lift(self)?;
            if v.bdims != 0 {
                return Err(Error::msg(
                    "resize_bilinear inside vmap isn't supported yet",
                ));
            }
            if out_h == 0 || out_w == 0 {
                return Err(Error::msg("resize dimensions must be positive"));
            }
            let shape = v.val.shape.clone();
            let (ih, iw, c) = match *shape.as_slice() {
                [h, w] => (h, w, 1),
                [h, w, c] => (h, w, c),
                _ => {
                    return Err(Error::msg(format!(
                        "resize_bilinear expects [h, w] or [h, w, c], got {:?}",
                        shape
                    )));
                }
            };
            let dtype = v.val.dtype;
            let rw = interp_matrix(&mut tr.graph, out_h, ih, dtype);
            let cw = interp_matrix(&mut tr.graph, out_w, iw, dtype);
            let x0 = tr.graph.reshape(&v.val, vec![ih, iw * c]);
            let a = tr.graph.dot(&rw, &x0, vec![], vec![], vec![1], vec![0]);
            let a2 = tr.graph.reshape(&a, vec![out_h, iw, c]);
            let a3 = tr.graph.emit(
                OpKind::Transpose(vec![1, 0, 2]),
                vec![a2.id],
                vec![iw, out_h, c],
                dtype,
            );
            let a4 = tr.graph.reshape(&a3, vec![iw, out_h * c]);
            let b = tr.graph.dot(&cw, &a4, vec![], vec![], vec![1], vec![0]);
            let b2 = tr.graph.reshape(&b, vec![out_w, out_h, c]);
            let b3 = tr.graph.emit(
                OpKind::Transpose(vec![1, 0, 2]),
                vec![b2.id],
                vec![out_h, out_w, c],
                dtype,
            );
            let out = if shape.len() == 3 {
                b3
            } else {
                tr.graph.reshape(&b3, vec![out_h, out_w])
            };
            Ok(BVal { val: out, bdims: 0 })
        })
    }

    /// Crop an image tensor `[h, w]` or `[h, w, c]`.
    pub fn crop(&self, top: usize, left: usize, h: usize, w: usize) -> Self {
        self.slice_axis(0, top, top + h)
            .slice_axis(1, left, left + w)
    }
}

fn interp_matrix(
    graph: &mut crate::ir::graph::Graph,
    out_n: usize,
    in_n: usize,
    dtype: Dtype,
) -> Val {
    let mut vals = vec![0.0f64; out_n * in_n];
    for i in 0..out_n {
        let src = ((i as f64 + 0.5) * in_n as f64 / out_n as f64 - 0.5).max(0.0);
        let i0 = (src.floor() as usize).min(in_n - 1);
        let i1 = (i0 + 1).min(in_n - 1);
        let f = src - i0 as f64;
        vals[i * in_n + i0] += 1.0 - f;
        vals[i * in_n + i1] += f;
    }
    graph.emit(OpKind::DenseConst(vals), vec![], vec![out_n, in_n], dtype)
}

fn adaptive_avg_matrix(out_n: usize, in_n: usize, dtype: Dtype) -> Tensor {
    let mut vals = vec![0.0f32; out_n * in_n];
    for i in 0..out_n {
        let start = (i * in_n) / out_n;
        let end = ((i + 1) * in_n).div_ceil(out_n).min(in_n);
        let len = (end - start).max(1) as f32;
        for j in start..end {
            vals[i * in_n + j] = 1.0 / len;
        }
    }
    let t = Tensor::from_f32(&vals, &[out_n, in_n]);
    if dtype != Dtype::F32 {
        t.to_dtype(dtype)
    } else {
        t
    }
}
