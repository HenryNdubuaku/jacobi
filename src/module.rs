use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// Core trait for differentiable models, optimizer states, tensors, and composite containers.
///
/// Apply `#[module]` to any Rust struct to implement `Module` automatically.
/// Primitive config fields (`usize`, `f64`, `bool`, `String`, tuples/arrays of primitives)
/// are passed through with zero tensor leaves automatically.
pub trait Module: Sized {
    fn flatten(&self, out: &mut Vec<Tensor>);

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        let mut leaves = Vec::new();
        self.flatten(&mut leaves);
        for (i, t) in leaves.into_iter().enumerate() {
            let key = if prefix.is_empty() {
                i.to_string()
            } else {
                format!("{}.{}", prefix, i)
            };
            out.push((key, t));
        }
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self>;

    /// Apply a function to every tensor parameter in this module.
    fn map(&self, f: impl FnMut(&Tensor) -> Tensor) -> Self {
        module_map(self, f)
    }

    /// Combine corresponding tensor leaves of two modules with matching structure.
    fn zip_map(&self, other: &Self, f: impl FnMut(&Tensor, &Tensor) -> Tensor) -> Result<Self> {
        module_zip_map(self, other, f)
    }

    /// Total number of scalar parameters across all tensors in this module.
    fn num_params(&self) -> usize {
        leaves(self).iter().map(|t| t.numel()).sum()
    }

    /// Vanilla SGD parameter update: `self - lr * grads`.
    fn update(&self, grads: &Self, lr: f64) -> Self {
        self.zip_map(grads, |w, g| w - g * lr)
            .expect("grads structure matches module")
    }

    /// In-place vanilla SGD parameter update: `*self = self - lr * grads`.
    fn update_in_place(&mut self, grads: &Self, lr: f64) {
        *self = self.update(grads, lr);
    }

    /// Return a module of the same structure with every tensor zeroed.
    fn zeros_like(&self) -> Self {
        self.map(|t| t.zeros_like())
    }

    /// Cast all floating-point tensors in this module to `dtype` (leaves integer/bool tensors untouched).
    fn to_dtype(&self, dtype: crate::ir::graph::Dtype) -> Self {
        self.map(|t| {
            if t.dtype().is_float() {
                t.to_dtype(dtype)
            } else {
                t.clone()
            }
        })
    }

    /// Cast all floating-point tensors in this module to `bf16` (for BF16 mixed-precision training/inference).
    fn to_bf16(&self) -> Self {
        self.to_dtype(crate::ir::graph::Dtype::BF16)
    }

    /// Cast all floating-point tensors in this module to `f16`.
    fn to_f16(&self) -> Self {
        self.to_dtype(crate::ir::graph::Dtype::F16)
    }

    /// Cast all floating-point tensors in this module to `f32`.
    fn to_f32(&self) -> Self {
        self.to_dtype(crate::ir::graph::Dtype::F32)
    }

    /// Save all named parameters to a `.safetensors` file.
    fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::io::safetensors::save(self, path)
    }

    /// Load matching named parameters from a `.safetensors` file into a new instance of this module.
    fn load(&self, path: impl AsRef<Path>) -> Result<Self> {
        crate::io::safetensors::load_into(self, path)
    }

    /// Export this module's forward pass as standalone StableHLO `.mlir` with baked weights.
    fn export<I: Module, O: Module>(
        &self,
        example_input: &I,
        forward: impl Fn(&Self, I) -> O,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        crate::io::export::export_mlir(self, example_input, forward, path)
    }

    /// Export this module's forward pass as a binary `.onnx` model (ONNX IR v9, Opset 18).
    fn export_onnx<I: Module, O: Module>(
        &self,
        example_input: &I,
        forward: impl Fn(&Self, I) -> O,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        crate::io::onnx::export_onnx(self, example_input, forward, path)
    }
}

impl Module for Tensor {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        out.push(self.clone());
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        let key = if prefix.is_empty() {
            "tensor".to_string()
        } else {
            prefix.to_string()
        };
        out.push((key, self.clone()));
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        leaves
            .next()
            .cloned()
            .ok_or_else(|| Error::msg("Module unflatten: not enough tensor leaves"))
    }
}

macro_rules! impl_static_module {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl Module for $ty {
                fn flatten(&self, _out: &mut Vec<Tensor>) {}
                fn flatten_named(&self, _prefix: &str, _out: &mut Vec<(String, Tensor)>) {}
                fn unflatten(&self, _leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
                    Ok(self.clone())
                }
            }
        )+
    };
}

impl_static_module!(
    (),
    bool,
    usize,
    isize,
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
    f32,
    f64,
    String,
    &'static str,
);

impl<T: Module> Module for Option<T> {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        if let Some(inner) = self {
            inner.flatten(out);
        }
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        if let Some(inner) = self {
            inner.flatten_named(prefix, out);
        }
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        match self {
            Some(inner) => Ok(Some(inner.unflatten(leaves)?)),
            None => Ok(None),
        }
    }
}

impl<T: Module> Module for Vec<T> {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        for item in self {
            item.flatten(out);
        }
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        for (i, item) in self.iter().enumerate() {
            let key = if prefix.is_empty() {
                i.to_string()
            } else {
                format!("{}.{}", prefix, i)
            };
            item.flatten_named(&key, out);
        }
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        let mut out = Vec::with_capacity(self.len());
        for item in self {
            out.push(item.unflatten(leaves)?);
        }
        Ok(out)
    }
}

impl<T: Module, const N: usize> Module for [T; N] {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        for item in self {
            item.flatten(out);
        }
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        for (i, item) in self.iter().enumerate() {
            let key = if prefix.is_empty() {
                i.to_string()
            } else {
                format!("{}.{}", prefix, i)
            };
            item.flatten_named(&key, out);
        }
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        let mut items = Vec::with_capacity(N);
        for item in self {
            items.push(item.unflatten(leaves)?);
        }
        items
            .try_into()
            .map_err(|_| Error::msg("Module array length mismatch"))
    }
}

impl<T: Module> Module for BTreeMap<String, T> {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        for v in self.values() {
            v.flatten(out);
        }
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        for (k, v) in self {
            let key = if prefix.is_empty() {
                k.clone()
            } else {
                format!("{}.{}", prefix, k)
            };
            v.flatten_named(&key, out);
        }
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        let mut out = BTreeMap::new();
        for (k, v) in self {
            out.insert(k.clone(), v.unflatten(leaves)?);
        }
        Ok(out)
    }
}

macro_rules! impl_module_tuple {
    ($(($($name:ident : $idx:tt),+)),+ $(,)?) => {
        $(
            impl<$($name: Module),+> Module for ($($name,)+) {
                fn flatten(&self, out: &mut Vec<Tensor>) {
                    $(self.$idx.flatten(out);)+
                }

                fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
                    $(
                        let key = if prefix.is_empty() {
                            stringify!($idx).to_string()
                        } else {
                            format!("{}.{}", prefix, stringify!($idx))
                        };
                        self.$idx.flatten_named(&key, out);
                    )+
                }

                fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
                    Ok(($(self.$idx.unflatten(leaves)?,)+))
                }
            }
        )+
    };
}

impl_module_tuple!(
    (A: 0),
    (A: 0, B: 1),
    (A: 0, B: 1, C: 2),
    (A: 0, B: 1, C: 2, D: 3),
    (A: 0, B: 1, C: 2, D: 3, E: 4),
    (A: 0, B: 1, C: 2, D: 3, E: 4, F: 5),
);

pub fn leaves<M: Module>(m: &M) -> Vec<Tensor> {
    let mut out = Vec::new();
    m.flatten(&mut out);
    out
}

pub fn named_leaves<M: Module>(m: &M) -> Vec<(String, Tensor)> {
    let mut out = Vec::new();
    m.flatten_named("", &mut out);
    out
}

pub fn unflatten<M: Module>(template: &M, leaves: &[Tensor]) -> Result<M> {
    let mut iter = leaves.iter();
    let res = template.unflatten(&mut iter)?;
    if iter.next().is_some() {
        return Err(Error::msg("Module unflatten: extra leaves remaining"));
    }
    Ok(res)
}

pub fn module_map<M: Module>(m: &M, f: impl FnMut(&Tensor) -> Tensor) -> M {
    let ls = leaves(m);
    let mapped: Vec<Tensor> = ls.iter().map(f).collect();
    unflatten(m, &mapped).expect("module_map preserves structure")
}

pub fn module_zip_map<M: Module>(
    a: &M,
    b: &M,
    mut f: impl FnMut(&Tensor, &Tensor) -> Tensor,
) -> Result<M> {
    let la = leaves(a);
    let lb = leaves(b);
    if la.len() != lb.len() {
        return Err(Error::msg(format!(
            "Module structure mismatch: {} vs {} tensor leaves",
            la.len(),
            lb.len()
        )));
    }
    let mapped: Vec<Tensor> = la.iter().zip(&lb).map(|(x, y)| f(x, y)).collect();
    unflatten(a, &mapped)
}
