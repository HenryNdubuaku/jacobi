//! Pytree / parameter-tree traversal via the [`crate::module::Module`] trait and flattening utilities.
//!
//! Derive [`crate::module::Module`] (or annotate a struct with `#[module]`) so neural network parameters,
//! optimizer states, and custom containers can be traced through [`crate::jit`], differentiated
//! with [`crate::grad`], and serialized to safetensors.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::tensor::Tensor;

/// A pytree of [`Tensor`] leaves with static metadata preserved across flatten/unflatten.
pub trait Module: Sized {
    /// Appends every [`Tensor`] leaf in deterministic traversal order into `out`.
    fn flatten(&self, out: &mut Vec<Tensor>);

    /// Appends `(name, tensor)` pairs with dot-separated paths prefixed by `prefix`.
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

    /// Reconstructs a `Self` with the same structure using tensors consumed from `leaves`.
    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self>;

    /// Applies `f` to every tensor leaf, returning a new module with the same structure.
    fn map(&self, f: impl FnMut(&Tensor) -> Tensor) -> Self {
        module_map(self, f)
    }

    /// Applies `f` pairwise across leaves of `self` and `other`.
    fn zip_map(&self, other: &Self, f: impl FnMut(&Tensor, &Tensor) -> Tensor) -> Result<Self> {
        module_zip_map(self, other, f)
    }

    /// Returns the total scalar element count across all tensor leaves.
    fn num_params(&self) -> usize {
        leaves(self).iter().map(|t| t.numel()).sum()
    }

    /// Returns a copy updated by one SGD step: `w - lr * g`.
    fn update(&self, grads: &Self, lr: f64) -> Self {
        self.zip_map(grads, |w, g| w - g * lr)
            .expect("grads structure matches module")
    }

    /// Updates `self` in place by one SGD step: `w -= lr * g`.
    fn update_in_place(&mut self, grads: &Self, lr: f64) {
        *self = self.update(grads, lr);
    }

    /// Returns a module with the same structure whose leaves are zero-filled.
    fn zeros_like(&self) -> Self {
        self.map(|t| t.zeros_like())
    }

    /// Casts all floating-point leaves to `dtype`, leaving integer/boolean leaves unchanged.
    fn to_dtype(&self, dtype: crate::ir::graph::Dtype) -> Self {
        self.map(|t| {
            if t.dtype().is_float() {
                t.to_dtype(dtype)
            } else {
                t.clone()
            }
        })
    }

    /// Casts all floating-point leaves to `BF16`.
    fn to_bf16(&self) -> Self {
        self.to_dtype(crate::ir::graph::Dtype::BF16)
    }

    /// Casts all floating-point leaves to `F16`.
    fn to_f16(&self) -> Self {
        self.to_dtype(crate::ir::graph::Dtype::F16)
    }

    /// Casts all floating-point leaves to `F32`.
    fn to_f32(&self) -> Self {
        self.to_dtype(crate::ir::graph::Dtype::F32)
    }

    /// Copies all tensor leaves of `self` to `device_idx` on the same engine.
    fn to_device(&self, device_idx: usize) -> Result<Self> {
        to_device(self, device_idx)
    }

    /// Saves all named tensor leaves to a `.safetensors` file at `path`.
    fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::io::safetensors::save(self, path)
    }

    /// Loads matching named leaves from a `.safetensors` file at `path`.
    fn load(&self, path: impl AsRef<Path>) -> Result<Self> {
        crate::io::safetensors::load_into(self, path)
    }

    /// Traces `forward` with `example_input` and exports StableHLO MLIR to `path`.
    fn export<I: Module, O: Module>(
        &self,
        example_input: &I,
        forward: impl Fn(&Self, I) -> O,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        crate::io::export::export_mlir(self, example_input, forward, path)
    }

    /// Traces `forward` with `example_input` and exports an ONNX model to `path`.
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
    (A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6),
    (A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7),
);

impl<T> Module for std::marker::PhantomData<T> {
    fn flatten(&self, _out: &mut Vec<Tensor>) {}

    fn flatten_named(&self, _prefix: &str, _out: &mut Vec<(String, Tensor)>) {}

    fn unflatten(&self, _leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        Ok(std::marker::PhantomData)
    }
}

/// Collects all [`Tensor`] leaves of `m` in traversal order.
pub fn leaves<M: Module>(m: &M) -> Vec<Tensor> {
    let mut out = Vec::new();
    m.flatten(&mut out);
    out
}

/// Collects all `(name, tensor)` leaves of `m` with dot-separated hierarchical keys.
pub fn named_leaves<M: Module>(m: &M) -> Vec<(String, Tensor)> {
    let mut out = Vec::new();
    m.flatten_named("", &mut out);
    out
}

/// Reconstructs a module matching `template`'s structure from an exact slice of `leaves`.
pub fn unflatten<M: Module>(template: &M, leaves: &[Tensor]) -> Result<M> {
    let mut iter = leaves.iter();
    let res = template.unflatten(&mut iter)?;
    if iter.next().is_some() {
        return Err(Error::msg("Module unflatten: extra leaves remaining"));
    }
    Ok(res)
}

/// Maps `f` over every tensor leaf in `m`, preserving module structure.
pub fn module_map<M: Module>(m: &M, f: impl FnMut(&Tensor) -> Tensor) -> M {
    let ls = leaves(m);
    let mapped: Vec<Tensor> = ls.iter().map(f).collect();
    unflatten(m, &mapped).expect("module_map preserves structure")
}

/// Maps `f` pairwise across corresponding leaves of `a` and `b`.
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

/// Moves every tensor leaf of `m` to device `device_idx`, preserving module structure.
pub fn to_device<M: Module>(m: &M, device_idx: usize) -> Result<M> {
    let ls = leaves(m);
    let mut moved = Vec::with_capacity(ls.len());
    for t in &ls {
        moved.push(t.to_device(device_idx)?);
    }
    unflatten(m, &moved)
}

/// Inverse mapping returned by [`ravel_module`] that unpacks a flat 1D vector back into `M`.
pub struct Unravel<M> {
    template: M,
    shapes: Vec<Vec<usize>>,
    dtypes: Vec<crate::ir::graph::Dtype>,
    offsets: Vec<(usize, usize)>,
    total_len: usize,
}

impl<M: Module> Unravel<M> {
    /// Total number of elements in the flattened 1D parameter vector.
    pub fn len(&self) -> usize {
        self.total_len
    }

    /// Returns `true` if the flattened parameter vector has zero elements.
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    /// Slices, reshapes, and casts `flat` back into the original `M` structure.
    pub fn unravel(&self, flat: &Tensor) -> Result<M> {
        let fshape = flat.shape();
        if fshape.len() != 1 || fshape[0] != self.total_len {
            return Err(Error::msg(format!(
                "unravel expects 1D tensor of length {}, got shape {:?}",
                self.total_len, fshape
            )));
        }
        let mut restored = Vec::with_capacity(self.shapes.len());
        for ((&(start, end), shape), &dtype) in
            self.offsets.iter().zip(&self.shapes).zip(&self.dtypes)
        {
            let slice = flat.slice_axis(0, start, end).reshape(shape);
            let leaf = if slice.dtype() != dtype {
                slice.to_dtype(dtype)
            } else {
                slice
            };
            restored.push(leaf);
        }
        unflatten(&self.template, &restored)
    }
}

/// Concatenates all tensor leaves of `m` into a single 1D [`Tensor`] paired with an [`Unravel`]
/// decoder to restore the original shapes and dtypes.
pub fn ravel_module<M: Module>(m: &M) -> (Tensor, Unravel<M>) {
    let ls = leaves(m);
    let template = module_map(m, |t| t.clone());
    if ls.is_empty() {
        return (
            Tensor::zeros(&[0]),
            Unravel {
                template,
                shapes: vec![],
                dtypes: vec![],
                offsets: vec![],
                total_len: 0,
            },
        );
    }
    let first_dtype = ls[0].dtype();
    let uniform_dtype = ls.iter().all(|t| t.dtype() == first_dtype);
    let pack_dtype = if uniform_dtype {
        first_dtype
    } else {
        crate::ir::graph::Dtype::F32
    };
    let mut shapes = Vec::with_capacity(ls.len());
    let mut dtypes = Vec::with_capacity(ls.len());
    let mut offsets = Vec::with_capacity(ls.len());
    let mut flat_parts = Vec::with_capacity(ls.len());
    let mut cursor = 0usize;
    for t in &ls {
        let shape = t.shape();
        let n: usize = shape.iter().product::<usize>().max(1);
        let dtype = t.dtype();
        let flat = if dtype != pack_dtype {
            t.to_dtype(pack_dtype).reshape(&[n])
        } else {
            t.reshape(&[n])
        };
        shapes.push(shape);
        dtypes.push(dtype);
        offsets.push((cursor, cursor + n));
        flat_parts.push(flat);
        cursor += n;
    }
    let refs: Vec<&Tensor> = flat_parts.iter().collect();
    let packed = if refs.len() == 1 {
        flat_parts.pop().unwrap()
    } else {
        Tensor::concat(&refs, 0)
    };
    (
        packed,
        Unravel {
            template,
            shapes,
            dtypes,
            offsets,
            total_len: cursor,
        },
    )
}
