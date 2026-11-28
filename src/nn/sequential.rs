use std::fmt;
use std::rc::Rc;

use crate::error::Result;
use crate::module::Module;
use crate::nn::{
    Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, Embedding, GroupNorm, LayerNorm,
    Linear, LoraLinear, RmsNorm,
};
use crate::tensor::Tensor;

/// Unified forward-pass trait for unary neural network layers (PyTorch / Flax style).
///
/// Implemented by built-in layers (`Linear`, `LayerNorm`, `RmsNorm`, `GroupNorm`, `Embedding`,
/// `Conv1d`/`2d`/`3d`, `ConvTranspose1d`/`2d`, `Sequential`) as well as any custom `#[module]`
/// struct you want to compose inside [`Sequential`].
pub trait Layer {
    fn forward(&self, x: &Tensor) -> Tensor;
}

impl Layer for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        Linear::forward(self, x)
    }
}

impl Layer for LoraLinear {
    fn forward(&self, x: &Tensor) -> Tensor {
        LoraLinear::forward(self, x)
    }
}

impl Layer for LayerNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        LayerNorm::forward(self, x)
    }
}

impl Layer for RmsNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        RmsNorm::forward(self, x)
    }
}

impl Layer for GroupNorm {
    fn forward(&self, x: &Tensor) -> Tensor {
        GroupNorm::forward(self, x)
    }
}

impl Layer for Embedding {
    fn forward(&self, x: &Tensor) -> Tensor {
        Embedding::forward(self, x)
    }
}

impl Layer for Conv1d {
    fn forward(&self, x: &Tensor) -> Tensor {
        Conv1d::forward(self, x)
    }
}

impl Layer for Conv2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        Conv2d::forward(self, x)
    }
}

impl Layer for Conv3d {
    fn forward(&self, x: &Tensor) -> Tensor {
        Conv3d::forward(self, x)
    }
}

impl Layer for ConvTranspose1d {
    fn forward(&self, x: &Tensor) -> Tensor {
        ConvTranspose1d::forward(self, x)
    }
}

impl Layer for ConvTranspose2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        ConvTranspose2d::forward(self, x)
    }
}

trait DynLayer {
    fn forward_dyn(&self, x: &Tensor) -> Tensor;
    fn flatten_dyn(&self, out: &mut Vec<Tensor>);
    fn flatten_named_dyn(&self, prefix: &str, out: &mut Vec<(String, Tensor)>);
    fn unflatten_dyn(&self, leaves: &mut std::slice::Iter<'_, Tensor>)
    -> Result<Box<dyn DynLayer>>;
    fn clone_dyn(&self) -> Box<dyn DynLayer>;
}

struct ModuleLayer<L>(L);

impl<L> DynLayer for ModuleLayer<L>
where
    L: Layer + Module + Clone + 'static,
{
    fn forward_dyn(&self, x: &Tensor) -> Tensor {
        self.0.forward(x)
    }

    fn flatten_dyn(&self, out: &mut Vec<Tensor>) {
        self.0.flatten(out);
    }

    fn flatten_named_dyn(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        self.0.flatten_named(prefix, out);
    }

    fn unflatten_dyn(
        &self,
        leaves: &mut std::slice::Iter<'_, Tensor>,
    ) -> Result<Box<dyn DynLayer>> {
        let next = self.0.unflatten(leaves)?;
        Ok(Box::new(ModuleLayer(next)))
    }

    fn clone_dyn(&self) -> Box<dyn DynLayer> {
        Box::new(ModuleLayer(self.0.clone()))
    }
}

struct FnLayer(Rc<dyn Fn(&Tensor) -> Tensor>);

impl DynLayer for FnLayer {
    fn forward_dyn(&self, x: &Tensor) -> Tensor {
        (self.0)(x)
    }

    fn flatten_dyn(&self, _out: &mut Vec<Tensor>) {}

    fn flatten_named_dyn(&self, _prefix: &str, _out: &mut Vec<(String, Tensor)>) {}

    fn unflatten_dyn(
        &self,
        _leaves: &mut std::slice::Iter<'_, Tensor>,
    ) -> Result<Box<dyn DynLayer>> {
        Ok(self.clone_dyn())
    }

    fn clone_dyn(&self) -> Box<dyn DynLayer> {
        Box::new(FnLayer(Rc::clone(&self.0)))
    }
}

struct ResidualLayer(Box<dyn DynLayer>);

impl DynLayer for ResidualLayer {
    fn forward_dyn(&self, x: &Tensor) -> Tensor {
        x + self.0.forward_dyn(x)
    }

    fn flatten_dyn(&self, out: &mut Vec<Tensor>) {
        self.0.flatten_dyn(out);
    }

    fn flatten_named_dyn(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        self.0.flatten_named_dyn(prefix, out);
    }

    fn unflatten_dyn(
        &self,
        leaves: &mut std::slice::Iter<'_, Tensor>,
    ) -> Result<Box<dyn DynLayer>> {
        Ok(Box::new(ResidualLayer(self.0.unflatten_dyn(leaves)?)))
    }

    fn clone_dyn(&self) -> Box<dyn DynLayer> {
        Box::new(ResidualLayer(self.0.clone_dyn()))
    }
}

/// Zero-boilerplate sequential layer container (PyTorch `nn.Sequential` + Flax functional feel).
///
/// Implements [`Module`] and [`Layer`] directly with no nested generic tuple types, so it works
/// inside `jit`, `grad`, `value_and_grad`, `vmap`, `pmap`, `AdamW`, `.save()`, and `.export_onnx()`.
///
/// ```no_run
/// use jacobi::prelude::*;
///
/// let mlp = Sequential::new()
///     .add(Linear::new(784, 256))
///     .add_fn(|x| x.gelu())
///     .add(LayerNorm::new(256))
///     .add(Linear::new(256, 10));
/// ```
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn DynLayer>>,
}

impl fmt::Debug for Sequential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sequential")
            .field("num_layers", &self.layers.len())
            .field("num_params", &self.num_params())
            .finish()
    }
}

impl Clone for Sequential {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.iter().map(|l| l.clone_dyn()).collect(),
        }
    }
}

impl Sequential {
    /// Create an empty `Sequential` container.
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Append a trainable [`Layer`] + [`Module`] (builder style).
    #[allow(clippy::should_implement_trait)]
    pub fn add<L: Layer + Module + Clone + 'static>(mut self, layer: L) -> Self {
        self.push(layer);
        self
    }

    /// Append a trainable [`Layer`] + [`Module`] in place (useful inside `for` loops).
    pub fn push<L: Layer + Module + Clone + 'static>(&mut self, layer: L) {
        self.layers.push(Box::new(ModuleLayer(layer)));
    }

    /// Append a stateless activation or tensor transform closure such as `|x| x.gelu()`.
    pub fn add_fn<F: Fn(&Tensor) -> Tensor + 'static>(mut self, f: F) -> Self {
        self.push_fn(f);
        self
    }

    /// Append a stateless closure in place.
    pub fn push_fn<F: Fn(&Tensor) -> Tensor + 'static>(&mut self, f: F) {
        self.layers.push(Box::new(FnLayer(Rc::new(f))));
    }

    /// Append a residual skip-connected block computing `x + layer.forward(x)`.
    pub fn add_residual<L: Layer + Module + Clone + 'static>(mut self, layer: L) -> Self {
        self.push_residual(layer);
        self
    }

    /// Append a residual skip-connected block in place.
    pub fn push_residual<L: Layer + Module + Clone + 'static>(&mut self, layer: L) {
        self.layers
            .push(Box::new(ResidualLayer(Box::new(ModuleLayer(layer)))));
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Run all layers in order on `x`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mut cur = x.clone();
        for layer in &self.layers {
            cur = layer.forward_dyn(&cur);
        }
        cur
    }
}

impl Layer for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor {
        Sequential::forward(self, x)
    }
}

impl Module for Sequential {
    fn flatten(&self, out: &mut Vec<Tensor>) {
        for layer in &self.layers {
            layer.flatten_dyn(out);
        }
    }

    fn flatten_named(&self, prefix: &str, out: &mut Vec<(String, Tensor)>) {
        for (i, layer) in self.layers.iter().enumerate() {
            let p = if prefix.is_empty() {
                i.to_string()
            } else {
                format!("{}.{}", prefix, i)
            };
            layer.flatten_named_dyn(&p, out);
        }
    }

    fn unflatten(&self, leaves: &mut std::slice::Iter<'_, Tensor>) -> Result<Self> {
        let mut next = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            next.push(layer.unflatten_dyn(leaves)?);
        }
        Ok(Self { layers: next })
    }
}
