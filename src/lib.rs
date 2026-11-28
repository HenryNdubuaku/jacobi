//! # Jacobi
//!
//! A minimalist machine learning framework for Rust with PyTorch-style ergonomics,
//! compiled to CPUs, GPUs (NVIDIA CUDA, Apple Metal, AMD ROCm), and TPUs via XLA/PJRT.
//!
//! - **Zero runtime setup:** Direct PJRT C ABI bindings (`dlopen`/`dlsym`);
//!   plugins auto-download on first use (`cargo add jacobi` and run).
//! - **PyTorch-style ergonomics, XLA speed:** Implicit default backend, implicit RNG
//!   (`manual_seed`, `Tensor::rand`, `Tensor::randn`, `Tensor::randint`, `Tensor::randperm`,
//!   `nn::dropout`, `Tensor::sample`) automatically threaded through `jit`, `for_loop`,
//!   `while_loop`, and `vmap`, plus stateful optimizers (`Sgd`, `Adam`, `AdamW`).
//! - **Hugging Face ecosystem native:** Powered by official `tokenizers`, `safetensors`,
//!   and `hf-hub` crates (`Tokenizer::from_pretrained`, `hub::load_safetensors`,
//!   `hub::load_dataset`).
//! - **`#[module]` macro:** Marks any Rust struct as differentiable, serializable,
//!   and compatible with [`jit`], [`grad()`], [`vmap`], [`for_loop`], and optimizers.

extern crate self as jacobi;

pub mod einsum;
pub mod emit;
pub mod error;
pub mod grad;
pub mod graph;
#[cfg(feature = "hf")]
pub mod hub;
pub mod io;
pub mod module;
pub mod nn;
pub mod optim;
pub mod pjrt;
pub mod rng;
pub mod runtime;
pub mod setup;
pub mod tensor;
pub mod trace;
pub mod transform;

pub use einsum::einsum;
pub use error::{Error, Result};
pub use graph::Dtype;
#[cfg(feature = "hf")]
pub use io::text::Tokenizer;
pub use jacobi_macros::{module, Module};
pub use module::{leaves, module_map, module_zip_map, named_leaves, unflatten, Module};
pub use rng::{manual_seed, rand, rand_uniform, randint, randn, randperm, set_seed};
pub use runtime::{
    backend_name, default_engine, set_engine, use_backend, Backend, Engine, EngineConfig, HostData,
    HostTensor, Prefetcher,
};
pub use tensor::Tensor;
pub use trace::with_autocast;
pub use transform::{
    eval, for_loop, grad, jacobian, jit, jit_autocast, jit_on, scan, value_and_grad, vmap,
    while_loop, JitFn, PendingCall,
};

pub mod prelude {
    pub use crate::einsum::einsum;
    pub use crate::error::{Error, Result};
    pub use crate::graph::Dtype;
    #[cfg(feature = "hf")]
    pub use crate::hub;
    #[cfg(feature = "hf")]
    pub use crate::io::text::Tokenizer;
    pub use crate::module::Module;
    pub use crate::nn::{
        self, BatchNorm2d, BatchNormStats, Conv1d, Conv2d, Conv3d, Dropout, Embedding, LayerNorm,
        Linear, RmsNorm,
    };
    pub use crate::optim::{self, Adam, AdamW, Sgd};
    pub use crate::rng::{manual_seed, rand, rand_uniform, randint, randn, randperm, set_seed};
    pub use crate::runtime::{backend_name, use_backend, Backend, HostTensor, Prefetcher};
    pub use crate::tensor::Tensor;
    pub use crate::trace::with_autocast;
    pub use crate::transform::{
        eval, for_loop, grad, jacobian, jit, jit_autocast, scan, value_and_grad, vmap, while_loop,
        JitFn, PendingCall,
    };
    pub use jacobi_macros::module;
}
