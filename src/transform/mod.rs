//! Composable functional program transformations over traced [`Tensor`] graphs.
//!
//! Includes JIT compilation ([`jit`], [`eval`]), automatic differentiation ([`grad`],
//! [`value_and_grad`], [`jvp`], [`jacobian`], [`hessian`]), memory-efficient factored gradients
//! ([`efficient_grad`]), vectorization ([`vmap`]), structured control flow ([`scan`], [`cond`],
//! [`while_loop`]), and multi-device parallelism ([`pmap`], [`shard_map`]).

mod autodiff;
mod efficient;
mod jit;
mod loops;
mod parallel;
mod sharding;

pub use autodiff::{
    checkpoint, custom_vjp, grad, hessian, hvp, jacfwd, jacobian, jvp, remat, value_and_grad, vmap,
};
pub use efficient::{
    EfficientGrad, EfficientGradConfig, FactoredTensor, efficient_grad, efficient_grad_with,
    value_and_efficient_grad, value_and_efficient_grad_warm, value_and_efficient_grad_with,
};
pub(crate) use efficient::{
    append_dims, efficient_sketch_basis_batched, should_factorize, state_dtype, transpose_last2,
    value_and_efficient_grad_periodic_axes, value_and_efficient_grad_warm_axes,
};
pub use jit::{JitFn, PendingCall, TensorSpec, eval, eval_shape, jit, jit_autocast, jit_on};
pub use loops::{cond, for_loop, for_loop_selective, map_chunks, scan, switch, while_loop};
pub use parallel::{
    PmapFn, all_gather, gather_shards, pmap, pmap_on, pmax, pmean, pmin, psum, replica_id,
    replicate, replicate_n, shard_batch, shard_batch_n, unreplicate,
};
pub use sharding::{
    Mesh, NamedSharding, PartitionSpec, ShardMapFn, Sharded, all_gather_axis, all_to_all_axis,
    axis_index, barrier, barrier_on, pmax_axis, pmean_axis, pmin_axis, psum_axis, shard_map,
    shard_map_on, with_sharding_constraint,
};

use crate::error::Error;
use crate::module::{Module, leaves, unflatten};
use crate::tensor::Tensor;

pub(crate) fn module_error_like<M: Module>(template: &M, err: &Error) -> M {
    let ls = leaves(template);
    let errs: Vec<Tensor> = ls.iter().map(|_| Tensor::from_error(err.clone())).collect();
    unflatten(template, &errs).expect("error template matches structure")
}

pub(crate) trait CloneViaLeaves: Module {
    fn clone_via_leaves(&self) -> Self {
        let ls = leaves(self);
        unflatten(self, &ls).expect("clone_via_leaves preserves structure")
    }
}

impl<M: Module> CloneViaLeaves for M {}
