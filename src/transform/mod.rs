mod autodiff;
mod jit;
mod loops;
mod parallel;

pub use autodiff::{
    checkpoint, custom_vjp, grad, hvp, jacfwd, jacobian, jvp, remat, value_and_grad, vmap,
};
pub use jit::{JitFn, PendingCall, TensorSpec, eval, eval_shape, jit, jit_autocast, jit_on};
pub use loops::{cond, for_loop, scan, switch, while_loop};
pub use parallel::{
    PmapFn, all_gather, gather_shards, pmap, pmap_on, pmax, pmean, pmin, psum, replica_id,
    replicate, replicate_n, shard_batch, shard_batch_n, unreplicate,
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
