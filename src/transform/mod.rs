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
pub use jit::{
    CallCompletion, JitFn, PendingCall, TensorSpec, eval, eval_shape, jit, jit_autocast, jit_on,
};
pub use loops::{
    auto_ckpt_steps, cond, for_loop, for_loop_auto, for_loop_selective, map_chunks, scan,
    scan_auto, scan_selective, switch, while_loop,
};
pub use parallel::{
    PmapFn, all_gather, gather_shards, pmap, pmap_on, pmax, pmean, pmin, psum, replica_id,
    replicate, replicate_n, shard_batch, shard_batch_n, unreplicate,
};
pub use sharding::{
    Mesh, NamedSharding, PartitionSpec, ShardMapFn, Sharded, all_gather_axis, all_to_all_axis,
    axis_index, barrier, barrier_on, pmax_axis, pmean_axis, pmin_axis, psum_axis, shard_map,
    shard_map_on, with_sharding_constraint,
};

use std::collections::HashMap;
use std::hash::Hash;

use crate::error::Error;
use crate::module::{Module, leaves, unflatten};
use crate::tensor::Tensor;

pub(crate) const DEFAULT_FN_CACHE_MAX: usize = 64;

pub(crate) struct BoundedCache<K, V> {
    max_entries: usize,
    tick: u64,
    entries: HashMap<K, (u64, V)>,
}

impl<K: Eq + Hash, V> BoundedCache<K, V> {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    pub(crate) fn set_max_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries.max(1);
        while self.entries.len() > self.max_entries {
            self.evict_oldest();
        }
    }

    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    pub(crate) fn touch_and_get(&mut self, key: &K) -> Option<&V> {
        if self.entries.contains_key(key) {
            self.tick = self.tick.wrapping_add(1);
            let tick = self.tick;
            if let Some((last, val)) = self.entries.get_mut(key) {
                *last = tick;
                return Some(val);
            }
        }
        None
    }

    pub(crate) fn insert(&mut self, key: K, val: V) {
        if self.max_entries == 0 {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            self.evict_oldest();
        }
        self.entries.insert(key, (self.tick, val));
    }

    fn evict_oldest(&mut self) {
        let mut oldest: Option<u64> = None;
        for (t, _) in self.entries.values() {
            if oldest.is_none_or(|cur| *t < cur) {
                oldest = Some(*t);
            }
        }
        if let Some(target_tick) = oldest {
            let mut removed = false;
            self.entries.retain(|_, (t, _)| {
                if !removed && *t == target_tick {
                    removed = true;
                    false
                } else {
                    true
                }
            });
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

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
