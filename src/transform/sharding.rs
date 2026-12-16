use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::rc::Rc;

use super::parallel::{
    active_group_size, all_gather_in_group, all_reduce_tensor, all_to_all_in_group,
};
use super::{BoundedCache, CloneViaLeaves, DEFAULT_FN_CACHE_MAX};
use crate::backend::pjrt::{Buffer, LoadedExecutable};
use crate::error::{Error, Result};
use crate::ir::emit::build_module_for_target;
use crate::ir::graph::{BVal, Dtype, OpKind, Precision, Val};
use crate::ir::trace::{
    CollectiveContext, active_autocast, active_precision, check_tensor_nans, emit_debug_host,
    find_engine, is_tracing, with_active_trace, with_autocast, with_new_trace,
};
use crate::module::{Module, leaves, module_map, unflatten};
use crate::runtime::{Engine, default_engine};
use crate::tensor::{ConcreteTensor, Tensor};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mesh {
    axis_names: Vec<String>,
    shape: Vec<usize>,
    device_ids: Vec<usize>,
}

impl Mesh {
    pub fn new(axis_names: &[&str], shape: &[usize]) -> Result<Self> {
        let total: usize = shape.iter().product();
        Self::from_devices(axis_names, shape, (0..total).collect())
    }

    pub fn from_devices(
        axis_names: &[&str],
        shape: &[usize],
        device_ids: Vec<usize>,
    ) -> Result<Self> {
        if axis_names.len() != shape.len() {
            return Err(Error::msg(format!(
                "Mesh axis_names length ({}) must match shape length ({})",
                axis_names.len(),
                shape.len()
            )));
        }
        if shape.is_empty() || shape.contains(&0) {
            return Err(Error::msg(format!(
                "Mesh shape must be non-empty with positive dimensions, got {:?}",
                shape
            )));
        }
        let total: usize = shape.iter().product();
        if device_ids.len() != total {
            return Err(Error::msg(format!(
                "Mesh shape {:?} requires {} devices, got {}",
                shape,
                total,
                device_ids.len()
            )));
        }
        let mut seen = std::collections::HashSet::new();
        let mut names = Vec::with_capacity(axis_names.len());
        for &n in axis_names {
            if n.is_empty() {
                return Err(Error::msg("Mesh axis name cannot be empty"));
            }
            if !seen.insert(n) {
                return Err(Error::msg(format!("duplicate Mesh axis name '{}'", n)));
            }
            names.push(n.to_string());
        }
        Ok(Self {
            axis_names: names,
            shape: shape.to_vec(),
            device_ids,
        })
    }

    pub fn data_parallel(axis_name: &str) -> Result<Self> {
        let n = default_engine()?.num_global_devices()?;
        Self::new(&[axis_name], &[n])
    }

    pub fn hybrid_dp_ep() -> Result<Self> {
        let eng = default_engine()?;
        let dp = eng.num_processes().max(1);
        let ep = eng.num_devices()?;
        Self::new(&["dp", "ep"], &[dp, ep])
    }

    pub fn axis_names(&self) -> &[String] {
        &self.axis_names
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn device_ids(&self) -> &[usize] {
        &self.device_ids
    }

    pub fn size(&self) -> usize {
        self.device_ids.len()
    }

    pub fn axis_pos(&self, name: &str) -> Result<usize> {
        self.axis_names
            .iter()
            .position(|a| a == name)
            .ok_or_else(|| {
                Error::msg(format!(
                    "unknown mesh axis '{}' (mesh axes: {:?})",
                    name, self.axis_names
                ))
            })
    }

    pub fn axis_size(&self, name: &str) -> Result<usize> {
        let pos = self.axis_pos(name)?;
        Ok(self.shape[pos])
    }

    pub fn coords_of(&self, mut flat_idx: usize) -> Vec<usize> {
        let mut coords = vec![0usize; self.shape.len()];
        for d in (0..self.shape.len()).rev() {
            coords[d] = flat_idx % self.shape[d];
            flat_idx /= self.shape[d];
        }
        coords
    }

    pub fn flat_index(&self, coords: &[usize]) -> usize {
        let mut idx = 0;
        for (&c, &dim) in coords.iter().zip(&self.shape) {
            idx = idx * dim + c;
        }
        idx
    }

    pub fn axis_groups(&self, axis_name: &str) -> Result<Vec<Vec<i64>>> {
        let ax = self.axis_pos(axis_name)?;
        let ax_len = self.shape[ax];
        let mut outer_shape: Vec<usize> = self.shape.clone();
        outer_shape[ax] = 1;
        let num_groups = self.size() / ax_len;
        let mut groups = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            let mut rem = g;
            let mut coords = vec![0usize; self.shape.len()];
            for d in (0..self.shape.len()).rev() {
                if d == ax {
                    continue;
                }
                coords[d] = rem % self.shape[d];
                rem /= self.shape[d];
            }
            let mut members = Vec::with_capacity(ax_len);
            for k in 0..ax_len {
                coords[ax] = k;
                members.push(self.flat_index(&coords) as i64);
            }
            groups.push(members);
        }
        Ok(groups)
    }

    pub fn all_axis_groups(&self) -> HashMap<String, Vec<Vec<i64>>> {
        let mut out = HashMap::with_capacity(self.axis_names.len());
        for name in &self.axis_names {
            if let Ok(g) = self.axis_groups(name) {
                out.insert(name.clone(), g);
            }
        }
        out
    }

    pub fn all_axis_coords(&self) -> HashMap<String, Vec<i64>> {
        let mut out = HashMap::with_capacity(self.axis_names.len());
        for (ax_idx, name) in self.axis_names.iter().enumerate() {
            let coords: Vec<i64> = (0..self.size())
                .map(|flat| self.coords_of(flat)[ax_idx] as i64)
                .collect();
            out.insert(name.clone(), coords);
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PartitionSpec {
    axes: Vec<Option<String>>,
}

impl PartitionSpec {
    pub fn replicated() -> Self {
        Self { axes: Vec::new() }
    }

    pub fn new(axes: &[Option<&str>]) -> Self {
        Self {
            axes: axes.iter().map(|&o| o.map(str::to_string)).collect(),
        }
    }

    pub fn by_axis(axis_name: &str) -> Self {
        Self {
            axes: vec![Some(axis_name.to_string())],
        }
    }

    pub fn axes(&self) -> &[Option<String>] {
        &self.axes
    }

    pub fn dim_factors(&self, mesh: &Mesh, rank: usize) -> Result<Vec<usize>> {
        if self.axes.len() > rank {
            return Err(Error::msg(format!(
                "PartitionSpec has {} entries for a rank-{} tensor",
                self.axes.len(),
                rank
            )));
        }
        let mut used = std::collections::HashSet::new();
        let mut factors = vec![1usize; rank];
        for (d, opt) in self.axes.iter().enumerate() {
            if let Some(name) = opt {
                if !used.insert(name.as_str()) {
                    return Err(Error::msg(format!(
                        "PartitionSpec uses mesh axis '{}' more than once",
                        name
                    )));
                }
                factors[d] = mesh.axis_size(name)?;
            }
        }
        Ok(factors)
    }

    pub fn to_mhlo_sharding(&self, mesh: &Mesh, rank: usize) -> Result<String> {
        let factors = self.dim_factors(mesh, rank)?;
        let num_tiles: usize = factors.iter().product();
        if num_tiles <= 1 || mesh.size() <= 1 {
            return Ok("{replicated}".to_string());
        }

        let mut mesh_axis_for_dim: Vec<Option<usize>> = vec![None; rank];
        let mut bound_mesh_axes = vec![false; mesh.shape().len()];
        for (d, opt) in self.axes.iter().enumerate() {
            if let Some(name) = opt {
                let pos = mesh.axis_pos(name)?;
                mesh_axis_for_dim[d] = Some(pos);
                bound_mesh_axes[pos] = true;
            }
        }
        let rep_axes: Vec<usize> = (0..mesh.shape().len())
            .filter(|&a| !bound_mesh_axes[a])
            .collect();
        let rep_factor = mesh.size() / num_tiles;

        let mut tile_dims = factors.clone();
        if rep_factor > 1 {
            tile_dims.push(rep_factor);
        }

        let total_entries: usize = tile_dims.iter().product();
        let mut device_order = Vec::with_capacity(total_entries);
        for flat in 0..total_entries {
            let mut rem = flat;
            let mut tile_coords = vec![0usize; tile_dims.len()];
            for i in (0..tile_dims.len()).rev() {
                tile_coords[i] = rem % tile_dims[i];
                rem /= tile_dims[i];
            }
            let mut mesh_coords = vec![0usize; mesh.shape().len()];
            for d in 0..rank {
                if let Some(m_ax) = mesh_axis_for_dim[d] {
                    mesh_coords[m_ax] = tile_coords[d];
                }
            }
            if rep_factor > 1 {
                let mut r_rem = tile_coords[rank];
                for &m_ax in rep_axes.iter().rev() {
                    mesh_coords[m_ax] = r_rem % mesh.shape()[m_ax];
                    r_rem /= mesh.shape()[m_ax];
                }
            }
            let flat_dev = mesh.flat_index(&mesh_coords);
            device_order.push(mesh.device_ids()[flat_dev].to_string());
        }

        let dims_str: Vec<String> = tile_dims.iter().map(|d| d.to_string()).collect();
        if rep_factor > 1 {
            Ok(format!(
                "{{devices=[{}]{} last_tile_dim_replicate}}",
                dims_str.join(","),
                device_order.join(",")
            ))
        } else {
            Ok(format!(
                "{{devices=[{}]{}}}",
                dims_str.join(","),
                device_order.join(",")
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedSharding {
    pub mesh: Mesh,
    pub spec: PartitionSpec,
}

impl NamedSharding {
    pub fn new(mesh: Mesh, spec: PartitionSpec) -> Self {
        Self { mesh, spec }
    }

    pub fn replicated(mesh: Mesh) -> Self {
        Self {
            mesh,
            spec: PartitionSpec::replicated(),
        }
    }

    pub fn mhlo_sharding(&self, rank: usize) -> Result<String> {
        self.spec.to_mhlo_sharding(&self.mesh, rank)
    }

    pub fn local_shape(&self, global_shape: &[usize]) -> Result<Vec<usize>> {
        let factors = self.spec.dim_factors(&self.mesh, global_shape.len())?;
        let mut local = Vec::with_capacity(global_shape.len());
        for (d, (&dim, &f)) in global_shape.iter().zip(&factors).enumerate() {
            if dim % f != 0 {
                return Err(Error::msg(format!(
                    "global shape {:?} dim {} (size {}) is not divisible by shard factor {}",
                    global_shape, d, dim, f
                )));
            }
            local.push(dim / f);
        }
        Ok(local)
    }

    pub fn global_shape(&self, local_shape: &[usize]) -> Result<Vec<usize>> {
        let factors = self.spec.dim_factors(&self.mesh, local_shape.len())?;
        Ok(local_shape
            .iter()
            .zip(&factors)
            .map(|(&dim, &f)| dim * f)
            .collect())
    }

    pub fn shard_tensor(&self, global: &Tensor) -> Result<Vec<Tensor>> {
        global.check()?;
        let shape = global.shape();
        let factors = self.spec.dim_factors(&self.mesh, shape.len())?;
        let local_shape = self.local_shape(&shape)?;
        let mut axis_map: Vec<Option<usize>> = vec![None; shape.len()];
        for (d, opt) in self.spec.axes().iter().enumerate() {
            if let Some(name) = opt {
                axis_map[d] = Some(self.mesh.axis_pos(name)?);
            }
        }
        let mut out = Vec::with_capacity(self.mesh.size());
        for flat in 0..self.mesh.size() {
            let coords = self.mesh.coords_of(flat);
            let mut slice = global.clone();
            for (d, (&f, &loc)) in factors.iter().zip(&local_shape).enumerate() {
                if f > 1 {
                    let c = coords[axis_map[d].unwrap()];
                    let start = c * loc;
                    slice = slice.slice_axis(d, start, start + loc);
                }
            }
            let placed = slice.to_device(self.mesh.device_ids()[flat])?;
            out.push(placed);
        }
        Ok(out)
    }

    pub fn gather_tensor(&self, shards: &[Tensor]) -> Result<Tensor> {
        if shards.len() != self.mesh.size() {
            return Err(Error::msg(format!(
                "gather_tensor expected {} shards for mesh {:?}, got {}",
                self.mesh.size(),
                self.mesh.shape(),
                shards.len()
            )));
        }
        let rank = shards[0].ndim();
        let factors = self.spec.dim_factors(&self.mesh, rank)?;
        let sharded_dims: Vec<(usize, usize)> = self
            .spec
            .axes()
            .iter()
            .enumerate()
            .filter_map(|(d, opt)| {
                opt.as_ref()
                    .and_then(|name| self.mesh.axis_pos(name).ok())
                    .filter(|_| factors[d] > 1)
                    .map(|m_ax| (d, m_ax))
            })
            .collect();

        if sharded_dims.is_empty() {
            let first = &shards[0];
            return if first.device_index().unwrap_or(0) == 0 {
                Ok(first.clone())
            } else {
                first.to_device(0)
            };
        }

        fn concat_recursive(
            mesh: &Mesh,
            shards: &[Tensor],
            sharded_dims: &[(usize, usize)],
            depth: usize,
            mesh_coords: &mut [usize],
        ) -> Result<Tensor> {
            if depth == sharded_dims.len() {
                let flat = mesh.flat_index(mesh_coords);
                let t = &shards[flat];
                return if t.device_index().unwrap_or(0) == 0 {
                    Ok(t.clone())
                } else {
                    t.to_device(0)
                };
            }
            let (tensor_dim, mesh_ax) = sharded_dims[depth];
            let count = mesh.shape()[mesh_ax];
            let mut pieces = Vec::with_capacity(count);
            for c in 0..count {
                mesh_coords[mesh_ax] = c;
                pieces.push(concat_recursive(
                    mesh,
                    shards,
                    sharded_dims,
                    depth + 1,
                    mesh_coords,
                )?);
            }
            mesh_coords[mesh_ax] = 0;
            let refs: Vec<&Tensor> = pieces.iter().collect();
            let cat = Tensor::concat(&refs, tensor_dim);
            cat.check()?;
            Ok(cat)
        }

        let mut coords = vec![0usize; self.mesh.shape().len()];
        concat_recursive(&self.mesh, shards, &sharded_dims, 0, &mut coords)
    }
}

pub fn with_sharding_constraint(tensor: &Tensor, sharding: &NamedSharding) -> Tensor {
    if !is_tracing() {
        return tensor.clone();
    }
    with_active_trace(|tr| match tr.lift(tensor) {
        Ok(bval) => {
            let rank = bval.val.shape.len();
            match sharding.mhlo_sharding(rank) {
                Ok(attr) => {
                    let out = tr.graph.emit(
                        OpKind::ShardingConstraint { sharding: attr },
                        vec![bval.val.id],
                        bval.val.shape.clone(),
                        bval.val.dtype,
                    );
                    tr.wrap(BVal {
                        val: out,
                        bdims: bval.bdims,
                    })
                }
                Err(e) => {
                    tr.record_error(e);
                    let d = tr.dummy();
                    tr.wrap(d)
                }
            }
        }
        Err(e) => {
            tr.record_error(e);
            let d = tr.dummy();
            tr.wrap(d)
        }
    })
    .unwrap()
}

pub fn axis_index(axis_name: &str) -> Tensor {
    if !is_tracing() {
        return Tensor::scalar_i32(0);
    }
    with_active_trace(|tr| {
        let Some(ctx) = tr.collective.as_ref() else {
            let z = tr.graph.constant(0.0, Dtype::I32);
            return tr.wrap(BVal { val: z, bdims: 0 });
        };
        let Some(coords) = ctx.axis_coords.get(axis_name).cloned() else {
            tr.record_error(Error::msg(format!(
                "axis_index: unknown mesh axis '{}'",
                axis_name
            )));
            let d = tr.dummy();
            return tr.wrap(d);
        };
        if ctx.num_devices <= 1 || coords.iter().all(|&c| c == 0) {
            let z = tr.graph.constant(0.0, Dtype::I32);
            return tr.wrap(BVal { val: z, bdims: 0 });
        }
        let is_partition = ctx.is_spmd;
        let rid = tr.graph.emit(
            OpKind::ReplicaId { is_partition },
            vec![],
            vec![],
            Dtype::U32,
        );
        let rid_i64 = tr.graph.convert(&rid, Dtype::I64);
        let rid_1d = tr.graph.reshape(&rid_i64, vec![1]);
        let table_vals: Vec<f64> = coords.iter().map(|&c| c as f64).collect();
        let table = tr.graph.emit(
            OpKind::DenseConst(table_vals),
            vec![],
            vec![coords.len()],
            Dtype::I32,
        );
        let gathered = tr.graph.emit(
            OpKind::Gather(1),
            vec![table.id, rid_1d.id],
            vec![1],
            Dtype::I32,
        );
        let scalar = tr.graph.reshape(&gathered, vec![]);
        tr.wrap(BVal {
            val: scalar,
            bdims: 0,
        })
    })
    .unwrap()
}

pub fn psum_axis<M: Module>(value: &M, axis_name: &str) -> M {
    module_map(value, |t| all_reduce_tensor(t, "add", Some(axis_name)))
}

pub fn pmean_axis<M: Module>(value: &M, axis_name: &str) -> M {
    let n = active_group_size(Some(axis_name));
    if n <= 1 {
        return value.clone_via_leaves();
    }
    let scale = 1.0 / n as f64;
    module_map(value, |t| {
        let summed = all_reduce_tensor(t, "add", Some(axis_name));
        if summed.dtype().is_float() {
            let s = Tensor::constant(scale, summed.dtype());
            &summed * &s
        } else {
            summed
        }
    })
}

pub fn pmax_axis<M: Module>(value: &M, axis_name: &str) -> M {
    module_map(value, |t| all_reduce_tensor(t, "maximum", Some(axis_name)))
}

pub fn pmin_axis<M: Module>(value: &M, axis_name: &str) -> M {
    module_map(value, |t| all_reduce_tensor(t, "minimum", Some(axis_name)))
}

pub fn all_gather_axis(tensor: &Tensor, dim: usize, axis_name: &str) -> Tensor {
    all_gather_in_group(tensor, dim, Some(axis_name))
}

pub fn all_to_all_axis(
    tensor: &Tensor,
    axis_name: &str,
    split_dim: usize,
    concat_dim: usize,
) -> Tensor {
    all_to_all_in_group(tensor, split_dim, concat_dim, Some(axis_name))
}

pub fn barrier() -> Result<()> {
    let engine = default_engine()?;
    barrier_on(&engine)
}

pub fn barrier_on(engine: &Engine) -> Result<()> {
    let global_n = engine.num_global_devices()?;
    let local_n = engine.num_devices()?;
    if global_n <= 1 {
        return Ok(());
    }
    let group: Vec<String> = (0..global_n).map(|d| d.to_string()).collect();
    let mlir = format!(
        "module {{\n  func.func @main(%0: tensor<i32>) -> (tensor<i32>) {{\n    %1 = \"stablehlo.all_reduce\"(%0) ({{\n    ^bb0(%a: tensor<i32>, %b: tensor<i32>):\n      %c = stablehlo.add %a, %b : tensor<i32>\n      stablehlo.return %c : tensor<i32>\n    }}) {{replica_groups = dense<[[{}]]> : tensor<1x{}xi64>}} : (tensor<i32>) -> tensor<i32>\n    return %1 : tensor<i32>\n  }}\n}}\n",
        group.join(", "),
        global_n
    );
    let exec = engine.compile_with_options(&mlir, global_n, 1, false)?;
    let token = crate::runtime::HostTensor::scalar_i32(1);
    let mut bufs = Vec::with_capacity(local_n);
    for d in 0..local_n {
        bufs.push(engine.upload_on_device(&token, d)?);
    }
    let refs: Vec<Vec<&Buffer>> = bufs.iter().map(|b| vec![b]).collect();
    let _outs = engine.run_multi(&exec, &refs)?;
    Ok(())
}

type ShardSigKey = (usize, Precision, Option<Dtype>, Vec<(Vec<usize>, Dtype)>);

enum InputBuf {
    Owned(Buffer),
    Shared(Rc<Buffer>),
}

impl InputBuf {
    fn as_ref(&self) -> &Buffer {
        match self {
            InputBuf::Owned(b) => b,
            InputBuf::Shared(rc) => rc,
        }
    }

    fn into_owned(self) -> Option<Buffer> {
        match self {
            InputBuf::Owned(b) => Some(b),
            InputBuf::Shared(_) => None,
        }
    }
}

struct CompiledShardMapEntry<O> {
    executable: Rc<LoadedExecutable>,
    captured_per_device: Vec<Vec<Rc<Buffer>>>,
    donated: Vec<bool>,
    out_template: O,
    out_meta: Vec<(Vec<usize>, Dtype)>,
    uses_rng: bool,
    debug_meta: Vec<(String, Dtype)>,
}

pub struct ShardMapFn<I, O, F> {
    engine: Option<Engine>,
    mesh: Mesh,
    in_specs: Vec<PartitionSpec>,
    out_specs: Vec<PartitionSpec>,
    func: F,
    cache: RefCell<BoundedCache<ShardSigKey, CompiledShardMapEntry<O>>>,
    donate_buffers: bool,
    strict_donation: bool,
    donation_copy_count: Cell<usize>,
    autocast_dtype: Option<Dtype>,
    _marker: PhantomData<fn(I) -> O>,
}

pub fn shard_map<I, O, F>(
    mesh: Mesh,
    in_specs: Vec<PartitionSpec>,
    out_specs: Vec<PartitionSpec>,
    func: F,
) -> ShardMapFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    ShardMapFn {
        engine: None,
        mesh,
        in_specs,
        out_specs,
        func,
        cache: RefCell::new(BoundedCache::new(DEFAULT_FN_CACHE_MAX)),
        donate_buffers: true,
        strict_donation: false,
        donation_copy_count: Cell::new(0),
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

pub fn shard_map_on<I, O, F>(
    engine: &Engine,
    mesh: Mesh,
    in_specs: Vec<PartitionSpec>,
    out_specs: Vec<PartitionSpec>,
    func: F,
) -> ShardMapFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    ShardMapFn {
        engine: Some(engine.clone()),
        mesh,
        in_specs,
        out_specs,
        func,
        cache: RefCell::new(BoundedCache::new(DEFAULT_FN_CACHE_MAX)),
        donate_buffers: true,
        strict_donation: false,
        donation_copy_count: Cell::new(0),
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

fn expand_specs(specs: &[PartitionSpec], count: usize, label: &str) -> Result<Vec<PartitionSpec>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if specs.len() == 1 {
        return Ok(vec![specs[0].clone(); count]);
    }
    if specs.len() == count {
        return Ok(specs.to_vec());
    }
    Err(Error::msg(format!(
        "shard_map {}_specs has {} entries, expected 1 or {}",
        label,
        specs.len(),
        count
    )))
}

impl<I, O, F> ShardMapFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    pub fn donate(mut self, enabled: bool) -> Self {
        self.donate_buffers = enabled;
        self
    }

    /// Require donated per-device input buffers to have a unique reference count (`Rc::strong_count == 1`).
    pub fn donate_strict(mut self, enabled: bool) -> Self {
        self.strict_donation = enabled;
        self
    }

    /// Number of times a donated input buffer had to be duplicated because another clone was live.
    pub fn donation_copies(&self) -> usize {
        self.donation_copy_count.get()
    }

    pub fn autocast(mut self, dtype: Dtype) -> Self {
        self.autocast_dtype = Some(dtype);
        self
    }

    /// Caps the number of signature-specialized entries cached by this `ShardMapFn` (default `64`).
    pub fn max_cache_entries(self, max_entries: usize) -> Self {
        self.cache.borrow_mut().set_max_entries(max_entries);
        self
    }

    /// Drops all cached executables and captured per-device buffers held by this `ShardMapFn`.
    pub fn clear_cache(&self) {
        self.cache.borrow_mut().clear();
    }

    /// Number of compiled signature entries currently cached by this `ShardMapFn`.
    pub fn cache_len(&self) -> usize {
        self.cache.borrow().len()
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    fn resolve_engine(&self, sample_leaves: &[Tensor]) -> Result<Engine> {
        if let Some(ref e) = self.engine {
            return Ok(e.clone());
        }
        let refs: Vec<&Tensor> = sample_leaves.iter().collect();
        if let Some(e) = find_engine(&refs)? {
            return Ok(e);
        }
        default_engine()
    }

    fn local_device_count(&self, engine: &Engine) -> Result<(usize, bool)> {
        let n_devs = self.mesh.size();
        let global_avail = engine.num_global_devices()?;
        let local_avail = engine.num_devices()?;
        if n_devs > global_avail {
            return Err(Error::msg(format!(
                "shard_map mesh {:?} requires {} devices, but only {} PJRT devices are available",
                self.mesh.shape(),
                n_devs,
                global_avail
            )));
        }
        let multi_host = engine.num_processes() > 1 && n_devs > local_avail;
        if multi_host {
            if n_devs != global_avail {
                return Err(Error::msg(format!(
                    "multi-host shard_map mesh {:?} ({} devices) must match global device count ({})",
                    self.mesh.shape(),
                    n_devs,
                    global_avail
                )));
            }
            Ok((local_avail, true))
        } else {
            Ok((n_devs, false))
        }
    }

    fn get_or_compile_local(
        &self,
        engine: &Engine,
        local_example: &I,
        need_mlir: bool,
    ) -> Result<(ShardSigKey, Option<String>)> {
        let n_devs = self.mesh.size();
        let (local_n, multi_host) = self.local_device_count(engine)?;
        let in_leaves = leaves(local_example);
        for t in &in_leaves {
            t.check()?;
        }
        let sig: Vec<(Vec<usize>, Dtype)> =
            in_leaves.iter().map(|t| (t.shape(), t.dtype())).collect();
        let key: ShardSigKey = (
            engine.id(),
            active_precision(),
            self.autocast_dtype.or_else(active_autocast),
            sig,
        );
        let already_cached = self.cache.borrow().contains_key(&key);
        if already_cached && !need_mlir {
            return Ok((key, None));
        }

        let axis_groups = self.mesh.all_axis_groups();
        let axis_coords = self.mesh.all_axis_coords();
        let (out_tree, trace) = with_new_trace(|| {
            let param_tensors: Vec<Tensor> = with_active_trace(|tr| {
                tr.collective = Some(CollectiveContext::mesh(
                    n_devs,
                    false,
                    axis_groups,
                    axis_coords,
                ));
                in_leaves
                    .iter()
                    .map(|t| {
                        let bval = tr.add_param(t.shape(), t.dtype());
                        tr.wrap(bval)
                    })
                    .collect()
            })
            .unwrap();
            let traced_in = match unflatten(local_example, &param_tensors) {
                Ok(v) => v,
                Err(e) => {
                    with_active_trace(|tr| tr.record_error(e));
                    return None;
                }
            };
            let run = || (self.func)(traced_in);
            let out = match self.autocast_dtype {
                Some(dt) => with_autocast(dt, run),
                None => run(),
            };
            Some(out)
        });

        if let Some(err) = trace.error {
            return Err(err);
        }
        let out_template = out_tree.ok_or_else(|| Error::msg("shard_map tracing failed"))?;
        let out_leaves = leaves(&out_template);
        let mut trace = trace;
        let mut out_vals: Vec<Val> = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            let b = trace.lift(t)?;
            if b.bdims != 0 {
                return Err(Error::msg(
                    "shard_map output still has unclosed vmap batch dims",
                ));
            }
            out_vals.push(b.val);
        }

        let uses_rng = trace.rng_param_id.is_some();
        let user_out_count = out_vals.len();
        let out_meta: Vec<(Vec<usize>, Dtype)> = out_vals
            .iter()
            .map(|v| (v.shape.clone(), v.dtype))
            .collect();
        let mut rng_out_idx = None;
        if uses_rng {
            if let Some(rng_out) = trace.rng_current.clone() {
                rng_out_idx = Some(out_vals.len());
                out_vals.push(rng_out);
            }
        }
        let mut debug_meta: Vec<(String, Dtype)> = Vec::with_capacity(trace.debug_prints.len());
        for (label, val) in &trace.debug_prints {
            debug_meta.push((label.clone(), val.dtype));
            out_vals.push(val.clone());
        }

        let param_ids = trace.all_param_ids();
        let mut aliases: Vec<(usize, usize)> = Vec::new();
        let mut donated = vec![false; in_leaves.len()];
        if self.donate_buffers && !engine.is_metal() {
            let mut used_out = vec![false; out_vals.len()];
            for (p_idx, &pid) in param_ids.iter().enumerate().take(in_leaves.len()) {
                let pnode = &trace.graph.nodes[pid];
                for o_idx in 0..user_out_count {
                    if !used_out[o_idx]
                        && out_vals[o_idx].shape == pnode.shape
                        && out_vals[o_idx].dtype == pnode.dtype
                    {
                        aliases.push((p_idx, o_idx));
                        donated[p_idx] = true;
                        used_out[o_idx] = true;
                        break;
                    }
                }
            }
            if let Some(r_idx) = rng_out_idx {
                aliases.push((param_ids.len() - 1, r_idx));
            }
        }

        let mlir = build_module_for_target(
            &trace.graph.nodes,
            &param_ids,
            &out_vals,
            &aliases,
            &[],
            &[],
            engine.emit_target(),
        );
        if already_cached {
            return Ok((key, Some(mlir)));
        }
        let executable = engine.compile_with_options(&mlir, n_devs, 1, false)?;

        let captured_outer: Vec<ConcreteTensor> =
            trace.captured.into_iter().map(|(_, c)| c).collect();
        let mut captured_per_device: Vec<Vec<Rc<Buffer>>> = Vec::with_capacity(local_n);
        for flat in 0..local_n {
            let dev_id = if multi_host {
                flat
            } else {
                self.mesh.device_ids()[flat]
            };
            let mut dev_caps = Vec::with_capacity(captured_outer.len());
            for c in &captured_outer {
                if c.buffer.device_index().unwrap_or(0) == dev_id {
                    dev_caps.push(Rc::clone(&c.buffer));
                } else {
                    dev_caps.push(Rc::new(engine.copy_to_device(&c.buffer, dev_id)?));
                }
            }
            captured_per_device.push(dev_caps);
        }

        self.cache.borrow_mut().insert(
            key.clone(),
            CompiledShardMapEntry {
                executable,
                captured_per_device,
                donated,
                out_template,
                out_meta,
                uses_rng,
                debug_meta,
            },
        );
        Ok((key, need_mlir.then_some(mlir)))
    }

    pub fn call_sharded(&self, inputs: Vec<I>) -> Result<Vec<O>> {
        if inputs.is_empty() {
            return Err(Error::msg(
                "shard_map::call_sharded requires at least one per-device shard",
            ));
        }
        let first_leaves = leaves(&inputs[0]);
        let engine = self.resolve_engine(&first_leaves)?;
        let (local_n, multi_host) = self.local_device_count(&engine)?;
        if inputs.len() != local_n {
            return Err(Error::msg(format!(
                "shard_map::call_sharded expected {} per-device shards for mesh {:?}, got {}",
                local_n,
                self.mesh.shape(),
                inputs.len()
            )));
        }
        let (key, _) = self.get_or_compile_local(&engine, &inputs[0], false)?;
        drop(first_leaves);

        let expected_sig = &key.3;
        let mut all_dev_leaves: Vec<Vec<Tensor>> = Vec::with_capacity(local_n);
        for (flat, item) in inputs.into_iter().enumerate() {
            let ls = leaves(&item);
            if ls.len() != expected_sig.len() {
                return Err(Error::msg(format!(
                    "shard_map device {} has {} leaves, expected {}",
                    flat,
                    ls.len(),
                    expected_sig.len()
                )));
            }
            for (i, t) in ls.iter().enumerate() {
                t.check()?;
                if (t.shape(), t.dtype()) != expected_sig[i] {
                    return Err(Error::msg(format!(
                        "shard_map device {} leaf {} has {:?}:{}, expected {:?}:{}",
                        flat,
                        i,
                        t.shape(),
                        t.dtype(),
                        expected_sig[i].0,
                        expected_sig[i].1
                    )));
                }
            }
            all_dev_leaves.push(ls);
        }

        let mut cache = self.cache.borrow_mut();
        let entry = cache.touch_and_get(&key).unwrap();

        let proc_offset = if multi_host {
            engine.process_index() * local_n
        } else {
            0
        };
        let mut rng_keys_per_dev: Vec<Option<Buffer>> = Vec::with_capacity(local_n);
        if entry.uses_rng {
            let base = crate::rng::take_rng_device_buffer(&engine)?;
            let host = engine.download(&base)?;
            let base_words = match host.data() {
                crate::runtime::HostData::U32(v) if v.len() >= 2 => [v[0], v[1]],
                _ => [0u32, 0u32],
            };
            for flat in 0..local_n {
                let dev_id = if multi_host {
                    flat
                } else {
                    self.mesh.device_ids()[flat]
                };
                let global_flat = proc_offset + flat;
                let k = crate::runtime::HostTensor::from_u32(
                    vec![
                        base_words[0].wrapping_add(global_flat as u32),
                        base_words[1].wrapping_add(1),
                    ],
                    vec![2],
                )?;
                rng_keys_per_dev.push(Some(engine.upload_on_device(&k, dev_id)?));
            }
        } else {
            for _ in 0..local_n {
                rng_keys_per_dev.push(None);
            }
        }

        let mut owned_per_dev: Vec<Vec<InputBuf>> = Vec::with_capacity(local_n);
        for (flat, dev_leaves) in all_dev_leaves.into_iter().enumerate() {
            let dev_id = if multi_host {
                flat
            } else {
                self.mesh.device_ids()[flat]
            };
            let cap_count = entry.captured_per_device[flat].len();
            let mut dev_bufs =
                Vec::with_capacity(dev_leaves.len() + cap_count + usize::from(entry.uses_rng));
            for (i, t) in dev_leaves.into_iter().enumerate() {
                let on_dev = t.device_index().unwrap_or(usize::MAX) == dev_id;
                if entry.donated[i] {
                    if on_dev {
                        let (buf, copied) =
                            t.take_or_duplicate_buffer_checked(&engine, self.strict_donation)?;
                        if copied {
                            self.donation_copy_count
                                .set(self.donation_copy_count.get() + 1);
                        }
                        dev_bufs.push(InputBuf::Owned(buf));
                    } else {
                        let shared = t.share_buffer(&engine)?;
                        dev_bufs.push(InputBuf::Owned(engine.copy_to_device(&shared, dev_id)?));
                    }
                } else if on_dev {
                    dev_bufs.push(InputBuf::Shared(t.share_buffer(&engine)?));
                } else {
                    let shared = t.share_buffer(&engine)?;
                    dev_bufs.push(InputBuf::Owned(engine.copy_to_device(&shared, dev_id)?));
                }
            }
            for cap in &entry.captured_per_device[flat] {
                dev_bufs.push(InputBuf::Shared(Rc::clone(cap)));
            }
            if let Some(rng_buf) = rng_keys_per_dev[flat].take() {
                dev_bufs.push(InputBuf::Owned(rng_buf));
            }
            owned_per_dev.push(dev_bufs);
        }

        let per_dev_refs: Vec<Vec<&Buffer>> = owned_per_dev
            .iter()
            .map(|v| v.iter().map(InputBuf::as_ref).collect())
            .collect();
        let (mut all_out_bufs, events) =
            engine.run_multi_async(&entry.executable, &per_dev_refs)?;
        drop(per_dev_refs);
        // The outputs are returned while the call runs. The buffers made for this call alone
        // (donated inputs, copies) are held until it is done; shared ones are released now, so a
        // later call can take them (PJRT frees a released buffer once the calls reading it end).
        let held: Vec<Buffer> = owned_per_dev
            .into_iter()
            .flatten()
            .filter_map(InputBuf::into_owned)
            .collect();
        engine.hold_until_done(events, Box::new(held))?;

        if !entry.debug_meta.is_empty() {
            for (d, dev_out) in all_out_bufs.iter_mut().enumerate() {
                let split_at = dev_out.len().saturating_sub(entry.debug_meta.len());
                let debug_bufs = dev_out.split_off(split_at);
                for (buf, (label, dt)) in debug_bufs.iter().zip(&entry.debug_meta) {
                    if let Ok(host) = engine.download(buf) {
                        emit_debug_host(&format!("{}[dev={}]", label, proc_offset + d), &host, *dt);
                    }
                }
            }
        }

        if entry.uses_rng {
            if let Some(first_dev) = all_out_bufs.first_mut() {
                if let Some(next_rng) = first_dev.pop() {
                    crate::rng::store_rng_device_buffer(engine.clone(), next_rng);
                }
            }
            for dev_out in all_out_bufs.iter_mut().skip(1) {
                let _ = dev_out.pop();
            }
        }

        let mut results = Vec::with_capacity(local_n);
        for (d, dev_bufs) in all_out_bufs.into_iter().enumerate() {
            let tensors: Vec<Tensor> = dev_bufs
                .into_iter()
                .zip(&entry.out_meta)
                .map(|(buf, (shape, dtype))| {
                    Tensor::from_device_buffer(engine.clone(), buf, shape.clone(), *dtype)
                })
                .collect();
            for (idx, t) in tensors.iter().enumerate() {
                check_tensor_nans(
                    &format!("shard_map dev {} output[{}]", proc_offset + d, idx),
                    t,
                )?;
            }
            results.push(unflatten(&entry.out_template, &tensors)?);
        }
        Ok(results)
    }

    pub fn call(&self, global_input: I) -> Result<O> {
        let in_leaves = leaves(&global_input);
        let in_specs = expand_specs(&self.in_specs, in_leaves.len(), "in")?;
        let n_devs = self.mesh.size();

        let mut sharded_by_leaf: Vec<Vec<Tensor>> = Vec::with_capacity(in_leaves.len());
        for (leaf, spec) in in_leaves.iter().zip(&in_specs) {
            let ns = NamedSharding::new(self.mesh.clone(), spec.clone());
            sharded_by_leaf.push(ns.shard_tensor(leaf)?);
        }

        let mut per_dev_inputs = Vec::with_capacity(n_devs);
        for flat in 0..n_devs {
            let dev_leaves: Vec<Tensor> = sharded_by_leaf
                .iter()
                .map(|leaf_shards| leaf_shards[flat].clone())
                .collect();
            per_dev_inputs.push(unflatten(&global_input, &dev_leaves)?);
        }

        let per_dev_outputs = self.call_sharded(per_dev_inputs)?;
        let out_template = &per_dev_outputs[0];
        let out_leaf_count = leaves(out_template).len();
        let out_specs = expand_specs(&self.out_specs, out_leaf_count, "out")?;

        let per_dev_out_leaves: Vec<Vec<Tensor>> = per_dev_outputs.iter().map(leaves).collect();
        let mut global_out_leaves = Vec::with_capacity(out_leaf_count);
        for (leaf_idx, spec) in out_specs.iter().enumerate() {
            let leaf_shards: Vec<Tensor> = (0..n_devs)
                .map(|flat| per_dev_out_leaves[flat][leaf_idx].clone())
                .collect();
            let ns = NamedSharding::new(self.mesh.clone(), spec.clone());
            global_out_leaves.push(ns.gather_tensor(&leaf_shards)?);
        }
        unflatten(out_template, &global_out_leaves)
    }

    pub fn compile_for(&self, global_example: &I) -> Result<String> {
        let in_leaves = leaves(global_example);
        let engine = self.resolve_engine(&in_leaves)?;
        let in_specs = expand_specs(&self.in_specs, in_leaves.len(), "in")?;
        let mut local_specs = Vec::with_capacity(in_leaves.len());
        for (leaf, spec) in in_leaves.iter().zip(&in_specs) {
            let ns = NamedSharding::new(self.mesh.clone(), spec.clone());
            let loc = ns.local_shape(&leaf.shape())?;
            local_specs.push(Tensor::spec(&loc, leaf.dtype()));
        }
        let local_example = unflatten(global_example, &local_specs)?;
        let (_, mlir) = self.get_or_compile_local(&engine, &local_example, true)?;
        Ok(mlir.unwrap_or_default())
    }

    pub fn mlir(&self, global_example: &I) -> Result<String> {
        self.compile_for(global_example)
    }

    /// Executes the compiled `shard_map` program on a typed [`Sharded`] handle of per-device inputs.
    pub fn call_sharded_handle(&self, inputs: Sharded<I>) -> Result<Sharded<O>> {
        let out = self.call_sharded(inputs.into_shards())?;
        Sharded::from_shards(out)
    }
}

/// A typed handle to a module `M` distributed as one shard per local device.
///
/// Wraps per-device shards with helpers for replication, direct per-device construction,
/// mapping, and zipping/unzipping across [`ShardMapFn::call_sharded_handle`] and
/// [`crate::transform::PmapFn::call_sharded`].
#[derive(Debug, Clone)]
pub struct Sharded<M> {
    shards: Vec<M>,
}

impl<M> Sharded<M> {
    /// Wraps a non-empty list of per-device shards into a [`Sharded`] handle.
    pub fn from_shards(shards: Vec<M>) -> Result<Self> {
        if shards.is_empty() {
            return Err(Error::msg(
                "Sharded::from_shards requires at least one device shard",
            ));
        }
        Ok(Self { shards })
    }

    /// Builds `num_devices` per-device shards by calling `f(device_idx)` for `0..num_devices`.
    pub fn from_fn(num_devices: usize, mut f: impl FnMut(usize) -> Result<M>) -> Result<Self> {
        if num_devices == 0 {
            return Err(Error::msg("Sharded::from_fn requires num_devices >= 1"));
        }
        let mut shards = Vec::with_capacity(num_devices);
        for d in 0..num_devices {
            shards.push(f(d)?);
        }
        Ok(Self { shards })
    }

    /// Replicates `value` across all local addressable devices on its engine.
    pub fn replicate(value: &M) -> Result<Self>
    where
        M: Module,
    {
        Ok(Self {
            shards: super::parallel::replicate(value)?,
        })
    }

    /// Replicates `value` across `n` local devices `0..n`.
    pub fn replicate_n(value: &M, n: usize) -> Result<Self>
    where
        M: Module,
    {
        Ok(Self {
            shards: super::parallel::replicate_n(value, n)?,
        })
    }

    /// Returns the number of local device shards.
    pub fn len(&self) -> usize {
        self.shards.len()
    }

    /// Returns `true` if the handle contains zero shards (never true for valid handles).
    pub fn is_empty(&self) -> bool {
        self.shards.is_empty()
    }

    /// Borrows all per-device shards as a slice.
    pub fn shards(&self) -> &[M] {
        &self.shards
    }

    /// Borrows all per-device shards as a mutable slice.
    pub fn shards_mut(&mut self) -> &mut [M] {
        &mut self.shards
    }

    /// Consumes the handle and returns the underlying per-device shard vector.
    pub fn into_shards(self) -> Vec<M> {
        self.shards
    }

    /// Borrows the shard at `device_idx`, if present.
    pub fn get(&self, device_idx: usize) -> Option<&M> {
        self.shards.get(device_idx)
    }

    /// Borrows shard `0`.
    pub fn first(&self) -> &M {
        &self.shards[0]
    }

    /// Consumes the handle and returns shard `0`.
    pub fn into_first(self) -> M {
        self.shards
            .into_iter()
            .next()
            .expect("Sharded is non-empty")
    }

    /// Returns shard `0` placed on device `0`.
    pub fn unreplicate(&self) -> Result<M>
    where
        M: Module,
    {
        super::parallel::unreplicate(&self.shards)
    }

    /// Applies `f` by reference to every per-device shard.
    pub fn map<N>(&self, f: impl FnMut(&M) -> N) -> Sharded<N> {
        Sharded {
            shards: self.shards.iter().map(f).collect(),
        }
    }

    /// Applies a fallible `f` by reference to every per-device shard.
    pub fn try_map<N>(&self, mut f: impl FnMut(&M) -> Result<N>) -> Result<Sharded<N>> {
        let mut shards = Vec::with_capacity(self.shards.len());
        for s in &self.shards {
            shards.push(f(s)?);
        }
        Ok(Sharded { shards })
    }

    /// Consumes each shard and transforms it with `f`.
    pub fn into_map<N>(self, f: impl FnMut(M) -> N) -> Sharded<N> {
        Sharded {
            shards: self.shards.into_iter().map(f).collect(),
        }
    }

    /// Consumes each shard and transforms it with fallible `f`.
    pub fn try_into_map<N>(self, mut f: impl FnMut(M) -> Result<N>) -> Result<Sharded<N>> {
        let mut shards = Vec::with_capacity(self.shards.len());
        for s in self.shards {
            shards.push(f(s)?);
        }
        Ok(Sharded { shards })
    }

    /// Zips two [`Sharded`] handles with identical shard counts into per-device pairs.
    pub fn zip<N>(self, other: Sharded<N>) -> Result<Sharded<(M, N)>> {
        if self.shards.len() != other.shards.len() {
            return Err(Error::msg(format!(
                "Sharded::zip shard count mismatch: {} vs {}",
                self.shards.len(),
                other.shards.len()
            )));
        }
        Ok(Sharded {
            shards: self.shards.into_iter().zip(other.shards).collect(),
        })
    }

    /// Zips three [`Sharded`] handles with identical shard counts into per-device triples.
    pub fn zip3<B, C>(self, b: Sharded<B>, c: Sharded<C>) -> Result<Sharded<(M, B, C)>> {
        if self.shards.len() != b.shards.len() || self.shards.len() != c.shards.len() {
            return Err(Error::msg(format!(
                "Sharded::zip3 shard count mismatch: {} vs {} vs {}",
                self.shards.len(),
                b.shards.len(),
                c.shards.len()
            )));
        }
        Ok(Sharded {
            shards: self
                .shards
                .into_iter()
                .zip(b.shards)
                .zip(c.shards)
                .map(|((a, b), c)| (a, b, c))
                .collect(),
        })
    }
}

impl<A, B> Sharded<(A, B)> {
    /// Splits a handle of per-device pairs into two [`Sharded`] handles.
    pub fn unzip(self) -> (Sharded<A>, Sharded<B>) {
        let (a, b): (Vec<A>, Vec<B>) = self.shards.into_iter().unzip();
        (Sharded { shards: a }, Sharded { shards: b })
    }
}

impl<A, B, C> Sharded<(A, B, C)> {
    /// Splits a handle of per-device triples into three [`Sharded`] handles.
    pub fn unzip3(self) -> (Sharded<A>, Sharded<B>, Sharded<C>) {
        let n = self.shards.len();
        let (mut a, mut b, mut c) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for (x, y, z) in self.shards {
            a.push(x);
            b.push(y);
            c.push(z);
        }
        (
            Sharded { shards: a },
            Sharded { shards: b },
            Sharded { shards: c },
        )
    }
}

impl<M> IntoIterator for Sharded<M> {
    type Item = M;
    type IntoIter = std::vec::IntoIter<M>;

    fn into_iter(self) -> Self::IntoIter {
        self.shards.into_iter()
    }
}

impl<'a, M> IntoIterator for &'a Sharded<M> {
    type Item = &'a M;
    type IntoIter = std::slice::Iter<'a, M>;

    fn into_iter(self) -> Self::IntoIter {
        self.shards.iter()
    }
}
