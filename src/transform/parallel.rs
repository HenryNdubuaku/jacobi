use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::rc::Rc;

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

type PmapSigKey = (
    usize,
    usize,
    Precision,
    Option<Dtype>,
    Vec<(Vec<usize>, Dtype)>,
);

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

struct CompiledPmapEntry<O> {
    executable: Rc<LoadedExecutable>,

    captured_per_device: Vec<Vec<Rc<Buffer>>>,
    donated: Vec<bool>,
    out_template: O,
    out_meta: Vec<(Vec<usize>, Dtype)>,
    uses_rng: bool,
    debug_meta: Vec<(String, Dtype)>,
}

pub struct PmapFn<I, O, F> {
    engine: Option<Engine>,
    func: F,
    cache: RefCell<BoundedCache<PmapSigKey, CompiledPmapEntry<O>>>,
    num_devices_override: Option<usize>,
    donate_buffers: bool,
    strict_donation: bool,
    donation_copy_count: Cell<usize>,
    autocast_dtype: Option<Dtype>,
    _marker: PhantomData<fn(I) -> O>,
}

pub fn pmap<I, O, F>(func: F) -> PmapFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    PmapFn {
        engine: None,
        func,
        cache: RefCell::new(BoundedCache::new(DEFAULT_FN_CACHE_MAX)),
        num_devices_override: None,
        donate_buffers: true,
        strict_donation: false,
        donation_copy_count: Cell::new(0),
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

pub fn pmap_on<I, O, F>(engine: &Engine, func: F) -> PmapFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    PmapFn {
        engine: Some(engine.clone()),
        func,
        cache: RefCell::new(BoundedCache::new(DEFAULT_FN_CACHE_MAX)),
        num_devices_override: None,
        donate_buffers: true,
        strict_donation: false,
        donation_copy_count: Cell::new(0),
        autocast_dtype: None,
        _marker: PhantomData,
    }
}

impl<I, O, F> PmapFn<I, O, F>
where
    I: Module,
    O: Module,
    F: Fn(I) -> O,
{
    pub fn num_devices(mut self, n: usize) -> Self {
        self.num_devices_override = Some(n.max(1));
        self
    }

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

    /// Caps the number of signature-specialized entries cached by this `PmapFn` (default `64`).
    pub fn max_cache_entries(self, max_entries: usize) -> Self {
        self.cache.borrow_mut().set_max_entries(max_entries);
        self
    }

    /// Drops all cached executables and captured per-device buffers held by this `PmapFn`.
    pub fn clear_cache(&self) {
        self.cache.borrow_mut().clear();
    }

    /// Number of compiled signature entries currently cached by this `PmapFn`.
    pub fn cache_len(&self) -> usize {
        self.cache.borrow().len()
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

    fn get_or_compile(
        &self,
        engine: &Engine,
        n_devs: usize,
        example: &I,
        need_mlir: bool,
    ) -> Result<(PmapSigKey, Option<String>)> {
        let in_leaves = leaves(example);
        for t in &in_leaves {
            t.check()?;
        }
        let sig: Vec<(Vec<usize>, Dtype)> =
            in_leaves.iter().map(|t| (t.shape(), t.dtype())).collect();
        let key: PmapSigKey = (
            engine.id(),
            n_devs,
            active_precision(),
            self.autocast_dtype.or_else(active_autocast),
            sig,
        );
        let already_cached = self.cache.borrow().contains_key(&key);
        if already_cached && !need_mlir {
            return Ok((key, None));
        }

        let (out_tree, trace) = with_new_trace(|| {
            let param_tensors: Vec<Tensor> = with_active_trace(|tr| {
                tr.collective = Some(CollectiveContext::pmap(n_devs));
                in_leaves
                    .iter()
                    .map(|t| {
                        let bval = tr.add_param(t.shape(), t.dtype());
                        tr.wrap(bval)
                    })
                    .collect()
            })
            .unwrap();
            let traced_in = match unflatten(example, &param_tensors) {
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
        let out_template = out_tree.ok_or_else(|| Error::msg("pmap tracing failed"))?;
        let out_leaves = leaves(&out_template);
        let mut trace = trace;
        let mut out_vals: Vec<Val> = Vec::with_capacity(out_leaves.len());
        for t in &out_leaves {
            let b = trace.lift(t)?;
            if b.bdims != 0 {
                return Err(Error::msg("pmap output still has unclosed vmap batch dims"));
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
        let mut captured_per_device: Vec<Vec<Rc<Buffer>>> = Vec::with_capacity(n_devs);
        for d in 0..n_devs {
            let mut dev_caps = Vec::with_capacity(captured_outer.len());
            for c in &captured_outer {
                if c.buffer.device_index().unwrap_or(0) == d {
                    dev_caps.push(Rc::clone(&c.buffer));
                } else {
                    dev_caps.push(Rc::new(engine.copy_to_device(&c.buffer, d)?));
                }
            }
            captured_per_device.push(dev_caps);
        }

        self.cache.borrow_mut().insert(
            key.clone(),
            CompiledPmapEntry {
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

    pub fn call(&self, inputs: Vec<I>) -> Result<Vec<O>> {
        if inputs.is_empty() {
            return Err(Error::msg("pmap::call received an empty device input list"));
        }
        let first_leaves = leaves(&inputs[0]);
        let engine = self.resolve_engine(&first_leaves)?;
        let avail = engine.num_devices()?;
        let expected_devs = self.num_devices_override.unwrap_or(avail);
        if inputs.len() != expected_devs {
            return Err(Error::msg(format!(
                "pmap expected {} per-device inputs, got {} (available addressable devices: {})",
                expected_devs,
                inputs.len(),
                avail
            )));
        }
        if expected_devs > avail {
            return Err(Error::msg(format!(
                "pmap requested {} devices, but only {} addressable PJRT devices are available",
                expected_devs, avail
            )));
        }

        let (key, _) = self.get_or_compile(&engine, expected_devs, &inputs[0], false)?;
        drop(first_leaves);

        let expected_sig = &key.4;
        let mut all_dev_leaves: Vec<Vec<Tensor>> = Vec::with_capacity(expected_devs);
        for (d, item) in inputs.into_iter().enumerate() {
            let ls = leaves(&item);
            if ls.len() != expected_sig.len() {
                return Err(Error::msg(format!(
                    "pmap device {} has {} leaves, expected {}",
                    d,
                    ls.len(),
                    expected_sig.len()
                )));
            }
            for (i, t) in ls.iter().enumerate() {
                t.check()?;
                if (t.shape(), t.dtype()) != expected_sig[i] {
                    return Err(Error::msg(format!(
                        "pmap device {} leaf {} has {:?}:{}, expected {:?}:{}",
                        d,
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

        let mut rng_keys_per_dev: Vec<Option<Buffer>> = Vec::with_capacity(expected_devs);
        if entry.uses_rng {
            let base = crate::rng::take_rng_device_buffer(&engine)?;
            let host = engine.download(&base)?;
            let base_words = match host.data() {
                crate::runtime::HostData::U32(v) if v.len() >= 2 => [v[0], v[1]],
                _ => [0u32, 0u32],
            };
            for d in 0..expected_devs {
                let k = crate::runtime::HostTensor::from_u32(
                    vec![
                        base_words[0].wrapping_add(d as u32),
                        base_words[1].wrapping_add(1),
                    ],
                    vec![2],
                )?;
                rng_keys_per_dev.push(Some(engine.upload_on_device(&k, d)?));
            }
        } else {
            for _ in 0..expected_devs {
                rng_keys_per_dev.push(None);
            }
        }

        let mut owned_per_dev: Vec<Vec<InputBuf>> = Vec::with_capacity(expected_devs);
        for (d, dev_leaves) in all_dev_leaves.into_iter().enumerate() {
            let cap_count = entry.captured_per_device[d].len();
            let mut dev_bufs =
                Vec::with_capacity(dev_leaves.len() + cap_count + usize::from(entry.uses_rng));
            for (i, t) in dev_leaves.into_iter().enumerate() {
                let on_dev = t.device_index().unwrap_or(usize::MAX) == d;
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
                        dev_bufs.push(InputBuf::Owned(engine.copy_to_device(&shared, d)?));
                    }
                } else if on_dev {
                    dev_bufs.push(InputBuf::Shared(t.share_buffer(&engine)?));
                } else {
                    let shared = t.share_buffer(&engine)?;
                    dev_bufs.push(InputBuf::Owned(engine.copy_to_device(&shared, d)?));
                }
            }
            for cap in &entry.captured_per_device[d] {
                dev_bufs.push(InputBuf::Shared(Rc::clone(cap)));
            }
            if let Some(rng_buf) = rng_keys_per_dev[d].take() {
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
                        emit_debug_host(&format!("{}[dev={}]", label, d), &host, *dt);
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

        let mut results = Vec::with_capacity(expected_devs);
        for (d, dev_bufs) in all_out_bufs.into_iter().enumerate() {
            let tensors: Vec<Tensor> = dev_bufs
                .into_iter()
                .zip(&entry.out_meta)
                .map(|(buf, (shape, dtype))| {
                    Tensor::from_device_buffer(engine.clone(), buf, shape.clone(), *dtype)
                })
                .collect();
            for (idx, t) in tensors.iter().enumerate() {
                check_tensor_nans(&format!("pmap dev {} output[{}]", d, idx), t)?;
            }
            results.push(unflatten(&entry.out_template, &tensors)?);
        }
        Ok(results)
    }

    pub fn mlir(&self, example: &I) -> Result<String> {
        let in_leaves = leaves(example);
        let engine = self.resolve_engine(&in_leaves)?;
        let n_devs = self
            .num_devices_override
            .unwrap_or_else(|| engine.num_devices().unwrap_or(1));
        let (_, mlir) = self.get_or_compile(&engine, n_devs, example, true)?;
        Ok(mlir.unwrap_or_default())
    }

    /// Executes the compiled `pmap` program on a typed [`super::sharding::Sharded`] handle.
    pub fn call_sharded(
        &self,
        inputs: super::sharding::Sharded<I>,
    ) -> Result<super::sharding::Sharded<O>> {
        let out = self.call(inputs.into_shards())?;
        super::sharding::Sharded::from_shards(out)
    }
}

pub fn replicate<M: Module>(value: &M) -> Result<Vec<M>> {
    let ls = leaves(value);
    let refs: Vec<&Tensor> = ls.iter().collect();
    let engine = match find_engine(&refs)? {
        Some(e) => e,
        None => default_engine()?,
    };
    let n = engine.num_devices()?;
    replicate_n(value, n)
}

pub fn replicate_n<M: Module>(value: &M, n: usize) -> Result<Vec<M>> {
    if n == 0 {
        return Err(Error::msg("replicate_n requires n >= 1"));
    }
    let ls = leaves(value);
    for t in &ls {
        t.check()?;
    }
    let mut replicas = Vec::with_capacity(n);
    for d in 0..n {
        let mut dev_leaves = Vec::with_capacity(ls.len());
        for t in &ls {
            dev_leaves.push(t.to_device(d)?);
        }
        replicas.push(unflatten(value, &dev_leaves)?);
    }
    Ok(replicas)
}

pub fn unreplicate<M: Module>(replicas: &[M]) -> Result<M> {
    let first = replicas
        .first()
        .ok_or_else(|| Error::msg("unreplicate received an empty slice"))?;
    let ls = leaves(first);
    let mut out_leaves = Vec::with_capacity(ls.len());
    for t in &ls {
        if t.device_index().unwrap_or(0) == 0 {
            out_leaves.push(t.clone());
        } else {
            out_leaves.push(t.to_device(0)?);
        }
    }
    unflatten(first, &out_leaves)
}

pub fn shard_batch(tensor: &Tensor) -> Result<Vec<Tensor>> {
    let engine = match find_engine(&[tensor])? {
        Some(e) => e,
        None => default_engine()?,
    };
    let n = engine.num_devices()?;
    shard_batch_n(tensor, n)
}

pub fn shard_batch_n(tensor: &Tensor, n: usize) -> Result<Vec<Tensor>> {
    tensor.check()?;
    if n == 0 {
        return Err(Error::msg("shard_batch_n requires n >= 1"));
    }
    let shape = tensor.shape();
    if shape.is_empty() || shape[0] % n != 0 {
        return Err(Error::msg(format!(
            "cannot shard tensor of shape {:?} evenly across {} devices along axis 0",
            shape, n
        )));
    }
    let chunks = tensor.chunk(n, 0);
    let mut placed = Vec::with_capacity(n);
    for (d, c) in chunks.into_iter().enumerate() {
        placed.push(c.to_device(d)?);
    }
    Ok(placed)
}

pub fn gather_shards(shards: &[Tensor]) -> Result<Tensor> {
    if shards.is_empty() {
        return Err(Error::msg("gather_shards received an empty slice"));
    }
    let mut on_dev0 = Vec::with_capacity(shards.len());
    for s in shards {
        s.check()?;
        if s.device_index().unwrap_or(0) == 0 {
            on_dev0.push(s.clone());
        } else {
            on_dev0.push(s.to_device(0)?);
        }
    }
    let refs: Vec<&Tensor> = on_dev0.iter().collect();
    let cat = Tensor::concat(&refs, 0);
    cat.check()?;
    Ok(cat)
}

pub(crate) fn all_reduce_tensor(x: &Tensor, reducer: &str, axis_name: Option<&str>) -> Tensor {
    if !is_tracing() {
        return x.clone();
    }
    with_active_trace(|tr| {
        let Some(ctx) = tr.collective.as_mut() else {
            return x.clone();
        };
        let groups = match axis_name {
            Some(name) => match ctx.axis_groups.get(name) {
                Some(g) => g.clone(),
                None => {
                    tr.record_error(Error::msg(format!("unknown mesh axis '{}'", name)));
                    let dummy = tr.dummy();
                    return tr.wrap(dummy);
                }
            },
            None => ctx.default_groups.clone(),
        };
        let group_size = groups.first().map(|g| g.len()).unwrap_or(1);
        if group_size <= 1 {
            return x.clone();
        }
        let channel_id = ctx.alloc_channel_id();
        match tr.lift(x) {
            Ok(bval) => {
                let out = tr.graph.emit(
                    OpKind::AllReduce {
                        reducer: reducer.to_string(),
                        replica_groups: groups,
                        channel_id,
                    },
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
                let dummy = tr.dummy();
                tr.wrap(dummy)
            }
        }
    })
    .unwrap()
}

pub(crate) fn active_group_size(axis_name: Option<&str>) -> usize {
    if !is_tracing() {
        return 1;
    }
    with_active_trace(|tr| match &tr.collective {
        Some(ctx) => {
            let groups = match axis_name {
                Some(name) => ctx.axis_groups.get(name),
                None => Some(&ctx.default_groups),
            };
            groups.and_then(|g| g.first()).map(|r| r.len()).unwrap_or(1)
        }
        None => 1,
    })
    .unwrap_or(1)
}

pub fn psum<M: Module>(value: &M) -> M {
    module_map(value, |t| all_reduce_tensor(t, "add", None))
}

pub fn pmean<M: Module>(value: &M) -> M {
    let n = active_group_size(None);
    if n <= 1 {
        return value.clone_via_leaves();
    }
    let scale = 1.0 / n as f64;
    module_map(value, |t| {
        let summed = all_reduce_tensor(t, "add", None);
        if summed.dtype().is_float() {
            let s = Tensor::constant(scale, summed.dtype());
            &summed * &s
        } else {
            summed
        }
    })
}

pub fn pmax<M: Module>(value: &M) -> M {
    module_map(value, |t| all_reduce_tensor(t, "maximum", None))
}

pub fn pmin<M: Module>(value: &M) -> M {
    module_map(value, |t| all_reduce_tensor(t, "minimum", None))
}

pub fn all_gather(tensor: &Tensor, axis: usize) -> Tensor {
    all_gather_in_group(tensor, axis, None)
}

pub(crate) fn all_gather_in_group(tensor: &Tensor, axis: usize, axis_name: Option<&str>) -> Tensor {
    if !is_tracing() {
        return tensor.clone();
    }
    with_active_trace(|tr| {
        let Some(ctx) = tr.collective.as_mut() else {
            return tensor.clone();
        };
        let groups = match axis_name {
            Some(name) => match ctx.axis_groups.get(name) {
                Some(g) => g.clone(),
                None => {
                    tr.record_error(Error::msg(format!("unknown mesh axis '{}'", name)));
                    let dummy = tr.dummy();
                    return tr.wrap(dummy);
                }
            },
            None => ctx.default_groups.clone(),
        };
        let group_size = groups.first().map(|g| g.len()).unwrap_or(1);
        if group_size <= 1 {
            return tensor.clone();
        }
        let channel_id = ctx.alloc_channel_id();
        match tr.lift(tensor) {
            Ok(bval) => {
                let rank = bval.val.shape.len().saturating_sub(bval.bdims);
                if axis >= rank {
                    tr.record_error(Error::msg(format!(
                        "all_gather axis {} out of bounds for rank {}",
                        axis, rank
                    )));
                    let dummy = tr.dummy();
                    return tr.wrap(dummy);
                }
                let phys_dim = bval.bdims + axis;
                let mut out_shape = bval.val.shape.clone();
                out_shape[phys_dim] *= group_size;
                let out = tr.graph.emit(
                    OpKind::AllGather {
                        dim: phys_dim,
                        replica_groups: groups,
                        channel_id,
                    },
                    vec![bval.val.id],
                    out_shape,
                    bval.val.dtype,
                );
                tr.wrap(BVal {
                    val: out,
                    bdims: bval.bdims,
                })
            }
            Err(e) => {
                tr.record_error(e);
                let dummy = tr.dummy();
                tr.wrap(dummy)
            }
        }
    })
    .unwrap()
}

pub(crate) fn all_to_all_in_group(
    tensor: &Tensor,
    split_dim: usize,
    concat_dim: usize,
    axis_name: Option<&str>,
) -> Tensor {
    if !is_tracing() {
        return tensor.clone();
    }
    with_active_trace(|tr| {
        let Some(ctx) = tr.collective.as_mut() else {
            return tensor.clone();
        };
        let groups = match axis_name {
            Some(name) => match ctx.axis_groups.get(name) {
                Some(g) => g.clone(),
                None => {
                    tr.record_error(Error::msg(format!("unknown mesh axis '{}'", name)));
                    let dummy = tr.dummy();
                    return tr.wrap(dummy);
                }
            },
            None => ctx.default_groups.clone(),
        };
        let group_size = groups.first().map(|g| g.len()).unwrap_or(1);
        if group_size <= 1 {
            return tensor.clone();
        }
        let channel_id = ctx.alloc_channel_id();
        match tr.lift(tensor) {
            Ok(bval) => {
                let rank = bval.val.shape.len().saturating_sub(bval.bdims);
                if split_dim >= rank || concat_dim >= rank {
                    tr.record_error(Error::msg(format!(
                        "all_to_all dims ({}, {}) out of bounds for rank {}",
                        split_dim, concat_dim, rank
                    )));
                    let dummy = tr.dummy();
                    return tr.wrap(dummy);
                }
                let phys_split = bval.bdims + split_dim;
                let phys_concat = bval.bdims + concat_dim;
                if bval.val.shape[phys_split] % group_size != 0 {
                    tr.record_error(Error::msg(format!(
                        "all_to_all split_dim {} (size {}) must be divisible by group size {}",
                        split_dim, bval.val.shape[phys_split], group_size
                    )));
                    let dummy = tr.dummy();
                    return tr.wrap(dummy);
                }
                let mut out_shape = bval.val.shape.clone();
                out_shape[phys_split] /= group_size;
                out_shape[phys_concat] *= group_size;
                let out = tr.graph.emit(
                    OpKind::AllToAll {
                        split_dim: phys_split,
                        concat_dim: phys_concat,
                        split_count: group_size,
                        replica_groups: groups,
                        channel_id,
                    },
                    vec![bval.val.id],
                    out_shape,
                    bval.val.dtype,
                );
                tr.wrap(BVal {
                    val: out,
                    bdims: bval.bdims,
                })
            }
            Err(e) => {
                tr.record_error(e);
                let dummy = tr.dummy();
                tr.wrap(dummy)
            }
        }
    })
    .unwrap()
}

pub fn replica_id() -> Tensor {
    if !is_tracing() {
        return Tensor::scalar_i32(0);
    }
    with_active_trace(|tr| {
        let is_partition = tr.collective.as_ref().map(|c| c.is_spmd).unwrap_or(false);
        let has_collective = tr
            .collective
            .as_ref()
            .map(|c| c.num_devices > 1)
            .unwrap_or(false);
        if !has_collective {
            let z = tr.graph.constant(0.0, Dtype::I32);
            return tr.wrap(BVal { val: z, bdims: 0 });
        }
        let u32_id = tr.graph.emit(
            OpKind::ReplicaId { is_partition },
            vec![],
            vec![],
            Dtype::U32,
        );
        let i32_id = tr.graph.convert(&u32_id, Dtype::I32);
        tr.wrap(BVal {
            val: i32_id,
            bdims: 0,
        })
    })
    .unwrap()
}
