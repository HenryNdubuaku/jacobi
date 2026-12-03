use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

pub type StageStream<T> = Box<dyn FnMut(usize) -> T + Send>;
pub type StageFactory<T> = Arc<dyn Fn(usize) -> StageStream<T> + Send + Sync>;

enum PrefetchMode<T> {
    Single {
        rx: Option<Receiver<T>>,
        handle: Option<JoinHandle<()>>,
    },
    Parallel {
        rx: Option<Receiver<(usize, T)>>,
        work_tx: Option<SyncSender<usize>>,
        stop: Arc<AtomicBool>,
        handles: Vec<JoinHandle<()>>,
        reorder: BTreeMap<usize, T>,
        next_submit: usize,
        next_step: usize,
        end_step: usize,
    },
    Staged {
        done_rx: Option<Receiver<(usize, T)>>,
        task_txs: Vec<SyncSender<(usize, usize)>>,
        stop: Arc<AtomicBool>,
        handles: Vec<JoinHandle<()>>,
        reorder: BTreeMap<usize, T>,
        schedule: Vec<(usize, usize)>,
        submit_idx: usize,
        yield_idx: usize,
    },
    Pooled {
        rx: Option<Receiver<T>>,
        free_tx: Option<SyncSender<T>>,
        stop: Arc<AtomicBool>,
        handle: Option<JoinHandle<()>>,
    },
}

/// Background host prefetcher supporting single-stream, multi-worker ordered, and staged pipelines.
pub struct Prefetcher<T> {
    mode: PrefetchMode<T>,
}

impl<T: Send + 'static> Prefetcher<T> {
    /// Prefetches items from a single iterator on one background thread with queue `depth`.
    pub fn new<I>(iter: I, depth: usize) -> Self
    where
        I: IntoIterator<Item = T> + Send + 'static,
    {
        let (tx, rx) = mpsc::sync_channel(depth.max(1));
        let handle = thread::spawn(move || {
            for item in iter {
                if tx.send(item).is_err() {
                    break;
                }
            }
        });
        Self {
            mode: PrefetchMode::Single {
                rx: Some(rx),
                handle: Some(handle),
            },
        }
    }

    /// Prefetches `start_step..end_step` across `num_workers` background threads, yielding strictly
    /// in order while capping total in-flight and buffered steps at `depth.max(num_workers)`.
    pub fn parallel<F>(
        start_step: usize,
        end_step: usize,
        num_workers: usize,
        depth: usize,
        make_batch: F,
    ) -> Self
    where
        F: Fn(usize) -> T + Send + Sync + 'static,
    {
        let n_workers = num_workers.max(1);
        let cap = depth.max(n_workers);
        let (work_tx, work_rx) = mpsc::sync_channel::<usize>(cap);
        let work_rx = Arc::new(Mutex::new(work_rx));
        let (done_tx, done_rx) = mpsc::sync_channel::<(usize, T)>(cap);
        let stop = Arc::new(AtomicBool::new(false));
        let maker = Arc::new(make_batch);
        let mut handles = Vec::with_capacity(n_workers);

        for _ in 0..n_workers {
            let work_c = Arc::clone(&work_rx);
            let tx_c = done_tx.clone();
            let stop_c = Arc::clone(&stop);
            let maker_c = Arc::clone(&maker);
            handles.push(thread::spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    let step = {
                        let Ok(guard) = work_c.lock() else {
                            break;
                        };
                        match guard.recv() {
                            Ok(s) => s,
                            Err(_) => break,
                        }
                    };
                    if stop_c.load(Ordering::Relaxed) {
                        break;
                    }
                    let item = maker_c(step);
                    if tx_c.send((step, item)).is_err() {
                        break;
                    }
                }
            }));
        }

        drop(done_tx);
        let mut next_submit = start_step;
        let initial = end_step.saturating_sub(start_step).min(cap);
        for _ in 0..initial {
            if work_tx.send(next_submit).is_err() {
                break;
            }
            next_submit += 1;
        }
        Self {
            mode: PrefetchMode::Parallel {
                rx: Some(done_rx),
                work_tx: Some(work_tx),
                stop,
                handles,
                reorder: BTreeMap::new(),
                next_submit,
                next_step: start_step,
                end_step,
            },
        }
    }

    /// Prefetches multi-stage curriculum steps `begin..end` across `num_workers` stateful worker streams.
    pub fn staged(
        stages: Vec<(usize, StageFactory<T>)>,
        begin: usize,
        end: usize,
        num_workers: usize,
        depth: usize,
    ) -> Self {
        let n_workers = num_workers.max(1);
        let q_depth = depth.max(n_workers + 4);
        let mut kept: Vec<(usize, usize, StageFactory<T>)> = Vec::new();

        for (i, (start, factory)) in stages.iter().enumerate() {
            let stop = if i + 1 < stages.len() {
                stages[i + 1].0
            } else {
                end
            };
            if begin < stop {
                kept.push(((*start).max(begin), stop.min(end), Arc::clone(factory)));
            }
        }

        let mut schedule = Vec::new();
        for (stage_idx, &(s, e, _)) in kept.iter().enumerate() {
            for step in s..e {
                schedule.push((stage_idx, step));
            }
        }

        let factories: Arc<Vec<StageFactory<T>>> =
            Arc::new(kept.into_iter().map(|(_, _, f)| f).collect());
        let (done_tx, done_rx) = mpsc::sync_channel::<(usize, T)>(q_depth);
        let stop = Arc::new(AtomicBool::new(false));
        let mut task_txs = Vec::with_capacity(n_workers);
        let mut handles = Vec::with_capacity(n_workers);

        for w in 0..n_workers {
            let (tx, rx) = mpsc::sync_channel::<(usize, usize)>(q_depth);
            task_txs.push(tx);
            let done_c = done_tx.clone();
            let stop_c = Arc::clone(&stop);
            let facs_c = Arc::clone(&factories);
            handles.push(thread::spawn(move || {
                let mut current: Option<usize> = None;
                let mut stream: Option<StageStream<T>> = None;
                while !stop_c.load(Ordering::Relaxed) {
                    let Ok((stage_idx, step)) = rx.recv() else {
                        break;
                    };
                    if current != Some(stage_idx) {
                        stream = Some((facs_c[stage_idx])(w));
                        current = Some(stage_idx);
                    }
                    if let Some(ref mut f) = stream {
                        let batch = f(step);
                        if done_c.send((step, batch)).is_err() {
                            break;
                        }
                    }
                }
            }));
        }

        drop(done_tx);
        let mut prefetcher = Self {
            mode: PrefetchMode::Staged {
                done_rx: Some(done_rx),
                task_txs,
                stop,
                handles,
                reorder: BTreeMap::new(),
                schedule,
                submit_idx: 0,
                yield_idx: 0,
            },
        };
        for _ in 0..q_depth {
            prefetcher.submit_staged_one();
        }
        prefetcher
    }

    /// Prefetches into a fixed pool of recycled `buffers` on a background thread, avoiding
    /// per-step host allocations and page faults. Return each consumed buffer with [`Self::recycle`].
    pub fn pooled<F>(buffers: Vec<T>, mut fill: F) -> Self
    where
        F: FnMut(&mut T) -> bool + Send + 'static,
    {
        if buffers.is_empty() {
            return Self {
                mode: PrefetchMode::Pooled {
                    rx: None,
                    free_tx: None,
                    stop: Arc::new(AtomicBool::new(true)),
                    handle: None,
                },
            };
        }
        let cap = buffers.len();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<T>(cap);
        let (free_tx, free_rx) = mpsc::sync_channel::<T>(cap);
        let stop = Arc::new(AtomicBool::new(false));
        for buf in buffers {
            let _ = free_tx.send(buf);
        }
        let stop_c = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                let Ok(mut buf) = free_rx.recv() else {
                    break;
                };
                if stop_c.load(Ordering::Relaxed) || !fill(&mut buf) {
                    break;
                }
                if ready_tx.send(buf).is_err() {
                    break;
                }
            }
        });
        Self {
            mode: PrefetchMode::Pooled {
                rx: Some(ready_rx),
                free_tx: Some(free_tx),
                stop,
                handle: Some(handle),
            },
        }
    }

    /// Returns a consumed buffer back to a [`Self::pooled`] prefetcher for reuse (no-op for other modes).
    pub fn recycle(&self, buf: T) {
        if let PrefetchMode::Pooled {
            free_tx: Some(tx),
            stop,
            ..
        } = &self.mode
        {
            if !stop.load(Ordering::Relaxed) {
                let _ = tx.send(buf);
            }
        }
    }

    fn submit_staged_one(&mut self) {
        if let PrefetchMode::Staged {
            task_txs,
            schedule,
            submit_idx,
            ..
        } = &mut self.mode
        {
            if *submit_idx >= schedule.len() {
                return;
            }
            let (stage_idx, step) = schedule[*submit_idx];
            *submit_idx += 1;
            let w = step % task_txs.len();
            let _ = task_txs[w].send((stage_idx, step));
        }
    }
}

impl<T: Send + 'static> Iterator for Prefetcher<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        match &mut self.mode {
            PrefetchMode::Single { rx, .. } => rx.as_ref()?.recv().ok(),
            PrefetchMode::Parallel {
                rx,
                work_tx,
                reorder,
                next_submit,
                next_step,
                end_step,
                ..
            } => {
                if *next_step >= *end_step {
                    return None;
                }
                loop {
                    if let Some(item) = reorder.remove(next_step) {
                        *next_step += 1;
                        if *next_submit < *end_step {
                            if let Some(tx) = work_tx.as_ref() {
                                let _ = tx.send(*next_submit);
                            }
                            *next_submit += 1;
                        }
                        return Some(item);
                    }
                    match rx.as_ref()?.recv() {
                        Ok((step, item)) => {
                            reorder.insert(step, item);
                        }
                        Err(_) => return None,
                    }
                }
            }
            PrefetchMode::Staged {
                done_rx,
                reorder,
                schedule,
                yield_idx,
                ..
            } => {
                if *yield_idx >= schedule.len() {
                    return None;
                }
                let target = schedule[*yield_idx].1;
                loop {
                    if let Some(item) = reorder.remove(&target) {
                        *yield_idx += 1;
                        self.submit_staged_one();
                        return Some(item);
                    }
                    match done_rx.as_ref()?.recv() {
                        Ok((step, item)) => {
                            reorder.insert(step, item);
                        }
                        Err(_) => return None,
                    }
                }
            }
            PrefetchMode::Pooled { rx, .. } => rx.as_ref()?.recv().ok(),
        }
    }
}

impl<T> Drop for Prefetcher<T> {
    fn drop(&mut self) {
        match &mut self.mode {
            PrefetchMode::Single { rx, handle } => {
                drop(rx.take());
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
            PrefetchMode::Parallel {
                rx,
                work_tx,
                stop,
                handles,
                reorder,
                ..
            } => {
                stop.store(true, Ordering::Relaxed);
                drop(work_tx.take());
                drop(rx.take());
                reorder.clear();
                for h in handles.drain(..) {
                    let _ = h.join();
                }
            }
            PrefetchMode::Staged {
                done_rx,
                task_txs,
                stop,
                handles,
                reorder,
                ..
            } => {
                stop.store(true, Ordering::Relaxed);
                task_txs.clear();
                drop(done_rx.take());
                reorder.clear();
                for h in handles.drain(..) {
                    let _ = h.join();
                }
            }
            PrefetchMode::Pooled {
                rx,
                free_tx,
                stop,
                handle,
            } => {
                stop.store(true, Ordering::Relaxed);
                drop(free_tx.take());
                drop(rx.take());
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
        }
    }
}

pub trait Dataset: Send + Sync {
    type Item: Send + 'static;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Self::Item;
}

impl<T: Clone + Send + Sync + 'static> Dataset for Vec<T> {
    type Item = T;

    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn get(&self, index: usize) -> T {
        self[index].clone()
    }
}

pub struct DataLoader<D, B, C> {
    dataset: Arc<D>,
    collate: Arc<C>,
    batch_size: usize,
    shuffle: bool,
    drop_last: bool,
    prefetch: usize,
    num_workers: usize,
    rank: usize,
    world_size: usize,
    start_batch: usize,
    seed: u64,
    _batch: std::marker::PhantomData<fn() -> B>,
}

impl<D, B, C> DataLoader<D, B, C>
where
    D: Dataset + 'static,
    B: Send + 'static,
    C: Fn(Vec<D::Item>) -> B + Send + Sync + 'static,
{
    pub fn new(dataset: Arc<D>, batch_size: usize, collate: C) -> Self {
        Self {
            dataset,
            collate: Arc::new(collate),
            batch_size: batch_size.max(1),
            shuffle: false,
            drop_last: false,
            prefetch: 2,
            num_workers: 1,
            rank: 0,
            world_size: 1,
            start_batch: 0,
            seed: 0x243F6A8885A308D3,
            _batch: std::marker::PhantomData,
        }
    }

    pub fn shuffle(mut self, enabled: bool) -> Self {
        self.shuffle = enabled;
        self
    }

    pub fn drop_last(mut self, enabled: bool) -> Self {
        self.drop_last = enabled;
        self
    }

    pub fn prefetch(mut self, depth: usize) -> Self {
        self.prefetch = depth.max(1);
        self
    }

    pub fn num_workers(mut self, workers: usize) -> Self {
        self.num_workers = workers.max(1);
        self
    }

    pub fn shard(mut self, rank: usize, world_size: usize) -> Self {
        let ws = world_size.max(1);
        self.world_size = ws;
        self.rank = rank % ws;
        self
    }

    pub fn start_batch(mut self, batch: usize) -> Self {
        self.start_batch = batch;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        let total = if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        };
        if self.world_size <= 1 {
            total
        } else if self.drop_last {
            total / self.world_size
        } else if self.rank < total {
            (total - self.rank).div_ceil(self.world_size)
        } else {
            0
        }
    }

    pub fn iter_epoch_from(&self, epoch: usize, start_batch: usize) -> Prefetcher<B> {
        let n = self.dataset.len();
        let indices: Option<Arc<Vec<usize>>> = if self.shuffle && n > 1 {
            let mut perm: Vec<usize> = (0..n).collect();
            let mut state = self
                .seed
                .wrapping_add((epoch as u64).wrapping_mul(0x9E3779B97F4A7C15));
            for i in (1..n).rev() {
                state = state.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z ^= z >> 31;
                let j = (z as usize) % (i + 1);
                perm.swap(i, j);
            }
            Some(Arc::new(perm))
        } else {
            None
        };
        let batch_size = self.batch_size;
        let rank = self.rank;
        let world_size = self.world_size;
        let dataset = Arc::clone(&self.dataset);
        let collate = Arc::clone(&self.collate);
        let total_local = self.num_batches();
        let begin = start_batch.min(total_local);

        let make_batch = move |local_batch: usize| -> B {
            let global_batch = local_batch * world_size + rank;
            let start = global_batch * batch_size;
            let end = (start + batch_size).min(n);
            let mut items = Vec::with_capacity(end.saturating_sub(start));
            if let Some(ref perm) = indices {
                for &idx in &perm[start..end] {
                    items.push(dataset.get(idx));
                }
            } else {
                for idx in start..end {
                    items.push(dataset.get(idx));
                }
            }
            collate(items)
        };

        if self.num_workers > 1 {
            Prefetcher::parallel(
                begin,
                total_local,
                self.num_workers,
                self.prefetch,
                make_batch,
            )
        } else {
            Prefetcher::new((begin..total_local).map(make_batch), self.prefetch)
        }
    }

    pub fn iter_epoch(&self, epoch: usize) -> Prefetcher<B> {
        self.iter_epoch_from(epoch, self.start_batch)
    }

    pub fn iter(&self) -> Prefetcher<B> {
        self.iter_epoch(0)
    }
}
