use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

pub type StageStream<T> = Box<dyn FnMut(usize) -> T + Send>;
pub type StageFactory<T> = Arc<dyn Fn(usize) -> StageStream<T> + Send + Sync>;

enum PrefetchMode<T> {
    Single {
        rx: Receiver<T>,
        handle: Option<JoinHandle<()>>,
    },
    Parallel {
        rx: Receiver<(usize, T)>,
        stop: Arc<AtomicBool>,
        handles: Vec<JoinHandle<()>>,
        reorder: BTreeMap<usize, T>,
        next_step: usize,
        end_step: usize,
    },
    Staged {
        done_rx: Receiver<(usize, T)>,
        task_txs: Vec<SyncSender<(usize, usize)>>,
        stop: Arc<AtomicBool>,
        handles: Vec<JoinHandle<()>>,
        reorder: BTreeMap<usize, T>,
        schedule: Vec<(usize, usize)>,
        submit_idx: usize,
        yield_idx: usize,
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
                rx,
                handle: Some(handle),
            },
        }
    }

    /// Prefetches `start_step..end_step` across `num_workers` background threads, yielding strictly in order.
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
        let cap = depth.max(n_workers * 2);
        let (tx, rx) = mpsc::sync_channel::<(usize, T)>(cap);
        let stop = Arc::new(AtomicBool::new(false));
        let cursor = Arc::new(AtomicUsize::new(start_step));
        let maker = Arc::new(make_batch);
        let mut handles = Vec::with_capacity(n_workers);

        for _ in 0..n_workers {
            let tx_c = tx.clone();
            let stop_c = Arc::clone(&stop);
            let cur_c = Arc::clone(&cursor);
            let maker_c = Arc::clone(&maker);
            handles.push(thread::spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    let step = cur_c.fetch_add(1, Ordering::Relaxed);
                    if step >= end_step {
                        break;
                    }
                    let item = maker_c(step);
                    if tx_c.send((step, item)).is_err() {
                        break;
                    }
                }
            }));
        }

        drop(tx);
        Self {
            mode: PrefetchMode::Parallel {
                rx,
                stop,
                handles,
                reorder: BTreeMap::new(),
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
                done_rx,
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
            PrefetchMode::Single { rx, .. } => rx.recv().ok(),
            PrefetchMode::Parallel {
                rx,
                reorder,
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
                        return Some(item);
                    }
                    match rx.recv() {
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
                    match done_rx.recv() {
                        Ok((step, item)) => {
                            reorder.insert(step, item);
                        }
                        Err(_) => return None,
                    }
                }
            }
        }
    }
}

impl<T> Drop for Prefetcher<T> {
    fn drop(&mut self) {
        match &mut self.mode {
            PrefetchMode::Single { rx, handle } => {
                while rx.try_recv().is_ok() {}
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
            PrefetchMode::Parallel {
                rx, stop, handles, ..
            } => {
                stop.store(true, Ordering::Relaxed);
                while rx.try_recv().is_ok() {}
                for h in handles.drain(..) {
                    let _ = h.join();
                }
            }
            PrefetchMode::Staged {
                done_rx,
                task_txs,
                stop,
                handles,
                ..
            } => {
                stop.store(true, Ordering::Relaxed);
                task_txs.clear();
                while done_rx.try_recv().is_ok() {}
                for h in handles.drain(..) {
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

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    pub fn iter_epoch(&self, epoch: usize) -> Prefetcher<B> {
        let n = self.dataset.len();
        let mut indices: Vec<usize> = (0..n).collect();
        if self.shuffle && n > 1 {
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
                indices.swap(i, j);
            }
        }
        let batch_size = self.batch_size;
        let drop_last = self.drop_last;
        let dataset = Arc::clone(&self.dataset);
        let collate = Arc::clone(&self.collate);
        let batches: Vec<Vec<usize>> = indices
            .chunks(batch_size)
            .filter(|chunk| !drop_last || chunk.len() == batch_size)
            .map(|chunk| chunk.to_vec())
            .collect();
        let iter = batches.into_iter().map(move |batch_idx| {
            let items: Vec<D::Item> = batch_idx.into_iter().map(|i| dataset.get(i)).collect();
            collate(items)
        });
        Prefetcher::new(iter, self.prefetch)
    }

    pub fn iter(&self) -> Prefetcher<B> {
        self.iter_epoch(0)
    }
}
