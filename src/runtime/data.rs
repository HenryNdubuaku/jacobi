use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

pub struct Prefetcher<T> {
    rx: Receiver<T>,
    handle: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Prefetcher<T> {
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
            rx,
            handle: Some(handle),
        }
    }
}

impl<T> Iterator for Prefetcher<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.rx.recv().ok()
    }
}

impl<T> Drop for Prefetcher<T> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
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
