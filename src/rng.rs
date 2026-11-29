use std::cell::RefCell;

use jacobi_macros::module;

use crate::backend::pjrt::Buffer;
use crate::error::{Error, Result};
use crate::ir::graph::{BVal, Dtype, Graph, OpKind, Val};
use crate::ir::trace::{find_engine, trace_or_eager};
use crate::runtime::{Engine, HostTensor};
use crate::tensor::{Tensor, traced_or_concrete_from_f32};

// ---------------------------------------------------------------------------
// Implicit PyTorch-style thread-local RNG (backed by Threefry on device)
// ---------------------------------------------------------------------------

enum DefaultRngState {
    Seed([u32; 2]),
    Device(Tensor),
}

fn default_initial_seed() -> u64 {
    if let Ok(s) = std::env::var("JACOBI_SEED").or_else(|_| std::env::var("VECTOR_SEED")) {
        if let Ok(n) = s.parse::<u64>() {
            return n;
        }
    }
    0x243F6A8885A308D3
}

thread_local! {
    static DEFAULT_RNG: RefCell<DefaultRngState> = RefCell::new({
        let s = default_initial_seed();
        DefaultRngState::Seed([s as u32, (s >> 32) as u32])
    });
    static DEFAULT_INIT_RNG: RefCell<InitRng> = RefCell::new(InitRng::new(default_initial_seed()));
}

/// Set the deterministic seed for the current thread (PyTorch-style `manual_seed`).
///
/// Reproducibly seeds layer initialization (`Linear::new`, `Conv2d::new`, `Embedding::new`)
/// as well as all random tensor operations (`Tensor::rand`, `Tensor::randn`, `Tensor::randint`,
/// `Tensor::randperm`, `nn::dropout`, `Tensor::sample`) both eagerly and inside `jit`/`for_loop`/`vmap`.
pub fn manual_seed(seed: u64) {
    crate::ir::trace::flush_lazy_graph();
    DEFAULT_RNG.with(|cell| {
        *cell.borrow_mut() = DefaultRngState::Seed([seed as u32, (seed >> 32) as u32]);
    });
    DEFAULT_INIT_RNG.with(|cell| {
        *cell.borrow_mut() = InitRng::new(seed);
    });
}

/// Alias for [`manual_seed`].
pub fn set_seed(seed: u64) {
    manual_seed(seed);
}

pub(crate) fn take_rng_device_buffer(engine: &Engine) -> Result<Buffer> {
    enum RngSnapshot {
        Seed([u32; 2]),
        Device(Tensor),
    }
    let snapshot = DEFAULT_RNG.with(|cell| match &*cell.borrow() {
        DefaultRngState::Seed(pair) => RngSnapshot::Seed(*pair),
        DefaultRngState::Device(t) => RngSnapshot::Device(t.clone()),
    });
    match snapshot {
        RngSnapshot::Seed(pair) => {
            let host = HostTensor::from_u32(pair.to_vec(), vec![2])?;
            engine.upload(&host)
        }
        RngSnapshot::Device(t) => {
            if t.engine().as_ref() == Some(engine) {
                t.take_or_duplicate_buffer(engine)
            } else {
                // Backend changed (e.g. CPU -> Metal): transfer 8-byte key across engines.
                let host = t.to_host()?;
                engine.upload(&host)
            }
        }
    }
}

pub(crate) fn store_rng_device_buffer(engine: Engine, buf: Buffer) {
    let t = Tensor::from_device_buffer(engine, buf, vec![2], Dtype::U32);
    DEFAULT_RNG.with(|cell| {
        *cell.borrow_mut() = DefaultRngState::Device(t);
    });
}

pub(crate) fn with_default_rng<R>(f: impl FnOnce(&mut InitRng) -> R) -> R {
    DEFAULT_INIT_RNG.with(|cell| f(&mut cell.borrow_mut()))
}

/// Generate uniform `f32` values in `[0, 1)`. Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn rand(shape: &[usize]) -> Tensor {
    let shape = shape.to_vec();
    trace_or_eager(None, |tr| {
        let key = tr.next_rng_key()?;
        let bdims = tr.vmap_prefix.len();
        let mut full_shape = tr.vmap_prefix.clone();
        full_shape.extend_from_slice(&shape);
        let val = uniform_val(&mut tr.graph, &key, &full_shape, 0x1BD11BDA)?;
        Ok(BVal { val, bdims })
    })
}

/// Generate uniform `f32` values in `[lo, hi)`. Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn rand_uniform(shape: &[usize], lo: f32, hi: f32) -> Tensor {
    rand(shape) * ((hi - lo) as f64) + (lo as f64)
}

/// Generate standard normal `N(0, 1)` `f32` values. Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn randn(shape: &[usize]) -> Tensor {
    let shape = shape.to_vec();
    trace_or_eager(None, |tr| {
        let k1 = tr.next_rng_key()?;
        let k2 = tr.next_rng_key()?;
        let bdims = tr.vmap_prefix.len();
        let mut full_shape = tr.vmap_prefix.clone();
        full_shape.extend_from_slice(&shape);
        let u1_raw = uniform_val(&mut tr.graph, &k1, &full_shape, 0x1BD11BDA)?;
        let eps = tr.graph.constant(1e-7, Dtype::F32);
        let u1 = tr.graph.ewise("maximum", u1_raw, eps)?;
        let u2 = uniform_val(&mut tr.graph, &k2, &full_shape, 0x1BD11BDA)?;
        let log_u1 = tr.graph.unary("log", &u1);
        let neg2 = tr.graph.constant(-2.0, Dtype::F32);
        let prod = tr.graph.ewise("multiply", log_u1, neg2)?;
        let r = tr.graph.unary("sqrt", &prod);
        let tau = tr.graph.constant(std::f64::consts::TAU, Dtype::F32);
        let angle = tr.graph.ewise("multiply", u2, tau)?;
        let c = tr.graph.unary("cosine", &angle);
        let val = tr.graph.ewise("multiply", r, c)?;
        Ok(BVal { val, bdims })
    })
}

/// Generate random `i32` integers uniformly in `[low, high)`.
/// Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn randint(low: i64, high: i64, shape: &[usize]) -> Tensor {
    if high <= low {
        return Tensor::from_error(Error::msg(format!(
            "randint requires high > low, got [{}, {})",
            low, high
        )));
    }
    let span = (high - low) as f64;
    let u = rand(shape);
    ((u * span).floor() + (low as f64)).to_i32()
}

/// Generate a random permutation of `0..n` as `i32` indices.
/// Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn randperm(n: usize) -> Tensor {
    rand(&[n]).argsort()
}

/// Inverted dropout: zeros elements with probability `p` and rescales kept elements by `1 / (1 - p)`.
/// Works eagerly and inside `jit`, `for_loop`, `while_loop`, `grad`, and `vmap`.
pub fn dropout(x: &Tensor, p: f64) -> Tensor {
    if !(0.0..1.0).contains(&p) {
        return Tensor::from_error(Error::msg(format!(
            "dropout probability must be in [0, 1), got {}",
            p
        )));
    }
    if p == 0.0 {
        return x.clone();
    }
    let u = rand(&x.shape());
    let keep = u.ge_scalar(p);
    let scaled = x * (1.0 / (1.0 - p));
    let zeros = scaled.zeros_like();
    Tensor::where_select(&keep, &scaled, &zeros)
}

/// Sample a categorical index from a 1D logits vector via Gumbel-max.
/// Works eagerly and inside `jit`, `for_loop`, and `while_loop`.
pub fn sample(logits: &Tensor) -> Tensor {
    let shape = logits.shape();
    if shape.len() != 1 {
        return Tensor::from_error(Error::msg(format!(
            "sample expects a 1D logits vector, got shape {:?}",
            shape
        )));
    }
    let u = rand(&shape).clamp(1e-7, 1.0 - 1e-7);
    let gumbel = -(-u.log()).log();
    (logits + gumbel).argmax()
}

/// Draw Bernoulli samples (`0.0` or `1.0` as `f32`) with success probability `p`.
/// Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn bernoulli(p: f64, shape: &[usize]) -> Tensor {
    if !(0.0..=1.0).contains(&p) {
        return Tensor::from_error(Error::msg(format!(
            "bernoulli probability must be in [0, 1], got {}",
            p
        )));
    }
    rand(shape).lt_scalar(p).where_scalars(1.0, 0.0)
}

/// Sample from a standard normal `N(0, 1)` truncated to `[lo, hi]` via inverse CDF.
/// Works eagerly and inside `jit`, `for_loop`, `while_loop`, and `vmap`.
pub fn truncated_normal(shape: &[usize], lo: f64, hi: f64) -> Tensor {
    if lo.partial_cmp(&hi) != Some(std::cmp::Ordering::Less) {
        return Tensor::from_error(Error::msg(format!(
            "truncated_normal requires lo < hi, got [{}, {}]",
            lo, hi
        )));
    }
    let p_lo = norm_cdf_f64(lo).clamp(1e-7, 1.0 - 1e-7);
    let p_hi = norm_cdf_f64(hi).clamp(1e-7, 1.0 - 1e-7);
    let u = rand_uniform(shape, p_lo as f32, p_hi as f32).clamp(1e-7, 1.0 - 1e-7);
    ndtri_tensor(&u).clamp(lo, hi)
}

/// Kaiming / He normal initialization (`std = sqrt(2 / fan_in)`).
/// Infers `fan_in` from `shape` (`shape[0]` for 2D `[in, out]`, or `prod(shape[..rank-1])` for conv kernels `[K..., Cin, Cout]`).
pub fn kaiming_normal(shape: &[usize]) -> Tensor {
    let fan_in = infer_fan_in(shape);
    let std = (2.0 / fan_in as f64).sqrt();
    randn(shape) * std
}

/// Kaiming / He uniform initialization (`limit = sqrt(6 / fan_in)`).
pub fn kaiming_uniform(shape: &[usize]) -> Tensor {
    let fan_in = infer_fan_in(shape);
    let limit = (6.0 / fan_in as f64).sqrt() as f32;
    rand_uniform(shape, -limit, limit)
}

/// Top-k categorical sampling from a 1D logits vector with temperature scaling.
/// Works eagerly and inside `jit` and `for_loop`.
pub fn sample_top_k(logits: &Tensor, k: usize, temperature: f64) -> Tensor {
    let shape = logits.shape();
    if shape.is_empty() || shape.contains(&0) {
        return Tensor::from_error(Error::msg(format!(
            "sample_top_k expects a non-empty tensor with rank >= 1, got shape {:?}",
            shape
        )));
    }
    if shape.len() > 1 {
        let vocab = *shape.last().unwrap();
        let batch: usize = shape[..shape.len() - 1].iter().product();
        let flat = logits.reshape(&[batch, vocab]);
        let sampled =
            crate::transform::vmap(|row: Tensor| sample_top_k(&row, k, temperature), &flat);
        return sampled.reshape(&shape[..shape.len() - 1]);
    }
    if temperature <= 0.0 {
        return logits.argmax();
    }
    let vocab = shape[0];
    let scaled = logits / temperature;
    let k = k.clamp(1, vocab);
    if k == vocab {
        return sample(&scaled);
    }
    let (top_logits, top_idx) = scaled.top_k(k);
    let picked = sample(&top_logits);
    top_idx.take(&picked)
}

/// Top-p (nucleus) categorical sampling along the last axis (`[..., V] -> [...]`) with temperature scaling.
/// Keeps the smallest prefix of highest-probability tokens whose cumulative probability reaches `p`.
/// Works eagerly and inside `jit` and `for_loop`.
pub fn sample_top_p(logits: &Tensor, p: f64, temperature: f64) -> Tensor {
    let shape = logits.shape();
    if shape.is_empty() || shape.contains(&0) {
        return Tensor::from_error(Error::msg(format!(
            "sample_top_p expects a non-empty tensor with rank >= 1, got shape {:?}",
            shape
        )));
    }
    if shape.len() > 1 {
        let vocab = *shape.last().unwrap();
        let batch: usize = shape[..shape.len() - 1].iter().product();
        let flat = logits.reshape(&[batch, vocab]);
        let sampled =
            crate::transform::vmap(|row: Tensor| sample_top_p(&row, p, temperature), &flat);
        return sampled.reshape(&shape[..shape.len() - 1]);
    }
    if temperature <= 0.0 || p <= 0.0 {
        return logits.argmax();
    }
    let scaled = logits / temperature;
    if p >= 1.0 {
        return sample(&scaled);
    }
    let sorted_idx = scaled.argsort().reverse(&[0]);
    let sorted_logits = scaled.take(&sorted_idx);
    let sorted_probs = sorted_logits.softmax();
    let cum_before = sorted_probs.cumsum() - &sorted_probs;
    let keep = cum_before.lt_scalar(p);
    let neg_inf = Tensor::constant(-1e9, sorted_logits.dtype());
    let masked_logits = Tensor::where_select(&keep, &sorted_logits, &neg_inf);
    let picked = sample(&masked_logits);
    sorted_idx.take(&picked)
}

fn infer_fan_in(shape: &[usize]) -> usize {
    match shape.len() {
        0 => 1,
        1 => shape[0].max(1),
        2 => shape[0].max(1),
        n => shape[..n - 1].iter().product::<usize>().max(1),
    }
}

fn norm_cdf_f64(x: f64) -> f64 {
    0.5 * (1.0 + erf_f64(x / std::f64::consts::SQRT_2))
}

fn erf_f64(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Acklam's rational approximation to the inverse standard normal CDF (`ndtri`).
fn ndtri_tensor(p: &Tensor) -> Tensor {
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    // Central region
    let q = p - 0.5;
    let r = &q * &q;
    let c_num = (((((-3.969683028665376e+01 * &r + 2.209460984245205e+02) * &r
        - 2.759285104469687e+02)
        * &r
        + 1.383_577_518_672_69e2)
        * &r
        - 3.066479806614716e+01)
        * &r
        + 2.506628277459239e+00)
        * &q;
    let c_den = (((((-5.447609879822406e+01 * &r + 1.615858368580409e+02) * &r
        - 1.556989798598866e+02)
        * &r
        + 6.680131188771972e+01)
        * &r
        - 1.328068155288572e+01)
        * &r)
        + 1.0;
    let central = c_num / c_den;

    // Tail regions (symmetric via min(p, 1 - p))
    let p_tail = p.minimum(&(1.0 - p)).max_scalar(1e-7);
    let qt = (p_tail.log() * -2.0).sqrt();
    let t_num = (((((-7.784894002430293e-03 * &qt - 3.223964580411365e-01) * &qt
        - 2.400758277161838e+00)
        * &qt
        - 2.549732539343734e+00)
        * &qt
        + 4.374664141464968e+00)
        * &qt)
        + 2.938163982698783e+00;
    let t_den = ((((7.784695709041462e-03 * &qt + 3.224671290700398e-01) * &qt
        + 2.445134137142996e+00)
        * &qt
        + 3.754408661907416e+00)
        * &qt)
        + 1.0;
    let lower_tail = t_num / t_den;
    let upper_tail = -&lower_tail;

    let is_low = p.lt_scalar(P_LOW);
    let is_high = p.gt_scalar(P_HIGH);
    let mid_or_high = Tensor::where_select(&is_high, &upper_tail, &central);
    Tensor::where_select(&is_low, &lower_tail, &mid_or_high)
}

// ---------------------------------------------------------------------------
// Optional explicit functional PRNG Key (for advanced / custom functional code)
// ---------------------------------------------------------------------------

/// Explicit stateless counter-based PRNG key (`[2]` `u32` tensor).
///
/// Most users should use [`manual_seed`] with [`Tensor::rand`], [`Tensor::randn`],
/// [`Tensor::randint`], [`Tensor::randperm`], [`crate::nn::dropout`], and [`Tensor::sample`],
/// which automatically thread PRNG state through `jit`, `for_loop`, `while_loop`, and `vmap`.
/// `Key` is available when you explicitly want manual functional key splitting.
#[module]
#[derive(Debug)]
pub struct Key(pub Tensor);

impl Key {
    /// Create a PRNG key from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        Self(Tensor::from_u32(&[lo, hi], &[2]))
    }

    /// Create a PRNG key from system entropy (or `JACOBI_SEED` if set).
    pub fn from_entropy() -> Self {
        let env_seed = std::env::var("JACOBI_SEED").or_else(|_| std::env::var("VECTOR_SEED"));
        let seed = match env_seed {
            Ok(s) => match s.parse::<u64>() {
                Ok(n) => n,
                Err(_) => {
                    return Self(Tensor::from_error(Error::msg(format!(
                        "JACOBI_SEED must be an integer, got {}",
                        s
                    ))));
                }
            },
            Err(_) => {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0x243F6A8885A308D3);
                splitmix64(now ^ (std::process::id() as u64))
            }
        };
        Self::new(seed)
    }

    /// Split a key into two statistically independent keys.
    pub fn split(&self) -> (Key, Key) {
        let eng = match find_engine(&[&self.0]) {
            Ok(e) => e,
            Err(e) => {
                return (
                    Key(Tensor::from_error(e.clone())),
                    Key(Tensor::from_error(e)),
                );
            }
        };
        let raw = trace_or_eager(eng.as_ref(), |tr| {
            let k = tr.lift(&self.0)?;
            let bits = threefry_u32(&mut tr.graph, &k.val, 4, 0x517CC1B7)?;
            Ok(BVal {
                val: bits,
                bdims: 0,
            })
        });
        let k1 = raw.slice_axis(0, 0, 2);
        let k2 = raw.slice_axis(0, 2, 4);
        (Key(k1), Key(k2))
    }

    /// Split a key into `n` independent keys.
    pub fn split_n(&self, n: usize) -> Vec<Key> {
        let eng = match find_engine(&[&self.0]) {
            Ok(e) => e,
            Err(e) => return vec![Key(Tensor::from_error(e)); n],
        };
        let raw = trace_or_eager(eng.as_ref(), |tr| {
            let k = tr.lift(&self.0)?;
            let bits = threefry_u32(&mut tr.graph, &k.val, n * 2, 0x9E3779B9)?;
            Ok(BVal {
                val: bits,
                bdims: 0,
            })
        });
        (0..n)
            .map(|i| Key(raw.slice_axis(0, i * 2, i * 2 + 2)))
            .collect()
    }

    /// Mix an integer/scalar tensor (e.g. loop step) into the key.
    pub fn fold_in(&self, data: &Tensor) -> Key {
        let eng = match find_engine(&[&self.0, data]) {
            Ok(e) => e,
            Err(e) => return Key(Tensor::from_error(e)),
        };
        let out = trace_or_eager(eng.as_ref(), |tr| {
            let k = tr.lift(&self.0)?;
            let d = tr.lift(data)?;
            let du = tr.graph.convert(&d.val, Dtype::U32);
            let k0 = slice_scalar(&mut tr.graph, &k.val, 0);
            let k1 = slice_scalar(&mut tr.graph, &k.val, 1);
            let mixed = tr.graph.ewise("xor", k1, du)?;
            let pair = stack_u32_pair(&mut tr.graph, k0, mixed);
            let bits = threefry_u32(&mut tr.graph, &pair, 2, 0xA5A5A5A5)?;
            Ok(BVal {
                val: bits,
                bdims: 0,
            })
        });
        Key(out)
    }

    /// Sample uniform `f32` values in `[0, 1)`.
    pub fn uniform(&self, shape: &[usize]) -> Tensor {
        let eng = match find_engine(&[&self.0]) {
            Ok(e) => e,
            Err(e) => return Tensor::from_error(e),
        };
        let shape = shape.to_vec();
        trace_or_eager(eng.as_ref(), |tr| {
            let k = tr.lift(&self.0)?;
            let val = uniform_val(&mut tr.graph, &k.val, &shape, 0x1BD11BDA)?;
            Ok(BVal { val, bdims: 0 })
        })
    }

    /// Sample standard normal `N(0, 1)` `f32` values (Box-Muller).
    pub fn normal(&self, shape: &[usize]) -> Tensor {
        let (k1, k2) = self.split();
        let u1 = k1.uniform(shape).max_scalar(1e-7);
        let u2 = k2.uniform(shape);
        let r = (u1.log() * -2.0).sqrt();
        let angle = u2 * std::f64::consts::TAU;
        r * angle.cos()
    }

    /// Sample a random permutation of `0..n` as `i32` indices.
    pub fn permutation(&self, n: usize) -> Tensor {
        self.uniform(&[n]).argsort()
    }

    /// Inverted dropout: keeps elements with probability `1 - rate` and rescales by `1 / (1 - rate)`.
    pub fn dropout(&self, x: &Tensor, rate: f64) -> Tensor {
        if !(0.0..1.0).contains(&rate) {
            return Tensor::from_error(Error::msg(format!(
                "dropout rate must be in [0, 1), got {}",
                rate
            )));
        }
        if rate == 0.0 {
            return x.clone();
        }
        let u = self.uniform(x.raw_shape());
        let keep = u.ge_scalar(rate);
        let scaled = x * (1.0 / (1.0 - rate));
        let zeros = scaled.zeros_like();
        Tensor::where_select(&keep, &scaled, &zeros)
    }

    /// Draw a categorical sample index from a 1D logits vector via Gumbel-max.
    pub fn sample(&self, logits: &Tensor) -> Tensor {
        let shape = logits.shape();
        if shape.len() != 1 {
            return Tensor::from_error(Error::msg(format!(
                "sample expects a 1D logits vector, got shape {:?}",
                shape
            )));
        }
        let u = self.uniform(&shape).clamp(1e-7, 1.0 - 1e-7);
        let gumbel = -(-u.log()).log();
        (logits + gumbel).argmax()
    }

    /// Gather `count` random contiguous windows of length `size` along axis 0 of `data`.
    pub fn random_windows(&self, data: &Tensor, count: usize, size: usize) -> Tensor {
        let n = data.len();
        if size == 0 || size > n {
            return Tensor::from_error(Error::msg(format!(
                "random_windows size {} out of range for length {}",
                size, n
            )));
        }
        let max_start = (n - size + 1) as f64;
        let starts = (self.uniform(&[count]) * max_start).floor();
        data.dynamic_slice(&starts, size)
    }
}

// ---------------------------------------------------------------------------
// Threefry-2x32 counter-based PRNG primitives (pure StableHLO)
// ---------------------------------------------------------------------------

pub(crate) fn threefry_split(graph: &mut Graph, key: &Val) -> Result<(Val, Val)> {
    let bits = threefry_u32(graph, key, 4, 0x517CC1B7)?;
    let k1 = graph.emit(OpKind::Slice(0, 0, 2), vec![bits.id], vec![2], Dtype::U32);
    let k2 = graph.emit(OpKind::Slice(0, 2, 4), vec![bits.id], vec![2], Dtype::U32);
    Ok((k1, k2))
}

fn slice_scalar(graph: &mut Graph, v: &Val, i: usize) -> Val {
    let s = graph.emit(OpKind::Slice(0, i, i + 1), vec![v.id], vec![1], v.dtype);
    graph.reshape(&s, vec![])
}

fn stack_u32_pair(graph: &mut Graph, a: Val, b: Val) -> Val {
    let a1 = graph.reshape(&a, vec![1]);
    let b1 = graph.reshape(&b, vec![1]);
    graph.emit(OpKind::Concat(0), vec![a1.id, b1.id], vec![2], Dtype::U32)
}

fn rotl(graph: &mut Graph, x: Val, r: u32) -> Result<Val> {
    let rl = graph.constant(r as f64, Dtype::U32);
    let rr = graph.constant((32 - r) as f64, Dtype::U32);
    let hi = graph.ewise("shift_left", x.clone(), rl)?;
    let lo = graph.ewise("shift_right_logical", x, rr)?;
    graph.ewise("or", hi, lo)
}

fn threefry_u32(graph: &mut Graph, key: &Val, n: usize, salt: u32) -> Result<Val> {
    if key.shape != [2] || key.dtype != Dtype::U32 {
        return Err(Error::msg(format!(
            "PRNG key must be tensor<2xui32>, got {:?}:{}",
            key.shape, key.dtype
        )));
    }
    let k0 = slice_scalar(graph, key, 0);
    let k1 = slice_scalar(graph, key, 1);
    let magic = graph.constant(salt as f64, Dtype::U32);
    let keyed = graph.ewise("xor", k0.clone(), k1.clone())?;
    let ks2 = graph.ewise("xor", keyed, magic)?;
    let ks = [k0, k1, ks2];

    let iota = graph.emit(OpKind::Iota, vec![], vec![n], Dtype::I32);
    let flat = graph.convert(&iota, Dtype::U32);
    let mut x0 = graph.ewise("add", flat, ks[0].clone())?;
    let mut x1 = graph.broadcast(&ks[1], &[n]);

    let rotations = [[13, 15, 26, 6], [17, 29, 16, 24]];
    for i in 0..5 {
        for &r in &rotations[i % 2] {
            x0 = graph.ewise("add", x0, x1.clone())?;
            x1 = rotl(graph, x1, r)?;
            x1 = graph.ewise("xor", x1, x0.clone())?;
        }
        x0 = graph.ewise("add", x0, ks[(i + 1) % 3].clone())?;
        let injected = graph.ewise("add", x1, ks[(i + 2) % 3].clone())?;
        let round = graph.constant((i + 1) as f64, Dtype::U32);
        x1 = graph.ewise("add", injected, round)?;
    }
    Ok(x0)
}

pub(crate) fn uniform_val(graph: &mut Graph, key: &Val, shape: &[usize], salt: u32) -> Result<Val> {
    let n = shape.iter().product::<usize>().max(1);
    let bits = threefry_u32(graph, key, n, salt)?;
    let f = graph.convert(&bits, Dtype::F32);
    let scale = graph.constant(1.0 / 4294967296.0, Dtype::F32);
    let scaled = graph.ewise("multiply", f, scale)?;
    let whole = graph.unary("floor", &scaled);
    let u = graph.ewise("subtract", scaled, whole)?;
    Ok(if u.shape == shape {
        u
    } else {
        graph.reshape(&u, shape.to_vec())
    })
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Deterministic host-side PRNG for reproducible parameter initialization.
#[derive(Debug, Clone)]
pub struct InitRng {
    state: u64,
}

impl Default for InitRng {
    fn default() -> Self {
        Self::new(0x243F6A8885A308D3)
    }
}

impl InitRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub fn uniform(&mut self, shape: &[usize], lo: f32, hi: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let span = (hi - lo) as f64;
        let data: Vec<f32> = (0..n)
            .map(|_| (lo as f64 + self.next_f64() * span) as f32)
            .collect();
        traced_or_concrete_from_f32(data, shape.to_vec())
    }

    pub fn normal(&mut self, shape: &[usize], std: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|_| (self.next_normal() * std as f64) as f32)
            .collect();
        traced_or_concrete_from_f32(data, shape.to_vec())
    }

    pub fn glorot_uniform(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        let limit = (6.0 / (fan_in + fan_out) as f64).sqrt() as f32;
        self.uniform(&[fan_in, fan_out], -limit, limit)
    }

    pub fn glorot_normal(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        let std = (2.0 / (fan_in + fan_out) as f64).sqrt() as f32;
        self.normal(&[fan_in, fan_out], std)
    }

    pub fn he_uniform(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        let limit = (6.0 / fan_in as f64).sqrt() as f32;
        self.uniform(&[fan_in, fan_out], -limit, limit)
    }

    pub fn he_normal(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        let std = (2.0 / fan_in as f64).sqrt() as f32;
        self.normal(&[fan_in, fan_out], std)
    }

    /// Alias for [`InitRng::he_uniform`] (PyTorch naming).
    pub fn kaiming_uniform(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        self.he_uniform(fan_in, fan_out)
    }

    /// Alias for [`InitRng::he_normal`] (PyTorch naming).
    pub fn kaiming_normal(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        self.he_normal(fan_in, fan_out)
    }

    pub fn lecun_uniform(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        let limit = (3.0 / fan_in as f64).sqrt() as f32;
        self.uniform(&[fan_in, fan_out], -limit, limit)
    }

    pub fn lecun_normal(&mut self, fan_in: usize, fan_out: usize) -> Tensor {
        let std = (1.0 / fan_in as f64).sqrt() as f32;
        self.normal(&[fan_in, fan_out], std)
    }
}
