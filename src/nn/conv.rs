use jacobi_macros::module;

use crate::rng::{InitRng, with_default_rng};
use crate::tensor::Tensor;

/// 1D convolution layer (`NLC` / `LC` layout, kernel `[KL, C_in / groups, C_out]`).
///
/// Supports standard, grouped (`.groups(g)`), and depthwise (`Conv1d::depthwise(...)`) convolutions.
#[module]
#[derive(Debug)]
pub struct Conv1d {
    pub kernel: Tensor,
    pub bias: Tensor,
    pub stride: usize,
    pub pad: (i64, i64),
    pub groups: usize,
}

impl Conv1d {
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(rng, in_channels, out_channels, kernel_size, 1)
        })
    }

    pub fn grouped(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        groups: usize,
    ) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(rng, in_channels, out_channels, kernel_size, groups)
        })
    }

    pub fn depthwise(channels: usize, kernel_size: usize) -> Self {
        Self::grouped(channels, channels, kernel_size, channels)
    }

    pub fn with_rng_grouped(
        rng: &mut InitRng,
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        groups: usize,
    ) -> Self {
        let p = ((kernel_size.saturating_sub(1)) / 2) as i64;
        let ci_g = in_channels / groups.max(1);
        let fan_in = kernel_size * ci_g;
        let kernel =
            rng.glorot_uniform(fan_in, out_channels)
                .reshape(&[kernel_size, ci_g, out_channels]);
        Self {
            kernel,
            bias: Tensor::zeros(&[out_channels]),
            stride: 1,
            pad: (p, p),
            groups,
        }
    }

    pub fn stride(mut self, s: usize) -> Self {
        self.stride = s;
        self
    }

    pub fn padding(mut self, p: i64) -> Self {
        self.pad = (p, p);
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv1d_grouped(&self.kernel, self.stride, self.pad, self.groups) + &self.bias
    }
}

/// 2D convolution layer (`NHWC` / `HWC` layout, kernel `[KH, KW, C_in / groups, C_out]`).
///
/// Constructor follows PyTorch argument order: `Conv2d::new(in_channels, out_channels, kernel_size)`.
/// Defaults to `stride = 1`, `groups = 1`, and symmetric same-padding `(kernel_size - 1) / 2`.
/// Supports grouped (`Conv2d::grouped`) and depthwise (`Conv2d::depthwise`) convolutions.
#[module]
#[derive(Debug)]
pub struct Conv2d {
    pub kernel: Tensor,
    pub bias: Tensor,
    pub stride: [usize; 2],
    pub pad: [(i64, i64); 2],
    pub groups: usize,
}

impl Conv2d {
    /// Create a square `kernel_size x kernel_size` Conv2d (`in_channels -> out_channels`).
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(
                rng,
                in_channels,
                out_channels,
                [kernel_size, kernel_size],
                1,
            )
        })
    }

    /// Create a grouped `kernel_size x kernel_size` Conv2d.
    pub fn grouped(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        groups: usize,
    ) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(
                rng,
                in_channels,
                out_channels,
                [kernel_size, kernel_size],
                groups,
            )
        })
    }

    /// Create a depthwise `kernel_size x kernel_size` Conv2d (`groups = channels`).
    pub fn depthwise(channels: usize, kernel_size: usize) -> Self {
        Self::grouped(channels, channels, kernel_size, channels)
    }

    /// Create a non-square `[kh, kw]` Conv2d (`in_channels -> out_channels`).
    pub fn new_2d(in_channels: usize, out_channels: usize, kernel_size: [usize; 2]) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(rng, in_channels, out_channels, kernel_size, 1)
        })
    }

    pub fn with_rng(
        rng: &mut InitRng,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
    ) -> Self {
        Self::with_rng_grouped(rng, in_channels, out_channels, kernel_size, 1)
    }

    pub fn with_rng_grouped(
        rng: &mut InitRng,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        groups: usize,
    ) -> Self {
        let ph = ((kernel_size[0].saturating_sub(1)) / 2) as i64;
        let pw = ((kernel_size[1].saturating_sub(1)) / 2) as i64;
        let ci_g = in_channels / groups.max(1);
        let fan_in = kernel_size[0] * kernel_size[1] * ci_g;
        let kernel = rng.glorot_uniform(fan_in, out_channels).reshape(&[
            kernel_size[0],
            kernel_size[1],
            ci_g,
            out_channels,
        ]);
        Self {
            kernel,
            bias: Tensor::zeros(&[out_channels]),
            stride: [1, 1],
            pad: [(ph, ph), (pw, pw)],
            groups,
        }
    }

    pub fn stride(mut self, s: usize) -> Self {
        self.stride = [s, s];
        self
    }

    pub fn stride_2d(mut self, stride: [usize; 2]) -> Self {
        self.stride = stride;
        self
    }

    pub fn padding(mut self, p: i64) -> Self {
        self.pad = [(p, p), (p, p)];
        self
    }

    pub fn padding_2d(mut self, pad: [(i64, i64); 2]) -> Self {
        self.pad = pad;
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv2d_grouped(&self.kernel, self.stride, self.pad, self.groups) + &self.bias
    }
}

/// 3D convolution layer (`NDHWC` / `DHWC` layout, kernel `[KD, KH, KW, C_in / groups, C_out]`).
#[module]
#[derive(Debug)]
pub struct Conv3d {
    pub kernel: Tensor,
    pub bias: Tensor,
    pub stride: [usize; 3],
    pub pad: [(i64, i64); 3],
    pub groups: usize,
}

impl Conv3d {
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(
                rng,
                in_channels,
                out_channels,
                [kernel_size, kernel_size, kernel_size],
                1,
            )
        })
    }

    pub fn grouped(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        groups: usize,
    ) -> Self {
        with_default_rng(|rng| {
            Self::with_rng_grouped(
                rng,
                in_channels,
                out_channels,
                [kernel_size, kernel_size, kernel_size],
                groups,
            )
        })
    }

    pub fn depthwise(channels: usize, kernel_size: usize) -> Self {
        Self::grouped(channels, channels, kernel_size, channels)
    }

    pub fn with_rng_grouped(
        rng: &mut InitRng,
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        groups: usize,
    ) -> Self {
        let pd = ((kernel_size[0].saturating_sub(1)) / 2) as i64;
        let ph = ((kernel_size[1].saturating_sub(1)) / 2) as i64;
        let pw = ((kernel_size[2].saturating_sub(1)) / 2) as i64;
        let ci_g = in_channels / groups.max(1);
        let fan_in = kernel_size[0] * kernel_size[1] * kernel_size[2] * ci_g;
        let kernel = rng.glorot_uniform(fan_in, out_channels).reshape(&[
            kernel_size[0],
            kernel_size[1],
            kernel_size[2],
            ci_g,
            out_channels,
        ]);
        Self {
            kernel,
            bias: Tensor::zeros(&[out_channels]),
            stride: [1, 1, 1],
            pad: [(pd, pd), (ph, ph), (pw, pw)],
            groups,
        }
    }

    pub fn stride(mut self, s: usize) -> Self {
        self.stride = [s, s, s];
        self
    }

    pub fn stride_3d(mut self, stride: [usize; 3]) -> Self {
        self.stride = stride;
        self
    }

    pub fn padding(mut self, p: i64) -> Self {
        self.pad = [(p, p), (p, p), (p, p)];
        self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv3d_grouped(&self.kernel, self.stride, self.pad, self.groups) + &self.bias
    }
}
