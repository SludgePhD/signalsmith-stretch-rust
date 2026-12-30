//! Zero-dependency Rust port of the C++ `signalsmith-stretch` library.
//!
//! The public API mirrors the original C++ `signalsmith-stretch` library.

// No unsafe allowed, except in `alloc.rs` for testing.
#![deny(unsafe_code)]

mod fft;
mod stft;
mod stretch;
#[cfg(test)]
mod test;

use std::cmp;

pub use stretch::Stretcher;

/// Fused multiply-add where the target supports it natively.
///
/// The C++ implementation is compiled by GCC, which contracts `a * b + c` into
/// a hardware FMA on targets like AArch64. Rust deliberately does not contract
/// floating-point expressions, so use this helper in the hot paths to get the
/// same (and slightly more accurate) rounding behaviour.
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Configuration for a [`Stretcher`].
///
/// To be passed to [`Stretcher::new`].
#[derive(Clone)]
pub struct Config {
    pub(crate) channels: u32,
    // There are undocumented requirements on the relation of `block_samples` to `interval_samples`
    // that cause UB when violated, so we can't allow setting these directly.
    // Both must be >0, and it seems that `block_samples` can't be less than `interval_samples`.
    pub(crate) block_samples: u32,
    pub(crate) interval_samples: u32,
    pub(crate) split_computation: bool,
}

impl Config {
    /// Creates a configuration from the default preset.
    ///
    /// The default preset is tuned for quality. Also see [`Config::from_cheaper_preset`], which
    /// uses a preset tuned for efficiency.
    ///
    /// # Panics
    ///
    /// Will panic if `channels` or `sample_rate` is 0.
    #[inline]
    pub fn from_default_preset(channels: u32, sample_rate: u32) -> Self {
        assert_ne!(channels, 0, "must have at least one channel");
        assert_ne!(sample_rate, 0, "sample rate must be above 0");
        Self {
            channels,
            block_samples: cmp::max(1, (sample_rate as f32 * 0.12) as u32),
            interval_samples: cmp::max(1, (sample_rate as f32 * 0.03) as u32),
            split_computation: false,
        }
    }

    /// Creates a configuration from the "cheaper" preset.
    ///
    /// The "cheaper" preset is tuned for efficiency. Also see [`Config::from_default_preset`],
    /// which uses a preset tuned for quality.
    ///
    /// # Panics
    ///
    /// Will panic if `channels` or `sample_rate` is 0.
    #[inline]
    pub fn from_cheaper_preset(channels: u32, sample_rate: u32) -> Self {
        assert_ne!(channels, 0, "must have at least one channel");
        assert_ne!(sample_rate, 0, "sample rate must be above 0");
        Self {
            channels,
            block_samples: cmp::max(1, (sample_rate as f32 * 0.1) as u32),
            interval_samples: cmp::max(1, (sample_rate as f32 * 0.04) as u32),
            split_computation: true,
        }
    }

    /// Creates a configuration from a custom block size.
    ///
    /// The interval size will be picked so that there is 75% overlap between blocks.
    ///
    /// As the stretching algorithm processes and synthesizes one block at a time, the block size
    /// determines the latency of the algorithm.
    ///
    /// # Panics
    ///
    /// Will panic if `channels` or `block_samples` is 0.
    #[inline]
    pub fn from_block_size(channels: u32, block_samples: u32) -> Self {
        assert_ne!(channels, 0, "must have at least one channel");
        assert_ne!(block_samples, 0, "block length must not be zero");
        Self {
            channels,
            block_samples,
            interval_samples: cmp::max(1, block_samples / 4),
            split_computation: false,
        }
    }

    /// Creates a configuration from raw block and interval sizes.
    ///
    /// The algorithm will process one block at a time, and the current block is moved
    /// forward by the interval size after each step.
    ///
    /// # Panics
    ///
    /// Panics if any argument is 0, or if `interval_samples > block_samples`.
    #[inline]
    pub fn from_block_and_interval_size(
        channels: u32,
        block_samples: u32,
        interval_samples: u32,
    ) -> Self {
        assert_ne!(channels, 0, "must have at least one channel");
        assert_ne!(block_samples, 0, "block length must not be zero");
        assert!(
            interval_samples > 0 && interval_samples <= block_samples,
            "interval length must be > 0 and <= block_samples"
        );
        Self {
            channels,
            block_samples,
            interval_samples,
            split_computation: false,
        }
    }

    /// Whether to split the computation more evenly across calls to [`Stretcher::process`].
    ///
    /// This can be enabled for better real-time behavior, at the cost of increasing the processing
    /// latency.
    #[inline]
    pub fn split_computation(mut self, split: bool) -> Self {
        self.split_computation = split;
        self
    }
}
