//! Port of `signalsmith-linear/stft.h` (`DynamicSTFT`).

#![allow(dead_code)]

use std::f64::consts::PI;

use crate::fft::{Complex, RealFFT};
use crate::madd;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowShape {
    Ignore,
    Acg,
    Kaiser,
}

#[derive(Clone, Default)]
pub(crate) struct Input {
    pub pos: usize,
    pub buffer: Vec<f32>,
}

impl Input {
    #[inline]
    pub fn swap(&mut self, other: &mut Input) {
        std::mem::swap(&mut self.pos, &mut other.pos);
        std::mem::swap(&mut self.buffer, &mut other.buffer);
    }

    /// Copies the contents of `other` into `self` without reallocating when possible.
    #[inline]
    pub fn copy_from(&mut self, other: &Input) {
        self.pos = other.pos;
        self.buffer.clear();
        self.buffer.extend_from_slice(&other.buffer);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Output {
    pub pos: usize,
    pub buffer: Vec<f32>,
    pub window_products: Vec<f32>,
}

impl Output {
    #[inline]
    pub fn swap(&mut self, other: &mut Output) {
        std::mem::swap(&mut self.pos, &mut other.pos);
        std::mem::swap(&mut self.buffer, &mut other.buffer);
        std::mem::swap(&mut self.window_products, &mut other.window_products);
    }

    /// Copies the contents of `other` into `self` without reallocating when possible.
    #[inline]
    pub fn copy_from(&mut self, other: &Output) {
        self.pos = other.pos;
        self.buffer.clear();
        self.buffer.extend_from_slice(&other.buffer);
        self.window_products.clear();
        self.window_products
            .extend_from_slice(&other.window_products);
    }
}

/// A self-normalising STFT, with variable position/window for output blocks.
pub(crate) struct DynamicSTFT<const SPLIT: bool, const MODIFIED: bool> {
    fft: RealFFT<SPLIT, MODIFIED>,

    pub input: Input,
    pub output: Output,

    spectrum_buffer: Vec<Complex>,
    time_buffer: Vec<f32>,

    analysis_window: Vec<f32>,
    synthesis_window: Vec<f32>,
    analysis_offset: usize,
    synthesis_offset: usize,

    analysis_channels: usize,
    synthesis_channels: usize,
    input_length_samples: usize,
    block_samples: usize,
    fft_samples: usize,
    fft_bins: usize,
    default_interval: usize,

    samples_since_synthesis: usize,
    samples_since_analysis: usize,
}

const ALMOST_ZERO: f32 = 1e-30;

impl<const SPLIT: bool, const MODIFIED: bool> DynamicSTFT<SPLIT, MODIFIED> {
    pub fn new() -> Self {
        Self {
            fft: RealFFT::new(0),
            input: Input::default(),
            output: Output::default(),
            spectrum_buffer: Vec::new(),
            time_buffer: Vec::new(),
            analysis_window: Vec::new(),
            synthesis_window: Vec::new(),
            analysis_offset: 0,
            synthesis_offset: 0,
            analysis_channels: 0,
            synthesis_channels: 0,
            input_length_samples: 0,
            block_samples: 0,
            fft_samples: 0,
            fft_bins: 0,
            default_interval: 0,
            samples_since_synthesis: 0,
            samples_since_analysis: 0,
        }
    }

    pub fn configure(
        &mut self,
        in_channels: usize,
        out_channels: usize,
        block_samples: usize,
        extra_input_history: usize,
        interval_samples: usize,
    ) {
        self.analysis_channels = in_channels;
        self.synthesis_channels = out_channels;
        self.block_samples = block_samples;
        self.fft_samples = RealFFT::<SPLIT, MODIFIED>::fast_size_above((block_samples + 1) / 2) * 2;
        self.fft.resize(self.fft_samples);
        self.fft_bins = self.fft_samples / 2;

        self.input_length_samples = self.block_samples + extra_input_history;
        self.input.buffer.clear();
        self.input
            .buffer
            .resize(self.input_length_samples * self.analysis_channels, 0.0);

        self.output.buffer.clear();
        self.output
            .buffer
            .resize(self.block_samples * self.synthesis_channels, 0.0);
        self.output.window_products.clear();
        self.output.window_products.resize(self.block_samples, 0.0);
        self.spectrum_buffer.clear();
        self.spectrum_buffer.resize(
            self.fft_bins * self.analysis_channels.max(self.synthesis_channels),
            Complex::ZERO,
        );
        self.time_buffer.clear();
        self.time_buffer.resize(self.fft_samples, 0.0);

        self.analysis_window.clear();
        self.analysis_window.resize(self.block_samples, 0.0);
        self.synthesis_window.clear();
        self.synthesis_window.resize(self.block_samples, 0.0);
        let interval = if interval_samples != 0 {
            interval_samples
        } else {
            block_samples / 4
        };
        self.set_interval(interval, WindowShape::Acg);

        self.reset(1.0);
    }

    pub fn block_samples(&self) -> usize {
        self.block_samples
    }
    pub fn fft_samples(&self) -> usize {
        self.fft_samples
    }
    pub fn default_interval(&self) -> usize {
        self.default_interval
    }
    pub fn bands(&self) -> usize {
        self.fft_bins
    }
    pub fn analysis_latency(&self) -> usize {
        self.block_samples - self.analysis_offset
    }
    pub fn synthesis_latency(&self) -> usize {
        self.synthesis_offset
    }
    pub fn bin_to_freq(&self, b: f32) -> f32 {
        (if MODIFIED { b + 0.5 } else { b }) / self.fft_samples as f32
    }
    pub fn freq_to_bin(&self, f: f32) -> f32 {
        if MODIFIED {
            f * self.fft_samples as f32 - 0.5
        } else {
            f * self.fft_samples as f32
        }
    }

    pub fn reset(&mut self, product_weight: f32) {
        self.input.pos = self.block_samples;
        self.output.pos = 0;
        for v in &mut self.input.buffer {
            *v = 0.0;
        }
        for v in &mut self.output.buffer {
            *v = 0.0;
        }
        for v in &mut self.spectrum_buffer {
            *v = Complex::ZERO;
        }
        for v in &mut self.output.window_products {
            *v = 0.0;
        }
        self.add_window_product();
        let block = self.block_samples as isize;
        let interval = self.default_interval as isize;
        let start = block - interval - 1;
        if start >= 0 {
            for i in (0..=start).rev() {
                let i = i as usize;
                self.output.window_products[i] +=
                    self.output.window_products[i + self.default_interval];
            }
        }
        for v in &mut self.output.window_products {
            *v = *v * product_weight + ALMOST_ZERO;
        }
        self.move_output(self.default_interval);
    }

    #[inline]
    pub fn write_input(
        &mut self,
        channel: usize,
        offset: usize,
        length: usize,
        input_array: &[f32],
    ) {
        let input_length = self.input_length_samples;
        let buffer = &mut self.input.buffer[channel * input_length..(channel + 1) * input_length];

        let offset_pos = (self.input.pos + offset) % input_length;
        let input_wrap_index = input_length - offset_pos;
        let chunk1 = length.min(input_wrap_index);
        buffer[offset_pos..offset_pos + chunk1].copy_from_slice(&input_array[..chunk1]);
        if chunk1 < length {
            buffer[..length - chunk1].copy_from_slice(&input_array[chunk1..length]);
        }
    }

    #[inline]
    pub fn move_input(&mut self, samples: usize, clear_input: bool) {
        if clear_input {
            let input_length = self.input_length_samples;
            let input_wrap_index = input_length - self.input.pos;
            let chunk1 = samples.min(input_wrap_index);
            for c in 0..self.analysis_channels {
                let buffer = &mut self.input.buffer[c * input_length..(c + 1) * input_length];
                for i in 0..chunk1 {
                    let i2 = self.input.pos + i;
                    buffer[i2] = 0.0;
                }
                for i in chunk1..samples {
                    let i2 = i + self.input.pos - input_length;
                    buffer[i2] = 0.0;
                }
            }
        }
        self.input.pos = (self.input.pos + samples) % self.input_length_samples;
        self.samples_since_analysis += samples;
    }

    pub fn samples_since_analysis(&self) -> usize {
        self.samples_since_analysis
    }

    pub fn finish_output(&mut self, strength: f32, offset: usize) {
        let mut max_window_product = 0.0f32;

        let chunk1 = offset.max(self.block_samples.min(self.block_samples - self.output.pos));

        for i in offset..chunk1 {
            let i2 = self.output.pos + i;
            let wp = &mut self.output.window_products[i2];
            max_window_product = wp.max(max_window_product);
            *wp += (max_window_product - *wp) * strength;
        }
        for i in chunk1..self.block_samples {
            let i2 = i + self.output.pos - self.block_samples;
            let wp = &mut self.output.window_products[i2];
            max_window_product = wp.max(max_window_product);
            *wp += (max_window_product - *wp) * strength;
        }
    }

    #[inline]
    pub fn read_output(
        &self,
        channel: usize,
        offset: usize,
        length: usize,
        output_array: &mut [f32],
    ) {
        let block = self.block_samples;
        let buffer = &self.output.buffer[channel * block..(channel + 1) * block];
        let offset_pos = (self.output.pos + offset) % block;
        let output_wrap_index = block - offset_pos;
        let chunk1 = length.min(output_wrap_index);
        let window_products = &self.output.window_products;
        for ((out, &b), &wp) in output_array[..chunk1]
            .iter_mut()
            .zip(&buffer[offset_pos..offset_pos + chunk1])
            .zip(&window_products[offset_pos..offset_pos + chunk1])
        {
            *out = b / wp;
        }
        for ((out, &b), &wp) in output_array[chunk1..length]
            .iter_mut()
            .zip(&buffer[..length - chunk1])
            .zip(&window_products[..length - chunk1])
        {
            *out = b / wp;
        }
    }

    #[inline]
    pub fn move_output(&mut self, samples: usize) {
        if samples == 1 {
            for c in 0..self.synthesis_channels {
                self.output.buffer[self.output.pos + c * self.block_samples] = 0.0;
            }
            self.output.window_products[self.output.pos] = ALMOST_ZERO;
            self.output.pos += 1;
            if self.output.pos >= self.block_samples {
                self.output.pos = 0;
            }
            return;
        }
        let block = self.block_samples;
        let pos = self.output.pos;
        let output_wrap_index = block - pos;
        let chunk1 = samples.min(output_wrap_index);
        for c in 0..self.synthesis_channels {
            let buffer = &mut self.output.buffer[c * block..(c + 1) * block];
            buffer[pos..pos + chunk1].fill(0.0);
            if chunk1 < samples {
                buffer[..samples - chunk1].fill(0.0);
            }
        }
        self.output.window_products[pos..pos + chunk1].fill(ALMOST_ZERO);
        if chunk1 < samples {
            self.output.window_products[..samples - chunk1].fill(ALMOST_ZERO);
        }
        self.output.pos = (pos + samples) % block;
        self.samples_since_synthesis += samples;
    }

    pub fn samples_since_synthesis(&self) -> usize {
        self.samples_since_synthesis
    }

    #[inline]
    pub fn spectrum(&self, channel: usize) -> &[Complex] {
        let start = channel * self.fft_bins;
        &self.spectrum_buffer[start..start + self.fft_bins]
    }

    #[inline]
    pub fn spectrum_mut(&mut self, channel: usize) -> &mut [Complex] {
        let start = channel * self.fft_bins;
        let bins = self.fft_bins;
        &mut self.spectrum_buffer[start..start + bins]
    }

    pub fn set_interval(&mut self, default_interval: usize, window_shape: WindowShape) {
        self.default_interval = default_interval;
        if window_shape == WindowShape::Ignore {
            return;
        }

        self.analysis_offset = self.block_samples / 2;
        self.synthesis_offset = self.block_samples / 2;

        if window_shape == WindowShape::Acg {
            let window = ApproximateConfinedGaussian::with_bandwidth(
                self.block_samples as f64 / default_interval as f64,
            );
            window.fill(&mut self.analysis_window, self.block_samples);
        } else if window_shape == WindowShape::Kaiser {
            let window =
                Kaiser::with_bandwidth(self.block_samples as f64 / default_interval as f64, true);
            window.fill(&mut self.analysis_window, self.block_samples);
        }

        force_perfect_reconstruction(
            &mut self.analysis_window,
            self.block_samples,
            self.default_interval,
        );
        for i in 0..self.block_samples {
            self.synthesis_window[i] = self.analysis_window[i];
        }
    }

    pub fn analyse(&mut self, samples_in_past: usize) {
        for s in 0..self.analyse_steps() {
            self.analyse_step(s, samples_in_past);
        }
    }

    #[inline]
    pub fn analyse_steps(&self) -> usize {
        if SPLIT {
            self.analysis_channels * (self.fft.steps() + 1)
        } else {
            self.analysis_channels
        }
    }

    #[inline]
    pub fn analyse_step(&mut self, step: usize, samples_in_past: usize) {
        let fft_steps = if SPLIT { self.fft.steps() } else { 0 };
        let channel = step / (fft_steps + 1);
        let step = step - channel * (fft_steps + 1);

        if step == 0 {
            // extra step at start of each channel: copy windowed input into buffer
            let input_length = self.input_length_samples;
            let block = self.block_samples;
            let fft_samples = self.fft_samples;
            let analysis_offset = self.analysis_offset;

            let raw = (2 * input_length + self.input.pos) as i64 - (block + samples_in_past) as i64;
            let offset_pos = raw.rem_euclid(input_length as i64) as usize;
            let input_wrap_index = input_length - offset_pos;
            let chunk1 = analysis_offset.min(input_wrap_index);
            let chunk2 = analysis_offset.max(block.min(input_wrap_index));

            self.samples_since_analysis = samples_in_past;
            let buffer = &self.input.buffer[channel * input_length..(channel + 1) * input_length];
            let window = &self.analysis_window;
            let time = &mut self.time_buffer;

            let time_head = fft_samples - analysis_offset;
            for ((dst, &src), &w) in time[time_head..time_head + chunk1]
                .iter_mut()
                .zip(&buffer[offset_pos..offset_pos + chunk1])
                .zip(&window[..chunk1])
            {
                *dst = src * if MODIFIED { -w } else { w };
            }
            if chunk1 < analysis_offset {
                for ((dst, &src), &w) in time[time_head + chunk1..time_head + analysis_offset]
                    .iter_mut()
                    .zip(&buffer[offset_pos + chunk1 - input_length..])
                    .zip(&window[chunk1..analysis_offset])
                {
                    *dst = src * if MODIFIED { -w } else { w };
                }
            }
            if chunk2 > analysis_offset {
                let n = chunk2 - analysis_offset;
                for ((dst, &src), &w) in time[..n]
                    .iter_mut()
                    .zip(&buffer[offset_pos + analysis_offset..offset_pos + chunk2])
                    .zip(&window[analysis_offset..chunk2])
                {
                    *dst = src * w;
                }
            }
            if chunk2 < block {
                for ((dst, &src), &w) in time[chunk2 - analysis_offset..block - analysis_offset]
                    .iter_mut()
                    .zip(&buffer[chunk2 + offset_pos - input_length..])
                    .zip(&window[chunk2..block])
                {
                    *dst = src * w;
                }
            }
            time[block - analysis_offset..fft_samples - analysis_offset].fill(0.0);
            if SPLIT {
                return;
            }
        }

        let start = channel * self.fft_bins;
        let bins = self.fft_bins;
        if SPLIT {
            // step > 0 here
            let fft = &mut self.fft;
            let time = &self.time_buffer;
            let spectrum = &mut self.spectrum_buffer[start..start + bins];
            fft.fft_step(step - 1, time, spectrum);
        } else {
            let fft = &mut self.fft;
            let time = &self.time_buffer;
            let spectrum = &mut self.spectrum_buffer[start..start + bins];
            fft.fft(time, spectrum);
        }
    }

    pub fn synthesise(&mut self) {
        for s in 0..self.synthesise_steps() {
            self.synthesise_step(s);
        }
    }

    #[inline]
    pub fn synthesise_steps(&self) -> usize {
        if SPLIT {
            self.synthesis_channels * (self.fft.steps() + 1) + 1
        } else {
            self.synthesis_channels
        }
    }

    #[inline]
    pub fn synthesise_step(&mut self, mut step: usize) {
        if step == 0 {
            self.add_window_product();
            if SPLIT {
                return;
            }
        }
        if SPLIT {
            step -= 1;
        }

        let fft_steps = if SPLIT { self.fft.steps() } else { 0 };
        let channel = step / (fft_steps + 1);
        let step = step - channel * (fft_steps + 1);

        let start = channel * self.fft_bins;
        let bins = self.fft_bins;
        if SPLIT {
            if step < fft_steps {
                let fft = &mut self.fft;
                let spectrum = &self.spectrum_buffer[start..start + bins];
                let time_buf = &mut self.time_buffer;
                fft.ifft_step(step, spectrum, time_buf);
                return;
            }
        } else {
            let fft = &mut self.fft;
            let spectrum = &self.spectrum_buffer[start..start + bins];
            let time_buf = &mut self.time_buffer;
            fft.ifft(spectrum, time_buf);
        }

        // extra step after each channel's FFT: windowed overlap-add
        let block = self.block_samples;
        let fft_samples = self.fft_samples;
        let synthesis_offset = self.synthesis_offset;
        let output_pos = self.output.pos;
        let buffer = &mut self.output.buffer[channel * block..(channel + 1) * block];
        let time = &self.time_buffer;
        let window = &self.synthesis_window;

        let output_wrap_index = block - output_pos;
        let chunk1 = synthesis_offset.min(output_wrap_index);
        let chunk2 = block.min(synthesis_offset.max(output_wrap_index));
        let time_head = fft_samples - synthesis_offset;

        for ((dst, &src), &w) in buffer[output_pos..output_pos + chunk1]
            .iter_mut()
            .zip(&time[time_head..time_head + chunk1])
            .zip(&window[..chunk1])
        {
            *dst = madd(src, if MODIFIED { -w } else { w }, *dst);
        }
        if chunk1 < synthesis_offset {
            for ((dst, &src), &w) in buffer[..synthesis_offset - chunk1]
                .iter_mut()
                .zip(&time[time_head + chunk1..time_head + synthesis_offset])
                .zip(&window[chunk1..synthesis_offset])
            {
                *dst = madd(src, if MODIFIED { -w } else { w }, *dst);
            }
        }
        if chunk2 > synthesis_offset {
            for ((dst, &src), &w) in buffer[output_pos + synthesis_offset..output_pos + chunk2]
                .iter_mut()
                .zip(&time[..chunk2 - synthesis_offset])
                .zip(&window[synthesis_offset..chunk2])
            {
                *dst = madd(src, w, *dst);
            }
        }
        if chunk2 < block {
            let bi_start = chunk2 + output_pos - block;
            for ((dst, &src), &w) in buffer[bi_start..bi_start + block - chunk2]
                .iter_mut()
                .zip(&time[chunk2 - synthesis_offset..block - synthesis_offset])
                .zip(&window[chunk2..block])
            {
                *dst = madd(src, w, *dst);
            }
        }
    }

    #[inline]
    fn add_window_product(&mut self) {
        self.samples_since_synthesis = 0;

        let window_shift = self.synthesis_offset as isize - self.analysis_offset as isize;
        let w_min = 0isize.max(window_shift) as usize;
        let w_max =
            (self.block_samples as isize).min(self.block_samples as isize + window_shift) as usize;

        let block = self.block_samples;
        let output_pos = self.output.pos;
        let output_wrap_index = block - output_pos;
        let chunk1 = w_max.min(w_min.max(output_wrap_index));
        let scale = self.fft_samples as f32;
        let analysis_window = &self.analysis_window;
        let synthesis_window = &self.synthesis_window;
        let window_products = &mut self.output.window_products;
        if chunk1 > w_min {
            let wa_start = (w_min as isize - window_shift) as usize;
            let n = chunk1 - w_min;
            for ((wp, &wa), &ws) in window_products[output_pos + w_min..output_pos + chunk1]
                .iter_mut()
                .zip(&analysis_window[wa_start..wa_start + n])
                .zip(&synthesis_window[w_min..chunk1])
            {
                *wp = madd(wa * ws, scale, *wp);
            }
        }
        if w_max > chunk1 {
            let wa_start = (chunk1 as isize - window_shift) as usize;
            let n = w_max - chunk1;
            let bi_start = chunk1 + output_pos - block;
            for ((wp, &wa), &ws) in window_products[bi_start..bi_start + n]
                .iter_mut()
                .zip(&analysis_window[wa_start..wa_start + n])
                .zip(&synthesis_window[chunk1..w_max])
            {
                *wp = madd(wa * ws, scale, *wp);
            }
        }
    }
}

struct Kaiser {
    beta: f64,
    inv_b0: f64,
}

impl Kaiser {
    fn bessel0(x: f64) -> f64 {
        let significance_limit = 1e-4;
        let mut result = 0.0;
        let mut term = 1.0;
        let mut m = 0.0;
        while term > significance_limit {
            result += term;
            m += 1.0;
            term *= (x * x) / (4.0 * m * m);
        }
        result
    }

    fn heuristic_bandwidth(bandwidth: f64) -> f64 {
        bandwidth
            + 8.0 / ((bandwidth + 3.0) * (bandwidth + 3.0))
            + 0.25 * (3.0 - bandwidth).max(0.0)
    }

    fn bandwidth_to_beta(mut bandwidth: f64, heuristic_optimal: bool) -> f64 {
        if heuristic_optimal {
            bandwidth = Self::heuristic_bandwidth(bandwidth);
        }
        bandwidth = bandwidth.max(2.0);
        let alpha = (bandwidth * bandwidth * 0.25 - 1.0).sqrt();
        alpha * PI
    }

    fn with_bandwidth(bandwidth: f64, heuristic_optimal: bool) -> Self {
        let beta = Self::bandwidth_to_beta(bandwidth, heuristic_optimal);
        Self {
            beta,
            inv_b0: 1.0 / Self::bessel0(beta),
        }
    }

    fn fill(&self, data: &mut [f32], size: usize) {
        let inv_size = 1.0 / size as f64;
        for i in 0..size {
            let r = (2 * i + 1) as f64 * inv_size - 1.0;
            let arg = (1.0 - r * r).sqrt();
            data[i] = (Self::bessel0(self.beta * arg) * self.inv_b0) as f32;
        }
    }
}

struct ApproximateConfinedGaussian {
    gaussian_factor: f64,
}

impl ApproximateConfinedGaussian {
    fn bandwidth_to_sigma(bandwidth: f64) -> f64 {
        0.3 / bandwidth.sqrt()
    }

    fn with_bandwidth(bandwidth: f64) -> Self {
        let sigma = Self::bandwidth_to_sigma(bandwidth);
        Self {
            gaussian_factor: 0.0625 / (sigma * sigma),
        }
    }

    fn gaussian(&self, x: f64) -> f64 {
        (-x * x * self.gaussian_factor).exp()
    }

    fn fill(&self, data: &mut [f32], size: usize) {
        let inv_size = 1.0 / size as f64;
        let offset_scale = self.gaussian(1.0) / (self.gaussian(3.0) + self.gaussian(-1.0));
        let norm = 1.0 / (self.gaussian(0.0) - 2.0 * offset_scale * self.gaussian(2.0));
        for i in 0..size {
            let r = (2 * i + 1) as f64 * inv_size - 1.0;
            data[i] = (norm
                * (self.gaussian(r)
                    - offset_scale * (self.gaussian(r - 2.0) + self.gaussian(r + 2.0))))
                as f32;
        }
    }
}

fn force_perfect_reconstruction(data: &mut [f32], window_length: usize, interval: usize) {
    if interval == 0 {
        return;
    }
    for i in 0..interval {
        let mut sum2 = 0.0f64;
        let mut index = i;
        while index < window_length {
            let v = data[index] as f64;
            sum2 += v * v;
            index += interval;
        }
        let factor = 1.0 / sum2.sqrt();
        let mut index = i;
        while index < window_length {
            data[index] = (data[index] as f64 * factor) as f32;
            index += interval;
        }
    }
}
