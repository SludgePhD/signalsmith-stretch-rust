//! Port of the parts of `signalsmith-linear/fft.h` used by Signalsmith Stretch.
//!
//! Both the interleaved-complex and split-complex (separate real/imaginary arrays) code
//! paths are implemented.  The split-complex path is used for whole-block transforms
//! because it vectorizes better, matching the C++ implementation's `prefersSplit` choice.

#![allow(dead_code)]

use std::f64::consts::PI;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use crate::madd;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn polar(rho: f32, theta: f32) -> Self {
        Self {
            re: rho * theta.cos(),
            im: rho * theta.sin(),
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm(self) -> f32 {
        let r = self.re;
        let i = self.im;
        r.mul_add(r, i * i)
    }

    /// `a * conjugate(b)`, matching `_impl::mul<true>(a, b)` in the C++ source.
    #[inline]
    pub fn mul_conj_second(a: Self, b: Self) -> Self {
        Self {
            re: a.re.mul_add(b.re, a.im * b.im),
            im: a.im.mul_add(b.re, -(a.re * b.im)),
        }
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl AddAssign for Complex {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re.mul_add(rhs.re, -(self.im * rhs.im)),
            im: self.re.mul_add(rhs.im, self.im * rhs.re),
        }
    }
}

impl Mul<f32> for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl Mul<Complex> for f32 {
    type Output = Complex;
    #[inline]
    fn mul(self, rhs: Complex) -> Complex {
        Complex {
            re: self * rhs.re,
            im: self * rhs.im,
        }
    }
}

impl Div<f32> for Complex {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl Neg for Complex {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

/// Fairly simple power-of-2 FFT, ported from `SimpleFFT`.
pub(crate) struct SimpleFFT {
    twiddles: Vec<Complex>,
    working: Vec<Complex>,
    working_r: Vec<f32>,
    working_i: Vec<f32>,
}

impl SimpleFFT {
    pub fn new(size: usize) -> Self {
        let mut fft = Self {
            twiddles: Vec::new(),
            working: Vec::new(),
            working_r: Vec::new(),
            working_i: Vec::new(),
        };
        fft.resize(size);
        fft
    }

    pub fn resize(&mut self, size: usize) {
        self.twiddles.clear();
        self.twiddles.resize(size * 3 / 4, Complex::ZERO);
        for (i, twiddle) in self.twiddles.iter_mut().enumerate() {
            let twiddle_phase = (-2.0 * PI * i as f64 / size as f64) as f32;
            *twiddle = Complex::polar(1.0, twiddle_phase);
        }
        self.working.clear();
        self.working.resize(size, Complex::ZERO);
        self.working_r.clear();
        self.working_r.resize(size, 0.0);
        self.working_i.clear();
        self.working_i.resize(size, 0.0);
    }

    pub fn fft_split(&mut self, time_r: &[f32], time_i: &[f32], freq_r: &mut [f32], freq_i: &mut [f32]) {
        let size = self.working_r.len();
        if size <= 1 {
            if !freq_r.is_empty() {
                freq_r[0] = time_r[0];
                freq_i[0] = time_i[0];
            }
            return;
        }
        let SimpleFFT {
            twiddles,
            working_r,
            working_i,
            ..
        } = self;
        fft_pass_split::<false>(
            size,
            1,
            time_r,
            time_i,
            freq_r,
            freq_i,
            working_r,
            working_i,
            twiddles,
            size,
        );
    }

    pub fn ifft_split(&mut self, freq_r: &[f32], freq_i: &[f32], time_r: &mut [f32], time_i: &mut [f32]) {
        let size = self.working_r.len();
        if size <= 1 {
            if !time_r.is_empty() {
                time_r[0] = freq_r[0];
                time_i[0] = freq_i[0];
            }
            return;
        }
        let SimpleFFT {
            twiddles,
            working_r,
            working_i,
            ..
        } = self;
        fft_pass_split::<true>(
            size,
            1,
            freq_r,
            freq_i,
            time_r,
            time_i,
            working_r,
            working_i,
            twiddles,
            size,
        );
    }

    pub fn fft(&mut self, time: &[Complex], freq: &mut [Complex]) {
        let size = self.working.len();
        if size <= 1 {
            if !freq.is_empty() {
                freq[0] = time[0];
            }
            return;
        }
        let total_size = size;
        fft_pass_complex(
            false,
            size,
            1,
            time,
            freq,
            &mut self.working,
            &self.twiddles,
            total_size,
        );
    }

    pub fn ifft(&mut self, freq: &[Complex], time: &mut [Complex]) {
        let size = self.working.len();
        if size <= 1 {
            if !time.is_empty() {
                time[0] = freq[0];
            }
            return;
        }
        let total_size = size;
        fft_pass_complex(
            true,
            size,
            1,
            freq,
            time,
            &mut self.working,
            &self.twiddles,
            total_size,
        );
    }
}

fn fft_pass_complex(
    inverse: bool,
    size: usize,
    stride: usize,
    input: &[Complex],
    output: &mut [Complex],
    working: &mut [Complex],
    twiddles: &[Complex],
    total_size: usize,
) {
    if size / 4 > 1 {
        fft_pass_complex(
            inverse,
            size / 4,
            stride * 4,
            input,
            working,
            output,
            twiddles,
            total_size,
        );
        combine4_complex(inverse, size, stride, working, output, twiddles, total_size);
    } else if size == 4 {
        combine4_complex(inverse, 4, stride, input, output, twiddles, total_size);
    } else {
        // 2-point FFT
        for s in 0..stride {
            let a = input[s];
            let b = input[s + stride];
            output[s] = a + b;
            output[s + stride] = a - b;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn combine4_complex(
    inverse: bool,
    size: usize,
    stride: usize,
    input: &[Complex],
    output: &mut [Complex],
    twiddles: &[Complex],
    total_size: usize,
) {
    let twiddle_step = total_size / size;
    let quarter = size / 4;
    for i in 0..quarter {
        let twiddle_b = twiddles[i * twiddle_step];
        let twiddle_c = twiddles[i * 2 * twiddle_step];
        let twiddle_d = twiddles[i * 3 * twiddle_step];

        let input_base = 4 * i * stride;
        let output_base_a = i * stride;
        let output_base_b = (i + quarter) * stride;
        let output_base_c = (i + 2 * quarter) * stride;
        let output_base_d = (i + 3 * quarter) * stride;

        let mul = |a: Complex, b: Complex| {
            if inverse {
                Complex::mul_conj_second(a, b)
            } else {
                a * b
            }
        };

        for s in 0..stride {
            let a = input[input_base + s];
            let b = mul(input[input_base + stride + s], twiddle_b);
            let c = mul(input[input_base + 2 * stride + s], twiddle_c);
            let d = mul(input[input_base + 3 * stride + s], twiddle_d);
            let ac0 = a + c;
            let ac1 = a - c;
            let bd0 = b + d;
            let bd1 = if inverse { b - d } else { d - b };
            let bd1i = Complex::new(-bd1.im, bd1.re);
            output[output_base_a + s] = ac0 + bd0;
            output[output_base_b + s] = ac1 + bd1i;
            output[output_base_c + s] = ac0 - bd0;
            output[output_base_d + s] = ac1 - bd1i;
        }
    }
}

fn fft_pass_split<const INVERSE: bool>(
    size: usize,
    stride: usize,
    input_r: &[f32],
    input_i: &[f32],
    output_r: &mut [f32],
    output_i: &mut [f32],
    working_r: &mut [f32],
    working_i: &mut [f32],
    twiddles: &[Complex],
    total_size: usize,
) {
    if size / 4 > 1 {
        fft_pass_split::<INVERSE>(
            size / 4,
            stride * 4,
            input_r,
            input_i,
            working_r,
            working_i,
            output_r,
            output_i,
            twiddles,
            total_size,
        );
        combine4_split::<INVERSE>(
            size,
            stride,
            working_r,
            working_i,
            output_r,
            output_i,
            twiddles,
            total_size,
        );
    } else if size == 4 {
        combine4_split::<INVERSE>(
            4,
            stride,
            input_r,
            input_i,
            output_r,
            output_i,
            twiddles,
            total_size,
        );
    } else {
        for s in 0..stride {
            let ar = input_r[s];
            let ai = input_i[s];
            let br = input_r[s + stride];
            let bi = input_i[s + stride];
            output_r[s] = ar + br;
            output_i[s] = ai + bi;
            output_r[s + stride] = ar - br;
            output_i[s + stride] = ai - bi;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn combine4_split<const INVERSE: bool>(
    size: usize,
    stride: usize,
    input_r: &[f32],
    input_i: &[f32],
    output_r: &mut [f32],
    output_i: &mut [f32],
    twiddles: &[Complex],
    total_size: usize,
) {
    let twiddle_step = total_size / size;
    let quarter = size / 4;
    let region = size * stride;
    let half = quarter * stride;
    let in_r = &input_r[..region];
    let in_i = &input_i[..region];
    let out_r = &mut output_r[..region];
    let out_i = &mut output_i[..region];
    let (out_ar, rest) = out_r.split_at_mut(half);
    let (out_br, rest) = rest.split_at_mut(half);
    let (out_cr, out_dr) = rest.split_at_mut(half);
    let (out_ai, rest) = out_i.split_at_mut(half);
    let (out_bi, rest) = rest.split_at_mut(half);
    let (out_ci, out_di) = rest.split_at_mut(half);

    let mut in_r_chunks = in_r.chunks_exact(4 * stride);
    let mut in_i_chunks = in_i.chunks_exact(4 * stride);
    let mut out_ar_chunks = out_ar.chunks_exact_mut(stride);
    let mut out_ai_chunks = out_ai.chunks_exact_mut(stride);
    let mut out_br_chunks = out_br.chunks_exact_mut(stride);
    let mut out_bi_chunks = out_bi.chunks_exact_mut(stride);
    let mut out_cr_chunks = out_cr.chunks_exact_mut(stride);
    let mut out_ci_chunks = out_ci.chunks_exact_mut(stride);
    let mut out_dr_chunks = out_dr.chunks_exact_mut(stride);
    let mut out_di_chunks = out_di.chunks_exact_mut(stride);

    for i in 0..quarter {
        let tb = twiddles[i * twiddle_step];
        let tc = twiddles[i * 2 * twiddle_step];
        let td = twiddles[i * 3 * twiddle_step];

        let in_r_chunk = in_r_chunks.next().unwrap();
        let in_i_chunk = in_i_chunks.next().unwrap();
        let (ar, rest) = in_r_chunk.split_at(stride);
        let (br0, rest) = rest.split_at(stride);
        let (cr0, dr0) = rest.split_at(stride);
        let (ai, rest) = in_i_chunk.split_at(stride);
        let (bi0, rest) = rest.split_at(stride);
        let (ci0, di0) = rest.split_at(stride);
        let oa_r = out_ar_chunks.next().unwrap();
        let oa_i = out_ai_chunks.next().unwrap();
        let ob_r = out_br_chunks.next().unwrap();
        let ob_i = out_bi_chunks.next().unwrap();
        let oc_r = out_cr_chunks.next().unwrap();
        let oc_i = out_ci_chunks.next().unwrap();
        let od_r = out_dr_chunks.next().unwrap();
        let od_i = out_di_chunks.next().unwrap();

        for (((((((((((((((&ar, &ai), &br0), &bi0), &cr0), &ci0), &dr0), &di0), oa_r), oa_i), ob_r), ob_i), oc_r), oc_i), od_r), od_i) in ar.iter().zip(ai.iter()).zip(br0.iter()).zip(bi0.iter()).zip(cr0.iter()).zip(ci0.iter()).zip(dr0.iter()).zip(di0.iter()).zip(oa_r.iter_mut()).zip(oa_i.iter_mut()).zip(ob_r.iter_mut()).zip(ob_i.iter_mut()).zip(oc_r.iter_mut()).zip(oc_i.iter_mut()).zip(od_r.iter_mut()).zip(od_i.iter_mut()) {
            let br = if INVERSE {
                (br0).mul_add(tb.re, (bi0) * tb.im)
            } else {
                (br0).mul_add(tb.re, -(bi0 * tb.im))
            };
            let bi = if INVERSE {
                (bi0).mul_add(tb.re, -(br0 * tb.im))
            } else {
                (bi0).mul_add(tb.re, (br0) * tb.im)
            };
            let cr = if INVERSE {
                (cr0).mul_add(tc.re, (ci0) * tc.im)
            } else {
                (cr0).mul_add(tc.re, -(ci0 * tc.im))
            };
            let ci = if INVERSE {
                (ci0).mul_add(tc.re, -(cr0 * tc.im))
            } else {
                (ci0).mul_add(tc.re, (cr0) * tc.im)
            };
            let dr = if INVERSE {
                (dr0).mul_add(td.re, (di0) * td.im)
            } else {
                (dr0).mul_add(td.re, -(di0 * td.im))
            };
            let di = if INVERSE {
                (di0).mul_add(td.re, -(dr0 * td.im))
            } else {
                (di0).mul_add(td.re, (dr0) * td.im)
            };
            let ac0r = ar + cr;
            let ac0i = ai + ci;
            let ac1r = ar - cr;
            let ac1i = ai - ci;
            let bd0r = br + dr;
            let bd0i = bi + di;
            let (bd1r, bd1i) = if INVERSE {
                (br - dr, bi - di)
            } else {
                (dr - br, di - bi)
            };
            let bd1r_i = -bd1i;
            let bd1i_i = bd1r;
            *oa_r = ac0r + bd0r;
            *oa_i = ac0i + bd0i;
            *ob_r = ac1r + bd1r_i;
            *ob_i = ac1i + bd1i_i;
            *oc_r = ac0r - bd0r;
            *oc_i = ac0i - bd0i;
            *od_r = ac1r - bd1r_i;
            *od_i = ac1i - bd1i_i;
        }
    }
}

/// Power-of-2-only FFT wrapper, ported from `Pow2FFT`.
pub(crate) struct Pow2FFT {
    simple_fft: SimpleFFT,
}

impl Pow2FFT {
    pub fn new(size: usize) -> Self {
        Self {
            simple_fft: SimpleFFT::new(size),
        }
    }

    pub fn resize(&mut self, size: usize) {
        self.simple_fft.resize(size);
    }

    pub fn fft(&mut self, time: &[Complex], freq: &mut [Complex]) {
        self.simple_fft.fft(time, freq);
    }

    pub fn ifft(&mut self, freq: &[Complex], time: &mut [Complex]) {
        self.simple_fft.ifft(freq, time);
    }

    pub fn fft_split(
        &mut self,
        time_r: &[f32],
        time_i: &[f32],
        freq_r: &mut [f32],
        freq_i: &mut [f32],
    ) {
        self.simple_fft.fft_split(time_r, time_i, freq_r, freq_i);
    }

    pub fn ifft_split(
        &mut self,
        freq_r: &[f32],
        freq_i: &[f32],
        time_r: &mut [f32],
        time_i: &mut [f32],
    ) {
        self.simple_fft.ifft_split(freq_r, freq_i, time_r, time_i);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepType {
    Passthrough,
    InterleaveOrder2,
    InterleaveOrder3,
    InterleaveOrder4,
    InterleaveOrder5,
    InterleaveOrderN,
    FirstFFT,
    MiddleFFT,
    Twiddles,
    FinalOrder2,
    FinalOrder3,
    FinalOrder4,
    FinalOrder5,
    FinalOrderN,
}

#[derive(Clone, Copy, Debug)]
struct Step {
    kind: StepType,
    offset: usize,
}

/// FFT which can handle multiples of 3 and 5, and can be computed in chunks.
pub(crate) struct SplitFFT<const SPLIT: bool> {
    inner_fft: Pow2FFT,
    inner_size: usize,
    outer_size: usize,
    tmp_freq: Vec<Complex>,
    outer_twiddles: Vec<Complex>,
    dft_twists: Vec<Complex>,
    dft_tmp: Vec<Complex>,
    tmp_freq_r: Vec<f32>,
    tmp_freq_i: Vec<f32>,
    outer_twiddles_r: Vec<f32>,
    outer_twiddles_i: Vec<f32>,
    dft_tmp_r: Vec<f32>,
    dft_tmp_i: Vec<f32>,
    plan: Vec<Step>,
}

impl<const SPLIT: bool> SplitFFT<SPLIT> {
    pub fn new(size: usize) -> Self {
        let mut fft = Self {
            inner_fft: Pow2FFT::new(0),
            inner_size: 1,
            outer_size: 0,
            tmp_freq: Vec::new(),
            outer_twiddles: Vec::new(),
            dft_twists: Vec::new(),
            dft_tmp: Vec::new(),
            tmp_freq_r: Vec::new(),
            tmp_freq_i: Vec::new(),
            outer_twiddles_r: Vec::new(),
            outer_twiddles_i: Vec::new(),
            dft_tmp_r: Vec::new(),
            dft_tmp_i: Vec::new(),
            plan: Vec::new(),
        };
        fft.resize(size);
        fft
    }

    pub fn fast_size_above(size: usize) -> usize {
        let mut pow2 = 1usize;
        while pow2 < 16 && pow2 < size {
            pow2 *= 2;
        }
        while pow2 * 8 < size {
            pow2 *= 2;
        }
        let mut multiple = (size + pow2 - 1) / pow2;
        if multiple == 7 {
            multiple += 1;
        }
        multiple * pow2
    }

    pub fn resize(&mut self, size: usize) {
        let max_split = if SPLIT { 4 } else { 1 };
        let min_inner_size = 32;

        self.inner_size = 1;
        self.outer_size = size;

        self.dft_tmp.clear();
        self.dft_twists.clear();
        self.plan.clear();
        self.tmp_freq.clear();
        self.outer_twiddles.clear();
        self.tmp_freq_r.clear();
        self.tmp_freq_i.clear();
        self.outer_twiddles_r.clear();
        self.outer_twiddles_i.clear();
        self.dft_tmp_r.clear();
        self.dft_tmp_i.clear();
        if size == 0 {
            return;
        }

        while self.outer_size & 1 == 0
            && (self.outer_size > max_split || self.inner_size < min_inner_size)
        {
            self.inner_size *= 2;
            self.outer_size /= 2;
        }

        self.tmp_freq.resize(size, Complex::ZERO);
        self.tmp_freq_r.resize(size, 0.0);
        self.tmp_freq_i.resize(size, 0.0);
        self.inner_fft.resize(self.inner_size);

        let twiddle_count = self.inner_size * (self.outer_size.saturating_sub(1));
        self.outer_twiddles.resize(twiddle_count, Complex::ZERO);
        for i in 0..self.inner_size {
            for s in 1..self.outer_size {
                let twiddle_phase = (-2.0 * PI * i as f64 / self.inner_size as f64 * s as f64
                    / self.outer_size as f64) as f32;
                self.outer_twiddles[i + (s - 1) * self.inner_size] =
                    Complex::polar(1.0, twiddle_phase);
            }
        }
        self.outer_twiddles_r
            .resize(twiddle_count, 0.0);
        self.outer_twiddles_i
            .resize(twiddle_count, 0.0);
        for (i, tw) in self.outer_twiddles.iter().enumerate() {
            self.outer_twiddles_r[i] = tw.re;
            self.outer_twiddles_i[i] = tw.im;
        }

        let mut interleave_step = StepType::InterleaveOrderN;
        let mut final_step = StepType::FinalOrderN;
        if self.outer_size == 2 {
            interleave_step = StepType::InterleaveOrder2;
            final_step = StepType::FinalOrder2;
        }
        if self.outer_size == 3 {
            interleave_step = StepType::InterleaveOrder3;
            final_step = StepType::FinalOrder3;
        }
        if self.outer_size == 4 {
            interleave_step = StepType::InterleaveOrder4;
            final_step = StepType::FinalOrder4;
        }
        if self.outer_size == 5 {
            interleave_step = StepType::InterleaveOrder5;
            final_step = StepType::FinalOrder5;
        }

        if self.outer_size <= 1 {
            if size > 0 {
                self.plan.push(Step {
                    kind: StepType::Passthrough,
                    offset: 0,
                });
            }
        } else {
            self.plan.push(Step {
                kind: interleave_step,
                offset: 0,
            });
            self.plan.push(Step {
                kind: StepType::FirstFFT,
                offset: 0,
            });
            for s in 1..self.outer_size {
                self.plan.push(Step {
                    kind: StepType::MiddleFFT,
                    offset: s * self.inner_size,
                });
            }
            self.plan.push(Step {
                kind: StepType::Twiddles,
                offset: 0,
            });
            self.plan.push(Step {
                kind: final_step,
                offset: 0,
            });

            if final_step == StepType::FinalOrderN {
                self.dft_tmp.resize(self.outer_size, Complex::ZERO);
                self.dft_tmp_r.resize(self.outer_size, 0.0);
                self.dft_tmp_i.resize(self.outer_size, 0.0);
                self.dft_twists.resize(self.outer_size, Complex::ZERO);
                for s in 0..self.outer_size {
                    let dft_phase = (-2.0 * PI * s as f64 / self.outer_size as f64) as f32;
                    self.dft_twists[s] = Complex::polar(1.0, dft_phase);
                }
            }
        }
    }

    pub fn fft_split(
        &mut self,
        input_r: &[f32],
        input_i: &[f32],
        output_r: &mut [f32],
        output_i: &mut [f32],
    ) {
        let plan_len = self.plan.len();
        for idx in 0..plan_len {
            let step = self.plan[idx];
            self.fft_step_split_impl(false, step, input_r, input_i, output_r, output_i);
        }
    }

    pub fn ifft_split(
        &mut self,
        input_r: &[f32],
        input_i: &[f32],
        output_r: &mut [f32],
        output_i: &mut [f32],
    ) {
        let plan_len = self.plan.len();
        for idx in 0..plan_len {
            let step = self.plan[idx];
            self.fft_step_split_impl(true, step, input_r, input_i, output_r, output_i);
        }
    }

    fn interleave_split(
        &mut self,
        input_r: &[f32],
        input_i: &[f32],
        a_stride: usize,
        b_stride: usize,
    ) {
        for bi in 0..b_stride {
            for ai in 0..a_stride {
                let dst = bi + ai * b_stride;
                let src = bi * a_stride + ai;
                self.tmp_freq_r[dst] = input_r[src];
                self.tmp_freq_i[dst] = input_i[src];
            }
        }
    }

    fn fft_step_split_impl(
        &mut self,
        inverse: bool,
        step: Step,
        input_r: &[f32],
        input_i: &[f32],
        output_r: &mut [f32],
        output_i: &mut [f32],
    ) {
        match step.kind {
            StepType::Passthrough => {
                if inverse {
                    self.inner_fft
                        .ifft_split(input_r, input_i, output_r, output_i);
                } else {
                    self.inner_fft
                        .fft_split(input_r, input_i, output_r, output_i);
                }
            }
            StepType::InterleaveOrder2 => {
                self.interleave_split(input_r, input_i, 2, self.inner_size)
            }
            StepType::InterleaveOrder3 => {
                self.interleave_split(input_r, input_i, 3, self.inner_size)
            }
            StepType::InterleaveOrder4 => {
                self.interleave_split(input_r, input_i, 4, self.inner_size)
            }
            StepType::InterleaveOrder5 => {
                self.interleave_split(input_r, input_i, 5, self.inner_size)
            }
            StepType::InterleaveOrderN => {
                let outer = self.outer_size;
                let inner = self.inner_size;
                self.interleave_split(input_r, input_i, outer, inner);
            }
            StepType::FirstFFT => {
                let inner = self.inner_size;
                let Self {
                    inner_fft,
                    tmp_freq_r,
                    tmp_freq_i,
                    ..
                } = self;
                let tmp_r = &tmp_freq_r[..inner];
                let tmp_i = &tmp_freq_i[..inner];
                let out_r = &mut output_r[..inner];
                let out_i = &mut output_i[..inner];
                if inverse {
                    inner_fft.ifft_split(tmp_r, tmp_i, out_r, out_i);
                } else {
                    inner_fft.fft_split(tmp_r, tmp_i, out_r, out_i);
                }
            }
            StepType::MiddleFFT => {
                let offset = step.offset;
                let inner = self.inner_size;
                let Self {
                    inner_fft,
                    tmp_freq_r,
                    tmp_freq_i,
                    ..
                } = self;
                let tmp_r = &tmp_freq_r[offset..offset + inner];
                let tmp_i = &tmp_freq_i[offset..offset + inner];
                let out_r = &mut output_r[offset..offset + inner];
                let out_i = &mut output_i[offset..offset + inner];
                if inverse {
                    inner_fft.ifft_split(tmp_r, tmp_i, out_r, out_i);
                } else {
                    inner_fft.fft_split(tmp_r, tmp_i, out_r, out_i);
                }
            }
            StepType::Twiddles => {
                let inner = self.inner_size;
                let count = self.outer_twiddles_r.len();
                let tw_r = &self.outer_twiddles_r[..count];
                let tw_i = &self.outer_twiddles_i[..count];
                let out_r = &mut output_r[inner..inner + count];
                let out_i = &mut output_i[inner..inner + count];
                if inverse {
                    for (((or, oi), &tr), &ti) in out_r
                        .iter_mut()
                        .zip(out_i.iter_mut())
                        .zip(tw_r.iter())
                        .zip(tw_i.iter())
                    {
                        let br = *or;
                        let bi = *oi;
                        *or = madd(br, tr, bi * ti);
                        *oi = madd(bi, tr, -(br * ti));
                    }
                } else {
                    for (((or, oi), &tr), &ti) in out_r
                        .iter_mut()
                        .zip(out_i.iter_mut())
                        .zip(tw_r.iter())
                        .zip(tw_i.iter())
                    {
                        let br = *or;
                        let bi = *oi;
                        *or = madd(br, tr, -(bi * ti));
                        *oi = madd(bi, tr, br * ti);
                    }
                }
            }
            StepType::FinalOrder2 => {
                let inner = self.inner_size;
                for i in 0..inner {
                    let ar = output_r[i];
                    let ai = output_i[i];
                    let br = output_r[inner + i];
                    let bi = output_i[inner + i];
                    output_r[i] = ar + br;
                    output_i[i] = ai + bi;
                    output_r[inner + i] = ar - br;
                    output_i[inner + i] = ai - bi;
                }
            }
            StepType::FinalOrder3 => {
                let inner = self.inner_size;
                let tw1r: f32 = -0.5;
                let tw1i: f32 = -(0.75f32).sqrt() * if inverse { -1.0 } else { 1.0 };
                let (f0r, rest) = output_r.split_at_mut(inner);
                let (f1r, f2r) = rest.split_at_mut(inner);
                let (f0i, rest) = output_i.split_at_mut(inner);
                let (f1i, f2i) = rest.split_at_mut(inner);
                for (((((a_r, a_i), b_r), b_i), c_r), c_i) in f0r
                    .iter_mut()
                    .zip(f0i.iter_mut())
                    .zip(f1r.iter_mut())
                    .zip(f1i.iter_mut())
                    .zip(f2r.iter_mut())
                    .zip(f2i.iter_mut())
                {
                    let ar = *a_r;
                    let ai = *a_i;
                    let br = *b_r;
                    let bi = *b_i;
                    let cr = *c_r;
                    let ci = *c_i;
                    *a_r = ar + br + cr;
                    *a_i = ai + bi + ci;
                    *b_r = madd(cr, tw1r, madd(ci, tw1i, madd(-bi, tw1i, madd(br, tw1r, ar))));
                    *b_i = madd(ci, tw1r, madd(-cr, tw1i, madd(br, tw1i, madd(bi, tw1r, ai))));
                    *c_r = madd(cr, tw1r, madd(-ci, tw1i, madd(bi, tw1i, madd(br, tw1r, ar))));
                    *c_i = madd(ci, tw1r, madd(cr, tw1i, madd(-br, tw1i, madd(bi, tw1r, ai))));
                }
            }
            StepType::FinalOrder4 => {
                let inner = self.inner_size;
                let sign: f32 = if inverse { -1.0 } else { 1.0 };
                for i in 0..inner {
                    let ar = output_r[i];
                    let ai = output_i[i];
                    let br = output_r[inner + i];
                    let bi = output_i[inner + i];
                    let cr = output_r[2 * inner + i];
                    let ci = output_i[2 * inner + i];
                    let dr = output_r[3 * inner + i];
                    let di = output_i[3 * inner + i];
                    let ac0r = ar + cr;
                    let ac0i = ai + ci;
                    let ac1r = ar - cr;
                    let ac1i = ai - ci;
                    let bd0r = br + dr;
                    let bd0i = bi + di;
                    let bd1r = br - dr;
                    let bd1i = bi - di;
                    output_r[i] = ac0r + bd0r;
                    output_i[i] = ac0i + bd0i;
                    output_r[inner + i] = ac1r + sign * bd1i;
                    output_i[inner + i] = ac1i - sign * bd1r;
                    output_r[2 * inner + i] = ac0r - bd0r;
                    output_i[2 * inner + i] = ac0i - bd0i;
                    output_r[3 * inner + i] = ac1r - sign * bd1i;
                    output_i[3 * inner + i] = ac1i + sign * bd1r;
                }
            }
            StepType::FinalOrder5 => {
                let inner = self.inner_size;
                let tw1r: f32 = 0.30901699437494745;
                let tw1i: f32 = -0.9510565162951535 * if inverse { -1.0 } else { 1.0 };
                let tw2r: f32 = -0.8090169943749473;
                let tw2i: f32 = -0.5877852522924732 * if inverse { -1.0 } else { 1.0 };
                for i in 0..inner {
                    let ar = output_r[i];
                    let ai = output_i[i];
                    let br = output_r[inner + i];
                    let bi = output_i[inner + i];
                    let cr = output_r[2 * inner + i];
                    let ci = output_i[2 * inner + i];
                    let dr = output_r[3 * inner + i];
                    let di = output_i[3 * inner + i];
                    let er = output_r[4 * inner + i];
                    let ei = output_i[4 * inner + i];
                    let be0r = br + er;
                    let be0i = bi + ei;
                    let be1r = ei - bi;
                    let be1i = br - er;
                    let cd0r = cr + dr;
                    let cd0i = ci + di;
                    let cd1r = di - ci;
                    let cd1i = cr - dr;
                    let bcde01r = be0r * tw1r + cd0r * tw2r;
                    let bcde01i = be0i * tw1r + cd0i * tw2r;
                    let bcde02r = be0r * tw2r + cd0r * tw1r;
                    let bcde02i = be0i * tw2r + cd0i * tw1r;
                    let bcde11r = be1r * tw1i + cd1r * tw2i;
                    let bcde11i = be1i * tw1i + cd1i * tw2i;
                    let bcde12r = be1r * tw2i - cd1r * tw1i;
                    let bcde12i = be1i * tw2i - cd1i * tw1i;
                    output_r[i] = ar + be0r + cd0r;
                    output_i[i] = ai + be0i + cd0i;
                    output_r[inner + i] = ar + bcde01r + bcde11r;
                    output_i[inner + i] = ai + bcde01i + bcde11i;
                    output_r[2 * inner + i] = ar + bcde02r + bcde12r;
                    output_i[2 * inner + i] = ai + bcde02i + bcde12i;
                    output_r[3 * inner + i] = ar + bcde02r - bcde12r;
                    output_i[3 * inner + i] = ai + bcde02i - bcde12i;
                    output_r[4 * inner + i] = ar + bcde01r - bcde11r;
                    output_i[4 * inner + i] = ai + bcde01i - bcde11i;
                }
            }
            StepType::FinalOrderN => self.final_pass_n_split(inverse, output_r, output_i),
        }
    }

    fn final_pass_n_split(
        &mut self,
        inverse: bool,
        freq_r: &mut [f32],
        freq_i: &mut [f32],
    ) {
        let Self {
            outer_size,
            inner_size,
            dft_twists,
            dft_tmp_r,
            dft_tmp_i,
            ..
        } = self;
        let outer = *outer_size;
        let inner = *inner_size;
        let tmp_r = &mut dft_tmp_r[..outer];
        let tmp_i = &mut dft_tmp_i[..outer];
        for i in 0..inner {
            let mut sum_r = 0.0f32;
            let mut sum_i = 0.0f32;
            for i2 in 0..outer {
                let vr = freq_r[i + i2 * inner];
                let vi = freq_i[i + i2 * inner];
                tmp_r[i2] = vr;
                tmp_i[i2] = vi;
                sum_r += vr;
                sum_i += vi;
            }
            freq_r[i] = sum_r;
            freq_i[i] = sum_i;
            for f in 1..outer {
                let mut sum_r = tmp_r[0];
                let mut sum_i = tmp_i[0];
                for i2 in 1..outer {
                    let twist_index = (i2 * f) % outer;
                    let twist = if inverse {
                        dft_twists[twist_index].conj()
                    } else {
                        dft_twists[twist_index]
                    };
                    let vr = tmp_r[i2];
                    let vi = tmp_i[i2];
                    sum_r = madd(vr, twist.re, madd(-vi, twist.im, sum_r));
                    sum_i = madd(vi, twist.re, madd(vr, twist.im, sum_i));
                }
                freq_r[i + f * inner] = sum_r;
                freq_i[i + f * inner] = sum_i;
            }
        }
    }

    pub fn size(&self) -> usize {
        self.inner_size * self.outer_size
    }

    pub fn steps(&self) -> usize {
        self.plan.len()
    }

    pub fn fft(&mut self, time: &[Complex], freq: &mut [Complex]) {
        let plan_len = self.plan.len();
        for idx in 0..plan_len {
            let step = self.plan[idx];
            self.fft_step_impl(false, step, time, freq);
        }
    }

    pub fn fft_step(&mut self, step_index: usize, time: &[Complex], freq: &mut [Complex]) {
        let step = self.plan[step_index];
        self.fft_step_impl(false, step, time, freq);
    }

    pub fn ifft(&mut self, freq: &[Complex], time: &mut [Complex]) {
        let plan_len = self.plan.len();
        for idx in 0..plan_len {
            let step = self.plan[idx];
            self.fft_step_impl(true, step, freq, time);
        }
    }

    pub fn ifft_step(&mut self, step_index: usize, freq: &[Complex], time: &mut [Complex]) {
        let step = self.plan[step_index];
        self.fft_step_impl(true, step, freq, time);
    }

    fn interleave(&mut self, input: &[Complex], a_stride: usize, b_stride: usize) {
        for bi in 0..b_stride {
            for ai in 0..a_stride {
                self.tmp_freq[bi + ai * b_stride] = input[bi * a_stride + ai];
            }
        }
    }

    fn fft_step_impl(
        &mut self,
        inverse: bool,
        step: Step,
        input: &[Complex],
        output: &mut [Complex],
    ) {
        match step.kind {
            StepType::Passthrough => {
                if inverse {
                    self.inner_fft.ifft(input, output);
                } else {
                    self.inner_fft.fft(input, output);
                }
            }
            StepType::InterleaveOrder2 => self.interleave(input, 2, self.inner_size),
            StepType::InterleaveOrder3 => self.interleave(input, 3, self.inner_size),
            StepType::InterleaveOrder4 => self.interleave(input, 4, self.inner_size),
            StepType::InterleaveOrder5 => self.interleave(input, 5, self.inner_size),
            StepType::InterleaveOrderN => {
                let outer = self.outer_size;
                let inner = self.inner_size;
                self.interleave(input, outer, inner);
            }
            StepType::FirstFFT => {
                let inner = self.inner_size;
                let tmp = &self.tmp_freq[..inner];
                let out = &mut output[..inner];
                if inverse {
                    self.inner_fft.ifft(tmp, out);
                } else {
                    self.inner_fft.fft(tmp, out);
                }
            }
            StepType::MiddleFFT => {
                let offset = step.offset;
                let inner = self.inner_size;
                let tmp = &self.tmp_freq[offset..offset + inner];
                let out = &mut output[offset..offset + inner];
                if inverse {
                    self.inner_fft.ifft(tmp, out);
                } else {
                    self.inner_fft.fft(tmp, out);
                }
            }
            StepType::Twiddles => {
                let inner = self.inner_size;
                let count = self.outer_twiddles.len();
                for i in 0..count {
                    let b = output[inner + i];
                    let c = self.outer_twiddles[i];
                    output[inner + i] = if inverse {
                        Complex::mul_conj_second(b, c)
                    } else {
                        b * c
                    };
                }
            }
            StepType::FinalOrder2 => {
                let inner = self.inner_size;
                for i in 0..inner {
                    let a = output[i];
                    let b = output[inner + i];
                    output[i] = a + b;
                    output[inner + i] = a - b;
                }
            }
            StepType::FinalOrder3 => {
                let inner = self.inner_size;
                let tw1 = Complex::new(-0.5, -(0.75f32).sqrt() * if inverse { -1.0 } else { 1.0 });
                for i in 0..inner {
                    let a = output[i];
                    let b = output[inner + i];
                    let c = output[2 * inner + i];
                    let bc0 = b + c;
                    let bc1 = b - c;
                    output[i] = a + bc0;
                    output[inner + i] = Complex::new(
                        madd(bc0.re, tw1.re, madd(-bc1.im, tw1.im, a.re)),
                        madd(bc0.im, tw1.re, madd(bc1.re, tw1.im, a.im)),
                    );
                    output[2 * inner + i] = Complex::new(
                        madd(bc0.re, tw1.re, madd(bc1.im, tw1.im, a.re)),
                        madd(bc0.im, tw1.re, madd(-bc1.re, tw1.im, a.im)),
                    );
                }
            }
            StepType::FinalOrder4 => {
                let inner = self.inner_size;
                for i in 0..inner {
                    let a = output[i];
                    let b = output[inner + i];
                    let c = output[2 * inner + i];
                    let d = output[3 * inner + i];
                    let ac0 = a + c;
                    let ac1 = a - c;
                    let bd0 = b + d;
                    let bd1 = if inverse { b - d } else { d - b };
                    let bd1i = Complex::new(-bd1.im, bd1.re);
                    output[i] = ac0 + bd0;
                    output[inner + i] = ac1 + bd1i;
                    output[2 * inner + i] = ac0 - bd0;
                    output[3 * inner + i] = ac1 - bd1i;
                }
            }
            StepType::FinalOrder5 => {
                let inner = self.inner_size;
                let tw1r: f32 = 0.30901699437494745;
                let tw1i: f32 = -0.9510565162951535 * if inverse { -1.0 } else { 1.0 };
                let tw2r: f32 = -0.8090169943749473;
                let tw2i: f32 = -0.5877852522924732 * if inverse { -1.0 } else { 1.0 };
                for i in 0..inner {
                    let a = output[i];
                    let b = output[inner + i];
                    let c = output[2 * inner + i];
                    let d = output[3 * inner + i];
                    let e = output[4 * inner + i];
                    let be0 = b + e;
                    let be1 = Complex::new(e.im - b.im, b.re - e.re);
                    let cd0 = c + d;
                    let cd1 = Complex::new(d.im - c.im, c.re - d.re);
                    let bcde01 = be0 * tw1r + cd0 * tw2r;
                    let bcde02 = be0 * tw2r + cd0 * tw1r;
                    let bcde11 = be1 * tw1i + cd1 * tw2i;
                    let bcde12 = be1 * tw2i - cd1 * tw1i;
                    output[i] = a + be0 + cd0;
                    output[inner + i] = a + bcde01 + bcde11;
                    output[2 * inner + i] = a + bcde02 + bcde12;
                    output[3 * inner + i] = a + bcde02 - bcde12;
                    output[4 * inner + i] = a + bcde01 - bcde11;
                }
            }
            StepType::FinalOrderN => self.final_pass_n(inverse, output),
        }
    }

    fn final_pass_n(&mut self, inverse: bool, f0: &mut [Complex]) {
        let outer = self.outer_size;
        let inner = self.inner_size;
        let twists = &self.dft_twists;
        let dft_tmp = &mut self.dft_tmp;
        for i in 0..inner {
            let offset = i;
            let mut sum = Complex::ZERO;
            for i2 in 0..outer {
                let value = f0[offset + i2 * inner];
                dft_tmp[i2] = value;
                sum += value;
            }
            f0[offset] = sum;
            for f in 1..outer {
                let mut sum = dft_tmp[0];
                for i2 in 1..outer {
                    let twist_index = (i2 * f) % outer;
                    let twist = if inverse {
                        twists[twist_index].conj()
                    } else {
                        twists[twist_index]
                    };
                    let value = dft_tmp[i2];
                    sum += Complex::new(
                        madd(value.re, twist.re, -(value.im * twist.im)),
                        madd(value.im, twist.re, value.re * twist.im),
                    );
                }
                f0[offset + f * inner] = sum;
            }
        }
    }
}

/// Real FFT with the half-bin shift option, ported from `RealFFT`.
pub(crate) struct RealFFT<const SPLIT: bool, const HALF_BIN_SHIFT: bool> {
    complex_fft: SplitFFT<SPLIT>,
    tmp_freq: Vec<Complex>,
    tmp_time: Vec<Complex>,
    tmp_freq_r: Vec<f32>,
    tmp_freq_i: Vec<f32>,
    tmp_time_r: Vec<f32>,
    tmp_time_i: Vec<f32>,
    twiddles: Vec<Complex>,
    half_bin_twists: Vec<Complex>,
}

impl<const SPLIT: bool, const HALF_BIN_SHIFT: bool> RealFFT<SPLIT, HALF_BIN_SHIFT> {
    pub fn new(size: usize) -> Self {
        let mut fft = Self {
            complex_fft: SplitFFT::new(0),
            tmp_freq: Vec::new(),
            tmp_time: Vec::new(),
            tmp_freq_r: Vec::new(),
            tmp_freq_i: Vec::new(),
            tmp_time_r: Vec::new(),
            tmp_time_i: Vec::new(),
            twiddles: Vec::new(),
            half_bin_twists: Vec::new(),
        };
        fft.resize(size);
        fft
    }

    pub fn fast_size_above(size: usize) -> usize {
        SplitFFT::<SPLIT>::fast_size_above((size + 1) / 2) * 2
    }

    pub fn resize(&mut self, size: usize) {
        let h_size = size / 2;
        self.complex_fft.resize(h_size);
        self.tmp_freq.clear();
        self.tmp_freq.resize(h_size, Complex::ZERO);
        self.tmp_time.clear();
        self.tmp_time.resize(h_size, Complex::ZERO);
        self.tmp_freq_r.clear();
        self.tmp_freq_r.resize(h_size, 0.0);
        self.tmp_freq_i.clear();
        self.tmp_freq_i.resize(h_size, 0.0);
        self.tmp_time_r.clear();
        self.tmp_time_r.resize(h_size, 0.0);
        self.tmp_time_i.clear();
        self.tmp_time_i.resize(h_size, 0.0);

        let twiddle_count = h_size / 2 + 1;
        self.twiddles.clear();
        self.twiddles.resize(twiddle_count, Complex::ZERO);
        if !HALF_BIN_SHIFT {
            for (i, twiddle) in self.twiddles.iter_mut().enumerate() {
                let rot_phase = (i as f64 * (-2.0 * PI / size as f64) - PI / 2.0) as f32;
                *twiddle = Complex::polar(1.0, rot_phase);
            }
        } else {
            for (i, twiddle) in self.twiddles.iter_mut().enumerate() {
                let rot_phase = ((i as f64 + 0.5) * (-2.0 * PI / size as f64) - PI / 2.0) as f32;
                *twiddle = Complex::polar(1.0, rot_phase);
            }
            self.half_bin_twists.clear();
            self.half_bin_twists.resize(h_size, Complex::ZERO);
            for (i, twist) in self.half_bin_twists.iter_mut().enumerate() {
                let twist_phase = (-2.0 * PI * i as f64 / size as f64) as f32;
                *twist = Complex::polar(1.0, twist_phase);
            }
        }
    }

    pub fn size(&self) -> usize {
        self.complex_fft.size() * 2
    }

    pub fn steps(&self) -> usize {
        self.complex_fft.steps() + if SPLIT { 3 } else { 2 }
    }

    pub fn fft(&mut self, time: &[f32], freq: &mut [Complex]) {
        if !SPLIT {
            self.fft_split_full(time, freq);
            return;
        }
        let steps = self.steps();
        for step in 0..steps {
            self.fft_step(step, time, freq);
        }
    }

    fn fft_split_full(&mut self, time: &[f32], freq: &mut [Complex]) {
        let h_size = self.complex_fft.size();
        if HALF_BIN_SHIFT {
            let twists = &self.half_bin_twists[..h_size];
            let time_r = &mut self.tmp_time_r[..h_size];
            let time_i = &mut self.tmp_time_i[..h_size];
            for ((chunk, &twist), (tr, ti)) in time[..2 * h_size]
                .chunks_exact(2)
                .zip(twists.iter())
                .zip(time_r.iter_mut().zip(time_i.iter_mut()))
            {
                let tr0 = chunk[0];
                let ti0 = chunk[1];
                *tr = madd(tr0, twist.re, -(ti0 * twist.im));
                *ti = madd(ti0, twist.re, tr0 * twist.im);
            }
        } else {
            let time_r = &mut self.tmp_time_r[..h_size];
            let time_i = &mut self.tmp_time_i[..h_size];
            for ((chunk, tr), ti) in time[..2 * h_size]
                .chunks_exact(2)
                .zip(time_r.iter_mut())
                .zip(time_i.iter_mut())
            {
                *tr = chunk[0];
                *ti = chunk[1];
            }
        }

        {
            let RealFFT {
                complex_fft,
                tmp_time_r,
                tmp_time_i,
                tmp_freq_r,
                tmp_freq_i,
                ..
            } = self;
            complex_fft.fft_split(
                &tmp_time_r[..h_size],
                &tmp_time_i[..h_size],
                &mut tmp_freq_r[..h_size],
                &mut tmp_freq_i[..h_size],
            );
        }

        if !HALF_BIN_SHIFT {
            let bin0r = self.tmp_freq_r[0];
            let bin0i = self.tmp_freq_i[0];
            freq[0] = Complex::new(bin0r + bin0i, bin0r - bin0i);
        }

        let start_i = if HALF_BIN_SHIFT { 0 } else { 1 };
        let end_i = h_size / 2 + 1;
        let freq_r = &self.tmp_freq_r;
        let freq_i = &self.tmp_freq_i;
        for i in start_i..end_i {
            let conj_i = if HALF_BIN_SHIFT {
                h_size - 1 - i
            } else {
                h_size - i
            };
            let twiddle = self.twiddles[i];

            let odd_r = (freq_r[i] + freq_r[conj_i]) * 0.5;
            let odd_i = (freq_i[i] - freq_i[conj_i]) * 0.5;
            let even_i_r = (freq_r[i] - freq_r[conj_i]) * 0.5;
            let even_i_i = (freq_i[i] + freq_i[conj_i]) * 0.5;
            let even_rot_r = madd(even_i_r, twiddle.re, -(even_i_i * twiddle.im));
            let even_rot_i = madd(even_i_i, twiddle.re, even_i_r * twiddle.im);

            freq[i] = Complex::new(odd_r + even_rot_r, odd_i + even_rot_i);
            freq[conj_i] = Complex::new(odd_r - even_rot_r, even_rot_i - odd_i);
        }
    }

    pub(crate) fn fft_step(&mut self, step: usize, time: &[f32], freq: &mut [Complex]) {
        let h_size = self.complex_fft.size();
        let complex_steps = self.complex_fft.steps();

        if step == 0 {
            if HALF_BIN_SHIFT {
                for i in 0..h_size {
                    let tr = time[2 * i];
                    let ti = time[2 * i + 1];
                    let twist = self.half_bin_twists[i];
                    self.tmp_time[i] = Complex::new(
                        madd(tr, twist.re, -(ti * twist.im)),
                        madd(ti, twist.re, tr * twist.im),
                    );
                }
            } else {
                for i in 0..h_size {
                    self.tmp_time[i] = Complex::new(time[2 * i], time[2 * i + 1]);
                }
            }
            return;
        }

        if step <= complex_steps {
            self.complex_fft
                .fft_step(step - 1, &self.tmp_time, &mut self.tmp_freq);
            return;
        }

        // final twiddle stage
        if !HALF_BIN_SHIFT {
            let bin0 = self.tmp_freq[0];
            freq[0] = Complex::new(bin0.re + bin0.im, bin0.re - bin0.im);
        }

        let mut start_i = if HALF_BIN_SHIFT { 0 } else { 1 };
        let mut end_i = h_size / 2 + 1;
        if SPLIT {
            let stage = step - complex_steps - 1;
            if stage == 0 {
                end_i = (start_i + end_i) / 2;
            } else {
                start_i = (start_i + end_i) / 2;
            }
        }

        for i in start_i..end_i {
            let conj_i = if HALF_BIN_SHIFT {
                h_size - 1 - i
            } else {
                h_size - i
            };
            let twiddle = self.twiddles[i];

            let odd_r = (self.tmp_freq[i].re + self.tmp_freq[conj_i].re) * 0.5;
            let odd_i = (self.tmp_freq[i].im - self.tmp_freq[conj_i].im) * 0.5;
            let even_i_r = (self.tmp_freq[i].re - self.tmp_freq[conj_i].re) * 0.5;
            let even_i_i = (self.tmp_freq[i].im + self.tmp_freq[conj_i].im) * 0.5;
            let even_rot_r = madd(even_i_r, twiddle.re, -(even_i_i * twiddle.im));
            let even_rot_i = madd(even_i_i, twiddle.re, even_i_r * twiddle.im);

            freq[i] = Complex::new(odd_r + even_rot_r, odd_i + even_rot_i);
            freq[conj_i] = Complex::new(odd_r - even_rot_r, even_rot_i - odd_i);
        }
    }

    pub fn ifft(&mut self, freq: &[Complex], time: &mut [f32]) {
        if !SPLIT {
            self.ifft_split_full(freq, time);
            return;
        }
        let steps = self.steps();
        for step in 0..steps {
            self.ifft_step(step, freq, time);
        }
    }

    fn ifft_split_full(&mut self, freq: &[Complex], time: &mut [f32]) {
        let h_size = self.complex_fft.size();
        let bin0 = freq[0];
        if !HALF_BIN_SHIFT {
            self.tmp_freq_r[0] = bin0.re + bin0.im;
            self.tmp_freq_i[0] = bin0.re - bin0.im;
        }
        let start_i = if HALF_BIN_SHIFT { 0 } else { 1 };
        let end_i = h_size / 2 + 1;
        for i in start_i..end_i {
            let conj_i = if HALF_BIN_SHIFT {
                h_size - 1 - i
            } else {
                h_size - i
            };
            let twiddle = self.twiddles[i];
            let fi = freq[i];
            let fc = freq[conj_i];
            let odd_r = fi.re + fc.re;
            let odd_i = fi.im - fc.im;
            let even_rot_minus_i_r = fi.re - fc.re;
            let even_rot_minus_i_i = fi.im + fc.im;
            let even_r = madd(
                even_rot_minus_i_r,
                twiddle.re,
                even_rot_minus_i_i * twiddle.im,
            );
            let even_i = madd(
                even_rot_minus_i_i,
                twiddle.re,
                -(even_rot_minus_i_r * twiddle.im),
            );

            self.tmp_freq_r[i] = odd_r + even_r;
            self.tmp_freq_i[i] = odd_i + even_i;
            self.tmp_freq_r[conj_i] = odd_r - even_r;
            self.tmp_freq_i[conj_i] = even_i - odd_i;
        }

        {
            let RealFFT {
                complex_fft,
                tmp_freq_r,
                tmp_freq_i,
                tmp_time_r,
                tmp_time_i,
                ..
            } = self;
            complex_fft.ifft_split(
                &tmp_freq_r[..h_size],
                &tmp_freq_i[..h_size],
                &mut tmp_time_r[..h_size],
                &mut tmp_time_i[..h_size],
            );
        }

        if HALF_BIN_SHIFT {
            let twists = &self.half_bin_twists[..h_size];
            let time_r = &self.tmp_time_r[..h_size];
            let time_i = &self.tmp_time_i[..h_size];
            for ((chunk, &twist), (&tr, &ti)) in time[..2 * h_size]
                .chunks_exact_mut(2)
                .zip(twists.iter())
                .zip(time_r.iter().zip(time_i.iter()))
            {
                chunk[0] = madd(tr, twist.re, ti * twist.im);
                chunk[1] = madd(ti, twist.re, -(tr * twist.im));
            }
        } else {
            let time_r = &self.tmp_time_r[..h_size];
            let time_i = &self.tmp_time_i[..h_size];
            for ((chunk, &tr), &ti) in time[..2 * h_size]
                .chunks_exact_mut(2)
                .zip(time_r.iter())
                .zip(time_i.iter())
            {
                chunk[0] = tr;
                chunk[1] = ti;
            }
        }
    }

    pub(crate) fn ifft_step(&mut self, step: usize, freq: &[Complex], time: &mut [f32]) {
        let h_size = self.complex_fft.size();
        let complex_steps = self.complex_fft.steps();

        let first_twiddle = if SPLIT {
            if step < 2 {
                Some(step)
            } else {
                None
            }
        } else if step == 0 {
            Some(0)
        } else {
            None
        };

        if let Some(stage) = first_twiddle {
            let bin0 = freq[0];
            if !HALF_BIN_SHIFT {
                self.tmp_freq[0] = Complex::new(bin0.re + bin0.im, bin0.re - bin0.im);
            }
            let mut start_i = if HALF_BIN_SHIFT { 0 } else { 1 };
            let mut end_i = h_size / 2 + 1;
            if SPLIT {
                if stage == 0 {
                    end_i = (start_i + end_i) / 2;
                } else {
                    start_i = (start_i + end_i) / 2;
                }
            }
            for i in start_i..end_i {
                let conj_i = if HALF_BIN_SHIFT {
                    h_size - 1 - i
                } else {
                    h_size - i
                };
                let twiddle = self.twiddles[i];

                let odd = freq[i] + freq[conj_i].conj();
                let even_rot_minus_i = freq[i] - freq[conj_i].conj();
                let even_i = Complex::new(
                    madd(
                        even_rot_minus_i.re,
                        twiddle.re,
                        even_rot_minus_i.im * twiddle.im,
                    ),
                    madd(
                        even_rot_minus_i.im,
                        twiddle.re,
                        -(even_rot_minus_i.re * twiddle.im),
                    ),
                );

                self.tmp_freq[i] = odd + even_i;
                self.tmp_freq[conj_i] = Complex::new(odd.re - even_i.re, even_i.im - odd.im);
            }
            return;
        }

        let complex_step = if SPLIT {
            Some(step - 2)
        } else {
            Some(step - 1)
        };
        if let Some(complex_step) = complex_step {
            if complex_step < complex_steps {
                self.complex_fft
                    .ifft_step(complex_step, &self.tmp_freq, &mut self.tmp_time);
                return;
            }
        }

        // final time-domain twist
        if HALF_BIN_SHIFT {
            for i in 0..h_size {
                let tr = self.tmp_time[i].re;
                let ti = self.tmp_time[i].im;
                let twist = self.half_bin_twists[i];
                time[2 * i] = madd(tr, twist.re, ti * twist.im);
                time[2 * i + 1] = madd(ti, twist.re, -(tr * twist.im));
            }
        } else {
            for i in 0..h_size {
                time[2 * i] = self.tmp_time[i].re;
                time[2 * i + 1] = self.tmp_time[i].im;
            }
        }
    }
}

#[allow(dead_code)]
pub(crate) type ModifiedRealFFT<const SPLIT: bool> = RealFFT<SPLIT, true>;
