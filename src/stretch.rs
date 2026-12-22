//! Port of `signalsmith-stretch.h` (`SignalsmithStretch`).

use crate::fft::Complex;
use crate::madd;
use crate::stft::{DynamicSTFT, Input as StftInput, Output as StftOutput, WindowShape};
use crate::Config;

const NOISE_FLOOR: f32 = 1e-15;
const MAX_CLEAN_STRETCH: f32 = 2.0;
const SPLIT_MAIN_PREDICTION: usize = 8;
const SMOOTH_ENERGY_STEPS: usize = 3;

type STFT = DynamicSTFT<false, true>;
type FreqMap = Box<dyn FnMut(f32) -> f32 + Send>;

#[derive(Clone, Copy, Debug)]
struct BlockProcess {
    samples_since_last: usize,
    steps: usize,
    step: usize,
    new_spectrum: bool,
    reanalyse_prev: bool,
    mapped_frequencies: bool,
    process_formants: bool,
    time_factor: f32,
}

impl Default for BlockProcess {
    fn default() -> Self {
        Self {
            samples_since_last: usize::MAX, // size_t(-1)
            steps: 0,
            step: 0,
            new_spectrum: false,
            reanalyse_prev: false,
            mapped_frequencies: false,
            process_formants: false,
            time_factor: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Band {
    input: Complex,
    prev_input: Complex,
    output: Complex,
    input_energy: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Peak {
    input: f32,
    output: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct PitchMapPoint {
    input_bin: f32,
    freq_grad: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Prediction {
    energy: f32,
    input: Complex,
}

impl Prediction {
    fn make_output(self, mut phase: Complex) -> Complex {
        let mut phase_norm = phase.norm();
        if phase_norm <= NOISE_FLOOR {
            phase = self.input;
            phase_norm = self.input.norm() + NOISE_FLOOR;
        }
        phase * (self.energy / phase_norm).sqrt()
    }
}

#[inline]
fn get_band_input(bins: &[Band], index: i32) -> Complex {
    if index < 0 || index as usize >= bins.len() {
        return Complex::ZERO;
    }
    bins[index as usize].input
}

#[inline]
fn get_band_prev_input(bins: &[Band], index: i32) -> Complex {
    if index < 0 || index as usize >= bins.len() {
        return Complex::ZERO;
    }
    bins[index as usize].prev_input
}

#[inline]
fn get_band_energy(bins: &[Band], index: i32) -> f32 {
    if index < 0 || index as usize >= bins.len() {
        return 0.0;
    }
    bins[index as usize].input_energy
}

#[inline]
fn get_fractional_input(bins: &[Band], low_index: i32, fractional: f32) -> Complex {
    let low = get_band_input(bins, low_index);
    let high = get_band_input(bins, low_index + 1);
    low + (high - low) * fractional
}

#[inline]
fn get_fractional_input_at(bins: &[Band], input_index: f32) -> Complex {
    let low_index = input_index.floor() as i32;
    let frac_index = input_index - low_index as f32;
    if low_index >= 0 && (low_index as usize + 1) < bins.len() {
        let low = bins[low_index as usize].input;
        let high = bins[low_index as usize + 1].input;
        low + (high - low) * frac_index
    } else {
        get_fractional_input(bins, low_index, frac_index)
    }
}

#[inline]
fn get_fractional_prev_input(bins: &[Band], low_index: i32, fractional: f32) -> Complex {
    let low = get_band_prev_input(bins, low_index);
    let high = get_band_prev_input(bins, low_index + 1);
    low + (high - low) * fractional
}

#[inline]
fn get_fractional_energy(bins: &[Band], low_index: i32, fractional: f32) -> f32 {
    let low = get_band_energy(bins, low_index);
    let high = get_band_energy(bins, low_index + 1);
    low + (high - low) * fractional
}

#[inline(always)]
fn get_fractional_values(bins: &[Band], low_index: i32, fractional: f32) -> (Complex, Complex, f32) {
    if low_index >= 0 && (low_index as usize + 1) < bins.len() {
        let low = &bins[low_index as usize];
        let high = &bins[low_index as usize + 1];
        let input = low.input + (high.input - low.input) * fractional;
        let prev = low.prev_input + (high.prev_input - low.prev_input) * fractional;
        let energy = low.input_energy + (high.input_energy - low.input_energy) * fractional;
        (input, prev, energy)
    } else {
        (
            get_fractional_input(bins, low_index, fractional),
            get_fractional_prev_input(bins, low_index, fractional),
            get_fractional_energy(bins, low_index, fractional),
        )
    }
}

#[inline]
fn map_freq_raw(
    custom_freq_map: &mut Option<FreqMap>,
    freq_multiplier: f32,
    freq_tonality_limit: f32,
    freq: f32,
) -> f32 {
    if let Some(custom) = custom_freq_map.as_mut() {
        return custom(freq);
    }
    if freq > freq_tonality_limit {
        freq + (freq_multiplier - 1.0) * freq_tonality_limit
    } else {
        freq * freq_multiplier
    }
}

#[inline]
fn rng_next(state: &mut u64) -> u32 {
    // std::minstd_rand0 (GCC's std::default_random_engine)
    *state = (*state * 16807) % 2147483647;
    *state as u32
}

#[inline]
fn rng_uniform(state: &mut u64, low: f32, high: f32) -> f32 {
    let r = rng_next(state) as f64;
    let unit = (r - 1.0) / 2147483646.0;
    (low as f64 + unit * (high - low) as f64) as f32
}

/// A time stretcher and frequency shifter.
pub struct Stretcher {
    split_computation: bool,
    block_process: BlockProcess,

    channels: usize,
    bands: usize,
    prev_input_offset: i32,
    did_seek: bool,
    seek_time_factor: f32,

    stft: STFT,
    stashed_input: StftInput,
    stashed_output: StftOutput,

    tmp_buffer: Vec<f32>,

    channel_bands: Vec<Band>,
    peaks: Vec<Peak>,
    energy: Vec<f32>,
    smoothed_energy: Vec<f32>,
    output_map: Vec<PitchMapPoint>,
    channel_predictions: Vec<Prediction>,
    short_cache: Vec<Complex>,
    short_cache_channel: Vec<usize>,
    long_cache: Vec<Complex>,
    long_cache_channel: Vec<usize>,

    freq_multiplier: f32,
    freq_tonality_limit: f32,
    custom_freq_map: Option<FreqMap>,

    formant_compensation: bool,
    formant_multiplier: f32,
    inv_formant_multiplier: f32,

    random_state: u64,

    process_spectrum_steps: usize,
    smooth_energy_state: f32,

    freq_estimate_weighted: f32,
    freq_estimate_weight: f32,
    freq_estimate: f32,

    formant_metric: Vec<f32>,
    formant_base_freq: f32,

    silence_counter: usize,
    silence_first: bool,
}

impl Stretcher {
    /// Creates a stretcher from a [`Config`].
    pub fn new(config: Config) -> Self {
        let mut stretcher = Self {
            split_computation: false,
            block_process: BlockProcess::default(),

            channels: 0,
            bands: 0,
            prev_input_offset: -1,
            did_seek: false,
            seek_time_factor: 1.0,

            stft: DynamicSTFT::new(),
            stashed_input: StftInput::default(),
            stashed_output: StftOutput::default(),

            tmp_buffer: Vec::new(),

            channel_bands: Vec::new(),
            peaks: Vec::new(),
            energy: Vec::new(),
            smoothed_energy: Vec::new(),
            output_map: Vec::new(),
            channel_predictions: Vec::new(),
            short_cache: Vec::new(),
            short_cache_channel: Vec::new(),
            long_cache: Vec::new(),
            long_cache_channel: Vec::new(),

            freq_multiplier: 1.0,
            freq_tonality_limit: 0.5,
            custom_freq_map: None,

            formant_compensation: false,
            formant_multiplier: 1.0,
            inv_formant_multiplier: 1.0,

            random_state: 1,

            process_spectrum_steps: 0,
            smooth_energy_state: 0.0,

            freq_estimate_weighted: 0.0,
            freq_estimate_weight: 0.0,
            freq_estimate: 0.0,

            formant_metric: Vec::new(),
            formant_base_freq: 0.0,

            silence_counter: 0,
            silence_first: true,
        };
        stretcher.configure(config);
        stretcher
    }

    fn configure(&mut self, config: Config) {
        let channels = config.channels as usize;
        let block_samples = config.block_samples as usize;
        let interval_samples = config.interval_samples as usize;

        self.split_computation = config.split_computation;
        self.channels = channels;
        self.stft
            .configure(channels, channels, block_samples, interval_samples + 1, 0);
        self.stft
            .set_interval(interval_samples, WindowShape::Kaiser);
        self.stft.reset(0.1);
        self.stashed_input.copy_from(&self.stft.input);
        self.stashed_output.copy_from(&self.stft.output);

        self.tmp_buffer.clear();
        self.tmp_buffer
            .resize(block_samples + interval_samples, 0.0);

        self.bands = self.stft.bands();
        self.channel_bands.clear();
        self.channel_bands
            .resize(self.bands * channels, Band::default());

        self.peaks.clear();
        self.peaks.reserve(self.bands);
        self.energy.clear();
        self.energy.resize(self.bands, 0.0);
        self.smoothed_energy.clear();
        self.smoothed_energy.resize(self.bands, 0.0);
        self.output_map.clear();
        self.output_map.resize(self.bands, PitchMapPoint::default());
        self.channel_predictions.clear();
        self.channel_predictions
            .resize(channels * self.bands, Prediction::default());
        self.short_cache.clear();
        self.short_cache.resize(self.bands, Complex::ZERO);
        self.short_cache_channel.clear();
        self.short_cache_channel.resize(self.bands, usize::MAX);
        self.long_cache.clear();
        self.long_cache.resize(self.bands, Complex::ZERO);
        self.long_cache_channel.clear();
        self.long_cache_channel.resize(self.bands, usize::MAX);

        self.block_process = BlockProcess::default();
        self.formant_metric.clear();
        self.formant_metric.resize(self.bands + 2, 0.0);
    }

    /// Convenience method that creates a [`Stretcher`] from the default preset.
    ///
    /// Equivalent to calling [`Stretcher::new`] with [`Config::from_default_preset`].
    pub fn from_default_preset(channels: u32, sample_rate: u32) -> Self {
        Self::new(Config::from_default_preset(channels, sample_rate))
    }

    /// Clears all internal buffers.
    pub fn reset(&mut self) {
        self.stft.reset(0.1);
        self.stashed_input.copy_from(&self.stft.input);
        self.stashed_output.copy_from(&self.stft.output);

        self.prev_input_offset = -1;
        for band in &mut self.channel_bands {
            *band = Band::default();
        }
        self.silence_counter = 0;
        self.did_seek = false;
        self.block_process = BlockProcess::default();
        self.freq_estimate_weighted = 0.0;
        self.freq_estimate_weight = 0.0;
    }

    /// Returns the size of each block of the processed signal.
    ///
    /// This is the size of the short-time fourier transform (STFT) window. The window is shifted
    /// along the signal by the interval size.
    pub fn block_samples(&self) -> usize {
        self.stft.block_samples()
    }

    /// Returns the distance between processed blocks of the signal.
    ///
    /// This is the distance between subsequent blocks. It is always less than or equal to the block
    /// size, resulting in overlap. For best quality, an overlap of 75% should be used.
    pub fn interval_samples(&self) -> usize {
        self.stft.default_interval()
    }

    /// Returns the latency in samples between the samples input by the caller, and the current
    /// processing time.
    pub fn input_latency(&self) -> usize {
        self.stft.analysis_latency()
    }

    /// Returns the latency in samples between the current processing time and the samples output
    /// to the caller.
    pub fn output_latency(&self) -> usize {
        self.stft.synthesis_latency()
            + if self.split_computation {
                self.stft.default_interval()
            } else {
                0
            }
    }

    /// Sets the frequency shift to apply, as a frequency multiplier.
    ///
    /// Equivalent to calling [`Stretcher::set_transpose_factor`] with a `tonality_limit` of 0.0.
    pub fn set_frequency_multiplier(&mut self, multiplier: f32) {
        self.set_transpose_factor(multiplier, 0.0);
    }

    /// Sets the frequency shift to apply, as a frequency multiplier, and configures a tonality
    /// limit.
    ///
    /// If `tonality_limit` is 0.0, an automatic limit will be picked.
    ///
    /// # Panics
    ///
    /// `multiplier` and `tonality_limit` must be 0.0 or positive, otherwise this method panics.
    pub fn set_transpose_factor(&mut self, multiplier: f32, tonality_limit: f32) {
        assert!(
            multiplier >= 0.0 && tonality_limit >= 0.0,
            "multiplier and tonality limit must be positive or 0.0"
        );
        self.freq_multiplier = multiplier;
        if tonality_limit > 0.0 {
            self.freq_tonality_limit = tonality_limit / multiplier.sqrt();
        } else {
            self.freq_tonality_limit = 1.0;
        }
        self.custom_freq_map = None;
    }

    /// Sets the frequency shift to apply, in semitones.
    pub fn set_transpose_semitones(&mut self, semitones: f32, tonality_limit: f32) {
        self.set_transpose_factor(2.0f32.powf(semitones / 12.0), tonality_limit);
    }

    /// Configures formant processing.
    ///
    /// By default, a `factor` of 1.0 is used, and pitch compensation is disabled.
    ///
    /// # Panics
    ///
    /// `factor` must be (strictly) greater than 0.0, or this method will panic.
    pub fn set_formant_processing(&mut self, factor: f32, compensate_pitch: bool) {
        assert!(factor > 0.0, "factor must be positive");
        self.formant_multiplier = factor;
        self.inv_formant_multiplier = 1.0 / factor;
        self.formant_compensation = compensate_pitch;
    }

    /// Configures formant processing, in semitones.
    pub fn set_formant_semitones(&mut self, semitones: f32, compensate_pitch: bool) {
        self.set_formant_processing(2.0f32.powf(semitones / 12.0), compensate_pitch);
    }

    /// Configures an estimate of the formant base frequency.
    ///
    /// If 0.0 (the default), the frequency will be estimated automatically.
    ///
    /// Also see [`Stretcher::set_formant_processing`].
    pub fn set_formant_base(&mut self, base_freq: f32) {
        self.formant_base_freq = base_freq;
    }

    /// Configures a custom frequency mapper.
    ///
    /// During processing, `map` will be invoked with normalized frequencies in range 0.0 to 1.0,
    /// and is expected to return a result in that range as well.
    ///
    /// This overrides the transpose factor set with [`Stretcher::set_transpose_factor`]. If
    /// [`Stretcher::set_transpose_factor`] is called, the custom frequency mapper will be removed.
    pub fn set_freq_map<F>(&mut self, map: F)
    where
        F: FnMut(f32) -> f32 + Send + 'static,
    {
        self.custom_freq_map = Some(Box::new(map));
    }

    fn validate_inputs(&self, inputs: &[&[f32]]) -> usize {
        assert!(
            inputs.len() <= self.channels,
            "too many input buffers: expected exactly {}",
            self.channels
        );
        assert_eq!(
            inputs.len(),
            self.channels,
            "must have exactly {} input buffers",
            self.channels
        );
        let input_samples = inputs[0].len();
        assert!(
            inputs.iter().all(|input| input.len() == input_samples),
            "all input buffers must have the same length"
        );
        input_samples
    }

    fn validate_outputs(&self, outputs: &[&mut [f32]]) -> usize {
        assert!(
            outputs.len() <= self.channels,
            "too many output buffers: expected exactly {}",
            self.channels
        );
        assert_eq!(
            outputs.len(),
            self.channels,
            "must have exactly {} output buffers",
            self.channels
        );
        let output_samples = outputs[0].len();
        assert!(
            outputs.iter().all(|output| output.len() == output_samples),
            "all output buffers must have the same length"
        );
        output_samples
    }

    /// Feeds input samples into the processor without retrieving output samples.
    ///
    /// This can be used to seek the processing time forward.
    pub fn seek(&mut self, inputs: &[&[f32]]) {
        self.seek_with_rate(inputs, 1.0);
    }

    pub fn seek_with_rate(&mut self, inputs: &[&[f32]], playback_rate: f64) {
        let input_samples = self.validate_inputs(inputs);
        self.seek_internal(input_samples, playback_rate, inputs);
    }

    /// Feeds input samples into the processor, and retrieves output samples.
    ///
    /// Both `inputs` and `outputs` must yield one sample buffer per channel. All input buffers
    /// must have the same size, and all output buffers must have the same size. If the output
    /// buffers have a different size than the input buffers, time stretching will be performed.
    ///
    /// # Panics
    ///
    /// Panics when the number of input or output buffers doesn't match the number of configured
    /// channels.
    /// Panics when any input buffers have different lengths, or when any output buffers have
    /// different lengths.
    pub fn process(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]]) {
        let input_samples = self.validate_inputs(inputs);
        let output_samples = self.validate_outputs(outputs);
        self.process_internal(input_samples, output_samples, inputs, outputs);
    }

    /// Flushes the output of the processor without providing more input data.
    ///
    /// When processing a fixed-length input, this method can be used after feeding the final part
    /// of the input into [`Stretcher::process`], to fetch the final output samples.
    pub fn flush(&mut self, outputs: &mut [&mut [f32]]) {
        let output_samples = self.validate_outputs(outputs);
        self.flush_internal(output_samples, outputs);
    }

    fn copy_input(&mut self, inputs: &[&[f32]], to_index: i32, prev_copied_input: &mut i32) {
        let max_length = (self.stft.block_samples() + self.stft.default_interval()) as i32;
        let length = max_length.min(to_index - *prev_copied_input).max(0) as usize;
        let offset = (to_index - length as i32) as usize;

        for c in 0..self.channels {
            let source = &inputs[c][offset..offset + length];
            self.stft.write_input(c, 0, length, source);
        }
        self.stft.move_input(length, false);
        *prev_copied_input = to_index;
    }

    fn seek_internal(&mut self, input_samples: usize, playback_rate: f64, inputs: &[&[f32]]) {
        let block_samples = self.stft.block_samples();
        let default_interval = self.stft.default_interval();
        let tmp_length = block_samples + default_interval;
        self.tmp_buffer.clear();
        self.tmp_buffer.resize(tmp_length, 0.0);

        let input_samples_i = input_samples as i32;
        let tmp_length_i = tmp_length as i32;
        let start_index = 0.max(input_samples_i - tmp_length_i);
        let pad_start = (tmp_length_i + start_index) - input_samples_i;

        let mut total_energy = 0.0f32;
        for c in 0..self.channels {
            let input = inputs[c];
            for i in start_index..input_samples_i {
                let s = input[i as usize];
                total_energy += s * s;
                self.tmp_buffer[(i - start_index + pad_start) as usize] = s;
            }
            let tmp = &self.tmp_buffer;
            self.stft.write_input(c, 0, tmp_length, tmp);
        }
        self.stft.move_input(tmp_length, false);
        if total_energy >= NOISE_FLOOR {
            self.silence_counter = 0;
            self.silence_first = true;
        }
        self.did_seek = true;
        self.seek_time_factor = if playback_rate * default_interval as f64 > 1.0 {
            (1.0 / playback_rate) as f32
        } else {
            default_interval as f32
        };
    }

    fn updater_process_spectrum_steps(&mut self) {
        self.process_spectrum_steps = 0;
        if self.block_process.new_spectrum {
            self.process_spectrum_steps += self.channels;
        }
        if self.block_process.mapped_frequencies {
            self.process_spectrum_steps += SMOOTH_ENERGY_STEPS;
            self.process_spectrum_steps += 1; // findPeaks
        }
        self.process_spectrum_steps += 1; // updating the output map
        self.process_spectrum_steps += self.channels; // preliminary phase-vocoder prediction
        self.process_spectrum_steps += SPLIT_MAIN_PREDICTION;
        if self.block_process.new_spectrum {
            self.process_spectrum_steps += 1; // .input -> .prevInput
        }
        if self.block_process.process_formants {
            self.process_spectrum_steps += 3;
        }
    }

    fn process_spectrum(&mut self, mut step: usize) {
        let raw_time_factor = self.block_process.time_factor;
        let smoothing_bins = self.stft.fft_samples() as f32 / self.stft.default_interval() as f32;
        let long_vertical_step = smoothing_bins.round() as i32;
        let time_factor = raw_time_factor.max(1.0 / MAX_CLEAN_STRETCH);
        let random_time_factor = time_factor > MAX_CLEAN_STRETCH;
        let distribution_low =
            MAX_CLEAN_STRETCH * 2.0 * if random_time_factor { 1.0 } else { 0.0 } - time_factor;
        let distribution_high = time_factor;

        if self.block_process.new_spectrum {
            if step < self.channels {
                let channel = step;
                let bands = self.bands;
                let offset = channel * bands;
                let default_interval = self.stft.default_interval() as f32;
                let two_pi = (2.0 * std::f64::consts::PI) as f32;
                let mut rot =
                    Complex::polar(1.0, self.stft.bin_to_freq(0.0) * default_interval * two_pi);
                let freq_step = self.stft.bin_to_freq(1.0) - self.stft.bin_to_freq(0.0);
                let rot_step = Complex::polar(1.0, freq_step * default_interval * two_pi);
                for bin in &mut self.channel_bands[offset..offset + bands] {
                    bin.output = bin.output * rot;
                    bin.prev_input = bin.prev_input * rot;
                    rot = rot * rot_step;
                }
                return;
            }
            step -= self.channels;
        }

        if self.block_process.mapped_frequencies {
            if step < SMOOTH_ENERGY_STEPS {
                self.smooth_energy(step, smoothing_bins);
                return;
            }
            step -= SMOOTH_ENERGY_STEPS;
            if step == 0 {
                self.find_peaks();
                return;
            }
            step -= 1;
        }

        if step == 0 {
            if self.block_process.mapped_frequencies {
                self.update_output_map();
            } else {
                for c in 0..self.channels {
                    let offset = c * self.bands;
                    for b in 0..self.bands {
                        let energy = self.channel_bands[offset + b].input.norm();
                        self.channel_bands[offset + b].input_energy = energy;
                    }
                }
                for b in 0..self.bands {
                    self.output_map[b] = PitchMapPoint {
                        input_bin: b as f32,
                        freq_grad: 1.0,
                    };
                }
            }
            return;
        }
        step -= 1;

        if self.block_process.process_formants {
            if step < 3 {
                self.update_formants(step);
                return;
            }
            step -= 3;
        }

        if step < self.channels {
            // Preliminary output prediction from phase-vocoder
            let channel = step;
            let bands = self.bands;
            let offset = channel * bands;
            let bins = &mut self.channel_bands[offset..offset + bands];
            let predictions = &mut self.channel_predictions[offset..offset + bands];
            for b in 0..bands {
                let map_point = self.output_map[b];
                let low_index = map_point.input_bin.floor() as i32;
                let frac_index = map_point.input_bin - low_index as f32;

                let prev_energy = predictions[b].energy;
                let (prediction_input, prev_input, input_energy) =
                    get_fractional_values(bins, low_index, frac_index);
                let prediction_energy = input_energy * 0.0f32.max(map_point.freq_grad);
                predictions[b].energy = prediction_energy;
                predictions[b].input = prediction_input;

                let freq_twist = Complex::mul_conj_second(prediction_input, prev_input);
                let output_phase = bins[b].output * freq_twist;
                bins[b].output =
                    output_phase / (prev_energy.max(prediction_energy) + NOISE_FLOOR);
            }
            return;
        }
        step -= self.channels;

        if step < SPLIT_MAIN_PREDICTION {
            self.main_prediction(
                step,
                time_factor,
                random_time_factor,
                long_vertical_step,
                distribution_low,
                distribution_high,
            );
            return;
        }
        step -= SPLIT_MAIN_PREDICTION;

        if self.block_process.new_spectrum && step == 0 {
            for bin in &mut self.channel_bands {
                bin.prev_input = bin.input;
            }
        }
    }

    fn main_prediction(
        &mut self,
        chunk: usize,
        time_factor: f32,
        random_time_factor: bool,
        long_vertical_step: i32,
        distribution_low: f32,
        distribution_high: f32,
    ) {
        if random_time_factor {
            self.main_prediction_random(
                chunk,
                long_vertical_step,
                distribution_low,
                distribution_high,
            );
        } else {
            self.main_prediction_clean(chunk, time_factor, long_vertical_step);
        }
    }

    fn main_prediction_clean(&mut self, chunk: usize, time_factor: f32, long_vertical_step: i32) {
        let bands = self.bands;
        let channels = self.channels;
        let chunk_start = bands * chunk / SPLIT_MAIN_PREDICTION;
        let chunk_end = bands * (chunk + 1) / SPLIT_MAIN_PREDICTION;
        let channel_bands = &mut self.channel_bands;
        let channel_predictions = &self.channel_predictions;
        let output_map = &self.output_map;
        let short_cache = &mut self.short_cache;
        let short_cache_channel = &mut self.short_cache_channel;
        let long_cache = &mut self.long_cache;
        let long_cache_channel = &mut self.long_cache_channel;
        let long_step = long_vertical_step as usize;
        let long_step_f = long_vertical_step as f32;

        for b in chunk_start..chunk_end {
            let mut max_channel = 0usize;
            let mut max_energy = channel_predictions[b].energy;
            for c in 1..channels {
                let e = channel_predictions[c * bands + b].energy;
                if e > max_energy {
                    max_channel = c;
                    max_energy = e;
                }
            }

            let max_offset = max_channel * bands;
            let max_bins = &channel_bands[max_offset..max_offset + bands];
            let prediction = channel_predictions[max_offset + b];
            let mut phase = Complex::ZERO;
            let map_point = output_map[b];

            // Upwards vertical steps
            if b > 0 {
                let down_input = if short_cache_channel[b] == max_channel {
                    short_cache[b]
                } else {
                    get_fractional_input_at(max_bins, map_point.input_bin - time_factor)
                };
                let short_vertical_twist = Complex::mul_conj_second(prediction.input, down_input);
                phase += max_bins[b - 1].output * short_vertical_twist;

                if b as i32 >= long_vertical_step {
                    let long_index = b - long_step;
                    let long_down_input = if long_cache_channel[b] == max_channel {
                        long_cache[b]
                    } else {
                        get_fractional_input_at(
                            max_bins,
                            map_point.input_bin - long_step_f * time_factor,
                        )
                    };
                    let long_vertical_twist =
                        Complex::mul_conj_second(prediction.input, long_down_input);
                    phase += max_bins[long_index].output * long_vertical_twist;
                }
            }
            // Downwards vertical steps
            if b < bands - 1 {
                let up_prediction = channel_predictions[max_offset + b + 1];
                let up_map_point = output_map[b + 1];
                let down_input =
                    get_fractional_input_at(max_bins, up_map_point.input_bin - time_factor);
                short_cache[b + 1] = down_input;
                short_cache_channel[b + 1] = max_channel;
                let short_vertical_twist =
                    Complex::mul_conj_second(up_prediction.input, down_input);
                phase += Complex::mul_conj_second(
                    max_bins[b + 1].output,
                    short_vertical_twist,
                );

                if (b as i32) < bands as i32 - long_vertical_step {
                    let long_up_index = (b as i32 + long_vertical_step) as usize;
                    let long_up_prediction = channel_predictions[max_offset + long_up_index];
                    let long_up_map_point = output_map[long_up_index];
                    let long_down_input = get_fractional_input_at(
                        max_bins,
                        long_up_map_point.input_bin - long_step_f * time_factor,
                    );
                    long_cache[long_up_index] = long_down_input;
                    long_cache_channel[long_up_index] = max_channel;
                    let long_vertical_twist =
                        Complex::mul_conj_second(long_up_prediction.input, long_down_input);
                    phase += Complex::mul_conj_second(
                        max_bins[long_up_index].output,
                        long_vertical_twist,
                    );
                }
            }

            let output = prediction.make_output(phase);
            channel_bands[max_offset + b].output = output;

            // All other bins are locked in phase
            for c in 0..channels {
                if c != max_channel {
                    let channel_offset = c * bands;
                    let channel_prediction = channel_predictions[channel_offset + b];
                    let channel_twist =
                        Complex::mul_conj_second(channel_prediction.input, prediction.input);
                    let channel_phase = output * channel_twist;
                    channel_bands[channel_offset + b].output =
                        channel_prediction.make_output(channel_phase);
                }
            }
        }
    }

    fn main_prediction_random(
        &mut self,
        chunk: usize,
        long_vertical_step: i32,
        distribution_low: f32,
        distribution_high: f32,
    ) {
        let bands = self.bands;
        let channels = self.channels;
        let chunk_start = bands * chunk / SPLIT_MAIN_PREDICTION;
        let chunk_end = bands * (chunk + 1) / SPLIT_MAIN_PREDICTION;
        let mut rng_state = self.random_state;
        let channel_bands = &mut self.channel_bands;
        let channel_predictions = &self.channel_predictions;
        let output_map = &self.output_map;
        let long_step = long_vertical_step as usize;
        let long_step_f = long_vertical_step as f32;

        for b in chunk_start..chunk_end {
            let mut max_channel = 0usize;
            let mut max_energy = channel_predictions[b].energy;
            for c in 1..channels {
                let e = channel_predictions[c * bands + b].energy;
                if e > max_energy {
                    max_channel = c;
                    max_energy = e;
                }
            }

            let max_offset = max_channel * bands;
            let max_bins = &channel_bands[max_offset..max_offset + bands];
            let prediction = channel_predictions[max_offset + b];
            let mut phase = Complex::ZERO;
            let map_point = output_map[b];

            if b > 0 {
                let bin_time_factor =
                    rng_uniform(&mut rng_state, distribution_low, distribution_high);
                let down_input =
                    get_fractional_input_at(max_bins, map_point.input_bin - bin_time_factor);
                let short_vertical_twist = Complex::mul_conj_second(prediction.input, down_input);
                phase += max_bins[b - 1].output * short_vertical_twist;

                if b as i32 >= long_vertical_step {
                    let long_index = b - long_step;
                    let long_down_input = get_fractional_input_at(
                        max_bins,
                        map_point.input_bin - long_step_f * bin_time_factor,
                    );
                    let long_vertical_twist =
                        Complex::mul_conj_second(prediction.input, long_down_input);
                    phase += max_bins[long_index].output * long_vertical_twist;
                }
            }
            if b < bands - 1 {
                let up_prediction = channel_predictions[max_offset + b + 1];
                let up_map_point = output_map[b + 1];
                let bin_time_factor =
                    rng_uniform(&mut rng_state, distribution_low, distribution_high);
                let down_input =
                    get_fractional_input_at(max_bins, up_map_point.input_bin - bin_time_factor);
                let short_vertical_twist =
                    Complex::mul_conj_second(up_prediction.input, down_input);
                phase += Complex::mul_conj_second(
                    max_bins[b + 1].output,
                    short_vertical_twist,
                );

                if (b as i32) < bands as i32 - long_vertical_step {
                    let long_up_index = (b as i32 + long_vertical_step) as usize;
                    let long_up_prediction = channel_predictions[max_offset + long_up_index];
                    let long_up_map_point = output_map[long_up_index];
                    let long_down_input = get_fractional_input_at(
                        max_bins,
                        long_up_map_point.input_bin - long_step_f * bin_time_factor,
                    );
                    let long_vertical_twist =
                        Complex::mul_conj_second(long_up_prediction.input, long_down_input);
                    phase += Complex::mul_conj_second(
                        max_bins[long_up_index].output,
                        long_vertical_twist,
                    );
                }
            }

            let output = prediction.make_output(phase);
            channel_bands[max_offset + b].output = output;

            for c in 0..channels {
                if c != max_channel {
                    let channel_offset = c * bands;
                    let channel_prediction = channel_predictions[channel_offset + b];
                    let channel_twist =
                        Complex::mul_conj_second(channel_prediction.input, prediction.input);
                    let channel_phase = output * channel_twist;
                    channel_bands[channel_offset + b].output =
                        channel_prediction.make_output(channel_phase);
                }
            }
        }
        self.random_state = rng_state;
    }

    fn smooth_energy(&mut self, step: usize, smoothing_bins: f32) {
        let smoothing_slew = 1.0 / (1.0 + smoothing_bins * 0.5);
        let bands = self.bands;
        let channels = self.channels;
        if step == 0 {
            self.energy.fill(0.0);
            let channel_bands = &mut self.channel_bands;
            let energy = &mut self.energy;
            for c in 0..channels {
                let offset = c * bands;
                for (bin, e_sum) in channel_bands[offset..offset + bands]
                    .iter_mut()
                    .zip(energy.iter_mut())
                {
                    let e = bin.input.norm();
                    bin.input_energy = e;
                    *e_sum += e;
                }
            }
            self.smoothed_energy.copy_from_slice(energy);
            self.smooth_energy_state = 0.0;
            return;
        }

        let mut e = self.smooth_energy_state;
        for v in self.smoothed_energy.iter_mut().rev() {
            e = madd(*v - e, smoothing_slew, e);
            *v = e;
        }
        for v in self.smoothed_energy.iter_mut() {
            e = madd(*v - e, smoothing_slew, e);
            *v = e;
        }
        self.smooth_energy_state = e;
    }

    fn map_freq(&mut self, freq: f32) -> f32 {
        let multiplier = self.freq_multiplier;
        let tonality_limit = self.freq_tonality_limit;
        map_freq_raw(&mut self.custom_freq_map, multiplier, tonality_limit, freq)
    }

    fn find_peaks(&mut self) {
        self.peaks.clear();

        let bands = self.bands;
        let mut start = 0;
        while start < bands {
            if self.energy[start] > self.smoothed_energy[start] {
                let mut end = start;
                let mut band_sum = 0.0f32;
                let mut energy_sum = 0.0f32;
                while end < bands && self.energy[end] > self.smoothed_energy[end] {
                    band_sum += end as f32 * self.energy[end];
                    energy_sum += self.energy[end];
                    end += 1;
                }
                let avg_band = band_sum / energy_sum;
                let avg_freq = self.stft.bin_to_freq(avg_band);
                let mapped = self.map_freq(avg_freq);
                let output_band = self.stft.freq_to_bin(mapped);
                self.peaks.push(Peak {
                    input: avg_band,
                    output: output_band,
                });
                start = end;
            }
            start += 1;
        }
    }

    fn update_output_map(&mut self) {
        let bands = self.bands;
        if self.peaks.is_empty() {
            for b in 0..bands {
                self.output_map[b] = PitchMapPoint {
                    input_bin: b as f32,
                    freq_grad: 1.0,
                };
            }
            return;
        }
        let first_peak = self.peaks[0];
        let bottom_offset = first_peak.input - first_peak.output;
        let bottom_end = (bands as i32).min(first_peak.output.ceil() as i32).max(0) as usize;
        for b in 0..bottom_end {
            self.output_map[b] = PitchMapPoint {
                input_bin: b as f32 + bottom_offset,
                freq_grad: 1.0,
            };
        }
        // Interpolate between points
        for p in 1..self.peaks.len() {
            let prev = self.peaks[p - 1];
            let next = self.peaks[p];
            let range_scale = 1.0 / (next.output - prev.output);
            let out_offset = prev.input - prev.output;
            let out_scale = next.input - next.output - prev.input + prev.output;
            let grad_scale = out_scale * range_scale;
            let start_bin = 0.max(prev.output.ceil() as i32);
            let end_bin = (bands as i32).min(next.output.ceil() as i32);
            for b in start_bin..end_bin {
                let r = (b as f32 - prev.output) * range_scale;
                let h = r * r * (3.0 - 2.0 * r);
                let out_b = b as f32 + out_offset + h * out_scale;
                let grad_h = 6.0 * r * (1.0 - r);
                let grad_b = 1.0 + grad_h * grad_scale;
                self.output_map[b as usize] = PitchMapPoint {
                    input_bin: out_b,
                    freq_grad: grad_b,
                };
            }
        }
        let last_peak = *self.peaks.last().unwrap();
        let top_offset = last_peak.input - last_peak.output;
        let mut b = 0.max(last_peak.output as i32);
        while b < bands as i32 {
            self.output_map[b as usize] = PitchMapPoint {
                input_bin: b as f32 + top_offset,
                freq_grad: 1.0,
            };
            b += 1;
        }
    }

    fn estimate_frequency(&mut self) -> f32 {
        // 3 highest peaks in the input
        let mut peak_indices = [0usize; 3];
        let bands = self.bands;
        if bands > 1 {
            for b in 1..(bands - 1) {
                let e = self.formant_metric[b];
                // local maxima only
                if e < self.formant_metric[b - 1] || e <= self.formant_metric[b + 1] {
                    continue;
                }
                if e > self.formant_metric[peak_indices[0]] {
                    if e > self.formant_metric[peak_indices[1]] {
                        if e > self.formant_metric[peak_indices[2]] {
                            peak_indices = [peak_indices[1], peak_indices[2], b];
                        } else {
                            peak_indices = [peak_indices[1], b, peak_indices[2]];
                        }
                    } else {
                        peak_indices[0] = b;
                    }
                }
            }
        }

        // VERY rough pitch estimation
        let mut peak_estimate = peak_indices[2] as i32;
        let metric1 = self.formant_metric[peak_indices[1]];
        let metric2 = self.formant_metric[peak_indices[2]];
        if metric1 > metric2 * 0.1 {
            let diff = (peak_estimate - peak_indices[1] as i32).abs();
            if diff > peak_estimate / 8 && diff < peak_estimate * 7 / 8 {
                peak_estimate %= diff;
            }
            if self.formant_metric[peak_indices[0]] > metric2 * 0.01 {
                let diff = (peak_estimate - peak_indices[0] as i32).abs();
                if diff > peak_estimate / 8 && diff < peak_estimate * 7 / 8 {
                    peak_estimate %= diff;
                }
            }
        }
        let weight = self.formant_metric[peak_indices[2]];
        // Smooth it out a bit
        self.freq_estimate_weighted +=
            (peak_estimate as f32 * weight - self.freq_estimate_weighted) * 0.25;
        self.freq_estimate_weight += (weight - self.freq_estimate_weight) * 0.25;

        self.freq_estimate_weighted / (self.freq_estimate_weight + 1e-30)
    }

    fn update_formants(&mut self, step: usize) {
        let bands = self.bands;
        let channels = self.channels;
        if step == 0 {
            for e in &mut self.formant_metric {
                *e = 0.0;
            }
            for c in 0..channels {
                let offset = c * bands;
                for b in 0..bands {
                    self.formant_metric[b] += self.channel_bands[offset + b].input_energy;
                }
            }

            self.freq_estimate = self.stft.freq_to_bin(self.formant_base_freq);
            if self.formant_base_freq <= 0.0 {
                self.freq_estimate = self.estimate_frequency();
            }

            for b in 0..bands {
                self.formant_metric[b] = self.formant_metric[b].sqrt();
            }
        } else if step == 1 {
            let slew = 1.0 / (self.freq_estimate * 0.5 + 1.0);
            let mut e = 0.0f32;
            for _repeat in 0..2 {
                for b in (0..bands).rev() {
                    e = madd(self.formant_metric[b] - e, slew, e);
                    self.formant_metric[b] = e;
                }
                for b in 0..bands {
                    e = madd(self.formant_metric[b] - e, slew, e);
                    self.formant_metric[b] = e;
                }
            }
        } else {
            let metric = &self.formant_metric;
            let custom_freq_map = &mut self.custom_freq_map;
            let channel_bands = &mut self.channel_bands;
            let stft = &self.stft;
            let freq_multiplier = self.freq_multiplier;
            let freq_tonality_limit = self.freq_tonality_limit;
            let formant_multiplier = self.formant_multiplier;
            let inv_formant_multiplier = self.inv_formant_multiplier;
            let formant_compensation = self.formant_compensation;

            let get_formant = |band: f32| -> f32 {
                if band < 0.0 {
                    return 0.0;
                }
                let band = band.min(bands as f32);
                let floor_band = band.floor() as i32;
                let frac_band = band - floor_band as f32;
                let low = metric[floor_band as usize];
                let high = metric[floor_band as usize + 1];
                low + (high - low) * frac_band
            };

            for b in 0..bands {
                let input_f = stft.bin_to_freq(b as f32);
                let mut output_f = if formant_compensation {
                    map_freq_raw(
                        custom_freq_map,
                        freq_multiplier,
                        freq_tonality_limit,
                        input_f,
                    )
                } else {
                    input_f
                };
                output_f = if output_f * inv_formant_multiplier > freq_tonality_limit {
                    output_f + (1.0 - formant_multiplier) * freq_tonality_limit
                } else {
                    output_f * inv_formant_multiplier
                };

                let input_e = metric[b];
                let target_e = get_formant(stft.freq_to_bin(output_f));

                let formant_ratio = target_e / (input_e + 1e-30);
                let energy_ratio = formant_ratio * formant_ratio;

                for c in 0..channels {
                    channel_bands[c * bands + b].input_energy *= energy_ratio;
                }
            }
        }
    }

    fn process_internal(
        &mut self,
        input_samples: usize,
        output_samples: usize,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
    ) {
        let channels = self.channels;
        let block_samples = self.stft.block_samples();
        let default_interval = self.stft.default_interval();
        let mut prev_copied_input = 0i32;

        let mut total_energy = 0.0f32;
        for c in 0..channels {
            for &s in &inputs[c][..input_samples] {
                total_energy += s * s;
            }
        }

        if total_energy < NOISE_FLOOR {
            if self.silence_counter >= 2 * block_samples {
                if self.silence_first {
                    // first block of silence processing
                    self.silence_first = false;
                    self.block_process = BlockProcess::default();
                    for b in &mut self.channel_bands {
                        b.input = Complex::ZERO;
                        b.prev_input = Complex::ZERO;
                        b.output = Complex::ZERO;
                        b.input_energy = 0.0;
                    }
                }

                if input_samples > 0 {
                    // copy from the input, wrapping around if needed
                    for output_index in 0..output_samples {
                        let input_index = output_index % input_samples;
                        for c in 0..channels {
                            outputs[c][output_index] = inputs[c][input_index];
                        }
                    }
                } else {
                    for output in outputs.iter_mut().take(channels) {
                        output[..output_samples].fill(0.0);
                    }
                }

                // Store input in history buffer
                self.copy_input(inputs, input_samples as i32, &mut prev_copied_input);
                return;
            } else {
                self.silence_counter += input_samples;
            }
        } else {
            self.silence_counter = 0;
            self.silence_first = true;
        }

        let mut output_index = 0;
        while output_index < output_samples {
            let new_block = self.block_process.samples_since_last >= default_interval;
            if new_block {
                self.block_process.step = 0;
                self.block_process.steps = 0;
                self.block_process.samples_since_last = 0;

                // Time to process a spectrum! Where should it come from in the input?
                let input_offset = ((output_index as f32) * (input_samples as f32)
                    / (output_samples as f32))
                    .round() as i32;
                let input_interval = input_offset - self.prev_input_offset;
                self.prev_input_offset = input_offset;

                self.copy_input(inputs, input_offset, &mut prev_copied_input);
                if self.split_computation {
                    self.stashed_input.copy_from(&self.stft.input);
                    self.stashed_output.copy_from(&self.stft.output);
                    self.stft.move_output(default_interval);
                }

                self.block_process.new_spectrum = self.did_seek || input_interval > 0;
                self.block_process.mapped_frequencies =
                    self.custom_freq_map.is_some() || self.freq_multiplier != 1.0;
                if self.block_process.new_spectrum {
                    self.block_process.reanalyse_prev =
                        self.did_seek || (input_interval - default_interval as i32).abs() > 1;
                    if self.block_process.reanalyse_prev {
                        self.block_process.steps += self.stft.analyse_steps() + 1;
                    }
                    self.block_process.steps += self.stft.analyse_steps() + 1;
                }

                self.block_process.process_formants = self.formant_multiplier != 1.0
                    || (self.formant_compensation && self.block_process.mapped_frequencies);

                self.block_process.time_factor = if self.did_seek {
                    self.seek_time_factor
                } else {
                    default_interval as f32 / 1.0f32.max(input_interval as f32)
                };
                self.did_seek = false;

                self.updater_process_spectrum_steps();
                self.block_process.steps += self.process_spectrum_steps;

                self.block_process.steps += self.stft.synthesise_steps() + 1;
            }

            let mut process_to_step = if new_block {
                self.block_process.steps
            } else {
                0
            };
            if self.split_computation {
                let process_ratio =
                    (self.block_process.samples_since_last + 1) as f32 / default_interval as f32;
                let computed = ((self.block_process.steps as f32 + 0.999) * process_ratio) as usize;
                process_to_step = self.block_process.steps.min(computed);
            }

            while self.block_process.step < process_to_step {
                let mut step = self.block_process.step;
                self.block_process.step += 1;

                if self.block_process.new_spectrum {
                    if self.block_process.reanalyse_prev {
                        let analyse_steps = self.stft.analyse_steps();
                        if step < analyse_steps {
                            // analyse past input
                            if self.split_computation {
                                self.stashed_input.swap(&mut self.stft.input);
                            }
                            self.stft.analyse_step(step, default_interval);
                            if self.split_computation {
                                self.stashed_input.swap(&mut self.stft.input);
                            }
                            continue;
                        }
                        step -= analyse_steps;
                        if step == 0 {
                            // Copy previous analysis to our band objects
                            for c in 0..channels {
                                let offset = c * self.bands;
                                let spectrum = self.stft.spectrum(c);
                                for b in 0..self.bands {
                                    self.channel_bands[offset + b].prev_input = spectrum[b];
                                }
                            }
                            continue;
                        }
                        step -= 1;
                    }

                    // Analyse latest (stashed) input
                    let analyse_steps = self.stft.analyse_steps();
                    if step < analyse_steps {
                        if self.split_computation {
                            self.stashed_input.swap(&mut self.stft.input);
                        }
                        self.stft.analyse_step(step, 0);
                        if self.split_computation {
                            self.stashed_input.swap(&mut self.stft.input);
                        }
                        continue;
                    }
                    step -= analyse_steps;
                    if step == 0 {
                        // Copy analysed spectrum into our band objects
                        for c in 0..channels {
                            let offset = c * self.bands;
                            let spectrum = self.stft.spectrum(c);
                            for b in 0..self.bands {
                                self.channel_bands[offset + b].input = spectrum[b];
                            }
                        }
                        continue;
                    }
                    step -= 1;
                }

                if step < self.process_spectrum_steps {
                    self.process_spectrum(step);
                    continue;
                }
                step -= self.process_spectrum_steps;

                if step == 0 {
                    // Copy band objects into spectrum
                    for c in 0..channels {
                        let offset = c * self.bands;
                        let spectrum = self.stft.spectrum_mut(c);
                        for b in 0..self.bands {
                            spectrum[b] = self.channel_bands[offset + b].output;
                        }
                    }
                    continue;
                }
                step -= 1;

                if step < self.stft.synthesise_steps() {
                    self.stft.synthesise_step(step);
                    continue;
                }
            }

            if !self.split_computation {
                // No further processing happens between blocks, so read and clear
                // the whole run of samples before the next block in one go.
                let run = (default_interval - self.block_process.samples_since_last)
                    .min(output_samples - output_index);
                for c in 0..channels {
                    self.stft.read_output(
                        c,
                        0,
                        run,
                        &mut outputs[c][output_index..output_index + run],
                    );
                }
                self.stft.move_output(run);
                self.block_process.samples_since_last += run;
                output_index += run;
                continue;
            }

            self.block_process.samples_since_last += 1;
            self.stashed_output.swap(&mut self.stft.output);
            for c in 0..channels {
                let mut v = 0.0f32;
                self.stft.read_output(c, 0, 1, std::slice::from_mut(&mut v));
                outputs[c][output_index] = v;
            }
            self.stft.move_output(1);
            self.stashed_output.swap(&mut self.stft.output);
            output_index += 1;
        }

        self.copy_input(inputs, input_samples as i32, &mut prev_copied_input);
        self.prev_input_offset -= input_samples as i32;
    }

    fn flush_internal(&mut self, output_samples: usize, outputs: &mut [&mut [f32]]) {
        let block_samples = self.stft.block_samples();
        let plain_output = output_samples.min(block_samples);
        let folded_back_output = output_samples.min(block_samples - plain_output);
        self.stft.finish_output(1.0, 0);
        for c in 0..self.channels {
            self.tmp_buffer.clear();
            self.tmp_buffer.resize(plain_output, 0.0);
            let stft = &self.stft;
            let tmp = &mut self.tmp_buffer;
            stft.read_output(c, 0, plain_output, tmp);
            let output = &mut *outputs[c];
            for i in 0..plain_output {
                output[i] = self.tmp_buffer[i];
            }
            self.tmp_buffer.clear();
            self.tmp_buffer.resize(folded_back_output, 0.0);
            if folded_back_output > 0 {
                let stft = &self.stft;
                let tmp = &mut self.tmp_buffer;
                stft.read_output(c, plain_output, folded_back_output, tmp);
                for i in 0..folded_back_output {
                    let index = output_samples - 1 - i;
                    output[index] -= self.tmp_buffer[i];
                }
            }
        }
        self.stft.reset(0.1);

        // Reset the phase-vocoder stuff, so the next block gets a fresh start
        let bands = self.bands;
        for c in 0..self.channels {
            let offset = c * bands;
            for b in 0..bands {
                self.channel_bands[offset + b].prev_input = Complex::ZERO;
                self.channel_bands[offset + b].output = Complex::ZERO;
            }
        }
    }
}
