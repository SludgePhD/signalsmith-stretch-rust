use divan::Bencher;
use signalsmith_stretch_rust as port;

fn main() {
    divan::main();
}

const SAMPLE_RATE: u32 = 48_000;
const SAMPLES: usize = 48_000;

fn make_input(len: usize, channel: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let phase = channel as f32 * 0.7;
            (t * std::f32::consts::TAU * 220.0 + phase).sin() * 0.5
                + (t * std::f32::consts::TAU * 660.0 + phase).sin() * 0.2
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Split {
    Split,
    NoSplit,
}

struct StereoState {
    engine: port::Stretcher,
    left: Vec<f32>,
    right: Vec<f32>,
    out_left: Vec<f32>,
    out_right: Vec<f32>,
}

impl StereoState {
    fn new(input_samples: usize, output_samples: usize, pitch: f32, split: Split) -> Self {
        let split = match split {
            Split::Split => true,
            Split::NoSplit => false,
        };
        let mut engine = port::Stretcher::new(
            port::Config::from_default_preset(2, SAMPLE_RATE).split_computation(split),
        );
        engine.set_frequency_multiplier(pitch);
        Self {
            engine,
            left: make_input(input_samples, 0),
            right: make_input(input_samples, 1),
            out_left: vec![0.0; output_samples],
            out_right: vec![0.0; output_samples],
        }
    }

    fn run(&mut self) {
        self.engine.process(
            &[&self.left, &self.right],
            &mut [&mut self.out_left, &mut self.out_right],
        );
    }
}

#[divan::bench(args = [Split::NoSplit, Split::Split])]
fn shift_up(bencher: Bencher, split: Split) {
    bencher
        .with_inputs(|| StereoState::new(SAMPLES, SAMPLES, 1.5, split))
        .bench_refs(|state| state.run());
}

#[divan::bench(args = [Split::NoSplit, Split::Split])]
fn shift_down(bencher: Bencher, split: Split) {
    bencher
        .with_inputs(|| StereoState::new(SAMPLES, SAMPLES, 0.75, split))
        .bench_refs(|state| state.run());
}
