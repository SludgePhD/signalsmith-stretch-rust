use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc,
};

use super::alloc::assert_no_alloc;
use crate::{Config, Stretcher};

fn test_input() -> [f32; 1000] {
    let mut input = [0.0; 1000];
    for (i, sample) in input.iter_mut().enumerate() {
        *sample = (i as f32 / 100.0).sin();
    }
    input
}

#[test]
fn create_delete() {
    let stretcher = Stretcher::from_default_preset(2, 2);
    drop(stretcher);

    let stretcher = Stretcher::from_default_preset(2, 48_000);
    drop(stretcher);

    let stretcher = Stretcher::from_default_preset(1, 8_000);
    drop(stretcher);

    let stretcher = Stretcher::from_default_preset(8, 2_000);
    drop(stretcher);

    let stretcher = Stretcher::from_default_preset(8, 96_000);
    drop(stretcher);

    let stretcher = Stretcher::new(Config::from_cheaper_preset(2, 48_000));
    drop(stretcher);
}

#[test]
fn stretcher_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Stretcher>();
}

#[test]
fn pitchshift() {
    let mut stretcher = Stretcher::from_default_preset(1, 1_000);
    stretcher.set_frequency_multiplier(1.5);

    let input = test_input();
    let mut output = [0.0; 1000];
    assert_no_alloc(|| stretcher.process(&[&input[..]], &mut [&mut output[..]]));
    stretcher.reset();
    assert_no_alloc(|| stretcher.process(&[&input[..]], &mut [&mut output[..]]));
    assert_no_alloc(|| stretcher.process(&[&input[..]], &mut [&mut output[..]]));
}

#[test]
fn pitchshift_stereo() {
    let mut stretcher = Stretcher::from_default_preset(2, 1_000);
    stretcher.set_frequency_multiplier(1.5);

    let input = test_input();
    let mut output_l = [0.0; 1000];
    let mut output_r = [0.0; 1000];

    assert_no_alloc(|| {
        stretcher.process(
            &[&input[..], &input[..]],
            &mut [&mut output_l[..], &mut output_r[..]],
        );
    });
}

#[test]
fn sample_rate_1() {
    let mut stretcher = Stretcher::from_default_preset(1, 1);
    stretcher.set_frequency_multiplier(1.5);

    let input = test_input();
    let mut output = [0.0; 1000];
    assert_no_alloc(|| stretcher.process(&[&input[..]], &mut [&mut output[..]]));
}

#[test]
fn timestretch_and_shift_stereo() {
    let mut stretcher = Stretcher::from_default_preset(2, 1_000);
    stretcher.set_frequency_multiplier(0.5);

    let input = test_input();
    let mut output_l = [0.0; 1250];
    let mut output_r = [0.0; 1250];

    assert_no_alloc(|| {
        stretcher.process(
            &[&input[..], &input[..]],
            &mut [&mut output_l[..], &mut output_r[..]],
        );
    });
}

#[test]
fn freq_map() {
    let mut stretcher = Stretcher::from_default_preset(1, 1_000);
    let invoc = Arc::new(AtomicU32::new(0));
    let invoc2 = invoc.clone();
    stretcher.set_freq_map(move |freq| {
        assert!(freq >= 0.0 && freq <= 1.0);

        invoc2.fetch_add(1, Ordering::Relaxed);
        (freq / 100.0).round() * 100.0
    });

    let input = test_input();
    let mut output = [0.0; 1000];
    assert_no_alloc(|| stretcher.process(&[&input[..]], &mut [&mut output[..]]));

    assert!(invoc.load(Ordering::Relaxed) > 0);
}

#[test]
#[should_panic = "must have exactly 2 input buffers"]
fn too_few_buffers() {
    let mut stretcher = Stretcher::from_default_preset(2, 1_000);
    let input = test_input();
    let mut output = [0.0; 1000];
    stretcher.process(&[&input[..]], &mut [&mut output[..]]);
}

#[test]
#[should_panic = "too many input buffers: expected exactly 1"]
fn too_many_buffers() {
    let mut stretcher = Stretcher::from_default_preset(1, 1_000);
    let input = test_input();
    let mut output_l = [0.0; 1000];
    let mut output_r = [0.0; 1000];
    stretcher.process(
        &[&input[..], &input[..]],
        &mut [&mut output_l[..], &mut output_r[..]],
    );
}

#[test]
#[should_panic = "all input buffers must have the same length"]
fn mismatched_input_buffers() {
    let mut stretcher = Stretcher::from_default_preset(2, 1_000);
    let input = test_input();
    let mut output_l = [0.0; 1000];
    let mut output_r = [0.0; 1000];
    stretcher.process(
        &[&input[..], &input[1..]],
        &mut [&mut output_l[..], &mut output_r[..]],
    );
}

#[test]
#[should_panic = "all output buffers must have the same length"]
fn mismatched_output_buffers() {
    let mut stretcher = Stretcher::from_default_preset(2, 1_000);
    let input = test_input();
    let mut output_l = [0.0; 1000];
    let mut output_r = [0.0; 1000];
    stretcher.process(
        &[&input[..], &input[..]],
        &mut [&mut output_l[..], &mut output_r[1..]],
    );
}

#[test]
fn set_transpose_semitones_matches_factor() {
    let input = test_input();
    let mut a = Stretcher::from_default_preset(1, 1_000);
    let mut b = Stretcher::from_default_preset(1, 1_000);
    a.set_transpose_semitones(7.0, 0.05);
    b.set_transpose_factor(2.0f32.powf(7.0 / 12.0), 0.05);
    let mut oa = [0.0; 1000];
    let mut ob = [0.0; 1000];
    a.process(&[&input[..]], &mut [&mut oa[..]]);
    b.process(&[&input[..]], &mut [&mut ob[..]]);
    let max_diff = oa
        .iter()
        .zip(&ob)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-6, "max diff {max_diff}");
}

#[test]
fn set_formant_semitones_matches_factor() {
    let input = test_input();
    let mut a = Stretcher::from_default_preset(1, 1_000);
    let mut b = Stretcher::from_default_preset(1, 1_000);
    a.set_formant_semitones(-3.0, true);
    b.set_formant_processing(2.0f32.powf(-3.0 / 12.0), true);
    let mut oa = [0.0; 1000];
    let mut ob = [0.0; 1000];
    a.process(&[&input[..]], &mut [&mut oa[..]]);
    b.process(&[&input[..]], &mut [&mut ob[..]]);
    let max_diff = oa
        .iter()
        .zip(&ob)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-6, "max diff {max_diff}");
}
