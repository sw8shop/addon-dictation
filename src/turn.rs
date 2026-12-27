//! Hears from the sound itself if a user has finished or only pauses, with Smart Turn v3.2 of Pipecat.

use anyhow::{Context, Result};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::{f32::consts::PI, path::Path, sync::Arc};
use tract_onnx::prelude::*;

const RATE: usize = 16_000;
/// The model looks at the last 8 seconds.
const SOUND: usize = 8 * RATE;
const FRAMES: usize = 800;
const HOP: usize = RATE / 100;
const WINDOW: usize = 400;
const BANDS: usize = 80;

pub struct Turn {
    model: TypedRunnableModel<TypedModel>,
    fft: Arc<dyn Fft<f32>>,
    bands: Vec<[f32; WINDOW / 2 + 1]>,
}

impl Turn {
    pub fn load(model: &Path) -> Result<Turn> {
        let mut model = tract_onnx::onnx().model_for_path(model)?;
        // The file names its shapes with a variable for the number of sounds, which tract does not match with 1.
        let input = model.input_outlets()?[0].node;
        for node in 0..model.nodes().len() {
            if node != input && model.node(node).op.name() != "Const" {
                for slot in 0..model.node(node).outputs.len() {
                    model.set_outlet_fact(OutletId::new(node, slot), InferenceFact::default())?;
                }
            }
        }
        let model = model
            .with_input_fact(0, f32::fact([1, BANDS, FRAMES]).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Turn { model, fft: FftPlanner::new().plan_fft_forward(WINDOW), bands: bands() })
    }

    /// How sure it is that the user has finished, from 0 to 1. The sound ends in the pause.
    pub fn finished(&self, sound: &[f32]) -> Result<f32> {
        let heard = tract_ndarray::Array3::from_shape_vec((1, BANDS, FRAMES), self.features(sound))?;
        let sure = self.model.run(tvec!(Tensor::from(heard).into()))?;
        sure[0].to_array_view::<f32>()?.iter().next().copied().context("no answer")
    }

    /// Whisper's: the loudness of 80 bands, 100 times a second.
    fn features(&self, sound: &[f32]) -> Vec<f32> {
        let sound = &sound[sound.len().saturating_sub(SOUND)..];
        let mut padded = vec![0.0; SOUND - sound.len()];
        padded.extend(sound);
        let mean = padded.iter().sum::<f32>() / SOUND as f32;
        let spread = (padded.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / SOUND as f32 + 1e-7).sqrt();
        let at = |i: isize| {
            // The sound is mirrored at both ends.
            let last = SOUND as isize - 1;
            let i = if i < 0 {
                -i
            } else if i > last {
                2 * last - i
            } else {
                i
            };
            (padded[i as usize] - mean) / spread
        };
        let mut out = vec![0.0; BANDS * FRAMES];
        let mut wave = vec![Complex::default(); WINDOW];
        for frame in 0..FRAMES {
            for (i, x) in wave.iter_mut().enumerate() {
                let hann = 0.5 - 0.5 * (2.0 * PI * i as f32 / WINDOW as f32).cos();
                *x = Complex::new(hann * at((frame * HOP + i) as isize - WINDOW as isize / 2), 0.0);
            }
            self.fft.process(&mut wave);
            for (band, weights) in self.bands.iter().enumerate() {
                let power: f32 = weights.iter().zip(&wave).map(|(w, x)| w * x.norm_sqr()).sum();
                out[band * FRAMES + frame] = power.max(1e-10).log10();
            }
        }
        let floor = out.iter().copied().fold(f32::MIN, f32::max) - 8.0;
        out.iter_mut().for_each(|x| *x = (x.max(floor) + 4.0) / 4.0);
        out
    }
}

/// The bands of the mel scale, after Slaney, up to 8 kHz.
fn bands() -> Vec<[f32; WINDOW / 2 + 1]> {
    let hertz = |mel: f32| {
        if mel < 15.0 { mel * 200.0 / 3.0 } else { 1000.0 * ((mel - 15.0) * 6.4f32.ln() / 27.0).exp() }
    };
    let top = 15.0 + 8f32.ln() * 27.0 / 6.4f32.ln();
    let edge = |i: usize| hertz(top * i as f32 / (BANDS + 1) as f32);
    (0..BANDS)
        .map(|band| {
            let (low, middle, high) = (edge(band), edge(band + 1), edge(band + 2));
            std::array::from_fn(|bin| {
                let f = (bin * RATE) as f32 / WINDOW as f32;
                ((f - low) / (middle - low)).min((high - f) / (high - middle)).max(0.0) * 2.0 / (high - low)
            })
        })
        .collect()
}
