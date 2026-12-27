//! The voice Supertonic 3, as a program of its own like the other voice: each line of stdin is a language, a tab and
//! one sentence, and an empty line stops the voice at once and drops the sentences that wait. stdout gets blocks of
//! sound at 44.1 kHz, a count and that many f32; 0 ends a sentence, and `u32::MAX` answers an empty line.

use anyhow::{Context, Result};
use ort::{
    session::{
        Session,
        builder::{AutoDevicePolicy, GraphOptimizationLevel},
    },
    value::Tensor,
};
use serde::Deserialize;
use std::{
    collections::VecDeque,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::mpsc::Receiver,
};
use unicode_normalization::UnicodeNormalization;

/// More make the sound a little cleaner and the wait longer.
const STEPS: u8 = 5;
/// The speed at which its makers use it.
const SPEED: f32 = 1.05;
/// One step of the latent sound: this many numbers for so many samples.
const LATENT: usize = 144;
const SAMPLES: usize = 3072;

/// It tells these languages apart. "na" is any other one.
const LANGUAGES: [&str; 2] = ["tr", "en"];

#[derive(Deserialize)]
struct Style {
    style_ttl: Numbers,
    style_dp: Numbers,
}

#[derive(Deserialize)]
struct Numbers {
    dims: Vec<usize>,
    data: Vec<Vec<Vec<f32>>>,
}

impl Numbers {
    fn tensor(self) -> Result<Tensor<f32>> {
        let numbers: Vec<f32> = self.data.into_iter().flatten().flatten().collect();
        Ok(Tensor::from_array((self.dims, numbers))?)
    }
}

struct Voice {
    duration: Session,
    text: Session,
    sound: Session,
    vocoder: Session,
    /// The number of each letter, or -1.
    letters: Vec<i64>,
    speaker: Tensor<f32>,
    rhythm: Tensor<f32>,
    noise: Noise,
}

/// ONNX Runtime, the four models in the order of their use, the letters and the speaker.
pub fn run(files: &[PathBuf]) -> Result<()> {
    let [runtime, duration, text, sound, vocoder, letters, speaker] = files else {
        anyhow::bail!("wrong files for the voice")
    };
    let runtime = ort::init_from(runtime)?.with_telemetry(false).build()?;
    let load = |path: &Path| -> Result<Session> {
        let builder = Session::builder(&runtime)?;
        // Only the processor: on a Mac the start would take 15 seconds with CoreML.
        let builder =
            builder.with_auto_device(AutoDevicePolicy::PreferCPU).map_err(ort::Error::<()>::from)?;
        // Not all cores, because the agents work beside it.
        let builder = builder.with_intra_threads(4).map_err(ort::Error::<()>::from)?;
        let mut builder =
            builder.with_optimization_level(GraphOptimizationLevel::All).map_err(ort::Error::<()>::from)?;
        Ok(builder.commit_from_file(path)?)
    };
    let style: Style = serde_json::from_slice(&fs::read(speaker)?)?;
    let mut voice = Voice {
        duration: load(duration)?,
        text: load(text)?,
        sound: load(sound)?,
        vocoder: load(vocoder)?,
        letters: serde_json::from_slice(&fs::read(letters)?)?,
        speaker: style.style_ttl.tensor()?,
        rhythm: style.style_dp.tensor()?,
        noise: Noise(1),
    };
    let lines = crate::lines();
    let mut wait = Waiting { lines: &lines, waiting: VecDeque::new() };
    // The first sentence is slower. Nobody hears it.
    voice.say("tr", "Merhaba.", &mut || false)?;
    give(&[])?;
    while let Some(line) = wait.next() {
        let line = line?;
        let Some((language, sentence)) = line.split_once('\t') else {
            io::stdout().write_all(&u32::MAX.to_le_bytes())?;
            io::stdout().flush()?;
            continue;
        };
        match voice.say(language, sentence, &mut || wait.stopped()) {
            Ok(sound) if !sound.is_empty() => give(&sound)?,
            Ok(_) => {}
            Err(e) => eprintln!("a sentence failed: {e:#}"),
        }
        give(&[])?;
    }
    Ok(())
}

struct Waiting<'a> {
    lines: &'a Receiver<io::Result<String>>,
    waiting: VecDeque<io::Result<String>>,
}

impl Waiting<'_> {
    fn next(&mut self) -> Option<io::Result<String>> {
        self.stopped();
        self.waiting.pop_front().or_else(|| self.lines.recv().ok())
    }

    /// Drops what waits before the last stop. Each stop still needs its answer.
    fn stopped(&mut self) -> bool {
        let stop = |line: &io::Result<String>| line.as_ref().is_ok_and(String::is_empty);
        self.waiting.extend(self.lines.try_iter());
        let Some(last) = self.waiting.iter().rposition(stop) else { return false };
        let mut at = 0;
        self.waiting.retain(|line| {
            at += 1;
            at > last || stop(line)
        });
        true
    }
}

/// An empty sound ends a sentence.
fn give(sound: &[f32]) -> Result<()> {
    let mut bytes = u32::try_from(sound.len())?.to_le_bytes().to_vec();
    bytes.extend(sound.iter().flat_map(|x| x.to_le_bytes()));
    let mut out = io::stdout().lock();
    out.write_all(&bytes)?;
    Ok(out.flush()?)
}

impl Voice {
    /// The whole sentence, or nothing when it was stopped.
    fn say(&mut self, language: &str, sentence: &str, stopped: &mut dyn FnMut() -> bool) -> Result<Vec<f32>> {
        let ids = self.ids(language, sentence);
        let mask = Tensor::from_array(([1, 1, ids.len()], vec![1f32; ids.len()]))?;
        let ids = Tensor::from_array(([1, ids.len()], ids))?;
        let out = self.duration.run(ort::inputs! {
            "text_ids" => &ids, "style_dp" => &self.rhythm, "text_mask" => &mask,
        })?;
        let seconds = out["duration"].try_extract_tensor::<f32>()?.1.first().context("no duration")? / SPEED;
        let out = self.text.run(ort::inputs! {
            "text_ids" => &ids, "style_ttl" => &self.speaker, "text_mask" => &mask,
        })?;
        let text = &out["text_emb"];

        let samples = (seconds * 44_100.0) as usize;
        let length = samples.div_ceil(SAMPLES).max(1);
        let noise: Vec<f32> = (0..LATENT * length).map(|_| self.noise.next()).collect();
        let whole = Tensor::from_array(([1, 1, length], vec![1f32; length]))?;
        let steps = Tensor::from_array(([1], vec![f32::from(STEPS)]))?;
        let mut latent = Tensor::<f32>::from_array(([1, LATENT, length], noise))?;
        for step in 0..STEPS {
            if stopped() {
                return Ok(vec![]);
            }
            let step = Tensor::from_array(([1], vec![f32::from(step)]))?;
            let mut out = self.sound.run(ort::inputs! {
                "noisy_latent" => &latent, "text_emb" => text, "style_ttl" => &self.speaker,
                "latent_mask" => &whole, "text_mask" => &mask, "current_step" => &step, "total_step" => &steps,
            })?;
            latent = out.remove("denoised_latent").context("no sound")?.downcast()?;
        }
        let out = self.vocoder.run(ort::inputs! { "latent" => &latent })?;
        let sound = out["wav_tts"].try_extract_tensor::<f32>()?.1;
        Ok(sound[..samples.min(sound.len())].to_vec())
    }

    fn ids(&self, language: &str, sentence: &str) -> Vec<i64> {
        let language = if LANGUAGES.contains(&language) { language } else { "na" };
        let end = if sentence.ends_with(['.', '!', '?', ',', ';', ':', '…']) { "" } else { "." };
        let text: String =
            sentence.nfkd().collect::<String>().replace(['‘', '’', '´'], "'").replace(['–', '‑', '—'], "-");
        let text = format!("<{language}>{text}{end}</{language}>");
        text.chars().filter_map(|c| self.letters.get(c as usize).copied()).filter(|id| *id >= 0).collect()
    }
}

/// Random numbers around 0 as the model needs them, from splitmix64.
struct Noise(u64);

impl Noise {
    fn even(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 40) as f32 / (1 << 24) as f32
    }

    fn next(&mut self) -> f32 {
        let (size, angle) = (1.0 - self.even(), self.even());
        (-2.0 * size.ln()).sqrt() * (std::f32::consts::TAU * angle).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_drops_what_waits_before_it() {
        let (send, lines) = std::sync::mpsc::channel();
        for line in ["en\tone", "", "en\ttwo", "", "en\tthree"] {
            send.send(Ok(line.to_owned())).unwrap();
        }
        drop(send);
        let mut wait = Waiting { lines: &lines, waiting: VecDeque::new() };
        let left: Vec<String> = std::iter::from_fn(|| wait.next()).map(Result::unwrap).collect();
        assert_eq!(left, ["", "", "en\tthree"]);
    }
}
