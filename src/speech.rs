//! A recording to its text: the voice detection of whisper.cpp, then Whisper, on the GPU where there is one.

#[cfg(target_os = "macos")]
use crate::mlx::Whisper;
use crate::text::{self, Language, Pieces};
#[cfg(not(target_os = "macos"))]
use crate::whisper::Whisper;
use anyhow::{Context, Result, anyhow, bail};
use std::{
    fs,
    path::{Path, PathBuf},
};
use sw8_contract::dictation::Said;
use whisper_rs::{WhisperVadContext, WhisperVadContextParams, WhisperVadParams};

const RATE: usize = 16_000;
/// Whisper hears 30 seconds at once.
const WINDOW: usize = 30 * RATE;
/// The voice detection gives one chance for each of these samples.
const STEP: usize = 512;

pub struct Speech {
    pub model: PathBuf,
    whisper: Whisper,
    pieces: Pieces,
    voice: WhisperVadContext,
}

impl Speech {
    pub fn load(model: PathBuf) -> Result<Speech> {
        // Its log would fill the daemon's.
        whisper_rs::install_logging_hooks();
        if !model.is_file() {
            bail!("The speech model is not on this computer.");
        }
        let whisper = load(&model).context("The speech model does not load")?;
        let pieces = Pieces::new()?;
        let voice = voice_detection()?;
        let mut speech = Speech { model, whisper, pieces, voice };
        // The first run builds the program of the graphics chip, which no recording should wait for.
        if speech.whisper.on_chip() {
            speech.write(&[0.0; RATE], &[])?;
        }
        Ok(speech)
    }

    fn write(&mut self, window: &[f32], hint: &[i32]) -> Result<(String, Language)> {
        self.whisper.hear(window)?;
        text::write(&mut self.whisper, &self.pieces, hint)
    }

    /// `chat` is what the user and the agent wrote before, the newest last.
    pub fn text(&mut self, path: &Path, chat: &[Said]) -> Result<String> {
        let sound = samples(&fs::read(path).context("The recording cannot be read")?)?;
        Ok(self.heard(&sound, chat)?.0)
    }

    pub fn heard(&mut self, sound: &[f32], chat: &[Said]) -> Result<(String, Language)> {
        let hint = text::hint(&self.pieces, hint(), chat.iter().map(|said| said.text.as_str()));
        let (mut texts, mut language) = (vec![], Language::default());
        for window in self.spoken(sound)? {
            let written = self.write(&window, &hint.pieces);
            // The graphics chip can lose its memory to a game.
            #[cfg(not(target_os = "macos"))]
            let written = written.or_else(|_| {
                self.whisper = Whisper::load(&self.model, false)?;
                self.write(&window, &hint.pieces)
            });
            let text;
            (text, language) = written.context("The speech model failed")?;
            texts.push(hint.repair(&self.pieces, text.trim()));
        }
        texts.retain(|text| !text.is_empty());
        Ok((texts.join(" "), language))
    }

    /// Only the parts with a voice, because in silence Whisper writes a sentence that nobody said. They come in
    /// windows that Whisper hears at once.
    fn spoken(&mut self, sound: &[f32]) -> Result<Vec<Vec<f32>>> {
        let mut params = WhisperVadParams::new();
        params.set_min_silence_duration(1000);
        params.set_speech_pad(300);
        let failed = "The voice detection failed";
        self.voice.detect_speech(sound).context(failed)?;
        let chances = self.voice.probabilities().to_vec();
        let parts = self.voice.segments_from_probabilities(params).context(failed)?;
        // Hundredths of a second.
        let at = |time: f32| ((time * RATE as f32 / 100.0) as usize).min(sound.len());
        let mut windows: Vec<Vec<f32>> = vec![];
        let mut add = |part: &[f32]| match windows.last_mut() {
            Some(window) if window.len() + part.len() <= WINDOW => window.extend(part),
            _ => windows.push(part.to_vec()),
        };
        for part in parts {
            let (mut start, end) = (at(part.start), at(part.end));
            while end - start > WINDOW {
                let cut = quietest(&chances, start + WINDOW / 2, start + WINDOW);
                add(&sound[start..cut]);
                start = cut;
            }
            add(&sound[start..end]);
        }
        Ok(windows)
    }
}

pub fn voice_detection() -> Result<WhisperVadContext> {
    // package/bin/sw8shop-dictation and package/models/silero-vad.bin
    let exe = std::env::current_exe()?;
    let package = exe.parent().and_then(Path::parent).context("no package folder")?;
    let voice = package.join("models/silero-vad.bin");
    let voice = voice.to_str().context("the path of the package is not UTF-8")?;
    let mut params = WhisperVadContextParams::new();
    // It is so small that more threads only wait for each other.
    params.set_n_threads(1);
    let voice = WhisperVadContext::new(voice, params);
    voice.context("The voice detection does not load")
}

/// The middle of the 0.3 seconds with the least voice between two places.
fn quietest(chances: &[f32], from: usize, to: usize) -> usize {
    const PAUSE: usize = 10;
    let voice = |i: &usize| chances[*i..*i + PAUSE].iter().sum::<f32>();
    let least = (from / STEP..to / STEP - PAUSE).min_by(|a, b| voice(a).total_cmp(&voice(b)));
    least.map_or(to, |i| (i + PAUSE / 2) * STEP)
}

#[cfg(target_os = "macos")]
fn load(model: &Path) -> Result<Whisper> {
    Whisper::load(model)
}

/// On the processor when the graphics chip cannot hold the model.
#[cfg(not(target_os = "macos"))]
fn load(model: &Path) -> Result<Whisper> {
    Whisper::load(model, true).or_else(|_| Whisper::load(model, false))
}

fn hint() -> &'static str {
    crate::prompt(include_str!("../notes/prompts/dictation.md"))
}

/// The daemon writes what a client sent, so this checks it.
fn samples(wav: &[u8]) -> Result<Vec<f32>> {
    let wrong = || anyhow!("The recording is not a WAV file with 16 kHz, mono and 16 bit");
    if wav.get(..4) != Some(b"RIFF") || wav.get(8..12) != Some(b"WAVE") {
        return Err(wrong());
    }
    let (mut at, mut right) = (12, false);
    while let (Some(name), Some(size)) = (wav.get(at..at + 4), wav.get(at + 4..at + 8)) {
        let size = u32::from_le_bytes(size.try_into()?) as usize;
        let body = &wav[at + 8..wav.len().min((at + 8).saturating_add(size))];
        match name {
            // PCM, one channel, the rate, and after the byte rate and the block size 16 bits.
            b"fmt " => {
                right = body.get(..4) == Some(&[1, 0, 1, 0])
                    && body.get(4..8) == Some(&(RATE as u32).to_le_bytes())
                    && body.get(14..16) == Some(&[16, 0]);
            }
            b"data" if right => {
                let sample = |two: &[u8; 2]| f32::from(i16::from_le_bytes(*two)) / 32768.0;
                return Ok(body.as_chunks::<2>().0.iter().map(sample).collect());
            }
            _ => {}
        }
        at = (at + 8).saturating_add(size).saturating_add(size % 2);
    }
    Err(wrong())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_right_wav_is_read() {
        let wav = |rate: u32| {
            let mut wav = b"RIFF\0\0\0\0WAVELIST\x01\0\0\0x\0fmt \x10\0\0\0\x01\0\x01\0".to_vec();
            wav.extend(rate.to_le_bytes());
            wav.extend([0, 125, 0, 0, 2, 0, 16, 0]);
            wav.extend(b"data\x04\0\0\0\0\0\0\x80");
            wav
        };
        assert_eq!(samples(&wav(16_000)).unwrap(), [0.0, -1.0]);
        assert!(samples(&wav(48_000)).is_err() && samples(b"RIFF").is_err() && samples(&[]).is_err());
        assert!(!hint().is_empty());
    }
}
