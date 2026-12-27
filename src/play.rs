//! What the user hears in a call: sentences from the voice program, one after the other.

use crate::spoken;
use anyhow::{Context, Result, bail};
use std::{
    collections::VecDeque,
    io::{BufReader, Read, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Mutex, MutexGuard},
    thread,
    time::Duration,
};

/// 20 ms at 48 kHz, one packet of Opus.
pub const FRAME: usize = 960;

#[derive(Default)]
struct State {
    /// Sentences that are not said yet, the one of now first.
    saying: VecDeque<String>,
    /// The sound that is there, and `None` at the end of each sentence.
    sound: VecDeque<Option<f32>>,
    /// The last sentence that the user heard to its end.
    heard: Option<String>,
    /// What still comes from the voice program belongs to sentences that nobody wants.
    stopping: usize,
}

/// Shared with the thread that reads from the voice program and with the one that sends the sound.
#[derive(Clone, Default)]
pub struct Player(Arc<Mutex<State>>);

impl Player {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().expect("no thread panics with it")
    }

    /// The next 20 ms. Silence when there is nothing to say.
    pub fn next(&self) -> [f32; FRAME] {
        let mut state = self.state();
        let mut frame = [0.0; FRAME];
        let mut at = 0;
        while at < FRAME {
            match state.sound.pop_front() {
                Some(Some(sample)) => {
                    frame[at] = sample;
                    at += 1;
                }
                // The short word is no sentence of the agent.
                Some(None) => match state.saying.pop_front() {
                    Some(said) if !said.is_empty() => state.heard = Some(said),
                    _ => {}
                },
                None => break,
            }
        }
        frame
    }

    pub fn speaks(&self) -> bool {
        !self.state().saying.is_empty()
    }

    /// The last whole sentence that the user heard of this answer.
    pub fn heard(&self) -> Option<String> {
        self.state().heard.clone()
    }

    fn block(&self, sound: Option<&[f32]>) {
        let mut state = self.state();
        if state.stopping == 0 {
            match sound {
                Some(sound) => state.sound.extend(sound.iter().copied().map(Some)),
                None => state.sound.push_back(None),
            }
        }
    }
}

pub struct Voice {
    program: Child,
    lines: ChildStdin,
    speed: f32,
    /// It wants to know the language of each sentence.
    language: bool,
    pub player: Player,
}

impl Voice {
    /// It takes some seconds until the first sentence, but sentences can come at once.
    pub fn start(mut command: Command, language: bool, speed: f32) -> Result<Voice> {
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        // CREATE_NO_WINDOW
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
        let mut program = command.spawn().context("The voice does not start")?;
        let lines = program.stdin.take().context("no stdin")?;
        let mut blocks = BufReader::new(program.stdout.take().context("no stdout")?);
        let player = Player::default();
        let to = player.clone();
        // It ends with the program.
        thread::spawn(move || -> Result<()> {
            let mut resample = Resample::default();
            let mut faster = Faster::new(speed);
            let mut start = Some(vec![]);
            let mut count = [0; 4];
            // The first end belongs to no sentence: the voice is ready.
            blocks.read_exact(&mut count)?;
            loop {
                blocks.read_exact(&mut count)?;
                match u32::from_le_bytes(count) {
                    0 => {
                        to.block(Some(&faster.push(&resample.finish())));
                        to.block(Some(&faster.finish()));
                        to.block(None);
                        start = Some(vec![]);
                    }
                    u32::MAX => {
                        resample = Resample::default();
                        faster = Faster::new(speed);
                        start = Some(vec![]);
                        to.state().stopping -= 1;
                    }
                    count => {
                        let mut bytes = vec![0; count as usize * 4];
                        blocks.read_exact(&mut bytes)?;
                        let sound: Vec<f32> =
                            bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                        let first = to.state().saying.len() == 1;
                        let sound = resample.push(&without_silence(&mut start, sound, first));
                        to.block(Some(&faster.push(&sound)));
                    }
                }
            }
        });
        Ok(Voice { program, lines, speed, language, player })
    }

    /// Says one sentence after those before. The user reads `sentence`, and the voice gets it as words.
    pub fn say(&mut self, sentence: &str, language: &str) -> Result<()> {
        let words = spoken::words(sentence, language);
        if words.is_empty() {
            return Ok(());
        }
        self.player.state().saying.push_back(sentence.into());
        if self.language {
            write!(self.lines, "{language}\t")?;
        }
        Ok(writeln!(self.lines, "{words}")?)
    }

    /// One sentence as a sound of 48 kHz.
    pub fn record(&mut self, sentence: &str, language: &str) -> Result<Vec<f32>> {
        self.say(sentence, language)?;
        // A sentence of some seconds is there in less than one, but the first start on a computer is slow.
        for _ in 0..1200 {
            let mut state = self.player.state();
            if state.sound.back() == Some(&None) {
                state.saying.clear();
                return Ok(state.sound.drain(..).flatten().collect());
            }
            drop(state);
            if self.ended() {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        bail!("The voice does not work on this computer.")
    }

    /// Says a sound that `record` made.
    pub fn play(&mut self, sound: &[f32]) {
        let mut faster = Faster::new(self.speed);
        let sound = [faster.push(sound), faster.finish()].concat();
        let mut state = self.player.state();
        state.saying.push_back(String::new());
        state.sound.extend(sound.into_iter().map(Some));
        state.sound.push_back(None);
    }

    /// Quiet at once. What was not said yet is dropped.
    pub fn stop(&mut self) -> Result<()> {
        let mut state = self.player.state();
        state.saying.clear();
        state.sound.clear();
        state.stopping += 1;
        drop(state);
        Ok(writeln!(self.lines)?)
    }

    /// A new answer begins.
    pub fn forget(&self) {
        self.player.state().heard = None;
    }

    pub fn ended(&mut self) -> bool {
        !matches!(self.program.try_wait(), Ok(None))
    }
}

impl Drop for Voice {
    fn drop(&mut self) {
        let _ = self.program.kill();
        let _ = self.program.wait();
    }
}

/// The voice starts each sentence with about 0.3 seconds of silence. Between two sentences that is a pause, but the
/// `first` one would only come later. `start` is what came of a sentence without a voice so far.
fn without_silence(start: &mut Option<Vec<f32>>, sound: Vec<f32>, first: bool) -> Vec<f32> {
    // 40 ms, because some letters start softly.
    const KEEP: usize = 1764;
    let Some(mut quiet) = start.take() else { return sound };
    quiet.extend(sound);
    if !first {
        return quiet;
    }
    let voice = quiet.iter().position(|x| x.abs() > 0.01);
    quiet.drain(..voice.unwrap_or(quiet.len()).saturating_sub(KEEP));
    if voice.is_none() {
        *start = Some(quiet);
        return vec![];
    }
    quiet
}

/// From the 44.1 kHz of the voice to the 48 kHz of a call: 160 samples for 147.
#[derive(Default)]
struct Resample {
    sound: Vec<f32>,
    /// The next sample to make, counted from the start of `sound`.
    next: usize,
}

const WIDTH: usize = 16;

impl Resample {
    fn push(&mut self, sound: &[f32]) -> Vec<f32> {
        if self.sound.is_empty() {
            self.sound = vec![0.0; WIDTH];
            self.next = WIDTH * 160 / 147;
        }
        self.sound.extend(sound);
        let mut out = vec![];
        while self.next * 147 / 160 + WIDTH < self.sound.len() {
            let (whole, part) = (self.next * 147 / 160, (self.next * 147 % 160) as f32 / 160.0);
            let near = &self.sound[whole + 1 - WIDTH..=whole + WIDTH];
            out.push(
                near.iter().enumerate().map(|(i, x)| x * wave(i as f32 - (WIDTH - 1) as f32 - part)).sum(),
            );
            self.next += 1;
        }
        // 147 samples in are 160 out, so whole blocks of them can go.
        let done = (self.next * 147 / 160).saturating_sub(WIDTH) / 147;
        self.sound.drain(..done * 147);
        self.next -= done * 160;
        out
    }

    fn finish(&mut self) -> Vec<f32> {
        let rest = if self.sound.is_empty() { vec![] } else { self.push(&[0.0; WIDTH]) };
        *self = Resample::default();
        rest
    }
}

/// Speech at the same pitch in less time: pieces of 30 ms, each from a later place than it goes to, and moved a
/// little to where the wave goes on as in the piece before.
struct Faster {
    speed: f32,
    sound: Vec<f32>,
    /// Where the next piece should start in `sound`.
    aim: f32,
    /// Where the last piece goes on in `sound`, and its second half, which fades out.
    last: Option<(usize, Vec<f32>)>,
}

const HALF: usize = 720;
/// 10 ms, a whole wave of a low voice.
const MOVE: usize = 480;

impl Faster {
    fn new(speed: f32) -> Faster {
        Faster { speed, sound: vec![], aim: 0.0, last: None }
    }

    fn push(&mut self, sound: &[f32]) -> Vec<f32> {
        if self.speed == 1.0 {
            return sound.to_vec();
        }
        self.sound.extend(sound);
        let fade = |i: usize| 0.5 - 0.5 * (std::f32::consts::PI * i as f32 / HALF as f32).cos();
        let mut out = vec![];
        while self.aim as usize + MOVE + 2 * HALF <= self.sound.len() {
            let aim = self.aim as usize;
            let (at, before) = match self.last.take() {
                None => (aim, (0..HALF).map(|i| self.sound[aim + i] * (1.0 - fade(i))).collect()),
                Some((next, before)) => {
                    let other = |at: &usize| -> f32 {
                        let pairs = (0..HALF).step_by(4);
                        pairs.map(|i| (self.sound[at + i] - self.sound[next + i]).powi(2)).sum()
                    };
                    let places = (aim.saturating_sub(MOVE)..=aim + MOVE).step_by(2);
                    (places.min_by(|a, b| other(a).total_cmp(&other(b))).unwrap_or(aim), before)
                }
            };
            out.extend((0..HALF).map(|i| before[i] + self.sound[at + i] * fade(i)));
            let next = at + HALF;
            self.last = Some((next, (0..HALF).map(|i| self.sound[next + i] * (1.0 - fade(i))).collect()));
            self.aim += HALF as f32 * self.speed;
        }
        if let Some((next, _)) = &mut self.last {
            let done = (*next).min((self.aim as usize).saturating_sub(MOVE)).min(self.sound.len());
            self.sound.drain(..done);
            *next -= done;
            self.aim -= done as f32;
        }
        out
    }

    fn finish(&mut self) -> Vec<f32> {
        let mut rest = if self.sound.is_empty() { vec![] } else { self.push(&[0.0; MOVE + 2 * HALF]) };
        rest.extend(self.last.take().into_iter().flat_map(|(_, end)| end));
        *self = Faster::new(self.speed);
        rest
    }
}

/// A sine wave over its angle, in a Hann window.
fn wave(x: f32) -> f32 {
    use std::f32::consts::PI;
    if x == 0.0 {
        return 1.0;
    }
    (PI * x).sin() / (PI * x) * (0.5 + 0.5 * (PI * x / WIDTH as f32).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_sentence_starts_without_silence() {
        let mut start = Some(vec![]);
        assert!(without_silence(&mut start, vec![0.0; 5000], true).is_empty());
        let voice = without_silence(&mut start, [vec![0.0; 100], vec![0.5; 10]].concat(), true);
        assert_eq!((voice.len(), start.is_none()), (1764 + 10, true));
        assert_eq!(without_silence(&mut start, vec![0.0; 9], true).len(), 9);
        assert_eq!(without_silence(&mut Some(vec![]), vec![0.0; 5000], false).len(), 5000);
    }

    #[test]
    fn a_faster_voice_keeps_its_pitch_and_loudness() {
        let sound: Vec<f32> =
            (0..96_000).map(|i| (i as f32 * 130.0 * std::f32::consts::TAU / 48_000.0).sin()).collect();
        for speed in [1.25, 1.5, 1.75, 2.0] {
            let mut faster = Faster::new(speed);
            let mut out: Vec<f32> = sound.chunks(3001).flat_map(|block| faster.push(block)).collect();
            out.extend(faster.finish());
            assert!(out.len().abs_diff((96_000.0 / speed) as usize) < 3000, "{speed}: {}", out.len());
            let middle = &out[2000..42_000];
            let waves = middle.windows(2).filter(|two| two[0] < 0.0 && two[1] >= 0.0).count();
            assert!(waves.abs_diff(108) < 3, "{speed}: {waves}");
            let loud = (middle.iter().map(|x| x * x).sum::<f32>() / 40_000.0).sqrt();
            assert!((loud - 0.707).abs() < 0.03, "{speed}: {loud}");
        }
        assert_eq!(Faster::new(1.0).push(&sound), sound);
    }

    #[test]
    fn the_voice_keeps_its_tone_in_any_blocks() {
        let tone = |i: usize, rate: f32| (i as f32 * 1000.0 * std::f32::consts::TAU / rate).sin();
        let voice: Vec<f32> = (0..44_100).map(|i| tone(i, 44_100.0)).collect();
        let mut resample = Resample::default();
        let mut out = vec![];
        for block in voice.chunks(701) {
            out.extend(resample.push(block));
        }
        out.extend(resample.finish());
        assert!(out.len().abs_diff(48_000) < 40, "{}", out.len());
        // The start is at most one sample off.
        let error = |shift: f32| {
            (2000..46_000)
                .map(|i| {
                    (out[i] - ((i as f32 + shift) * 1000.0 * std::f32::consts::TAU / 48_000.0).sin()).abs()
                })
                .fold(0.0, f32::max)
        };
        let best = (-20..20).map(|s| error(s as f32 / 20.0)).fold(f32::MAX, f32::min);
        assert!(best < 0.02, "{best}");
    }
}
