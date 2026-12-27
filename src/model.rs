//! The models on this computer, and their downloads. A download is a program of its own that goes on
//! when the user closes the page, and a stopped one continues where it was.

use crate::{play::Voice, say, speech::Speech, text::Language};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, TryLockError},
    io::{self, Read},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{Arc, Mutex, mpsc::RecvTimeoutError},
    thread,
    time::Duration,
};
use sw8_contract::dictation::State;

pub struct File {
    url: &'static str,
    size: u64,
    sha256: &'static str,
    name: &'static str,
    /// The one file that counts, when `url` is an archive.
    inside: Option<&'static str>,
}

/// What one button of the page downloads. Each part has files of its own for its state.
#[derive(Clone, Copy, PartialEq)]
pub enum Part {
    Dictation,
    Calls,
}
use Part::{Calls, Dictation};

/// A model that turns speech into text. One more is one more entry.
struct Model {
    id: &'static str,
    name: &'static str,
    /// What the user needs to choose.
    note: &'static str,
    file: File,
}

/// Whisper for MLX, quantized to 8 bits. The first one is the start.
#[cfg(target_os = "macos")]
static SPEECH: [Model; 2] = [
    Model {
        id: "large-v3",
        name: "Large v3",
        note: "Whisper large-v3, the most accurate. It takes about 2 GB of memory while it is loaded.",
        file: File {
            url: "https://huggingface.co/mlx-community/whisper-large-v3-8bit/resolve/7fede54fd97b154a4f5e476646484fc023b1bcdf/model.safetensors",
            size: 1_644_890_344,
            sha256: "473df949b32adeac800472dce346678f241030f410e365fe422d29b3262fe0b3",
            name: "large-v3-8bit.safetensors",
            inside: None,
        },
    },
    Model {
        id: "large-v3-turbo",
        name: "Large v3 turbo",
        note: "Whisper large-v3-turbo. It is faster, but it gets fewer names and English terms right, and it takes about 1 GB of memory while it is loaded.",
        file: File {
            url: "https://huggingface.co/mlx-community/whisper-large-v3-turbo-8bit/resolve/62103fc276a35fdc76e318f314d8ff47987fba89/model.safetensors",
            size: 863_659_156,
            sha256: "1dffa280543756dcdd5324250c811c2a1ba8654c363d7d0b1a5da2b1563629df",
            name: "large-v3-turbo-8bit.safetensors",
            inside: None,
        },
    },
];
/// Whisper for whisper.cpp, quantized to 5 bits.
#[cfg(not(target_os = "macos"))]
static SPEECH: [Model; 2] = [
    Model {
        id: "large-v3",
        name: "Large v3",
        note: "Whisper large-v3, the most accurate. It takes about 2 GB of the graphics chip's memory while it is loaded.",
        file: File {
            url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-q5_0.bin",
            size: 1_081_140_203,
            sha256: "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
            name: "large-v3-q5_0.bin",
            inside: None,
        },
    },
    Model {
        id: "large-v3-turbo",
        name: "Large v3 turbo",
        note: "Whisper large-v3-turbo. It is faster, but it gets fewer names and English terms right, and it takes about 1 GB of the graphics chip's memory while it is loaded.",
        file: File {
            url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo-q5_0.bin",
            size: 574_041_195,
            sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
            name: "large-v3-turbo-q5_0.bin",
            inside: None,
        },
    },
];

macro_rules! zonos {
    ($file:literal) => {
        concat!("https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/8843977b1f3340c2bd8d7082692809ad5189e33c/gguf/", $file)
    };
}
macro_rules! supertonic {
    ($file:literal) => {
        concat!(
            "https://huggingface.co/supertone-oss-archive/supertonic-3/resolve/aafc6e32416a594460b32413efc49d7fe4ce6d46/",
            $file
        )
    };
}

/// A model that speaks in calls. One more is one more entry, and its start in `speaker`.
struct VoiceModel {
    id: &'static str,
    name: &'static str,
    /// What the user needs to choose.
    note: &'static str,
    files: &'static [File],
    /// Each has a file with its name. The first one is the start.
    voices: &'static [(&'static str, &'static str)],
}

/// The first one is the start.
static VOICES: [VoiceModel; 2] = [
    VoiceModel {
        id: "zonos3-mini",
        name: "ZONOS3-Mini",
        note: "ZONOS3-Mini starts to speak at once. It takes about 1.2 GB of memory during a call.",
        files: &[
            File {
                url: zonos!("backbone-ptq.gguf"),
                size: 663_150_624,
                sha256: "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
                name: "zonos3-mini-ptq.gguf",
                inside: None,
            },
            File {
                url: zonos!("zac-keep2.gguf"),
                size: 452_325_440,
                sha256: "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd",
                name: "zonos3-zac-keep2.gguf",
                inside: None,
            },
            File {
                url: zonos!("voices/Spanish/Ximena_es_F_1.embedding.npy"),
                size: 896,
                sha256: "b9cc1284c52003705619b37f2c25c59e170d2c70650af39e5692b2fe91782bd6",
                name: "ximena.npy",
                inside: None,
            },
            File {
                url: zonos!("voices/Spanish/Rodrigo_es_M_1.embedding.npy"),
                size: 896,
                sha256: "0305b7ab40d5d4a1df07ed7aa1c164f64ede1ac4b6250fa56383b4c3ae03e1e1",
                name: "rodrigo.npy",
                inside: None,
            },
        ],
        voices: &[("ximena", "Ximena"), ("rodrigo", "Rodrigo")],
    },
    VoiceModel {
        id: "supertonic-3",
        name: "Supertonic 3",
        note: "Supertonic 3 starts to speak later, most of all while this computer is busy. It takes about 0.5 GB of memory during a call. Its license forbids some uses: huggingface.co/supertone-oss-archive/supertonic-3.",
        files: &[
            #[cfg(target_os = "macos")]
            File {
                url: "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-osx-arm64-1.32.0.tgz",
                size: 38_721_388,
                sha256: "8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043",
                name: "onnxruntime-1.32.0.dylib",
                inside: Some("onnxruntime-osx-arm64-1.32.0/lib/libonnxruntime.1.32.0.dylib"),
            },
            #[cfg(not(target_os = "macos"))]
            File {
                url: "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip",
                size: 96_945_131,
                sha256: "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127",
                name: "onnxruntime-1.32.0.dll",
                inside: Some("onnxruntime-win-x64-1.32.0/lib/onnxruntime.dll"),
            },
            File {
                url: supertonic!("onnx/duration_predictor.onnx"),
                size: 3_700_147,
                sha256: "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
                name: "supertonic-3-duration_predictor.onnx",
                inside: None,
            },
            File {
                url: supertonic!("onnx/text_encoder.onnx"),
                size: 36_416_150,
                sha256: "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
                name: "supertonic-3-text_encoder.onnx",
                inside: None,
            },
            File {
                url: supertonic!("onnx/vector_estimator.onnx"),
                size: 256_534_781,
                sha256: "883ac868ea0275ef0e991524dc64f16b3c0376efd7c320af6b53f5b780d7c61c",
                name: "supertonic-3-vector_estimator.onnx",
                inside: None,
            },
            File {
                url: supertonic!("onnx/vocoder.onnx"),
                size: 101_424_195,
                sha256: "085de76dd8e8d5836d6ca66826601f615939218f90e519f70ee8a36ed2a4c4ba",
                name: "supertonic-3-vocoder.onnx",
                inside: None,
            },
            File {
                url: supertonic!("onnx/unicode_indexer.json"),
                size: 277_676,
                sha256: "9bf7346e43883a81f8645c81224f786d43c5b57f3641f6e7671a7d6c493cb24f",
                name: "supertonic-3-letters.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/F1.json"),
                size: 292_046,
                sha256: "bbdec6ee00231c2c742ad05483df5334cab3b52fda3ba38e6a07059c4563dbc2",
                name: "f1.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/F2.json"),
                size: 292_423,
                sha256: "7c722c6a72707b1a77f035d67f0d1351ba187738e06f7683e8c72b1df3477fc6",
                name: "f2.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/F3.json"),
                size: 290_794,
                sha256: "12f6ef2573baa2defa1128069cb59f203e3ab67c92af77b42df8a0e3a2f7c6ab",
                name: "f3.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/F4.json"),
                size: 291_808,
                sha256: "c2fa764c1225a76dfc3e2c73e8aa4f70d9ee48793860eb34c295fff01c2e032b",
                name: "f4.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/F5.json"),
                size: 291_479,
                sha256: "45966e73316415626cf41a7d1c6f3b4c70dbc1ba2bee5c1978ef0ce33244fc8d",
                name: "f5.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/M1.json"),
                size: 291_748,
                sha256: "e35604687f5d23694b8e91593a93eec0e4eca6c0b02bb8ed69139ab2ea6b0a5b",
                name: "m1.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/M2.json"),
                size: 292_055,
                sha256: "b76cbf62bac707c710cf0ae5aba5e31eea1a6339a9734bfae33ab98499534a50",
                name: "m2.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/M3.json"),
                size: 290_198,
                sha256: "ea1ac35ccb91b0d7ecad533a2fbd0eec10c91513d8951e3b25fbba99954e159b",
                name: "m3.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/M4.json"),
                size: 291_522,
                sha256: "ca8eefad4fcd989c9379032ff3e50738adc547eeb5e221b82593a6d7b3bac303",
                name: "m4.json",
                inside: None,
            },
            File {
                url: supertonic!("voice_styles/M5.json"),
                size: 291_469,
                sha256: "dd22b92740314321f8ae11c5e87f8dd60d060f15dd3a632b5adf77f471f77af2",
                name: "m5.json",
                inside: None,
            },
        ],
        voices: &[
            ("f1", "Female 1"),
            ("f2", "Female 2"),
            ("f3", "Female 3"),
            ("f4", "Female 4"),
            ("f5", "Female 5"),
            ("m1", "Male 1"),
            ("m2", "Male 2"),
            ("m3", "Male 3"),
            ("m4", "Male 4"),
            ("m5", "Male 5"),
        ],
    },
];

/// Smart Turn v3.2, which hears the end of speech.
static ENDING: File = File {
    url: "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-gpu.onnx",
    size: 32_411_198,
    sha256: "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be",
    name: "smart-turn-v3.2.onnx",
    inside: None,
};

const SPEEDS: [(&str, &str); 5] =
    [("1", "1x"), ("1.25", "1.25x"), ("1.5", "1.5x"), ("1.75", "1.75x"), ("2", "2x")];
const START_SPEED: usize = 2;

/// How long the model can stay in memory after its last use, in seconds.
const TIMES: [(u64, &str); 11] = [
    (30, "30 seconds"),
    (60, "1 minute"),
    (120, "2 minutes"),
    (180, "3 minutes"),
    (300, "5 minutes"),
    (600, "10 minutes"),
    (900, "15 minutes"),
    (1200, "20 minutes"),
    (1800, "30 minutes"),
    (2700, "45 minutes"),
    (3600, "1 hour"),
];
const LOOK: Duration = Duration::from_millis(500);

/// Outside the package, so that an update of the addon keeps it.
fn file(name: &str) -> Result<PathBuf> {
    let folder = std::env::var_os("SW8SHOP_ADDON_DATA").context("sw8shop named no folder for the model")?;
    Ok(PathBuf::from(folder).join(name))
}

/// What the user chose, or nothing.
fn kept(name: &str) -> Result<String> {
    Ok(fs::read_to_string(file(name)?).unwrap_or_default())
}

/// The speech model that the user chose.
fn picked() -> Result<&'static Model> {
    let kept = kept("speech")?;
    Ok(SPEECH.iter().find(|model| model.id == kept).unwrap_or(&SPEECH[0]))
}

/// Until the chosen one is here, the one that is.
fn used() -> Result<&'static Model> {
    let picked = picked()?;
    Ok([picked].into_iter().chain(&SPEECH).find(|model| model.here()).unwrap_or(picked))
}

/// The voice model that the user chose.
fn picked_voice() -> Result<&'static VoiceModel> {
    let kept = kept("voice-model")?;
    Ok(VOICES.iter().find(|model| model.id == kept).unwrap_or(&VOICES[0]))
}

/// Until the chosen one is here, the one that is.
fn used_voice() -> Result<&'static VoiceModel> {
    let picked = picked_voice()?;
    Ok([picked].into_iter().chain(&VOICES).find(|model| model.here()).unwrap_or(picked))
}

impl Model {
    fn here(&self) -> bool {
        file(self.file.name).is_ok_and(|path| path.is_file())
    }
}

impl VoiceModel {
    fn here(&self) -> bool {
        let here = |path: Result<PathBuf>| path.is_ok_and(|path| path.is_file());
        // The short words are made last.
        let words =
            self.voices.iter().all(|(voice, _)| LOOKING.iter().all(|(l, _)| here(looking_file(voice, l))));
        words && self.files.iter().all(|one| here(file(one.name)))
    }

    /// All that it can have on the disk.
    fn paths(&self) -> Result<Vec<PathBuf>> {
        let mut paths = paths(self.files)?;
        for (voice, _) in self.voices {
            for (language, _) in LOOKING {
                paths.push(looking_file(voice, language)?);
            }
        }
        Ok(paths)
    }
}

/// The files and their unfinished downloads.
fn paths<'a>(files: impl IntoIterator<Item = &'a File>) -> Result<Vec<PathBuf>> {
    let mut paths = vec![];
    for one in files {
        paths.extend([file(one.name)?, part(one)?]);
    }
    Ok(paths)
}

pub fn path() -> Result<PathBuf> {
    file(used()?.file.name)
}

pub fn ending() -> Result<PathBuf> {
    file(ENDING.name)
}

impl Part {
    fn files(self) -> Result<Vec<&'static File>> {
        Ok(match self {
            Dictation => vec![&picked()?.file],
            // Another voice needs only its own files.
            Calls if used_voice()?.here() => picked_voice()?.files.iter().collect(),
            Calls => picked_voice()?.files.iter().chain([&ENDING]).collect(),
        })
    }

    fn size(self) -> Result<u64> {
        Ok(self.files()?.iter().map(|file| file.size).sum())
    }

    /// `lock` is held while a download runs, `stop` asks it to stop, and `failure` says why the last one failed.
    fn state(self, name: &str) -> Result<PathBuf> {
        match self {
            Dictation => file(name),
            Calls => file(&format!("calls-{name}")),
        }
    }

    /// For a download or a removal. `None`: another one has it.
    fn lock(self) -> Result<Option<fs::File>> {
        let lock = self.lock_file()?;
        // `busy` holds it for a moment.
        for _ in 0..20 {
            match lock.try_lock() {
                Ok(()) => return Ok(Some(lock)),
                Err(TryLockError::WouldBlock) => thread::sleep(LOOK / 50),
                Err(TryLockError::Error(e)) => return Err(e.into()),
            }
        }
        Ok(None)
    }

    /// Whether a download or a removal runs. The lock is shared, so two that ask do not see each other.
    fn busy(self) -> Result<bool> {
        match self.lock_file()?.try_lock_shared() {
            Ok(()) => Ok(false),
            Err(TryLockError::WouldBlock) => Ok(true),
            Err(TryLockError::Error(e)) => Err(e.into()),
        }
    }

    fn lock_file(self) -> Result<fs::File> {
        fs::create_dir_all(file("")?)?;
        Ok(fs::File::create(self.state("lock")?)?)
    }

    fn have(self) -> Result<u64> {
        let have = |one: &&File| -> Result<u64> {
            Ok(if file(one.name)?.is_file() {
                one.size
            } else {
                fs::metadata(part(one)?).map_or(0, |file| file.len())
            })
        };
        self.files()?.iter().map(have).sum()
    }

    /// Only looks at files, because a client waits for it before a recording or a call.
    fn check(self) -> Result<(State, String)> {
        let here = match self {
            Dictation => used()?.here(),
            Calls => used_voice()?.here() && ending()?.is_file(),
        };
        if here {
            // Also while another one downloads.
            return Ok((State::Ready, String::new()));
        }
        Ok(match (self.busy()?, self.complete()?) {
            (true, _) => (State::Downloading, "The speech model is still downloading".into()),
            (false, true) => (State::Ready, String::new()),
            (false, false) => (State::Missing, format!("a download of {} GB", gb(self.size()?))),
        })
    }

    /// All that the user chose is here.
    fn complete(self) -> Result<bool> {
        Ok(match self {
            Dictation => picked()?.here(),
            Calls => picked_voice()?.here() && ending()?.is_file(),
        })
    }

    fn ready(self) -> Result<bool> {
        Ok(self.check()?.0 == State::Ready)
    }

    fn failure(self) -> Result<String> {
        Ok(fs::read_to_string(self.state("failure")?).unwrap_or_default())
    }
}

fn part(one: &File) -> Result<PathBuf> {
    file(&format!("{}.part", one.name))
}

/// The user's choice among `TIMES`.
pub fn keep() -> Result<u64> {
    let kept = kept("keep")?.parse().ok();
    Ok(TIMES.iter().map(|time| time.0).find(|time| Some(*time) == kept).unwrap_or(TIMES[0].0))
}

fn voice_name() -> Result<&'static str> {
    let kept = kept("voice")?;
    let voices = used_voice()?.voices;
    Ok(voices.iter().map(|voice| voice.0).find(|voice| *voice == kept).unwrap_or(voices[0].0))
}

fn speed() -> Result<&'static str> {
    let kept = kept("speed")?;
    Ok(SPEEDS.iter().map(|speed| speed.0).find(|speed| *speed == kept).unwrap_or(SPEEDS[START_SPEED].0))
}

pub fn voice() -> Result<Voice> {
    if !Calls.ready()? {
        bail!("The voice for calls is not on this computer.");
    }
    speaker(used_voice()?, voice_name()?, speed()?.parse()?)
}

fn speaker(model: &VoiceModel, voice: &str, speed: f32) -> Result<Voice> {
    let this = std::env::current_exe()?;
    let supertonic = model.id == "supertonic-3";
    let mut command = if supertonic {
        let mut command = Command::new(this);
        command.arg("supertonic");
        command
    } else {
        // package/bin/sw8shop-voice beside this program
        Command::new(this.with_file_name(format!("sw8shop-voice{}", std::env::consts::EXE_SUFFIX)))
    };
    let other =
        |name: &str| model.voices.iter().any(|(id, _)| *id != voice && name.starts_with(&format!("{id}.")));
    for one in model.files.iter().filter(|one| !other(one.name)) {
        command.arg(file(one.name)?);
    }
    Voice::start(command, supertonic, speed)
}

/// The short words for "I heard you". The voice says a single word badly in some tries, so each is made once at the
/// download, and kept when the speech model understands it.
const LOOKING: [(&str, &str); 2] = [("tr", "Bakıyorum."), ("en", "One moment.")];

fn looking_file(voice: &str, language: &str) -> Result<PathBuf> {
    file(&format!("{voice}-{language}.f32"))
}

pub fn looking(language: Language) -> Result<Vec<f32>> {
    let language = if language.code() == "tr" { "tr" } else { "en" };
    let bytes = fs::read(looking_file(voice_name()?, language)?)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// `false`: the user stopped it.
fn make_looking(model: &VoiceModel, speech: &mut Speech) -> Result<bool> {
    let letters = |text: &str| text.to_lowercase().chars().filter(|c| c.is_alphabetic()).collect::<String>();
    for (name, _) in model.voices {
        if Calls.state("stop")?.exists() {
            return Ok(false);
        }
        let mut voice = speaker(model, name, 1.0)?;
        for (language, word) in LOOKING.into_iter().rev() {
            let mut best = None;
            for _ in 0..12 {
                let sound = voice.record(word, language)?;
                // The speech model hears 16 kHz. This rough way to it is enough for a check.
                let small: Vec<f32> =
                    sound.as_chunks::<3>().0.iter().map(|s| s.iter().sum::<f32>() / 3.0).collect();
                let heard = speech.heard(&[vec![0.0; 8000], small, vec![0.0; 8000]].concat(), &[])?.0;
                let right = letters(&heard) == letters(word);
                if right || best.is_none() {
                    best = Some(sound);
                }
                if right {
                    break;
                }
            }
            let bytes: Vec<u8> = best.unwrap_or_default().iter().flat_map(|x| x.to_le_bytes()).collect();
            fs::write(looking_file(name, language)?, bytes)?;
        }
    }
    Ok(true)
}

pub fn check() -> Result<Value> {
    let ((state, text), calls) = (Dictation.check()?, Calls.check()?);
    // A call needs the speech model too.
    let calls = if state == State::Ready { calls } else { (state, text.clone()) };
    Ok(json!({ "state": state, "text": text, "calls": { "state": calls.0, "text": calls.1 } }))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Answer {
    Button { button: String },
    Choice { choice: String, option: String },
}

pub fn setup() -> Result<()> {
    let lines = crate::lines();
    // The first line is the daemon's hello.
    let Ok(hello) = lines.recv() else { return Ok(()) };
    let hello: Value = serde_json::from_str(&hello?).context("a wrong hello")?;
    let firewall = Firewall::watch(hello["local"] == true);
    let mut last = None;
    loop {
        let page = page(&firewall)?;
        if last.as_ref() != Some(&page) {
            say(&page)?;
            last = Some(page);
        }
        let line = match lines.recv_timeout(LOOK) {
            Ok(line) => line?,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        };
        match serde_json::from_str(&line).context("a wrong answer")? {
            // The page waits for a state after a choice, also after the same one.
            Answer::Choice { choice, option } => {
                // Only these are names of files, because the answer comes from a client.
                let names = ["speech", "voice-model", "voice", "speed"];
                let name = names.into_iter().find(|name| *name == choice).unwrap_or("keep");
                let before = (picked()?.id, picked_voice()?.id);
                fs::write(file(name)?, option)?;
                for (part, same) in
                    [(Dictation, picked()?.id == before.0), (Calls, picked_voice()?.id == before.1)]
                {
                    if !same {
                        // Also between two steps of a download, when it does not hold the lock.
                        stop(part)?;
                        let _ = fs::remove_file(part.state("failure")?);
                        leave_others()?;
                    }
                }
                last = None;
            }
            Answer::Button { button } => match button.as_str() {
                "download" => start("dictation", Dictation)?,
                "calls" => start("calls", if Dictation.ready()? { Calls } else { Dictation })?,
                "stop" => stop(Dictation)?,
                "stop-calls" => stop(Calls)?,
                "direct" => firewall.ask(),
                "remove" => remove(Dictation)?,
                "remove-calls" => remove(Calls)?,
                _ => {}
            },
        }
    }
}

/// Whether the sound of calls can come straight to this computer. sw8shop knows it. If not, the sound takes the
/// connection of the client.
#[derive(Clone)]
struct Firewall {
    /// The page is on this computer.
    local: bool,
    state: Arc<Mutex<(String, Asked)>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Asked {
    No,
    Waiting,
    NoAnswer,
}

impl Firewall {
    fn watch(local: bool) -> Firewall {
        let firewall = Firewall { local, state: Arc::new(Mutex::new((String::new(), Asked::No))) };
        let watch = firewall.clone();
        thread::spawn(move || {
            loop {
                let state = watch.read(&[]);
                watch.state.lock().expect("no panic with it").0 = state;
                thread::sleep(LOOK * 10);
            }
        });
        firewall
    }

    fn read(&self, more: &[&str]) -> String {
        let run = Command::new("sw8shop")
            .args(["--json", "daemon", "firewall"])
            .args(more)
            .stdin(Stdio::null())
            .output();
        let state = run.ok().and_then(|run| serde_json::from_slice::<Value>(&run.stdout).ok());
        state.and_then(|state| Some(state["state"].as_str()?.to_owned())).unwrap_or_default()
    }

    /// The question of the system waits at most 2 minutes for an answer.
    fn ask(&self) {
        let firewall = self.clone();
        self.state.lock().expect("no panic with it").1 = Asked::Waiting;
        thread::spawn(move || {
            let state = firewall.read(&["--ask"]);
            let asked = if state == "never_asked" { Asked::NoAnswer } else { Asked::No };
            *firewall.state.lock().expect("no panic with it") = (state, asked);
        });
    }

    /// And whether the button belongs to it.
    fn line(&self) -> (String, bool) {
        let state = self.state.lock().expect("no panic with it");
        match (state.0.as_str(), state.1) {
            (_, Asked::Waiting) => ("Waiting for your yes on this computer…".into(), false),
            ("never_asked", asked) => {
                let mut line = "Calls from other devices work, and they sound better when the firewall of this \
                                computer lets sw8shop in."
                    .to_owned();
                if asked == Asked::NoAnswer {
                    line.push_str(" Nobody answered the question. Do this at this computer.");
                } else if !self.local {
                    line.push_str(" The question comes up on its screen.");
                }
                (line, true)
            }
            ("refused", _) => (
                "The firewall of this computer does not let sw8shop in. Calls from other devices work, but the \
                 sound can come a little later, and stutter in a weak network. To change it: \
                 System Settings > Network > Firewall."
                    .into(),
                false,
            ),
            _ => (String::new(), false),
        }
    }
}

fn stop(part: Part) -> Result<()> {
    // The download of both starts with dictation and must not go on with calls.
    drop(fs::File::create(part.state("stop")?)?);
    Ok(())
}

fn remove(of: Part) -> Result<()> {
    let Some(_alone) = of.lock()? else { return Ok(()) };
    let old = match of {
        Dictation => paths(SPEECH.iter().map(|model| &model.file))?,
        Calls => {
            let mut old = paths([&ENDING])?;
            for model in &VOICES {
                old.extend(model.paths()?);
            }
            old
        }
    };
    for path in old.into_iter().filter(|path| path.exists()) {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// Once the chosen model is here, the others only take space. Windows keeps a file that a program uses, so `run`
/// tries it again.
pub fn leave_others() -> Result<()> {
    let mut old = vec![];
    let picked = picked()?;
    if picked.here() {
        old = paths(SPEECH.iter().filter(|other| other.id != picked.id).map(|other| &other.file))?;
    }
    let picked = picked_voice()?;
    if picked.here() {
        for other in VOICES.iter().filter(|other| other.id != picked.id) {
            old.extend(other.paths()?);
        }
    }
    for path in old {
        let _ = fs::remove_file(path);
    }
    Ok(())
}

fn gb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / 1e9)
}

/// One line for each part, dictation first.
fn page(firewall: &Firewall) -> Result<Value> {
    let (mut texts, mut buttons, mut choices) = (vec![], vec![], vec![]);
    let mut button = |id: &str, title: String| buttons.push(json!({ "id": id, "title": title }));
    let (dictation, calls) = (Dictation.check()?.0, Calls.check()?.0);
    // The user chose another speech model, which is not here yet.
    let changes = dictation == State::Ready && !Dictation.complete()?;
    let voice_changes = calls == State::Ready && !Calls.complete()?;
    let mut tone = "ok";
    let mut loads = |part: Part, what: &str, stop: &str| -> Result<String> {
        let (have, all) = (part.have()?, part.size()?);
        tone = "busy";
        if have >= all {
            return Ok(format!("Preparing {what}…"));
        }
        button(stop, "Stop".into());
        Ok(format!("Downloading {what}: {} of {} GB. You can close this page.", gb(have), gb(all)))
    };
    let title = |what: &str, size: u64, have: u64| match have {
        0 => format!("Download {what}, {} GB", gb(size)),
        _ => format!("Continue the download of {what}, {} of {} GB", gb(have), gb(size)),
    };
    texts.extend([Dictation.failure()?, Calls.failure()?].into_iter().filter(|failure| !failure.is_empty()));
    let failed = !texts.is_empty();
    match dictation {
        State::Downloading => texts.push(loads(Dictation, "the speech model", "stop")?),
        State::Ready => {
            texts.push(format!(
                "Dictation is ready. The speech model uses {} GB on this computer.",
                gb(used()?.file.size)
            ));
            if changes && Dictation.busy()? {
                texts.push(loads(Dictation, picked()?.name, "stop")?);
            }
        }
        // Our own check never says Unknown.
        State::Missing | State::Unknown => {
            texts.push(
                "Dictation turns speech into text on this computer, with the model Whisper large-v3. \
                 No recording leaves your computers."
                    .into(),
            );
        }
    }
    match calls {
        State::Downloading => texts.push(loads(Calls, "calls", "stop-calls")?),
        State::Ready if dictation == State::Ready => {
            texts.push(
                "Calls are ready. Outside your own network, a VPN such as Tailscale gives them the best sound."
                    .into(),
            );
            if voice_changes && Calls.busy()? {
                texts.push(loads(Calls, picked_voice()?.name, "stop-calls")?);
            }
        }
        _ => texts.push(
            "Calls: talk with any agent that has no voice of its own. The voice runs on this computer."
                .into(),
        ),
    }
    if dictation == State::Missing {
        button("download", title("dictation", Dictation.size()?, Dictation.have()?));
        let (size, have) = (Dictation.size()? + Calls.size()?, Dictation.have()? + Calls.have()?);
        button("calls", title("dictation and calls", size, have));
    }
    if dictation != State::Downloading {
        let options = SPEECH.iter().map(|model| {
            let size =
                if model.here() { String::new() } else { format!(", {} GB download", gb(model.file.size)) };
            (model.id, format!("{}{size}", model.name))
        });
        let mut note = picked()?.note.to_owned();
        if changes {
            note.push_str(&format!(" Not on this computer yet. {} is used until then.", used()?.name));
        }
        choices.push(choice("speech", "Speech model", &note, options, SPEECH[0].id, picked()?.id));
    }
    if dictation == State::Ready {
        if changes && !Dictation.busy()? {
            button("download", title(picked()?.name, Dictation.size()?, Dictation.have()?));
        }
        let times = TIMES.map(|(time, title)| (time.to_string(), title.to_owned()));
        let options = times.iter().map(|(time, title)| (&**time, title.clone()));
        let label = "Keep it in memory for";
        choices.push(choice("keep", label, "", options, &times[0].0, &keep()?.to_string()));
        match calls {
            State::Ready => {
                if voice_changes && !Calls.busy()? {
                    button("calls", title(picked_voice()?.name, Calls.size()?, Calls.have()?));
                }
                voice_choice(voice_changes, &mut choices)?;
                let voices = used_voice()?.voices;
                let options = voices.iter().map(|(id, name)| (*id, (*name).to_owned()));
                choices.push(choice("voice", "Voice", "", options, voices[0].0, voice_name()?));
                let options = SPEEDS.iter().map(|(id, name)| (*id, (*name).to_owned()));
                let (note, start) = ("From the next call on.", SPEEDS[START_SPEED].0);
                choices.push(choice("speed", "Speed of the voice", note, options, start, speed()?));
                let (line, asks) = firewall.line();
                if !line.is_empty() {
                    texts.push(line);
                }
                if asks {
                    button("direct", "Allow direct sound".into());
                }
                if !Calls.busy()? {
                    button("remove-calls", "Remove calls".into());
                }
            }
            State::Missing => {
                voice_choice(false, &mut choices)?;
                button("calls", title("calls", Calls.size()?, Calls.have()?));
                button("remove", "Remove dictation".into());
            }
            State::Downloading | State::Unknown => {}
        }
    }
    if failed {
        tone = "attention";
    } else if dictation == State::Missing {
        tone = "off";
    }
    let mut text = texts.join("\n\n");
    if !firewall.local {
        text = text.replace("this computer", "that computer");
    }
    Ok(json!({ "tone": tone, "text": text, "choices": choices, "buttons": buttons }))
}

fn voice_choice(changes: bool, choices: &mut Vec<Value>) -> Result<()> {
    let options = VOICES.iter().map(|model| {
        let size = model.files.iter().map(|one| one.size).sum();
        let size = if model.here() { String::new() } else { format!(", {} GB download", gb(size)) };
        (model.id, format!("{}{size}", model.name))
    });
    let mut note = picked_voice()?.note.to_owned();
    if changes {
        note.push_str(&format!(" Not on this computer yet. {} is used until then.", used_voice()?.name));
    }
    choices.push(choice("voice-model", "Voice model", &note, options, VOICES[0].id, picked_voice()?.id));
    Ok(())
}

/// One list of the page. `start` is what a user has who touches nothing.
fn choice<'a>(
    id: &str,
    label: &str,
    note: &str,
    options: impl Iterator<Item = (&'a str, String)>,
    start: &str,
    value: &str,
) -> Value {
    let option = |(id, title): (&str, String)| {
        let title = if id == start && id != value { format!("{title} (recommended)") } else { title };
        json!({ "id": id, "title": title })
    };
    let options: Vec<Value> = options.map(option).collect();
    let note = (!note.is_empty()).then_some(note);
    json!({ "id": id, "label": label, "note": note, "options": options, "value": value })
}

/// Outside the process group or the job of the page, which ends with the page.
fn start(what: &str, first: Part) -> Result<()> {
    for part in [Dictation, Calls] {
        if !part.busy()? {
            let _ = fs::remove_file(part.state("stop")?);
        }
    }
    let mut command = Command::new(std::env::current_exe()?);
    command.args(["download", what]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    // CREATE_NO_WINDOW and CREATE_BREAKAWAY_FROM_JOB, which the daemon's jobs allow.
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0900_0000);
    command.spawn()?;
    // Until it holds the lock, the page would offer the button again.
    for _ in 0..20 {
        if first.busy()? {
            break;
        }
        thread::sleep(LOOK / 10);
    }
    Ok(())
}

/// Dictation, or dictation and calls.
pub fn download(what: &str) -> Result<()> {
    for part in [Dictation, Calls] {
        let wanted = match part {
            Dictation => what == "dictation" || !part.ready()?,
            Calls => what == "calls",
        };
        if !wanted || part.complete()? {
            continue;
        }
        let Some(_alone) = part.lock()? else { return Ok(()) };
        let _ = fs::remove_file(part.state("failure")?);
        let fetched = fetch(part);
        if let Err(e) = &fetched {
            fs::write(part.state("failure")?, format!("{e:#}"))?;
        }
        if !fetched? {
            return Ok(());
        }
    }
    Ok(())
}

/// `false`: the user stopped it.
fn fetch(of: Part) -> Result<bool> {
    let voice = picked_voice()?;
    for one in of.files()? {
        if of.state("stop")?.exists() {
            return Ok(false);
        }
        if file(one.name)?.is_file() {
            continue;
        }
        if !fetch_file(of, one)? {
            return Ok(false);
        }
        if of == Dictation {
            // The first load on a computer can take 15 seconds or more, because it builds the program for the
            // GPU. Until then the model before this one goes on.
            Speech::load(part(one)?)?;
        }
        match one.inside {
            None => fs::rename(part(one)?, file(one.name)?)?,
            Some(inside) => unpack(one, inside)?,
        }
    }
    if of == Calls && !make_looking(voice, &mut Speech::load(path()?)?)? {
        return Ok(false);
    }
    leave_others()?;
    Ok(true)
}

/// macOS and Windows both have a tar that also reads zip files.
fn unpack(one: &File, inside: &str) -> Result<()> {
    let half = file(&format!("{}.half", one.name))?;
    let mut tar = Command::new("tar");
    tar.arg("-xOf").arg(part(one)?).arg(inside).stdin(Stdio::null()).stdout(fs::File::create(&half)?);
    // CREATE_NO_WINDOW
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut tar, 0x0800_0000);
    if !tar.status().context("tar does not start")?.success() {
        fs::remove_file(half)?;
        bail!("The download cannot be unpacked.");
    }
    fs::rename(half, file(one.name)?)?;
    Ok(fs::remove_file(part(one)?)?)
}

fn fetch_file(of: Part, one: &File) -> Result<bool> {
    let part = part(one)?;
    if fs::metadata(&part).map_or(0, |part| part.len()) < one.size {
        // macOS and Windows both have curl. It continues a part that is there.
        let mut curl = Command::new("curl")
            .args(["-fsSL", "--retry", "5", "--connect-timeout", "20", "-C", "-", "-o"])
            .arg(&part)
            .arg(one.url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("curl does not start")?;
        let ended = loop {
            if let Some(ended) = curl.try_wait()? {
                break ended;
            }
            if of.state("stop")?.exists() {
                curl.kill()?;
                curl.wait()?;
                return Ok(false);
            }
            thread::sleep(LOOK);
        };
        if !ended.success() {
            let mut why = String::new();
            curl.stderr.take().context("no stderr")?.read_to_string(&mut why)?;
            bail!("The download stopped: {}", why.trim());
        }
    }
    let mut hash = Sha256::new();
    io::copy(&mut fs::File::open(&part)?, &mut hash)?;
    if format!("{:x}", hash.finalize()) != one.sha256 {
        fs::remove_file(&part)?;
        bail!("The download was damaged. Please start it again.");
    }
    Ok(true)
}
