//! Turns recordings into text with a speech model that runs in this program, and gives agents a voice in calls,
//! with a second model in a program beside it. The daemon calls `check`, `run` and `setup`. The sound of a call
//! goes only to the client of the user. The only other use of the network is the download of the models, after
//! the user's click.

mod call;
mod listen;
#[cfg(target_os = "macos")]
mod mlx;
mod model;
mod peer;
mod play;
mod speech;
mod spoken;
mod supertonic;
mod text;
mod turn;
#[cfg(not(target_os = "macos"))]
mod whisper;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use speech::Speech;
use std::{
    io::{self, BufRead, Write},
    sync::mpsc,
    thread,
};
use sw8_contract::{
    dictation::{Done, Recorded, Said},
    voice::{In, Out},
};
use text::Language;

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("check") => say(&model::check()?),
        Some("run") => run(),
        Some("setup") => model::setup(),
        Some("download") => model::download(std::env::args().nth(2).as_deref().unwrap_or_default()),
        Some("supertonic") => {
            supertonic::run(&std::env::args_os().skip(2).map(Into::into).collect::<Vec<_>>())
        }
        _ => bail!("usage: sw8shop-dictation check|run|setup"),
    }
}

fn say(line: &impl Serialize) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string(line)?)?;
    Ok(out.flush()?)
}

/// The text of a file in notes/prompts, without the part that explains it.
fn prompt(file: &'static str) -> &'static str {
    file.split_once("<!-- prompt -->").map_or("", |(_, text)| text.trim())
}

fn lines() -> mpsc::Receiver<io::Result<String>> {
    let (sender, lines) = mpsc::channel();
    thread::spawn(move || io::stdin().lock().lines().try_for_each(|line| sender.send(line)));
    lines
}

type Heard = Box<dyn FnOnce(Result<(String, Language)>) + Send>;

/// Work for the speech model, which is there once and does one after the other.
pub enum Job {
    Recorded(Recorded),
    /// A part of a call. `done` gets the text and its language.
    Heard {
        sound: Vec<f32>,
        chat: Vec<Said>,
        done: Heard,
    },
}

/// Until the daemon closes the input or ends the program, which it does some time after the last use, to free the
/// memory of the models.
fn run() -> Result<()> {
    model::leave_others()?;
    let (jobs, work) = mpsc::channel();
    thread::spawn(move || write_down(&work).inspect_err(fail));
    let (calls, events) = mpsc::channel();
    let (back, to) = (calls.clone(), jobs.clone());
    thread::spawn(move || call::run(&events, &back, &to).inspect_err(fail));
    for line in io::stdin().lines() {
        match serde_json::from_str(&line?).context("a wrong line")? {
            In::Recorded(recorded) => jobs.send(Job::Recorded(recorded)).ok().context("no speech model")?,
            In::Other => {}
            line => calls.send(call::Event::Line(line)).ok().context("no calls")?,
        }
    }
    Ok(())
}

/// The daemon starts the program again for the next use.
fn fail(error: &anyhow::Error) {
    eprintln!("{error:#}");
    std::process::exit(1);
}

fn write_down(work: &mpsc::Receiver<Job>) -> Result<()> {
    // The daemon starts this at the first recording, or when a user starts to record. An error comes back with
    // the recording.
    let mut speech = Speech::load(model::path()?).ok();
    for job in work {
        // The user can have chosen another model since then.
        let path = model::path()?;
        speech = speech.filter(|speech| speech.model == path);
        if speech.is_none() {
            speech = Speech::load(path).ok();
        }
        let model = speech.as_mut().context("The speech model does not load on this computer");
        match job {
            Job::Recorded(Recorded { id, path, chat }) => {
                let (text, error) = match model.and_then(|speech| speech.text(&path, &chat)) {
                    Ok(text) => (Some(text), None),
                    Err(e) => (None, Some(format!("{e:#}"))),
                };
                say(&Out::Done(Done { id, text, error, keep: Some(model::keep()?) }))?;
            }
            Job::Heard { sound, chat, done } => done(model.and_then(|speech| speech.heard(&sound, &chat))),
        }
    }
    Ok(())
}
