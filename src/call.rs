//! A call with an agent that has no voice of its own: the sound of the user becomes messages, and what the agent
//! writes is spoken sentence by sentence.

use crate::listen::{Heard, Listener, STEP};
use crate::{
    Job, model,
    peer::Peer,
    play::{Player, Voice},
    prompt, say, speech,
    spoken::Sentences,
    text::Language,
    turn::Turn as Ending,
};
use anyhow::{Context, Result};
use std::{
    collections::{HashSet, VecDeque},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use sw8_contract::{
    dictation::{Said, Writer},
    voice::{In, Out, Turn},
};
use uuid::Uuid;

/// An answer that is not there by then gets one short word, so that the user knows that they were heard.
const SOON: Duration = Duration::from_secs(2);
/// The agent uses a tool or asks something, and no text follows its last sentence.
const STILL: Duration = Duration::from_millis(300);
const TICK: Duration = Duration::from_millis(100);
/// As many messages as sw8shop gives with a recording.
const CHAT: usize = 20;
/// The voice detection needs some sound before, and looks again at each third step.
const LOOK_BACK: usize = 48 * STEP;
const LOOK_EACH: usize = 3;

pub enum Event {
    Line(In),
    /// From the ears of the call with this id.
    Heard(Uuid, Heard),
    Text {
        call: Uuid,
        text: Result<(String, Language)>,
        more: bool,
    },
    Failed(Uuid, String),
}

struct Call {
    id: Uuid,
    talk: Talk,
    voice: Voice,
    /// Its end closes the connection.
    _peer: Peer,
    ears: mpsc::Sender<Vec<f32>>,
}

/// Until sw8shop ends the program. One call at a time, the newest.
pub fn run(
    events: &mpsc::Receiver<Event>,
    back: &mpsc::Sender<Event>,
    jobs: &mpsc::Sender<Job>,
) -> Result<()> {
    let mut call: Option<Call> = None;
    loop {
        let event = match call {
            Some(_) => events.recv_timeout(TICK),
            None => events.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected),
        };
        let failed = match event {
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Ok(Event::Line(In::CallStart { id, offer, socket, addresses, chat })) => {
                let again = call.take().filter(|call| call.id == id);
                let begin = || -> Result<(String, Call)> {
                    let (voice, talk, ears) = match again {
                        Some(call) => (call.voice, call.talk, call.ears),
                        None => {
                            let voice = model::voice()?;
                            let ears = listen(id, voice.player.clone(), back.clone());
                            (voice, Talk::new(chat), ears)
                        }
                    };
                    let (answer, peer) =
                        Peer::start(&offer, &socket, &addresses, voice.player.clone(), ears.clone())?;
                    Ok((answer, Call { id, talk, voice, _peer: peer, ears }))
                };
                let (answer, problem) = match begin() {
                    Ok((answer, new)) => {
                        call = Some(new);
                        (Some(answer), None)
                    }
                    Err(e) => (None, Some(format!("{e:#}"))),
                };
                let spoken = Some(prompt(include_str!("../notes/prompts/call.md")).into());
                let written = Some(prompt(include_str!("../notes/prompts/call-ended.md")).into());
                say(&Out::CallAnswer { id, answer, problem, spoken, written })?;
                None
            }
            Ok(Event::Line(In::CallEnd { id })) => {
                call = call.filter(|call| call.id != id);
                None
            }
            Ok(Event::Failed(id, reason)) => Some((id, reason)),
            Ok(event) => match &mut call {
                Some(call) => call.event(event, back, jobs).err().map(|e| (call.id, format!("{e:#}"))),
                None => None,
            },
        };
        let failed = failed.or_else(|| {
            let call = call.as_mut()?;
            let next = call.talk.tick(Instant::now());
            let done = match call.voice.ended() {
                true => Err(anyhow::anyhow!("The voice stopped. Call again.")),
                false => call.act(next),
            };
            done.err().map(|e| (call.id, format!("{e:#}")))
        });
        if let Some((id, reason)) = failed
            && call.as_ref().is_some_and(|call| call.id == id)
        {
            call = None;
            say(&Out::CallFailed { id, reason })?;
        }
    }
}

impl Call {
    fn event(&mut self, event: Event, back: &mpsc::Sender<Event>, jobs: &mpsc::Sender<Job>) -> Result<()> {
        let id = self.id;
        let next = match event {
            Event::Heard(call, Heard::Voice) if call == id => {
                self.talk.voice(self.voice.player.speaks(), self.voice.player.heard())
            }
            Event::Heard(call, Heard::End { sound, more }) if call == id => {
                self.talk.ended();
                let (back, chat) = (back.clone(), self.talk.chat.iter().cloned().collect());
                let done = Box::new(move |text| {
                    let _ = back.send(Event::Text { call: id, text, more });
                });
                jobs.send(Job::Heard { sound, chat, done }).ok().context("The speech model is gone")?;
                vec![]
            }
            Event::Text { call, text, more } if call == id => {
                let (text, language) = text?;
                self.talk.text(text, language, more, Instant::now())
            }
            Event::Line(In::CallText { id: call, turn, text }) if call == id => self.talk.wrote(turn, &text),
            Event::Line(In::CallTurn { id: call, turn, state, error }) if call == id => {
                self.talk.turn(turn, state, error)
            }
            Event::Line(In::CallWaits { id: call, question }) if call == id => self.talk.waits(question),
            _ => vec![],
        };
        self.act(next)
    }

    fn act(&mut self, all: Vec<Do>) -> Result<()> {
        let id = self.id;
        for one in all {
            match one {
                Do::Say(sentence) => self.voice.say(&sentence, self.talk.language.code())?,
                Do::Look => self.voice.play(&model::looking(self.talk.language)?),
                Do::Stop => self.voice.stop()?,
                Do::Said { text, note } => {
                    self.voice.forget();
                    say(&Out::CallSaid { id, text, note })?;
                }
                Do::More { text, both, note } => {
                    self.voice.forget();
                    say(&Out::CallMore { id, text, both, note })?;
                }
            }
        }
        Ok(())
    }
}

fn interrupted(heard: Option<String>) -> String {
    let all = prompt(include_str!("../notes/prompts/call-interrupted.md"));
    let (some, none) = all.split_once("<!-- prompt: nothing heard -->").unwrap_or((all, all));
    heard.map_or_else(|| none.trim().into(), |heard| some.trim().replace("{sentence}", &heard))
}

/// Hears the user until the call and its connection are gone.
fn listen(call: Uuid, player: Player, back: mpsc::Sender<Event>) -> mpsc::Sender<Vec<f32>> {
    let (ears, sounds) = mpsc::channel::<Vec<f32>>();
    thread::spawn(move || {
        let failed = (|| -> Result<()> {
            let ending =
                Ending::load(&model::ending()?).context("The model for the end of speech does not load")?;
            let mut detection = speech::voice_detection()?;
            let mut listener = Listener::default();
            let (mut before, mut new) = (vec![0.0; LOOK_BACK], vec![]);
            while let Ok(sound) = sounds.recv() {
                new.extend(sound);
                if new.len() < LOOK_EACH * STEP {
                    continue;
                }
                let steps: Vec<f32> = new.drain(..LOOK_EACH * STEP).collect();
                before.drain(..steps.len());
                before.extend(&steps);
                detection.detect_speech(&before).context("The voice detection failed")?;
                let chances = detection.probabilities();
                let chances = chances[chances.len() - LOOK_EACH..].to_vec();
                for (step, chance) in steps.chunks(STEP).zip(chances) {
                    let over = player.speaks();
                    let finished = |sound: &[f32]| ending.finished(sound).is_ok_and(|sure| sure > 0.5);
                    if let Some(heard) = listener.step(step, chance, over, finished)
                        && back.send(Event::Heard(call, heard)).is_err()
                    {
                        return Ok(());
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = failed {
            let _ = back.send(Event::Failed(call, format!("{e:#}")));
        }
    });
    ears
}

#[derive(Clone, Debug, PartialEq)]
enum Do {
    Say(String),
    Look,
    Stop,
    Said { text: String, note: Option<String> },
    More { text: String, both: String, note: Option<String> },
}

/// Who says what and when, without any sound.
struct Talk {
    chat: VecDeque<Said>,
    language: Language,
    /// The newest turn of the agent, and the last one that the user does not want to hear any more.
    turn: u64,
    dropped: Option<u64>,
    sentences: Sentences,
    /// When the text counts as still.
    still: Option<Instant>,
    answer: String,
    /// The user speaks now.
    speaking: bool,
    /// Parts of the user's speech that are not text yet.
    writing: usize,
    /// Text that waits, because the user goes on, and if it goes on itself from `said`.
    kept: Option<(String, bool)>,
    said: String,
    note: Option<String>,
    /// When the short word is due.
    look: Option<Instant>,
    asked: HashSet<String>,
    /// The user hears of a question when they have finished.
    ask: bool,
}

impl Talk {
    fn new(chat: Vec<Said>) -> Talk {
        Talk {
            chat: chat.into(),
            language: Language::default(),
            turn: 0,
            dropped: None,
            sentences: Sentences::default(),
            still: None,
            answer: String::new(),
            speaking: false,
            writing: 0,
            kept: None,
            said: String::new(),
            note: None,
            look: None,
            asked: HashSet::new(),
            ask: false,
        }
    }

    fn voice(&mut self, over: bool, heard: Option<String>) -> Vec<Do> {
        self.speaking = true;
        self.look = None;
        self.dropped = Some(self.turn);
        if !over {
            return vec![];
        }
        self.note = Some(interrupted(heard));
        vec![Do::Stop]
    }

    fn ended(&mut self) {
        self.speaking = false;
        self.writing += 1;
    }

    fn text(&mut self, text: String, language: Language, more: bool, now: Instant) -> Vec<Do> {
        self.writing -= 1;
        if !text.is_empty() {
            self.language = language;
            self.kept = Some(match self.kept.take() {
                Some((before, more)) => (join(&before, &text), more),
                None => (text, more),
            });
        }
        if self.speaking || self.writing > 0 {
            return vec![];
        }
        let mut all = vec![];
        if let Some((text, more)) = self.kept.take() {
            let note = self.note.take();
            self.dropped = Some(self.turn);
            self.look = Some(now + SOON);
            if more && !self.said.is_empty() {
                self.said = join(&self.said, &text);
                self.chat.pop_back_if(|said| said.from == Writer::User);
                all.push(Do::More { text, both: self.said.clone(), note });
            } else {
                self.said.clone_from(&text);
                all.push(Do::Said { text, note });
            }
            self.wrote_down(Writer::User, self.said.clone());
        } else {
            // It was noise, so the agent goes on.
            self.dropped = None;
            self.note = None;
        }
        if std::mem::take(&mut self.ask) {
            all.push(self.question());
        }
        all
    }

    fn wrote(&mut self, turn: u64, text: &str) -> Vec<Do> {
        self.newer(turn);
        // The rest of an answer that the user talked over.
        if turn < self.turn {
            return vec![];
        }
        self.answer.push_str(text);
        self.still = Some(Instant::now() + STILL);
        let whole = self.sentences.push(text);
        self.say(turn, whole)
    }

    fn turn(&mut self, turn: u64, state: Turn, error: Option<String>) -> Vec<Do> {
        self.newer(turn);
        if state == Turn::Working || turn < self.turn {
            return vec![];
        }
        let mut whole: Vec<String> = self.sentences.finish().into_iter().collect();
        if !self.answer.is_empty() {
            let answer = std::mem::take(&mut self.answer);
            self.wrote_down(Writer::Agent, answer);
        }
        if state == Turn::Failed {
            let failed = match self.language.code() {
                "tr" => "Bir hata oldu.",
                _ => "Something went wrong.",
            };
            whole.push(failed.into());
            whole.extend(error);
        }
        if self.dropped.is_none_or(|dropped| turn > dropped) {
            self.look = None;
        }
        self.say(turn, whole)
    }

    fn waits(&mut self, question: String) -> Vec<Do> {
        if !self.asked.insert(question) {
            return vec![];
        }
        self.look = None;
        // What the agent wrote before it asks comes first.
        let whole = self.sentences.finish().into_iter().collect();
        let mut all = self.say(self.turn, whole);
        self.ask = self.speaking || self.writing > 0;
        if !self.ask {
            all.push(self.question());
        }
        all
    }

    fn tick(&mut self, now: Instant) -> Vec<Do> {
        if self.still.take_if(|still| *still <= now).is_some() {
            let whole = self.sentences.still().into_iter().collect();
            return self.say(self.turn, whole);
        }
        self.look.take_if(|look| *look <= now).map(|_| Do::Look).into_iter().collect()
    }

    fn question(&self) -> Do {
        Do::Say(match self.language.code() {
            "tr" => "Uygulamada cevabını bekleyen bir soru var.".into(),
            _ => "A question is waiting for your answer in the app.".into(),
        })
    }

    fn newer(&mut self, turn: u64) {
        if turn > self.turn {
            self.turn = turn;
            self.sentences = Sentences::default();
            self.answer.clear();
        }
    }

    fn say(&mut self, turn: u64, whole: Vec<String>) -> Vec<Do> {
        if turn < self.turn || self.dropped.is_some_and(|dropped| turn <= dropped) || whole.is_empty() {
            return vec![];
        }
        self.look = None;
        whole.into_iter().map(Do::Say).collect()
    }

    fn wrote_down(&mut self, from: Writer, text: String) {
        self.chat.push_back(Said { from, text });
        if self.chat.len() > CHAT {
            self.chat.pop_front();
        }
    }
}

/// Two parts of one sentence. The speech model ended the first one with a mark.
fn join(first: &str, second: &str) -> String {
    format!("{} {second}", first.trim_end_matches(['.', '…', ' ']))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(talk: &mut Talk, text: &str, more: bool) -> Vec<Do> {
        talk.ended();
        talk.text(text.into(), Language::default(), more, Instant::now())
    }

    fn said(text: &str, note: Option<&str>) -> Vec<Do> {
        vec![Do::Said { text: text.into(), note: note.map(Into::into) }]
    }

    fn says(text: &str) -> Vec<Do> {
        vec![Do::Say(text.into())]
    }

    #[test]
    fn a_pause_in_a_sentence_makes_one_message() {
        let mut talk = Talk::new(vec![]);
        assert_eq!(heard(&mut talk, "Run the tests.", false), said("Run the tests.", None));
        // The first part is a message already, and the agent answers it.
        talk.wrote(1, "I run ");
        assert!(talk.voice(false, None).is_empty());
        assert!(talk.wrote(1, "them all. ").is_empty());
        let more =
            |text: &str, both: &str| vec![Do::More { text: text.into(), both: both.into(), note: None }];
        assert_eq!(heard(&mut talk, "in core.", true), more("in core.", "Run the tests in core."));
        assert!(talk.wrote(1, "Done. ").is_empty());
        assert_eq!(talk.wrote(2, "Then only in core. "), says("Then only in core."));

        // The first part is still on its way to text when the user goes on.
        talk.voice(false, None);
        talk.ended();
        talk.voice(false, None);
        assert!(talk.text("And push.".into(), Language::default(), false, Instant::now()).is_empty());
        assert_eq!(heard(&mut talk, "to main.", true), said("And push to main.", None));
    }

    #[test]
    fn talking_over_the_agent_drops_the_rest() {
        let mut talk = Talk::new(vec![]);
        heard(&mut talk, "How is it?", false);
        assert_eq!(talk.wrote(1, "All is well here. The build"), says("All is well here."));
        assert_eq!(talk.voice(true, Some("All is well here.".into())), [Do::Stop]);
        assert!(talk.wrote(1, " took 2 s. ").is_empty());
        let note = "The user interrupted you. The last sentence they heard was: \"All is well here.\"";
        assert_eq!(heard(&mut talk, "Stop.", false), said("Stop.", Some(note)));
        assert!(talk.turn(1, Turn::Done, None).is_empty());
        assert_eq!(talk.wrote(2, "Stopped"), []);
        assert_eq!(talk.wrote(1, " And the old rest. "), []);
        assert_eq!(talk.turn(2, Turn::Done, None), says("Stopped"));
        // A noise is no message, and the agent goes on.
        assert_eq!(talk.voice(true, None), [Do::Stop]);
        assert!(heard(&mut talk, "", false).is_empty());
        assert_eq!(talk.wrote(2, "It comes late now. "), says("It comes late now."));
    }

    #[test]
    fn a_sentence_before_a_tool_or_a_question_does_not_wait() {
        let mut talk = Talk::new(vec![]);
        heard(&mut talk, "Build it.", false);
        let later = Instant::now() + STILL * 2;
        assert_eq!(talk.wrote(1, "I look at"), []);
        assert_eq!(talk.tick(later), []);
        assert_eq!(talk.wrote(1, " it."), []);
        assert_eq!(talk.tick(later), says("I look at it."));
        assert_eq!(talk.wrote(1, "\n\nOne question."), []);
        assert_eq!(talk.waits("a".into()), [says("One question."), vec![talk.question()]].concat());
    }

    #[test]
    fn one_short_word_and_each_question_once() {
        let mut talk = Talk::new(vec![]);
        heard(&mut talk, "Build it.", false);
        assert!(talk.tick(Instant::now()).is_empty());
        let later = Instant::now() + SOON;
        assert_eq!(talk.tick(later), [Do::Look]);
        assert!(talk.tick(later + SOON).is_empty());
        assert_eq!(talk.waits("1".into()).len(), 1);
        assert!(talk.waits("1".into()).is_empty());
        // Not while the user speaks.
        talk.voice(true, None);
        assert!(talk.waits("2".into()).is_empty());
        assert_eq!(heard(&mut talk, "Yes.", false).len(), 2);
        assert_eq!(talk.turn(2, Turn::Failed, Some("No network.".into())).len(), 2);
    }
}
