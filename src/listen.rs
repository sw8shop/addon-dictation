//! Finds in the sound of a call what the user says, and when it is time to answer.

/// The voice detection gives one chance for each step of 512 samples at 16 kHz.
pub const STEP: usize = 512;

const fn steps(ms: usize) -> usize {
    ms * 16 / STEP
}

/// From here it is speech, when the agent is quiet. A click is shorter.
const VOICE: usize = steps(200);
/// From here it is speech also while the agent speaks. A cough or an "mhm" is shorter.
const OVER: usize = steps(500);
/// What a voice starts with is soft, so the text gets some sound from before.
const BEFORE: usize = steps(400);
/// Speech has shorter holes than this.
const HOLE: usize = steps(130);
/// A pause that is worth the question if the user has finished.
const PAUSE: usize = steps(260);
/// Longer than the pauses in which people look for a word.
const LONGEST: usize = steps(2500);
/// Who goes on this soon after the end had only paused.
const AGAIN: usize = steps(3000);

#[derive(Debug, PartialEq)]
pub enum Heard {
    /// The user speaks.
    Voice,
    /// The user has finished. With `more` this goes on from the sound before.
    End { sound: Vec<f32>, more: bool },
}

#[derive(Default)]
pub struct Listener {
    sound: Vec<f32>,
    speaking: bool,
    voice: usize,
    quiet: usize,
    more: bool,
    /// Steps since the last word before.
    ended: Option<usize>,
}

impl Listener {
    /// One step of sound with its chance for a voice. `over`: the agent speaks now. `finished` says if the sound
    /// ends as a whole thought.
    pub fn step(
        &mut self,
        sound: &[f32],
        chance: f32,
        over: bool,
        finished: impl FnOnce(&[f32]) -> bool,
    ) -> Option<Heard> {
        self.sound.extend(sound);
        self.ended = self.ended.map(|steps| steps + 1);
        if chance > 0.5 {
            self.voice += 1;
            self.quiet = 0;
        } else {
            self.quiet += 1;
        }
        if self.speaking {
            if self.quiet != LONGEST && !(self.quiet == PAUSE && finished(&self.sound)) {
                return None;
            }
            let (sound, more) = (std::mem::take(&mut self.sound), self.more);
            *self = Listener { ended: Some(self.quiet), ..Listener::default() };
            return Some(Heard::End { sound, more });
        }
        if self.voice >= if over { OVER } else { VOICE } {
            self.speaking = true;
            self.more = self.ended.is_some_and(|steps| steps < AGAIN + self.voice);
            return Some(Heard::Voice);
        }
        if self.quiet >= HOLE {
            self.voice = 0;
        }
        let keep = (BEFORE + OVER + HOLE) * STEP;
        self.sound.drain(..self.sound.len().saturating_sub(keep));
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Voice and silence in turns, in milliseconds.
    fn heard(parts: &[usize], over: bool, finished: bool) -> Vec<(usize, Heard)> {
        let (mut listener, mut all, mut now) = (Listener::default(), vec![], 0);
        for (i, ms) in parts.iter().enumerate() {
            for _ in 0..steps(*ms) {
                now += STEP / 16;
                let chance = if i % 2 == 0 { 0.9 } else { 0.1 };
                all.extend(listener.step(&[0.0; STEP], chance, over, |_| finished).map(|heard| (now, heard)));
            }
        }
        all
    }

    fn ends(parts: &[usize], finished: bool) -> Vec<(usize, bool)> {
        let end = |(_, heard)| match heard {
            Heard::End { sound, more } => Some((sound.len() / 16, more)),
            _ => None,
        };
        heard(parts, false, finished).into_iter().filter_map(end).collect()
    }

    #[test]
    fn a_pause_is_not_the_end() {
        // Heard as a pause: one message, with the pause of 2 seconds in it.
        let whole = ends(&[1500, 2000, 1500, 3000], false);
        assert!(whole.len() == 1 && whole[0].0 > 5000 && !whole[0].1);
        // Heard as the end by mistake: the second part goes on from the first.
        let more = |parts: &[usize]| ends(parts, true).iter().map(|end| end.1).collect::<Vec<_>>();
        assert_eq!(more(&[1500, 2000, 1500, 3000]), [false, true]);
        // A new sentence after a longer time stands alone.
        assert_eq!(more(&[1500, 4000, 1500, 3000]), [false, false]);
        assert!(more(&[100, 3000]).is_empty());
    }

    #[test]
    fn the_agent_is_quiet_when_the_user_speaks() {
        let all = heard(&[1500, 3000], true, true);
        assert!(all[0].1 == Heard::Voice && all[0].0 <= 520);
        // An "mhm" does not stop it.
        assert!(heard(&[200, 100, 200, 2000], true, true).is_empty());
    }
}
