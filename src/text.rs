//! Writes down what Whisper hears in one window, piece by piece, as OpenAI's own code does it.

#[cfg(target_os = "macos")]
use crate::mlx::Whisper;
#[cfg(not(target_os = "macos"))]
use crate::whisper::Whisper;
use anyhow::{Context, Result};
use base64::Engine as _;
use std::{collections::HashMap, ops::Range};

// The special pieces of large-v3.
const END: i32 = 50_257;
const START: i32 = 50_258;
const LANGUAGES: Range<usize> = 50_259..50_359;
const TRANSCRIBE: i32 = 50_360;
const BEFORE: i32 = 50_362;
const NO_SPEECH: usize = 50_363;
/// With times, Whisper sometimes leaves out the first word.
const NO_TIMES: i32 = 50_364;
const SPACE: usize = 220;
/// Half of what the model can hold. The other half is for the hint.
const LONGEST: usize = 224;
/// With it, the longest text and the special pieces, the 448 places of the model are enough.
const LONGEST_HINT: usize = 200;

/// What a user speaks, as the place of its piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Language(usize);

impl Default for Language {
    fn default() -> Language {
        Language(LANGUAGES.start)
    }
}

impl Language {
    /// Whisper's code, for the languages in which the voice has words of its own.
    pub fn code(self) -> &'static str {
        match self.0 - LANGUAGES.start {
            0 => "en",
            9 => "tr",
            _ => "",
        }
    }
}

/// The text of the sound that `whisper` heard last.
pub fn write(whisper: &mut Whisper, pieces: &Pieces, hint: &[i32]) -> Result<(String, Language)> {
    let first = whisper.next(&[START], 0)?;
    let language = LANGUAGES.max_by(|a, b| first[*a].total_cmp(&first[*b])).unwrap_or(LANGUAGES.start);
    let silence = chance(&first, NO_SPEECH).exp();
    let start = [&[BEFORE], hint, &[START, i32::try_from(language)?, TRANSCRIBE, NO_TIMES]].concat();
    let mut text = vec![];
    // A text that repeats, or that the model doubts, is written again with more chance.
    for heat in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] {
        let sure;
        (text, sure) = attempt(whisper, &start, heat)?;
        if sure < -1.0 && silence > 0.6 {
            return Ok((String::new(), Language(language)));
        }
        if sure >= -1.0 && !repeats(&text) {
            break;
        }
    }
    Ok((pieces.text(&text), Language(language)))
}

/// The pieces, and how sure the model is: the mean logarithm of the chance of each.
fn attempt(whisper: &mut Whisper, start: &[i32], heat: f32) -> Result<(Vec<i32>, f32)> {
    let mut scores = whisper.next(start, 0)?;
    // It starts neither with a space nor with the end.
    scores[SPACE] = f32::NEG_INFINITY;
    scores[END as usize] = f32::NEG_INFINITY;
    let (mut text, mut sure, mut seed) = (vec![], 0.0, 1u64);
    loop {
        // Only text and the end.
        scores.truncate(END as usize + 1);
        let score = |i: usize, seed: &mut u64| match heat {
            0.0 => scores[i],
            // The greatest sum of a score and such a number is a draw by the chances.
            _ => scores[i] / heat - (-random(seed).ln()).ln(),
        };
        let mut best = (0, f32::NEG_INFINITY);
        for i in 0..scores.len() {
            let score = score(i, &mut seed);
            if score > best.1 {
                best = (i, score);
            }
        }
        sure += chance(&scores, best.0);
        let piece = i32::try_from(best.0)?;
        if piece == END || text.len() == LONGEST {
            let count = text.len() as f32 + 1.0;
            return Ok((text, sure / count));
        }
        text.push(piece);
        scores = whisper.next(&[piece], start.len() + text.len() - 1)?;
    }
}

/// The logarithm of the chance of one piece.
fn chance(scores: &[f32], piece: usize) -> f32 {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    scores[piece] - top - scores.iter().map(|score| (score - top).exp()).sum::<f32>().ln()
}

/// Between 0 and 1, by xorshift.
fn random(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    ((*seed >> 40) as f32 + 0.5) / (1u64 << 24) as f32
}

/// Whisper sometimes writes the same words until the end. The last 32 pieces then differ too little.
fn repeats(text: &[i32]) -> bool {
    let Some(last) = text.last_chunk::<32>() else { return false };
    let mut counts = HashMap::new();
    for piece in last {
        *counts.entry(piece).or_insert(0.0) += 1.0 / 32.0;
    }
    counts.values().map(|part: &f32| -part * part.ln()).sum::<f32>() < 2.4
}

/// The table of the bytes of each text piece, which OpenAI publishes with Whisper.
pub struct Pieces {
    bytes: Vec<Vec<u8>>,
    numbers: HashMap<Vec<u8>, i32>,
}

impl Pieces {
    pub fn new() -> Result<Pieces> {
        let mut bytes = vec![];
        for line in include_str!("multilingual.tiktoken").lines() {
            let (piece, _) = line.split_once(' ').context("a wrong line in the table of text pieces")?;
            bytes.push(base64::prelude::BASE64_STANDARD.decode(piece)?);
        }
        let numbers = (0..).zip(&bytes).map(|(number, piece)| (piece.clone(), number)).collect();
        Ok(Pieces { bytes, numbers })
    }

    fn text(&self, numbers: &[i32]) -> String {
        let bytes: Vec<u8> =
            numbers.iter().filter_map(|n| self.bytes.get(*n as usize)).flatten().copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Joins the two neighbours that come first in the table, until no two are in it.
    pub fn of(&self, text: &str) -> Vec<i32> {
        let mut parts: Vec<Vec<u8>> = text.bytes().map(|byte| vec![byte]).collect();
        let joined = |parts: &[Vec<u8>], at: usize| self.numbers.get(&parts[at..at + 2].concat()).copied();
        while let Some((_, at)) = (1..parts.len()).filter_map(|i| Some((joined(&parts, i - 1)?, i - 1))).min()
        {
            let next = parts.remove(at + 1);
            parts[at].extend(next);
        }
        parts.iter().filter_map(|part| self.numbers.get(part).copied()).collect()
    }
}

/// The names of the chat that a speech model cannot know, and the hint for the next recording.
pub struct Hint {
    pub pieces: Vec<i32>,
    names: Vec<String>,
}

/// More terms in a hint make the other words worse.
const MOST_TERMS: usize = 50;

/// The fixed hint, then the terms of the chat, the most important last, because the end of a hint counts most.
/// First come those that are no single piece of Whisper, such as names, then the ones that came often and late.
pub fn hint<'a>(pieces: &Pieces, fixed: &str, chat: impl DoubleEndedIterator<Item = &'a str>) -> Hint {
    let mut found: Vec<(String, usize)> = vec![];
    for term in chat.rev().flat_map(|text| terms(text).into_iter().rev()) {
        match found.iter_mut().find(|(old, _)| old.to_lowercase() == term.to_lowercase()) {
            Some((_, times)) => *times += 1,
            None => found.push((term, 1)),
        }
    }
    let odd = |term: &str| pieces.of(&format!(" {term}")).len() > 1;
    let names = found.iter().filter(|(term, _)| odd(term)).map(|(term, _)| term.clone()).collect();
    // The sort keeps the newest first among equals.
    found.sort_by_key(|(term, times)| std::cmp::Reverse((odd(term), *times)));
    let (mut hint, mut size) = (vec![], 0);
    for (term, _) in found.into_iter().take(MOST_TERMS) {
        let next = pieces.of(&format!(" {term}{}", if hint.is_empty() { '.' } else { ',' }));
        size += next.len();
        if size > LONGEST_HINT {
            break;
        }
        hint.push(next);
    }
    let fixed = pieces.of(&format!(" {fixed}"));
    let fixed = if size + fixed.len() > LONGEST_HINT { vec![] } else { fixed };
    Hint { pieces: [fixed, hint.into_iter().rev().flatten().collect()].concat(), names }
}

impl Hint {
    /// Writes a word that is almost a name of the chat as that name, such as "herder" for "herdr". A word that
    /// the chat has too, and one that Whisper knows as a whole, stays.
    pub fn repair(&self, pieces: &Pieces, text: &str) -> String {
        let right = |word: &str| {
            let stem = word.trim_start_matches(|c: char| !c.is_alphanumeric());
            let stem = stem.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
            let lower = stem.to_lowercase();
            if lower.chars().count() < 5 || self.names.iter().any(|name| name.to_lowercase() == lower) {
                return word.to_owned();
            }
            let mut near = self.names.iter().filter(|name| {
                let name = name.to_lowercase();
                name.chars().count() >= 5
                    && name.chars().next() == lower.chars().next()
                    && far(&name, &lower) == 1
            });
            match (near.next(), near.next()) {
                (Some(name), None) if pieces.of(&format!(" {lower}")).len() > 1 => {
                    word.replacen(stem, name, 1)
                }
                _ => word.to_owned(),
            }
        };
        text.split(' ').map(right).collect::<Vec<_>>().join(" ")
    }
}

/// How many letters differ, are missing or are too many.
fn far(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut before = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let next = (before + usize::from(x != *y)).min(row[j] + 1).min(row[j + 1] + 1);
            before = std::mem::replace(&mut row[j + 1], next);
        }
    }
    row[b.len()]
}

/// What a speech model writes wrong: `code`, names inside a sentence, and English words in a Turkish one, which
/// have an apostrophe before their ending or a letter that Turkish does not have.
fn terms(text: &str) -> Vec<String> {
    let mut terms = vec![];
    // Every second part is a block of code.
    for line in text.split("```").step_by(2).flat_map(str::lines) {
        let turkish = line.contains(['ç', 'ğ', 'ı', 'ö', 'ş', 'ü', 'Ç', 'Ğ', 'İ', 'Ö', 'Ş', 'Ü']);
        let mut starts = true;
        for word in line.split_whitespace() {
            let code = word.contains('`');
            let end = word.ends_with(['.', '!', '?', ':', '|']);
            let word = word.trim_matches(|c: char| !c.is_alphanumeric());
            let (stem, ending) = word.split_once(['\'', '’', '`']).unwrap_or((word, ""));
            let ending = ending.trim_start_matches(['\'', '’']);
            let english = matches!(ending, "" | "s" | "t" | "d" | "m" | "ll" | "re" | "ve");
            let name = !starts && stem.starts_with(char::is_uppercase);
            let foreign = turkish && stem.contains(['q', 'w', 'x', 'Q', 'W', 'X']);
            let stem = stem.rsplit(['/', '\\']).next().unwrap_or(stem);
            // Longer ones and those that begin with a number are ids, which nobody says.
            if (code || name || foreign || !english)
                && (2..=30).contains(&stem.chars().count())
                && stem.starts_with(char::is_alphabetic)
            {
                terms.push(stem.to_owned());
            }
            starts = end || word.is_empty();
        }
    }
    terms
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_becomes_the_pieces_of_openai() {
        let pieces = Pieces::new().unwrap();
        let text = " Agent'a yaz: component'in state'ini değiştir, pull request aç, branch'i merge et";
        let of_openai = [
            27174, 6, 64, 20819, 25, 6542, 6, 259, 1785, 6, 3812, 30435, 24000, 11, 2235, 5308, 12930, 11,
            9819, 6, 72, 22183, 1030,
        ];
        assert_eq!(pieces.of(text), of_openai);
        assert_eq!(pieces.text(&of_openai), text);
    }

    #[test]
    fn the_hint_has_the_terms_of_the_chat() {
        let pieces = Pieces::new().unwrap();
        let chat = [
            "Dünkü branch'i Deniz'e sor.",
            "## Done\n\nIt's in `src/Sidebar.tsx`, see Redux.\n```\nlet Secret = 1;\n```\n- Branch'te workflow güncel.",
        ];
        let found = hint(&pieces, "Fixed.", chat.into_iter());
        assert_eq!(pieces.text(&found.pieces), " Fixed. workflow, Branch, Deniz, Sidebar.tsx, Redux.");
        let long = (0..500).map(|i| format!("x Name{i}")).collect::<Vec<_>>().join(" ");
        let long = hint(&pieces, "Fixed.", [long.as_str()].into_iter());
        assert!(long.pieces.len() <= LONGEST_HINT && pieces.text(&long.pieces).ends_with(" Name499."));
    }

    #[test]
    fn a_word_that_is_almost_a_name_becomes_it() {
        let pieces = Pieces::new().unwrap();
        let hint = hint(&pieces, "Fixed.", ["`herdr` ve `plimvork`, `status` ne?"].into_iter());
        let text = hint.repair(&pieces, "Herdır'ı aç, plimvorg'e bak, statü ve herkes kalsın.");
        assert_eq!(text, "herdr'ı aç, plimvork'e bak, statü ve herkes kalsın.");
    }
}
