//! Turns what an agent writes into sentences for the voice, which misreads digits, file names and Markdown.

/// The voice often misreads a sentence of so few words, so it speaks it together with the next one.
const SHORT: usize = 3;

/// Cuts a text that still grows into sentences, and leaves out blocks of code.
#[derive(Default)]
pub struct Sentences {
    rest: String,
    code: bool,
    /// Waits for the next sentence.
    short: String,
}

impl Sentences {
    /// The sentences that are whole now.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.rest.push_str(text);
        let mut whole = Vec::new();
        while let Some(end) = self.end() {
            let sentence: String = self.rest.drain(..end).collect();
            self.keep(&sentence, &mut whole);
            if let Some(last) = whole.pop_if(|last| last.split_whitespace().count() <= SHORT) {
                self.short = last;
            }
        }
        whole
    }

    /// A sentence with its mark at the end of the text, when nothing has come after it for a while.
    pub fn still(&mut self) -> Option<String> {
        let marked = self.rest.trim_end().ends_with(['.', '!', '?', '…', ':']);
        let short = self.rest.trim().is_empty() && !self.short.is_empty();
        if self.code || !(marked || short) { None } else { self.finish() }
    }

    /// The last sentence, which may have no mark at its end.
    pub fn finish(&mut self) -> Option<String> {
        let mut last = Vec::new();
        let rest = std::mem::take(&mut self.rest);
        self.keep(&rest, &mut last);
        self.code = false;
        let short = std::mem::take(&mut self.short);
        last.pop().or(Some(short).filter(|short| !short.is_empty()))
    }

    fn keep(&mut self, sentence: &str, whole: &mut Vec<String>) {
        if sentence.trim_start().starts_with("```") {
            self.code = !self.code;
        } else if !self.code && sentence.chars().any(char::is_alphanumeric) {
            let short = std::mem::take(&mut self.short);
            let gap = match short.chars().last() {
                None => "",
                Some(end) if end.is_alphanumeric() => ". ",
                Some(_) => " ",
            };
            whole.push(format!("{short}{gap}{}", sentence.trim()));
        }
    }

    fn end(&self) -> Option<usize> {
        let line = self.rest.find('\n').map(|i| i + 1);
        let start = self.rest.trim_start();
        // A fence ends only with its line. One or two backticks can still become one.
        if self.code || start.starts_with("```") || !start.is_empty() && "```".starts_with(start) {
            return line;
        }
        let mut before = ' ';
        for (i, c) in self.rest.char_indices() {
            let after = i + c.len_utf8();
            let next = self.rest[after..].chars().next();
            if c == '\n' {
                return Some(after);
            }
            // "3. " starts a point of a list or names a third one.
            let mark = matches!(c, '!' | '?' | '…') || c == '.' && !before.is_ascii_digit();
            if mark && next.is_some_and(char::is_whitespace) {
                return Some(after);
            }
            before = c;
        }
        None
    }
}

/// One sentence as words. The language is Whisper's code of what the user speaks. Numbers become words in Turkish
/// and English, and stay digits in any other language.
pub fn words(sentence: &str, language: &str) -> String {
    let turkish = language == "tr";
    let mut out = String::new();
    for word in links(sentence).split_whitespace() {
        let word = word.trim_matches(['*', '`', '|', '#', '>', '"', '(', ')', '[', ']']);
        let core = word.trim_end_matches(['.', ',', ';', ':', '!', '?', '…', '*', '`', ')', '"', ']']);
        let tail: String = word[core.len()..].chars().filter(|c| ".,;:!?…".contains(*c)).collect();
        if !core.chars().any(char::is_alphanumeric) {
            continue;
        }
        let said = if core.contains("://") {
            if turkish { "bir bağlantı".into() } else { "a link".into() }
        } else {
            say(core, turkish, matches!(language, "tr" | "en"))
        };
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&said);
        out.push_str(&tail);
    }
    out
}

/// `[text](address)` as its text.
fn links(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(middle) = rest.find("](") {
        let Some(end) = rest[middle..].find(')') else { break };
        let start = rest[..middle].rfind('[').unwrap_or(0);
        out.push_str(&rest[..start]);
        out.push_str(rest[start..middle].trim_start_matches('['));
        rest = &rest[middle + end + 1..];
    }
    out + rest
}

fn say(word: &str, turkish: bool, numbers: bool) -> String {
    // Of a path only the name is worth hearing. "ve/veya" and "24/7" are no paths.
    let path = word.matches('/').count() > 1 || word.contains('/') && word.contains('.');
    let word = if path { word.trim_end_matches('/').rsplit('/').next().unwrap_or(word) } else { word };
    let (dot, percent) = if turkish { ("nokta", "yüzde") } else { ("dot", "percent") };
    let chars: Vec<char> = word.chars().collect();
    let digit = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if numbers && c.is_ascii_digit() {
            let start = i;
            while digit(i) || matches!(chars.get(i), Some('.' | ',')) && digit(i + 1) {
                i += 1;
            }
            let number: String = chars[start..i].iter().collect();
            space(&mut out);
            let before = start > 0 && chars[start - 1] == '%';
            let after = chars.get(i) == Some(&'%');
            if turkish && (before || after) {
                out.push_str("yüzde ");
            }
            out.push_str(&number_words(&number, turkish));
            if !turkish && (before || after) {
                out.push(' ');
                out.push_str(percent);
            }
            i += usize::from(after);
            // "3'ü" is one word, "üçü".
            if matches!(chars.get(i), Some('\'' | '’')) {
                i += 1;
            } else if chars.get(i).is_some_and(|c| c.is_alphanumeric()) {
                out.push(' ');
            }
            continue;
        }
        match c {
            '%' if numbers && digit(i + 1) => {}
            '-' if i == 0 && digit(1) => out.push_str(if turkish { "eksi" } else { "minus" }),
            '.' if i + 1 < chars.len() => {
                space(&mut out);
                out.push_str(dot);
                out.push(' ');
            }
            '_' | '/' | '-' | ':' | '=' | '#' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '*' | '`'
            | '|' | '\\' | '~' | '→' | '"' => space(&mut out),
            '&' | '+' if chars.len() > 1 => space(&mut out),
            _ => out.push(c),
        }
        i += 1;
    }
    out.trim().into()
}

fn space(out: &mut String) {
    if !out.is_empty() && !out.ends_with(' ') {
        out.push(' ');
    }
}

/// "2,4", "1.234", "0.1.18" and "128" as words.
fn number_words(number: &str, turkish: bool) -> String {
    let (thousands, comma, point) = if turkish { ('.', "virgül", "nokta") } else { (',', "comma", "point") };
    let groups: Vec<&str> = number.split(thousands).collect();
    if groups.len() > 1 && !groups[0].starts_with('0') && groups[1..].iter().all(|g| g.len() == 3) {
        return whole(&groups.concat(), turkish);
    }
    let many = number.matches('.').count() > 1;
    let mut out = String::new();
    let mut first = true;
    for part in number.split_inclusive(['.', ',']) {
        let digits = part.trim_end_matches(['.', ',']);
        space(&mut out);
        // English reads the digits after the point one by one.
        out.push_str(&if first || turkish || many {
            whole(digits, turkish)
        } else {
            single(digits, turkish)
        });
        first = false;
        match part.chars().last() {
            Some('.') => out.push_str(&format!(" {point}")),
            Some(',') => out.push_str(&format!(" {comma}")),
            _ => {}
        }
    }
    out
}

const TURKISH: [&str; 10] = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"];
const TURKISH_TENS: [&str; 10] =
    ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"];
const ENGLISH: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const ENGLISH_TENS: [&str; 10] =
    ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

fn single(digits: &str, turkish: bool) -> String {
    let names = if turkish { &TURKISH[..] } else { &ENGLISH[..] };
    let said: Vec<&str> = digits.bytes().map(|d| names[usize::from(d - b'0')]).collect();
    said.join(" ")
}

fn whole(digits: &str, turkish: bool) -> String {
    let n: u64 = match digits.parse() {
        Ok(0) => return single(digits, turkish),
        Ok(n) if digits.len() <= 12 => n,
        // An id, not an amount.
        _ => return single(digits, turkish),
    };
    let mut out = vec![if turkish { TURKISH[0] } else { ENGLISH[0] }; digits.len() - n.to_string().len()];
    let scales =
        if turkish { ["", "bin", "milyon", "milyar"] } else { ["", "thousand", "million", "billion"] };
    for (i, scale) in scales.iter().enumerate().rev() {
        let part = (n / 1000u64.pow(i as u32) % 1000) as usize;
        if part == 0 {
            continue;
        }
        // "bin", not "bir bin"
        if !(turkish && i == 1 && part == 1) {
            hundreds(part, turkish, &mut out);
        }
        out.extend((i > 0).then_some(*scale));
    }
    out.join(" ")
}

fn hundreds(n: usize, turkish: bool, out: &mut Vec<&'static str>) {
    let (hundred, ten, one) = (n / 100, n % 100 / 10, n % 10);
    if turkish {
        out.extend((hundred > 1).then_some(TURKISH[hundred]));
        out.extend((hundred > 0).then_some("yüz"));
        out.extend((ten > 0).then_some(TURKISH_TENS[ten]));
        out.extend((one > 0).then_some(TURKISH[one]));
    } else {
        out.extend((hundred > 0).then_some(ENGLISH[hundred]));
        out.extend((hundred > 0).then_some("hundred"));
        match n % 100 {
            0 => {}
            small @ 1..20 => out.push(ENGLISH[small]),
            _ => {
                out.push(ENGLISH_TENS[ten]);
                out.extend((one > 0).then_some(ENGLISH[one]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_names_become_words() {
        for (written, said) in [
            ("128 testin 3'ü hata verdi.", "yüz yirmi sekiz testin üçü hata verdi."),
            ("Sorun `src/Sidebar.tsx` dosyasında.", "Sorun Sidebar nokta tsx dosyasında."),
            (
                "Build 2,4 saniyeden 1,1 saniyeye indi, %54 daha kısa.",
                "Build iki virgül dört saniyeden bir virgül bir saniyeye indi, yüzde elli dört daha kısa.",
            ),
            (
                "**0.1.18** sürümü 1.234 satır.",
                "sıfır nokta bir nokta on sekiz sürümü bin iki yüz otuz dört satır.",
            ),
            ("[Rapor](https://a.b/c) saat 14:05 hazır.", "Rapor saat on dört sıfır beş hazır."),
            (
                "M4 ve contract-9 için `message_box` değişti.",
                "M dört ve contract dokuz için message box değişti.",
            ),
        ] {
            assert_eq!(words(written, "tr"), said);
        }
        assert_eq!(
            words("It took 1,250 ms, 2.45 s and 15%.", "en"),
            "It took one thousand two hundred fifty ms, two point four five s and fifteen percent."
        );
        assert_eq!(words("Das sind 12 Tests.", "de"), "Das sind 12 Tests.");
    }

    #[test]
    fn sentences_come_as_soon_as_they_are_whole() {
        let mut s = Sentences::default();
        assert!(s.push("Sürüm 0.1.").is_empty());
        assert_eq!(s.push("18 şimdi hazır. Sorun hâlâ src/a.ts"), ["Sürüm 0.1.18 şimdi hazır."]);
        let code = " içinde.\n```rust\nlet a = 1. ;\n```\n- Sen de bak";
        assert_eq!(s.push(code), ["Sorun hâlâ src/a.ts içinde."]);
        assert_eq!(s.push("ar mısın? "), ["- Sen de bakar mısın?"]);
        assert_eq!(s.finish(), None);
        assert_eq!(s.push("Bugün `a.b` dosyası değişti. Bitti"), ["Bugün `a.b` dosyası değişti."]);
        assert_eq!(s.finish().as_deref(), Some("Bitti"));
    }

    #[test]
    fn a_very_short_sentence_goes_with_the_next_one() {
        let mut s = Sentences::default();
        assert!(s.push("Tamam. Testler geçti. Şimdi").is_empty());
        assert_eq!(s.push(" commit ediyorum. "), ["Tamam. Testler geçti. Şimdi commit ediyorum."]);
        assert!(s.push("Özet\n").is_empty());
        assert_eq!(s.push("İki dosya değişti bugün. "), ["Özet. İki dosya değişti bugün."]);
        // Alone, when nothing comes after it.
        assert!(s.push("Bitti. ").is_empty());
        assert_eq!(s.still().as_deref(), Some("Bitti."));
        assert!(s.push("Oldu. ").is_empty());
        assert_eq!(s.finish().as_deref(), Some("Oldu."));
        assert_eq!(s.finish(), None);
    }
}
