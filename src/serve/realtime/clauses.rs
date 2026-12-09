//! Splits streamed LLM text into clauses that are synthesized one by one.
//!
//! Cuts after `.` `!` `?` `;` `:` followed by whitespace, and after a newline
//! (kept with its clause). The first clause also cuts on a comma once it
//! reaches [`FIRST_MIN_CHARS`] characters, so the first sound starts early. A
//! clause without punctuation is cut at the last whitespace after [`MAX_CHARS`].
//! The text is returned unchanged: concatenating the clauses gives the input.

/// Minimum length of the first clause before a cut on a comma.
const FIRST_MIN_CHARS: usize = 12;
/// Length beyond which a clause is cut at the last whitespace.
const MAX_CHARS: usize = 240;

/// Incremental splitter.
pub(super) struct Clauses {
    buffer: String,
    first: bool,
}

impl Default for Clauses {
    fn default() -> Self {
        Self {
            buffer: String::new(),
            first: true,
        }
    }
}

impl Clauses {
    /// Appends a delta and returns the completed clauses.
    pub(super) fn push(&mut self, delta: &str) -> Vec<String> {
        self.buffer.push_str(delta);
        let mut clauses = Vec::new();
        while let Some(cut) = self.boundary() {
            let rest = self.buffer.split_off(cut);
            clauses.push(std::mem::replace(&mut self.buffer, rest));
            self.first = false;
        }
        clauses
    }

    /// Returns the remainder at the end of the stream.
    pub(super) fn finish(&mut self) -> Option<String> {
        self.first = true;
        (!self.buffer.is_empty()).then(|| std::mem::take(&mut self.buffer))
    }

    fn boundary(&self) -> Option<usize> {
        let mut chars = self.buffer.char_indices().peekable();
        let mut count = 0;
        let mut last_blank = None;
        while let Some((index, c)) = chars.next() {
            count += 1;
            let end = index + c.len_utf8();
            if c == '\n' {
                return Some(end);
            }
            let next = chars.peek().map(|&(_, next)| next);
            let comma = self.first && c == ',' && count >= FIRST_MIN_CHARS;
            if next.is_some_and(char::is_whitespace)
                && (matches!(c, '.' | '!' | '?' | ';' | ':') || comma)
            {
                // A following newline belongs to the clause it closes.
                return Some(end + usize::from(next == Some('\n')));
            }
            if c.is_whitespace() && index > 0 {
                last_blank = Some(index);
            }
            if count >= MAX_CHARS {
                if let Some(blank) = last_blank {
                    return Some(blank);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(deltas: &[&str]) -> Vec<String> {
        let mut clauses = Clauses::default();
        let mut out: Vec<String> = deltas.iter().flat_map(|d| clauses.push(d)).collect();
        out.extend(clauses.finish());
        out
    }

    #[test]
    fn cuts_on_punctuation_followed_by_blank_and_keeps_all_text() {
        let deltas = [
            "Bonj",
            "our. Il est 3.",
            "14 h ; il ",
            "pleut! Vraiment",
            "?\nOui",
        ];
        let clauses = split(&deltas);
        assert_eq!(
            clauses,
            [
                "Bonjour.",
                " Il est 3.14 h ;",
                " il pleut!",
                " Vraiment?\n",
                "Oui"
            ]
        );
        assert_eq!(clauses.concat(), deltas.concat());
    }

    #[test]
    fn first_clause_also_cuts_on_comma_once_long_enough() {
        assert_eq!(
            split(&["Oui, bien sûr, je peux, ", "et ensuite, voilà."]),
            ["Oui, bien sûr,", " je peux, et ensuite, voilà."]
        );
    }

    #[test]
    fn long_clause_without_punctuation_cuts_at_last_blank() {
        let text = "mot ".repeat(100);
        let clauses = split(&[&text]);
        assert!(clauses.len() > 1);
        assert!(clauses.iter().all(|c| c.chars().count() <= MAX_CHARS));
        assert_eq!(clauses.concat(), text);
    }
}
