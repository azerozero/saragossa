//! Découpage du texte LLM streamé en clauses à synthétiser une à une.
//!
//! Coupe après `.` `!` `?` `;` `:` suivis d'un blanc, et après un saut de
//! ligne (gardé avec la clause). La première clause coupe aussi sur une virgule dès
//! [`FIRST_MIN_CHARS`] caractères, pour que le premier son parte tôt. Une
//! clause sans ponctuation est coupée au dernier blanc après [`MAX_CHARS`].
//! Le texte est rendu tel quel : la concaténation des clauses égale le texte.

/// Longueur minimale de la première clause avant une coupe sur virgule.
const FIRST_MIN_CHARS: usize = 12;
/// Longueur au-delà de laquelle une clause est coupée au dernier blanc.
const MAX_CHARS: usize = 240;

/// Découpeur incrémental.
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
    /// Ajoute un delta et rend les clauses complètes.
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

    /// Rend le reste à la fin du flux.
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
                // Un saut de ligne qui suit appartient à la clause qu'il ferme.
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
