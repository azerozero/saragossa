//! Speculative routing by prompt class: code goes to DFlash, prose to MTP.
//!
//! November 15 campaign (27B u4ls, 256 tokens): a DFlash turn costs
//! 87-126 ms whatever the acceptance. Code accepts 5.1-7.8 tokens
//! per turn (DFlash +18 to +36 % over MTP), prose 2.7-3.9, below the
//! break-even of about 4 tokens (MTP +4 to +28 % over DFlash). Switching on
//! observed acceptance pays for the slow DFlash start (verdict A of October 19):
//! so the decision is made before prefill, from the conversation.
//!
//! Conservative rule: DFlash stays the default choice, losing a little on
//! misclassified prose costs less than losing the code gain. MTP is picked only
//! if nothing in the request looks like code (docs/perf/spec-route.md).

#[cfg(all(feature = "embed", feature = "decision"))]
pub mod embed;

/// Stems of code words, compared as prefixes (`cod` covers code, coder,
/// codage; `compil` covers "erreur de compilation").
const CODE_STEMS: &[&str] = &[
    "cod",
    "fonction",
    "function",
    "script",
    "regex",
    "refactor",
    "program",
    "implement",
    "implément",
    "algorith",
    "sql",
    "compil",
    "debug",
    "débog",
];

/// Languages, formats and frameworks, compared as whole words.
const CODE_WORDS: &[&str] = &[
    "python",
    "rust",
    "typescript",
    "javascript",
    "js",
    "ts",
    "java",
    "kotlin",
    "swift",
    "go",
    "golang",
    "c",
    "c#",
    "c++",
    "cpp",
    "lua",
    "perl",
    "scala",
    "zig",
    "dart",
    "r",
    "julia",
    "ocaml",
    "elixir",
    "erlang",
    "haskell",
    "ruby",
    "php",
    "bash",
    "sh",
    "zsh",
    "fish",
    "shell",
    "powershell",
    "awk",
    "sed",
    "jq",
    "html",
    "css",
    "xml",
    "yaml",
    "yml",
    "json",
    "toml",
    "dockerfile",
    "docker",
    "makefile",
    "cmake",
    "terraform",
    "latex",
    "tex",
    "react",
    "vue",
    "angular",
    "svelte",
    "django",
    "flask",
    "rails",
    "swiftui",
    "node",
    "nodejs",
    "wasm",
    "cuda",
    "api",
    "bug",
    "git",
];

/// Syntax fragments that betray pasted code without a fence.
const CODE_SYNTAX: &[&str] = &[
    "`",
    "{",
    "}",
    "==",
    "!=",
    "=>",
    "->",
    "::",
    "()",
    "[]",
    "</",
    "/>",
    "&&",
    "||",
    "+=",
    ";\n",
    "#include",
    "#!/",
    "def ",
    "fn ",
    "function(",
];

/// Words that, within the two preceding words, cancel the `cod` stem ("sans code").
const NEGATIONS: &[&str] = &["sans", "no", "without", "pas", "aucun"];

/// Phrases that exclude code words (not the syntax of pasted code).
const PROSE_ONLY: &[&str] = &["uniquement de la prose", "only prose", "prose only"];

/// True if the request must go through DFlash.
///
/// `messages` gives `(role, text)` for the whole conversation, in order.
/// MTP is chosen only if: no tools, no ```` ``` ```` fence in the
/// conversation (assistant included), and a last user message in a
/// Latin script with no code hint, read in full.
pub fn prefers_dflash<R: AsRef<str>, S: AsRef<str>>(
    messages: impl IntoIterator<Item = (R, S)>,
    has_tools: bool,
) -> bool {
    if has_tools {
        return true;
    }
    let mut last_user = None;
    for (role, text) in messages {
        if text.as_ref().contains("```") {
            return true;
        }
        if role.as_ref() == "user" {
            last_user = Some(text);
        }
    }
    let Some(text) = last_user else {
        return true;
    };
    let text = text.as_ref();
    let lower = text.to_lowercase();
    if text.trim().is_empty()
        || has_syntax_hint(&lower)
        || has_language_name(&lower)
        || has_word_hint(&lower)
    {
        return true;
    }
    // Opt-in classifier: it replaces the "Latin script" rule and can
    // therefore also send non-Latin prose to MTP.
    #[cfg(all(feature = "embed", feature = "decision"))]
    if let Some(router) = embed::router() {
        return !router.is_prose(text);
    }
    !is_latin(text)
}

/// May greedy take DFlash? Always if routing is off
/// (`SARAGOSSA_RUST_SPEC_ROUTE=0`), without reading the conversation.
pub fn allows_dflash<R: AsRef<str>, S: AsRef<str>>(
    messages: impl IntoIterator<Item = (R, S)>,
    has_tools: bool,
) -> bool {
    !crate::runtime_flags::spec_route_enabled() || prefers_dflash(messages, has_tools)
}

/// All letters are Latin (ASCII, Latin-1, Latin Extended A/B and
/// Additional); digits, punctuation and emoji do not count.
fn is_latin(text: &str) -> bool {
    text.chars()
        .filter(|c| c.is_alphabetic())
        .all(is_latin_letter)
}

/// ASCII digit or Latin letter; also true for a non-alphabetic ASCII.
fn is_latin_letter(c: char) -> bool {
    c.is_ascii() || matches!(c, 'ª' | 'º' | '\u{00C0}'..='\u{024F}' | '\u{1E00}'..='\u{1EFF}')
}

/// Code syntax searched as substrings, whatever the language: CJK
/// and Korean have no spaces between words.
fn has_syntax_hint(lower: &str) -> bool {
    CODE_SYNTAX.iter().any(|fragment| lower.contains(fragment))
        || lower
            .lines()
            .any(|line| line.starts_with("    ") || line.starts_with('\t'))
        || lower
            .as_bytes()
            .windows(2)
            .any(|pair| pair[1] == b'(' && pair[0].is_ascii_alphanumeric())
        || lower
            .find("select ")
            .is_some_and(|at| lower[at..].contains(" from "))
}

/// ASCII language or format name, bounded by characters that are neither
/// ASCII alphanumeric nor `#`/`+`, and not followed by an elision apostrophe
/// ("c'est" is not C). "用python写" and "Pythonで" count.
fn has_language_name(lower: &str) -> bool {
    // A Latin letter (accented included) extends the word: "rédige" does not
    // contain the language R. CJK, Cyrillic, etc. bound it.
    let joins = |c: char| (c.is_alphanumeric() && is_latin_letter(c)) || c == '#' || c == '+';
    CODE_WORDS.iter().any(|name| {
        lower.match_indices(name).any(|(at, _)| {
            let rest = &lower[at + name.len()..];
            !lower[..at].chars().next_back().is_some_and(joins)
                && !rest.chars().next().is_some_and(joins)
                && !rest.starts_with(['\'', '’'])
        })
    })
}

/// Code word stems (Latin script), cancelable by a nearby negation
/// or a "uniquement de la prose" phrase.
fn has_word_hint(lower: &str) -> bool {
    if PROSE_ONLY.iter().any(|phrase| lower.contains(phrase)) {
        return false;
    }
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    words.iter().enumerate().any(|(index, word)| {
        // Only "code" can be negated ("sans code"): "il n'y a pas de fonction
        // main" still talks about code.
        let negated = word.starts_with("cod")
            && words[index.saturating_sub(2)..index]
                .iter()
                .any(|previous| NEGATIONS.contains(previous));
        CODE_STEMS.iter().any(|stem| word.starts_with(stem)) && !negated
    })
}

#[cfg(test)]
mod tests {
    use super::prefers_dflash;

    fn user(text: &str) -> bool {
        prefers_dflash([("user", text)], false)
    }

    /// Campaign corpus: prose goes to MTP, code and the ambiguous to DFlash.
    #[test]
    fn corpus_classes() {
        let code = [
            "Write a complete Python implementation of Dijkstra's shortest path algorithm, then explain the algorithm step by step.",
            "Écris en Rust un cache LRU générique de capacité fixe, avec les méthodes get et put. Donne le code complet puis explique les invariants.",
            "Implement a TypeScript async retry function with exponential backoff, jitter, a maximum attempt count and AbortSignal support. Include usage examples.",
            "Le journal décrit les opérations.\nLe contexte précédent décrit un journal de port. Écris un programme Python complet qui valide des événements JSON contenant numero, source et charge, détecte les doublons et résume les erreurs.",
            "Voici un fichier Python.\n\n```python\ndef valider(x):\n    return x\n```\n\nRéécris ce fichier intégralement en renommant la fonction.",
            "Écris une fonction Python de tri fusion avec une explication.",
            "Explique la différence entre un processus et un thread sous Linux, avec un court exemple en Python.",
            "Voici un dossier technique.\n\n```rust\nfn main() {}\n```\n\nRésume ce dossier en cinq points, une phrase par point.",
            "",
        ];
        let prose = [
            "Explique en français comment les marées influencent la vie dans un port breton. Écris un texte suivi, accessible et concret, sans code.",
            "Write a short story about a lighthouse keeper who receives an unexpected letter during a winter storm. Use vivid prose and dialogue.",
            "Compare les avantages et les difficultés du travail à distance pour une petite équipe. Rédige une analyse nuancée en plusieurs paragraphes avec des exemples concrets.",
            "Le journal décrit les opérations quotidiennes du port.\nÀ partir du journal précédent, rédige un récit en français sur une journée dans ce port, depuis les premières livraisons jusqu’à la relève du soir. Utilise uniquement de la prose.",
            "C'est l'hiver : raconte l'arrivée d'un bateau au port, depuis le quai.",
        ];
        for text in code {
            assert!(user(text), "DFlash expected: {text}");
        }
        for text in prose {
            assert!(!user(text), "MTP expected: {text}");
        }
    }

    /// Code hints outside Latin script, searched as substrings: the
    /// classifier must see them even if the "Latin script" rule fails.
    #[test]
    fn multilingual_code_hints() {
        use super::{has_language_name, has_syntax_hint};
        let code = [
            "用python写一个函数",
            "Pythonで関数を書いて",
            "Python으로 함수 작성",
            "напиши функцию на Rust",
            "اكتب دالة بلغة JavaScript",
            "写一个 SQL 查询：select name from users",
            "このコードを説明して：def main():",
            "escribe una función en Go",
            "schreibe ein Skript in Bash",
        ];
        for text in code {
            let lower = text.to_lowercase();
            assert!(
                has_language_name(&lower) || has_syntax_hint(&lower),
                "hint expected: {text}"
            );
            assert!(user(text), "DFlash expected: {text}");
        }
        // Non-Latin prose: DFlash as long as the "Latin script" rule holds.
        for text in [
            "写一个关于灯塔的短篇故事",
            "灯台守の物語を書いて",
            "등대지기에 관한 이야기를 써 줘",
            "Напиши рассказ о смотрителе маяка",
            "اكتب قصة عن حارس المنارة",
        ] {
            let lower = text.to_lowercase();
            assert!(
                !has_language_name(&lower) && !has_syntax_hint(&lower),
                "{text}"
            );
            assert!(user(text), "DFlash expected (non-Latin script): {text}");
        }
        // Latin-script prose (es, de) without hint: MTP.
        for text in [
            "Escribe un cuento corto sobre un faro en invierno.",
            "Schreibe eine kurze Geschichte über einen Leuchtturm im Winter.",
        ] {
            assert!(!user(text), "MTP expected: {text}");
        }
    }

    /// Cases outside the review corpus: each must stay on DFlash.
    #[test]
    fn ambiguous_requests_keep_dflash() {
        assert!(user("Écris une fonction de tri fusion.\n\nMerci !"));
        assert!(user("Que fait ceci ?\n\nfor i in range(10):\n    print(i)"));
        assert!(user("corrige l'erreur de compilation"));
        assert!(user("用Python写一个排序函数"));
        assert!(user("Écris une classe en C# pour gérer un panier."));
        assert!(user(
            "Résume en prose uniquement : x = f(y); z = g(x);\nreturn z;"
        ));
        assert!(prefers_dflash([("user", "Raconte une histoire.")], true));
        assert!(prefers_dflash(
            [
                ("user", "Raconte une histoire."),
                ("assistant", "Voici :```sh\necho fin\n```"),
                ("user", "Merci, une autre histoire."),
            ],
            false,
        ));
        assert!(prefers_dflash::<&str, &str>([], false));
        // Negation applies only to "code": the other stems remain.
        assert!(user("Il n'y a pas de fonction main dans mon fichier."));
        assert!(user("Pourquoi pas un script de sauvegarde ?"));
        assert!(user("No refactoring today, just explain the algorithm."));
        assert!(!user("Explique les marées, sans code."));
        assert!(!user("Raconte une légende, pas de code."));
        // Price of caution: "vue" (Vue.js) also sends this prose to DFlash.
        assert!(user("Décris la vue depuis le phare."));
    }
}
