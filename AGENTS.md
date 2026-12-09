# saragossa — Instructions for coding agents

Before changing the repository, read [`CLAUDE.md`](CLAUDE.md) for the
architecture and conventions, then [`llms.txt`](llms.txt) for the module map.

## Non-negotiable rules

1. Work on a dedicated branch. The public flow is fork, branch, pull request
   and CI checks.
2. Use Conventional Commits in English with a useful body. Do not add a
   generation trailer or `Co-Authored-By`.
3. Before finishing, run `cargo fmt --all -- --check`, `cargo clippy
   --all-targets --all-features`, `cargo build` and the relevant tests.
4. Do not add `unwrap()` or `panic!` on a production path. Use `Result` and
   `?`; reserve `expect("invariant: …")` for proven invariants.
5. Every `unsafe` block carries a `// SAFETY:` comment right away that states
   the Metal size, alignment or lifetime invariant.
6. Never add model weights, tokens, personal paths or private data to the
   public repository.
7. Never push, publish on crates.io or create a release without an explicit
   request from the maintainer.

## Scope

saragossa is the inference engine itself. Any new dependency or documentation
must stay within the engine and its public interfaces.
