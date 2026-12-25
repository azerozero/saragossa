# Contributing to saragossa

saragossa is a Rust inference engine for Apple Silicon. Contributions cover the
engine, its Metal kernels and its public interfaces. See
[CLAUDE.md](CLAUDE.md) for the architecture, the Rust and Metal conventions and
the detailed checks, then [llms.txt](llms.txt) for the module map.

## License

The project is distributed under [Apache-2.0](LICENSE-APACHE). Contributions
are offered under the same license. Do not add model weights, tokens, personal
paths or private data to the repository.

## Setting up your environment

- macOS on Apple Silicon to build and test the Metal backend.
- Stable Rust with `rustfmt` and `clippy`; the minimum version is declared in
  `Cargo.toml`.
- Xcode and the Metal Toolchain for the GPU kernels.
- [prek](https://github.com/j178/prek) and Gitleaks for the local hooks.
- `cargo-deny`, `cargo-audit`, `cargo-machete` and `cargo-sweep` for the
  dependency checks and build cache maintenance.

After creating your fork on GitHub:

```bash
git clone https://github.com/VOTRE_COMPTE/saragossa.git
cd saragossa
git remote add upstream https://github.com/azerozero/saragossa.git
git switch -c fix/sujet
rustup component add rustfmt clippy
prek install
cargo build
```

The hooks in [prek.toml](prek.toml) check file hygiene, formatting, Clippy and
secrets at commit. At push they add the dependency and documentation checks.
Tests must be run separately and are replayed in CI.

## Branches and commits

The public flow is: fork, dedicated branch, pull request to `main`, review and
green CI. Use a short name such as `feat/sujet`, `fix/sujet` or `ci/sujet`. Do
not work directly on `main`.

Write [Conventional Commits](https://www.conventionalcommits.org/) in English,
with a body explaining the reason for the change:

```text
fix(metal): check the buffer size before the copy

Return an error for a truncated tensor to preserve the bounds of the
GPU buffer.
```

Common types are `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `ci`,
`build` and `chore`. The scope is optional. Flag a breaking change with `!` or
a `BREAKING CHANGE:` footer. Do not add any attribution trailer.

Keep one coherent change per commit. Pull requests are merged with a merge
commit, so their commits must stay readable individually.

## Checking before the pull request

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --all-features --document-private-items
cargo build
cargo test --all-features
cargo deny check
cargo audit
cargo machete
```

Tests that need weights stay ignored or are enabled explicitly. Do not add
model downloads to the ordinary checks. Every GPU optimization must keep a CPU
oracle or a numerical reference. For a workflow change, also run `actionlint`.

## Proposing and getting reviewed

1. Open the pull request from your fork to `main` with a Conventional Commits
   title in English.
2. Describe the problem, the resulting behavior, the checks you ran and the
   known limits.
3. Wait for the `Required checks` status and the relevant checks, in
   particular synthetic GPU, CodeQL and documentation.
4. Answer the maintainer's remarks and rerun the checks after fixing.

The Rust workflow groups hygiene and dependencies on Ubuntu, the Metal checks
on macOS, the existing CPU tests, Gitleaks and actionlint. Documentation-only
changes skip the Rust builds; the aggregated status stays available for the
`main` protection ruleset.

`release-plz` prepares the versions and the changelog. Do not push a tag, do
not publish on crates.io and do not create a release without an explicit
request from the maintainer.

For a vulnerability, follow [SECURITY.md](SECURITY.md) instead of opening a
public issue.

## Release preparation and batching

The `Release-plz` workflow prepares the version PR after a successful `Rust`
workflow run on `main`. It ignores successes whose SHA no longer matches the
`main` checkout. A manual run is possible on `main`, but it also requires a
green `Rust` CI for that SHA.

`release-plz release-pr` prepares or updates the open `release-plz-*` PR.
Changes accumulate there until it is merged. The `release_commits` filter
requires at least one `feat`, `fix`, `refactor` or `perf` commit matching the
configured expression; it defines no release frequency. Filtered commits can
still appear in the changelog.
See the [release-plz configuration](https://release-plz.dev/docs/config#the-release_commits-field)
and [how release PRs work](https://release-plz.dev/docs/usage/release-pr).

**Continuous publishing.** As soon as release-plz opens or updates its PR with
the `release` label, the workflow enables auto-merge with a merge commit, after
the required checks: every eligible merge of `main` produces a release.
Removing `release` disables auto-merge as long as the PR is not merged. Do not
give the generic `automerge` label to release PRs. `release_always = false`
reserves publishing for a merged release PR.

The release PR keeps the ordinary CI and additionally builds the binary with
`--locked --release --target aarch64-apple-darwin --bin saragossa --features metal,devtools`,
then runs `--help`. The `gpu-synthetic` job is skipped on `release-plz-*`:
these branches are reserved for versions, the changelog and the workspace lock,
with no change to external dependencies or code. Nightly and manual tests stay
active.

Only the merge of a `release-plz-*` PR from this repository, labeled
`release`, starts the tag job, from its merge commit. An ordinary merge of
`main` creates no tag. The `v*` tag then triggers the `Release` workflow, which
rebuilds, publishes the archive, updates the Homebrew tap and tests the
installation. No package is published on crates.io.

### Recovering from a partial publication

The `Release` workflow is not idempotent after `gh release create`: rerunning
the `release` job fails if the release already exists. Inspect the jobs and the
published assets before any recovery.

- If the archive, its SHA256 sum, the SBOM and `CHECKSUMS.md` are present and
  valid, keep the release. If only `homebrew` or `homebrew-test` failed, rerun
  the failed jobs from the Actions interface, without replaying the `release`
  job. First check that the tap has not moved to a newer version; an old
  recovery must not downgrade it.
- If the release is incomplete or the `release` job must be replayed, delete
  the release and its assets manually after checking:

  ```bash
  gh release delete vX.Y.Z --repo azerozero/saragossa --yes
  ```

  Replace `vX.Y.Z` with the tag concerned. **Keep the Git tag**: do not use
  `--cleanup-tag`, do not delete or move the tag, and do not recreate a
  version PR. The deletion removes the public download links until the new
  publication; if the tap already references this version, its installations
  will be unavailable during that window. Then rerun the `release` job and its
  dependents from the Actions interface. If the `release-assets` artifact has
  expired, rerun all jobs to rebuild it before publishing.

After recovery, check the assets, their SHA256 sums and the Homebrew
installation. These operations are manual and reserved for the maintainer; the
commands above are not part of preparing a contribution.

## GitHub settings for the maintainer to apply

- Allow merge commits and auto-merge on the repository.
- Protect `main` with the aggregated **`Required checks`** status of the
  `Rust` workflow, with no bypass for the delivery account. This job depends on
  `release-build-check`: its failure blocks the merge, and its `skipped` status
  on ordinary PRs is non-fatal. Do not add
  **`Release build (Apple Silicon)`** as a separate required check; remove
  that requirement if it was already configured. Keep the other protections and
  relevant checks (GPU, CodeQL and documentation).
- Create the `release` label, the only label in `pr_labels`.
- Configure `RELEASE_PLZ_TOKEN` with the rights to create/update PRs, merge
  them and write tags in this repository, as well as write access to
  `azerozero/homebrew-tap`. Use a PAT or an app token that lets the PRs and
  tags it creates trigger the following workflows.
- Allow workflows to create PRs according to the repository and organization
  policy. The preparation job also uses `actions: read` to check the CI on a
  manual run.

These settings live outside the versioned files. Changing the workflows
locally does not apply them. The `workflow_run` trigger becomes active once the
workflow is on the default branch.
