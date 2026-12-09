# Security policy

## Supported versions

Security fixes target the latest published minor version of saragossa. Before
reporting a problem, try the
[latest release](https://github.com/azerozero/saragossa/releases).
Older minor versions do not receive fixes.

## Reporting a vulnerability

**Do not open a public issue for a security problem.**

Use [GitHub private reporting](https://github.com/azerozero/saragossa/security/advisories/new)
or write to <security@a00.fr>.

Include the following:

- A description of the problem and its impact.
- The saragossa version, the installation method (binary, Homebrew or
  sources), the macOS version and the Apple Silicon hardware used.
- A minimal reproduction: command, configuration, request to
  `saragossa serve`, expected result and observed result.
- The estimated severity and, if needed, a CVE request.

Remove tokens, personal data, private prompts and sensitive local paths from
the examples and logs.

### Target timelines

| Step | Target |
|------|--------|
| Acknowledgment | Within 3 business days |
| Triage and severity assessment | Within 7 business days |
| Fix or mitigation plan for a high or critical severity | Within 30 days |
| Coordinated disclosure | Agreed with the reporter, 90 days by default |

These timelines are targets. The reporter is credited in the release notes and
the security advisory, unless they ask to stay anonymous.

## Scope

In scope:

- The `saragossa` binary, its Rust library and their default configuration.
- Model and tensor loading, Metal buffers and kernels.
- The local API exposed by `saragossa serve`, on all its routes and listeners:
  HTTP, WebSocket (`/v1/realtime`, denoising), h2c and WebTransport, with the
  generated certificate.
- The files and metadata distributed with the GitHub release assets.
- The Homebrew formula `azerozero/tap/saragossa`.

Vulnerabilities in model providers and third-party dependencies are for their
maintainers to handle. Also report their impact on saragossa so that an update
or a mitigation can be made. A prior compromise of the local account and
binary modifications made by that account are not, on their own, a
vulnerability of the engine.

## Sensitive data

Prefer a reproduction with synthetic data. Do not attach private weights,
personal audio recordings or model access tokens. For sensitive items that are
unavoidable, use GitHub private reporting and agree on how to share them with
the maintainer.

## Good-faith research

Security research that follows this policy is welcome. We will not pursue
researchers who:

- Allow a reasonable time to fix the issue before public disclosure.
- Avoid privacy violations, data destruction and service degradation during
  testing.
- Do not retrieve data beyond what is strictly necessary to demonstrate the
  vulnerability.
