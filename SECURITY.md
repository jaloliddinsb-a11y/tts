# Security policy

## Supported versions

The project is in Phase 0 (no releases yet). Once releases begin,
security fixes are provided for:

| Version | Supported |
|---|---|
| latest release | yes |
| previous minor release | security fixes only |
| older versions | no |

Until the first release, only the `main` branch is supported.

## Reporting a vulnerability

Report vulnerabilities **only** via GitHub Private Vulnerability
Reporting: repository **Security** tab → **"Report a vulnerability"**
(<https://github.com/jaloliddinsb-a11y/tts/security/advisories/new>).

Do not open public issues, discussions, or pull requests for
vulnerabilities, and do not post details on social media before
coordinated disclosure.

### What to include

- Affected component and version/commit (package, model checkpoint,
  server, SDK, MCP server).
- Steps to reproduce or a proof of concept (minimal, non-destructive).
- Impact: what an attacker can achieve, and prerequisites.
- Suggested severity (CVSS 3.1 vector if you can) and any known
  mitigations.
- Whether you plan to publish, and your preferred credit name.

### Response timeline

- **Acknowledgment:** within 72 hours.
- **Triage and severity assessment:** within 7 days.
- **Fix targets by severity (CVSS):** critical — 14 days; high —
  30 days; medium — 60 days; low — next regular release. We will tell
  you if a target cannot be met and why.

## Coordinated disclosure

We follow coordinated disclosure with a default embargo of **90 days**
from acknowledgment, extendable by mutual agreement for complex fixes.
We publish a GitHub Security Advisory (with CVE where applicable),
credit reporters who wish to be named, and backport fixes per the
supported-versions table. Please give us the agreed time to ship a fix
before public disclosure.

## Scope

In scope:

- Code in this repository: `multivoice-text`, `multivoice-models`, `multivoice-server`,
  `multivoice-sdk`, `multivoice-mcp`, training and export tooling.
- **Model-specific issues:**
  - watermark removal or evasion that defeats AudioSeal detection on
    released models;
  - consent bypass in voice-cloning flows (defeating liveness or
    speaker-match verification);
  - prompt/SSML injection that escapes the supported SSML subset to
    alter behavior or leak data;
  - unsafe deserialization of checkpoints — released weights are
    **safetensors only**; any code path that loads pickle-based
    formats (`.pt`, `.bin`, `torch.load` with `weights_only=False`)
    from untrusted sources is a vulnerability.
- Supply-chain issues in our build, release, or dependency pinning.

The hosted MultiVoice Cloud service has its own reporting channel; use the
contact information on <https://voice.ebusinessglobe.com> for issues
that exist only in the hosted service.

## Out of scope

- Generated speech content that is merely low quality, mispronounced,
  or offensive without a security boundary being crossed (use the
  issue forms; misuse of the models → [RESPONSIBLE_AI.md](RESPONSIBLE_AI.md)).
- Attacks requiring physical access or a fully compromised host.
- Volumetric denial of service against the hosted service.
- Social engineering of maintainers or users.
- Findings from automated scanners without a demonstrated impact.
- Third-party dependencies' vulnerabilities with no exploitable path
  through MultiVoice (report those upstream; Dependabot tracks ours).

## Safe harbor

We support good-faith security research. If you make a good-faith
effort to comply with this policy — no privacy violations, no data
destruction, no service degradation, no disclosure before the agreed
embargo — we will not pursue or support legal action against you for
your research, and we will work with you to understand and fix the
issue. This safe harbor covers research on this repository's code and
released models; it does not authorize testing the hosted service or
other people's accounts.
