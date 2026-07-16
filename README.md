# AI Note

AI Note is a local-first meeting note workflow for Windows. It records or accepts
meeting audio, transcribes it on the local machine with `whisper.cpp`, creates a
structured summary through the Codex SDK using a ChatGPT login session, and can
optionally archive the result in Notion or associate it with Google Calendar.

This repository is a public project overview and safe configuration reference. It
intentionally contains no meeting recordings, transcripts, tokens, OAuth files,
personal paths, model binaries, or deployment-specific settings.

## Why this project exists

Meeting notes should be useful without making raw audio handling opaque. AI Note
keeps transcription close to the laptop, makes integrations optional, and treats
authentication and data retention as first-class operational concerns.

## Workflow

```mermaid
flowchart LR
    A[Browser recording or upload] --> B[Audio normalization]
    B --> C[Local whisper.cpp server]
    C --> D{Server healthy?}
    D -->|yes| E[Structured transcript]
    D -->|no| F[One restart, then CPU CLI fallback]
    F --> E
    E --> G[Codex summary]
    G --> H[Meeting note with decisions and actions]
    H --> I[Optional Notion archive]
    H --> J[Optional Google Calendar link]
```

## Current capabilities

| Area | Capability |
| --- | --- |
| Audio capture | Browser recording, file upload, input-device controls, and in-meeting scratch notes |
| Transcription | Local `whisper.cpp` runtime with a persistent server, Vulkan support, and CPU fallback |
| Summary | Structured meeting title, decisions, discussion points, and action items using Codex |
| Integrations | Optional Notion archive and Google Calendar context/linking |
| Reliability | Runtime status, login status, server health, benchmark support, and explicit fallback behavior |
| Mobile use | HTTPS-aware browser usage for microphone permission on phones |

## Design principles

1. **Local-first transcription.** Audio preprocessing and Whisper inference run on
   the meeting owner's machine.
2. **Transparent summarization.** Summaries are generated through the Codex SDK
   under the signed-in ChatGPT account. The account's applicable product and data
   handling terms still apply to that summary request.
3. **Optional integrations.** Notion and Google Calendar are not required for
   recording or transcription.
4. **Explicit degradation.** A persistent Whisper server is preferred; the app
   can retry it once and then fall back to a CPU CLI path when needed.
5. **No secret material in Git.** Real configuration stays in an ignored `.env`
   file. The checked-in [`.env.example`](.env.example) has placeholders only.

## Repository scope

This is not a turnkey installer or a source distribution of a live meeting
service. It documents the reference architecture and the operational boundaries
needed to build and run a local AI meeting-note workflow responsibly.

- [Architecture](docs/architecture.md)
- [Privacy and security](docs/privacy-and-security.md)
- [Roadmap](docs/roadmap.md)
- [Security reporting](SECURITY.md)

## Reference environment

The current reference implementation targets Windows 11 with Python, Node.js,
FFmpeg, `whisper.cpp`, and optionally Vulkan. Codex summaries require a valid
local ChatGPT session established with `codex login`.

For a public or shared deployment, use a valid HTTPS origin before requesting a
microphone permission from a mobile browser. Browser microphone permission is
intentionally restricted on insecure origins.

## Public repository checklist

Before adding implementation material here, verify that it does not contain:

- recordings, transcripts, or screen captures from real meetings;
- `.env` files, API keys, OAuth client secrets, session tokens, or browser data;
- personal file paths, internal host names, database identifiers, or calendar IDs;
- generated logs, benchmark artifacts, or raw model output.

The repository's [`.gitignore`](.gitignore) excludes the common local artifacts,
but review every staged file before publishing.
