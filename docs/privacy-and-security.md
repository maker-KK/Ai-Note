# Privacy and Security

## Data flow at a glance

| Data | Primary location | Notes |
| --- | --- | --- |
| Raw recording | Local device | Retain or delete according to the user's archive policy |
| Temporary normalized audio | Local device | Remove after the job when no longer needed |
| Transcript | Local application state and selected archive destination | Treat as meeting-confidential data |
| Summary request | Codex SDK under the user's ChatGPT session | Subject to the account and product terms that apply to that session |
| Notion / Calendar metadata | Optional third-party integration | Only present when the user connects it |

## Repository rules

Never commit the following to a public repository:

- `.env` files or configuration exports;
- API keys, OAuth client secret JSON, access tokens, refresh tokens, or session
  files;
- recordings, transcripts, generated summaries, raw Whisper JSON, or benchmark
  artifacts;
- personal Windows paths, internal DNS names, local IP addresses, or integration
  identifiers;
- logs that may contain prompts, meeting titles, or operational metadata.

Use the checked-in [configuration template](../.env.example) as a field guide;
fill real values only in an untracked `.env` file.

## Operational controls

1. Bind the managed Whisper service to `127.0.0.1`, not a network interface.
2. Expose the browser UI over HTTPS before requesting a phone microphone.
3. Confirm the active Codex login before processing a meeting. Re-authenticate
   with `codex login` when the session expires.
4. Use minimum-access OAuth credentials for Notion and Google Calendar, and
   disconnect integrations that are no longer needed.
5. Review the note before external archiving. A summary can contain confidential
   meeting decisions even when raw audio never leaves the device.
6. Rotate any credential that was accidentally printed, logged, or staged for
   Git. Removing it from a later commit does not remove it from history.

## Threat-model boundaries

Local transcription reduces exposure of raw audio, but it is not an encryption
system and does not replace endpoint security. Anyone with access to the Windows
account or its local storage can potentially access recordings and generated
artifacts. Use operating-system disk encryption, account protection, and an
appropriate retention policy for sensitive meetings.

## Reporting a security issue

Do not open a public issue for a potential credential leak or a vulnerability
that exposes meeting data. Use GitHub's private security advisory flow for this
repository instead; see [SECURITY.md](../SECURITY.md).
