# Architecture

## System boundary

AI Note separates the local recording and transcription path from optional cloud
integrations. The local runtime owns audio files, temporary PCM conversion, and
Whisper inference. The summary request is sent through the Codex SDK running
under the user's ChatGPT login session. Notion and Google Calendar are opt-in
destinations rather than prerequisites for the recording flow.

```mermaid
flowchart TB
    subgraph Device[Meeting owner's Windows device]
        UI[Browser UI]
        API[FastAPI application]
        FF[FFmpeg / FFprobe]
        WS[Managed whisper.cpp server]
        CLI[CPU whisper.cpp CLI fallback]
        UI --> API
        API --> FF
        FF --> WS
        FF --> CLI
    end

    API --> CX[Codex SDK / ChatGPT session]
    API -. optional .-> NT[Notion]
    API -. optional .-> GC[Google Calendar]
```

## Processing lifecycle

1. A user records in the browser or uploads an audio file.
2. The server validates the request and normalizes audio to the Whisper input
   format when necessary.
3. A managed `whisper.cpp` server handles the primary inference path. Keeping it
   alive avoids loading the model on every meeting.
4. If the server is unavailable, the runtime performs one controlled restart. If
   that still fails, it uses a CPU CLI fallback rather than silently dropping the
   job.
5. The transcript and optional user memo are converted into a structured meeting
   note through Codex.
6. The resulting note can be stored locally in the job result, then optionally
   archived to Notion and associated with a calendar event.

## Runtime decisions

### Persistent transcription service

Model initialization can take longer than a browser request. A dedicated local
server is therefore started once, health-checked, and reused for meetings. The
startup timeout must be tuned to the hardware: integrated GPUs can require more
than 30 seconds to load a large Turbo model.

### Backend selection

The reference approach supports CPU and Vulkan paths. A benchmark can choose a
validated local configuration, but correctness and availability take priority
over a synthetic throughput target. A CPU path remains available when Vulkan is
not installed or becomes unstable.

### Concurrency

The transcription runtime assumes one managed server and in-memory job state.
Run a single application worker unless the state and process-management model are
changed deliberately. Serializing heavyweight inference work also prevents two
meetings from competing for the same local GPU memory.

### Mobile microphone access

Modern mobile browsers require a secure context for microphone access. A phone
should open AI Note through a trusted HTTPS origin, including when a private
network overlay is used. A browser's home-screen web-app mode may maintain its
own permission state, so it should be verified independently from Safari.

## Integration boundaries

| Integration | Purpose | Required for transcription? |
| --- | --- | --- |
| Codex SDK | Structured summary generation | No, only required for AI summary |
| Notion | Archive a completed meeting note | No |
| Google Calendar | Meeting context and event linking | No |
| FFmpeg | Audio normalization and inspection | Yes for unsupported source formats |
| whisper.cpp | Local speech-to-text inference | Yes |

## Deliberate non-goals

- Sending raw audio to a hosted speech-to-text API by default.
- Publishing real meeting data, credentials, hardware paths, or model files.
- Claiming speed or accuracy gains without measurement on the target machine.
