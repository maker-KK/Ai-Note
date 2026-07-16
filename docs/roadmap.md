# Roadmap

This is a direction of travel, not a delivery commitment. Work is prioritized by
meeting-note reliability and privacy rather than by feature count.

## Reliability

- Make recording-device state and microphone failures easier to diagnose.
- Improve startup observability for large local Whisper models.
- Keep a tested CPU fallback for systems without a stable Vulkan path.

## Transcription quality

- Improve support for domain vocabulary through an optional glossary.
- Build repeatable evaluation sets that contain no real meeting data.
- Report measured quality and speed separately rather than inferring one from the
  other.

## Note quality

- Keep summaries grounded in the transcript and user-entered memo.
- Make decisions, owners, deadlines, and open questions easy to review before
  archiving.
- Preserve the difference between a fact in the meeting and an inference made by
  a summary model.

## Workflow integrations

- Improve calendar context selection and meeting-note linking.
- Keep Notion export optional and resilient to schema changes.
- Make local-only use fully useful without connecting third-party services.

## Public project hygiene

- Publish reproducible setup notes without publishing credentials or recordings.
- Add portable sample data only when it is synthetic and legally shareable.
- Keep benchmark claims tied to documented target hardware and test conditions.
