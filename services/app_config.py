"""Application configuration value object."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from services.summary_grounding.config import SummaryGroundingConfig
from services.transcription.config import TranscriptionConfig


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    upload_dir: Path
    static_dir: Path
    max_file_mb: int
    allowed_exts: set[str] = field(default_factory=set)
    archive_dir: Path | None = None
    codex_cli: str | None = None
    app_host: str = "0.0.0.0"
    app_port: int = 8100
    loop_seam_enabled: bool = False
    loop_inbox_dir: Path | None = None
    loop_ledger_path: Path | None = None
    loop_data_class: str = "confidential"
    transcription: TranscriptionConfig | None = None
    summary_grounding: SummaryGroundingConfig | None = None

    @classmethod
    def from_env(cls, project_root: Path) -> "AppConfig":
        upload_dir = Path(os.environ.get("UPLOAD_DIR", str(project_root / "uploads")))
        archive_dir_env = os.environ.get("ARCHIVE_DIR", "").strip()
        config = cls(
            upload_dir=upload_dir,
            archive_dir=Path(archive_dir_env) if archive_dir_env else None,
            static_dir=project_root / "static",
            max_file_mb=int(os.environ.get("MAX_FILE_MB", "500")),
            allowed_exts={".mp3", ".wav", ".m4a", ".mp4", ".ogg", ".flac", ".webm", ".aac"},
            codex_cli=os.environ.get("CODEX_CLI") or shutil.which("codex") or shutil.which("codex.cmd"),
            app_host=os.environ.get("APP_HOST", "0.0.0.0"),
            app_port=int(os.environ.get("APP_PORT", "8100")),
            loop_seam_enabled=_env_bool("LOOP_SEAM_ENABLED", False),
            loop_inbox_dir=Path(os.environ.get("LOOP_INBOX_DIR", str(project_root / ".loop" / "inbox"))),
            loop_ledger_path=Path(os.environ.get("LOOP_LEDGER_PATH", str(project_root / ".loop" / "run_ledger.jsonl"))),
            loop_data_class=os.environ.get("LOOP_DATA_CLASS", "confidential"),
            transcription=TranscriptionConfig.from_env(project_root),
            summary_grounding=SummaryGroundingConfig.from_env(project_root),
        )
        config.upload_dir.mkdir(parents=True, exist_ok=True)
        return config
