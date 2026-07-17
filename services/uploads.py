"""Upload validation and persistence."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, UploadFile

from services.app_config import AppConfig


@dataclass(frozen=True)
class UploadedAudio:
    job_id: str
    path: Path
    size: int


class UploadService:
    def __init__(self, config: AppConfig) -> None:
        self._config = config

    async def save_audio(self, file: UploadFile) -> UploadedAudio:
        filename = file.filename or "upload"
        suffix = Path(filename).suffix.lower()
        if suffix not in self._config.allowed_exts:
            raise HTTPException(status_code=400, detail=f"지원하지 않는 확장자: {suffix}")

        job_id = uuid.uuid4().hex[:12]
        dest = self._config.upload_dir / f"{job_id}{suffix}"
        size = 0
        max_bytes = self._config.max_file_mb * 1024 * 1024

        with dest.open("wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"파일이 {self._config.max_file_mb}MB를 초과합니다.")
                out.write(chunk)

        return UploadedAudio(job_id=job_id, path=dest, size=size)
