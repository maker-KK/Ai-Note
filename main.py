"""Whisper Recorder FastAPI app.

Upload audio -> whisper-cli -> Codex SDK summarize -> Notion pages.
Progress streamed over SSE.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv

# Load .env from this file's directory (works on Windows/macOS/Linux).
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from services import audio_control, google_calendar, notion, whisper  # noqa: E402
from services.app_config import AppConfig  # noqa: E402
from services.codex_auth import CodexAuthService  # noqa: E402
from services.jobs import JobStore  # noqa: E402
from services.pipeline import MeetingPipeline, MeetingProcessRequest  # noqa: E402
from services.transcription.benchmark_service import (  # noqa: E402
    TranscriptionBenchmarkService,
)
from services.uploads import UploadService  # noqa: E402


def _configure_logging() -> None:
    log_file_env = os.environ.get("LOG_FILE", "").strip()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file_env:
        from logging.handlers import RotatingFileHandler

        Path(log_file_env).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_file_env,
                maxBytes=10 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )


_configure_logging()
logger = logging.getLogger("whisper-recorder.main")

config = AppConfig.from_env(PROJECT_ROOT)
if config.transcription is not None:
    whisper.configure(config.transcription)
job_store = JobStore()
upload_service = UploadService(config)
codex_auth = CodexAuthService(config.codex_cli)
_max_transcription_concurrency = (
    config.transcription.max_concurrency if config.transcription is not None else 1
)
transcription_semaphore = asyncio.Semaphore(_max_transcription_concurrency)
pipeline = MeetingPipeline(config, transcription_semaphore)
benchmark_service = (
    TranscriptionBenchmarkService(
        config.transcription,
        transcription_semaphore,
        prepare_runtime=whisper.shutdown,
        activate_selection=whisper.reload,
    )
    if config.transcription is not None
    else None
)
benchmark_submission_lock = threading.Lock()


def _is_loopback_host(value: str) -> bool:
    hostname = urlsplit(f"//{value.strip()}").hostname
    if not hostname:
        return False
    if hostname.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def _benchmark_request_denial(request: Request) -> str | None:
    client_host = request.client.host if request.client is not None else ""
    request_host = request.headers.get("host", "")
    if not _is_loopback_host(client_host) or not _is_loopback_host(request_host):
        return "local benchmark access only"

    origin = request.headers.get("origin", "").strip()
    if origin:
        parsed_origin = urlsplit(origin)
        if (
            parsed_origin.scheme not in {"http", "https"}
            or parsed_origin.netloc.casefold() != request_host.casefold()
        ):
            return "cross-origin benchmark denied"
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await asyncio.to_thread(whisper.start)
        logger.info("transcription runtime ready")
    except Exception as e:
        logger.warning("transcription runtime warmup failed; CLI fallback may remain available: %s", e)
    try:
        notion.fetch_data_source_schema(os.environ["NOTION_MEETINGS_DS_ID"])
        notion.fetch_data_source_schema(os.environ["NOTION_TASKS_DS_ID"])
        logger.info("notion schemas cached")
    except Exception as e:
        logger.warning("notion schema warmup failed: %s", e)
    try:
        yield
    finally:
        await asyncio.to_thread(whisper.shutdown)


app = FastAPI(title="whisper-recorder", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def protect_benchmark_upload(request: Request, call_next: Any):
    if request.url.path == "/api/transcription/benchmark":
        denial = _benchmark_request_denial(request)
        if denial:
            return JSONResponse({"detail": denial}, status_code=403)
        if benchmark_submission_lock.locked():
            return JSONResponse(
                {"detail": "transcription benchmark already running"},
                status_code=429,
            )
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    transcription_status = whisper.status()
    managed = config.transcription
    whisper_cli_exists = (
        managed.cpu_cli.exists() or managed.vulkan_cli.exists()
        if managed is not None
        else whisper.WHISPER_CLI.exists()
    )
    model_exists = (
        managed.balanced_model.exists() or managed.quality_model.exists()
        if managed is not None
        else whisper.WHISPER_MODEL.exists()
    )
    return {
        "status": "ok",
        "whisper_cli_exists": whisper_cli_exists,
        "model_exists": model_exists,
        "transcription": transcription_status,
    }


@app.get("/api/transcription/status")
async def transcription_status() -> dict[str, Any]:
    return whisper.status()


@app.post("/api/transcription/benchmark")
async def transcription_benchmark(
    request: Request,
    file: UploadFile = File(...),
    glossary: str = Form(""),
    runs: int = Form(2, ge=1, le=5),
    language: str = Form("ko"),
) -> JSONResponse:
    if benchmark_service is None:
        raise HTTPException(status_code=503, detail="transcription is not configured")
    denial = _benchmark_request_denial(request)
    if denial:
        raise HTTPException(status_code=403, detail=denial)
    if not benchmark_submission_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="transcription benchmark already running")
    try:
        uploaded = await upload_service.save_audio(file)
        job = job_store.add(uploaded.job_id)
        asyncio.create_task(
            _run_transcription_benchmark(
                job,
                uploaded.path,
                glossary=glossary,
                runs=runs,
                language=language or "ko",
            )
        )
    except Exception:
        benchmark_submission_lock.release()
        raise
    return JSONResponse({"job_id": uploaded.job_id, "size": uploaded.size})


async def _run_transcription_benchmark(
    job: Any,
    audio_path: Path,
    *,
    glossary: str,
    runs: int,
    language: str,
) -> None:
    try:
        assert benchmark_service is not None
        await benchmark_service.run(
            job,
            audio_path,
            glossary=glossary,
            runs=runs,
            language=language,
        )
    finally:
        benchmark_submission_lock.release()


@app.get("/api/codex/status")
async def codex_status() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, codex_auth.status)


@app.post("/api/codex/login")
async def codex_login() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, codex_auth.start_login)
    except Exception as e:
        logger.exception("codex login spawn failed")
        raise HTTPException(status_code=500, detail=f"codex login 시작 실패: {e}")


@app.get("/api/mic/state")
async def mic_state() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, audio_control.get_mic_state)


@app.post("/api/mic/toggle")
async def mic_toggle() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, audio_control.toggle_mic_mute)


@app.post("/api/mic/volume")
async def mic_volume(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        volume = float(payload.get("volume"))
    except Exception as e:
        raise HTTPException(status_code=400, detail="volume must be a number between 0 and 1") from e
    if volume < 0 or volume > 1:
        raise HTTPException(status_code=400, detail="volume must be between 0 and 1")

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: audio_control.set_mic_volume(volume))


@app.get("/api/calendar/status")
async def calendar_status() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, google_calendar.get_status)


@app.post("/api/calendar/login")
async def calendar_login() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, google_calendar.start_login)
    except Exception as e:
        logger.exception("google calendar login start failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/calendar/current")
async def calendar_current() -> dict[str, Any]:
    loop = asyncio.get_event_loop()
    try:
        return await loop.run_in_executor(None, google_calendar.get_current_event)
    except Exception as e:
        logger.warning("google calendar current lookup failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(config.static_dir / "index.html")


@app.post("/api/process")
async def process(
    file: UploadFile = File(...),
    meeting_date: str = Form(...),
    participants: str = Form(""),
    project: str = Form("기타"),
    glossary: str = Form(""),
    prior_context: str = Form(""),
    meeting_note: str = Form(""),
    page_id: str = Form(""),
    calendar_id: str = Form(""),
    calendar_event_id: str = Form(""),
    audio_profile: str = Form("upload"),
    transcription_profile: str = Form("balanced"),
    enhance_audio: bool = Form(False),
) -> JSONResponse:
    if audio_profile not in {"system", "mic", "mix", "upload"}:
        raise HTTPException(status_code=400, detail="unsupported audio_profile")
    if transcription_profile not in {"fast", "balanced", "quality"}:
        raise HTTPException(status_code=400, detail="unsupported transcription_profile")
    uploaded = await upload_service.save_audio(file)
    job = job_store.add(uploaded.job_id)
    request = MeetingProcessRequest(
        audio_path=uploaded.path,
        meeting_date=meeting_date,
        participants_csv=participants,
        project_hint=project,
        glossary=glossary,
        prior_context=prior_context,
        audio_profile=audio_profile,
        transcription_profile=transcription_profile,
        enhance_audio=enhance_audio,
        meeting_note=meeting_note,
        page_id=page_id or None,
        calendar_id=calendar_id or None,
        calendar_event_id=calendar_event_id or None,
    )
    asyncio.create_task(pipeline.run(job, request))
    return JSONResponse({"job_id": uploaded.job_id, "size": uploaded.size})


@app.get("/api/status/{job_id}")
async def status(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")

    async def stream():
        yield {"data": json.dumps(job.snapshot(), ensure_ascii=False)}
        while True:
            try:
                event = await asyncio.wait_for(job.events.get(), timeout=30.0)
            except asyncio.TimeoutError:
                yield {"event": "ping", "data": "keep"}
                if job.finished:
                    break
                continue
            if event is None:
                break
            yield {"data": json.dumps(event, ensure_ascii=False)}

    return EventSourceResponse(stream())


if __name__ == "__main__":
    import uvicorn

    ssl_cert = os.environ.get("SSL_CERTFILE")
    ssl_key = os.environ.get("SSL_KEYFILE")
    ssl_kwargs = {}
    if ssl_cert and ssl_key:
        ssl_kwargs = {"ssl_certfile": ssl_cert, "ssl_keyfile": ssl_key}

    uvicorn.run(
        "main:app",
        host=config.app_host,
        port=config.app_port,
        reload=False,
        **ssl_kwargs,
    )
