"""Codex CLI login state and login launcher."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any


logger = logging.getLogger("whisper-recorder.codex_auth")
_SERVICE_TIER_RE = re.compile(r'(?m)^(\s*service_tier\s*=\s*)"([^"]+)"(\s*(?:#.*)?)$')
_VALID_SERVICE_TIERS = {"fast", "flex"}
_MODEL_REASONING_EFFORT_RE = re.compile(r'(?m)^(\s*model_reasoning_effort\s*=\s*)"([^"]+)"(\s*(?:#.*)?)$')
_VALID_MODEL_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}


def _default_codex_config_path() -> Path:
    codex_home = os.environ.get("CODEX_HOME")
    if codex_home:
        return Path(codex_home) / "config.toml"
    return Path.home() / ".codex" / "config.toml"


def repair_invalid_service_tier(config_path: Path | None = None) -> bool:
    path = config_path or _default_codex_config_path()
    if not path.exists():
        return False

    text = path.read_text(encoding="utf-8")
    match = _SERVICE_TIER_RE.search(text)
    if not match:
        return False

    current = match.group(2)
    if current in _VALID_SERVICE_TIERS:
        return False

    repaired = _SERVICE_TIER_RE.sub(r'\1"fast"\3', text, count=1)
    path.write_text(repaired, encoding="utf-8")
    logger.info("repaired invalid Codex service_tier=%s to fast in %s", current, path)
    return True


def repair_invalid_codex_config(config_path: Path | None = None) -> bool:
    path = config_path or _default_codex_config_path()
    if not path.exists():
        return False

    repaired = repair_invalid_service_tier(path)
    text = path.read_text(encoding="utf-8")
    match = _MODEL_REASONING_EFFORT_RE.search(text)
    if not match or match.group(2) in _VALID_MODEL_REASONING_EFFORTS:
        return repaired

    current = match.group(2)
    path.write_text(_MODEL_REASONING_EFFORT_RE.sub(r'\1"xhigh"\3', text, count=1), encoding="utf-8")
    logger.info("repaired invalid Codex model_reasoning_effort=%s to xhigh in %s", current, path)
    return True


class CodexAuthService:
    def __init__(self, codex_cli: str | None) -> None:
        self._codex_cli = codex_cli
        self._login_proc: subprocess.Popen | None = None

    def status(self) -> dict[str, Any]:
        if not self._codex_cli:
            return {"logged_in": False, "label": "Codex CLI를 PATH에서 찾을 수 없습니다", "available": False}
        repaired = False
        try:
            repaired = repair_invalid_codex_config()
            proc = subprocess.run(
                [self._codex_cli, "login", "status"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            result = {"logged_in": False, "label": "상태 확인 시간 초과", "available": True}
        except Exception as e:
            result = {"logged_in": False, "label": f"상태 확인 실패: {e}", "available": True}
        else:
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            text = out or err or "응답 없음"
            logged_in = "Logged in" in text and "Not logged in" not in text
            result = {"logged_in": logged_in, "label": text, "available": True}

        result["config_repaired"] = repaired
        result["login_in_progress"] = bool(self._login_proc and self._login_proc.poll() is None)
        return result

    def start_login(self) -> dict[str, Any]:
        if not self._codex_cli:
            raise RuntimeError("codex CLI not on PATH")

        repaired = repair_invalid_codex_config()

        if self._login_proc and self._login_proc.poll() is None:
            return {
                "started": False,
                "pid": self._login_proc.pid,
                "message": "이미 로그인 진행 중입니다. 브라우저에서 인증을 완료해주세요.",
                "config_repaired": repaired,
            }

        creationflags = 0
        if os.name == "nt":
            creationflags = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )

        self._login_proc = subprocess.Popen(
            [self._codex_cli, "login"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
        logger.info("codex login spawned pid=%s", self._login_proc.pid)
        return {
            "started": True,
            "pid": self._login_proc.pid,
            "message": "브라우저에서 ChatGPT 로그인을 완료해주세요.",
            "config_repaired": repaired,
        }
