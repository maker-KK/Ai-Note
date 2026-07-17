"""Run the transcription benchmark against a representative local recording."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from services.app_config import AppConfig
from services.transcription.benchmark_runtime import run_configured_benchmark


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the quality-gated CPU/Vulkan whisper.cpp benchmark.",
    )
    parser.add_argument("--file", required=True, type=Path)
    parser.add_argument("--glossary", default="")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--runs", type=int, default=2, choices=range(1, 6))
    return parser


def main() -> int:
    args = _parser().parse_args()
    source = args.file.expanduser().resolve()
    if not source.exists():
        raise SystemExit(f"Audio file not found: {source}")
    load_dotenv(PROJECT_ROOT / ".env")
    config = AppConfig.from_env(PROJECT_ROOT)
    if config.transcription is None:
        raise SystemExit("Transcription is not configured")

    result = run_configured_benchmark(
        config=config.transcription,
        audio_path=source,
        glossary=args.glossary,
        runs=args.runs,
        language=args.language,
    )
    output = {
        "selected": result.get("selected"),
        "report_json": result.get("report_json"),
        "report_markdown": result.get("report_markdown"),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
