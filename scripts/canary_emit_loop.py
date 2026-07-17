from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.loop_seam import emit_action_items


def main() -> None:
    result = emit_action_items(
        [
            {
                "task": "주간 지표 리포트 파일 생성",
                "owner_name": "automation",
                "due_date": "2026-07-10",
                "priority": "낮음",
                "description": "Create a no-op draft report file for loop seam verification.",
            },
            {
                "task": "홍길동님이 고객에게 이메일 발송",
                "owner_name": "홍길동",
                "priority": "높음",
                "description": "Human-owned and customer-impacting item; must not enter the loop.",
            },
        ],
        meeting_ctx={
            "title": "Loop canary meeting",
            "date": "2026-07-09",
            "participants": ["automation"],
            "data_class": "internal",
            "transcript": "THIS_TRANSCRIPT_MUST_NOT_APPEAR_IN_WORK_ORDER",
        },
        meta={"low_confidence_sections": [], "unclear_speakers": []},
        enabled=True,
        inbox_dir=ROOT / ".loop" / "inbox",
        ledger_path=ROOT / ".loop" / "run_ledger.jsonl",
        run_id="00000000-0000-4000-8000-000000000001",
    )
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
