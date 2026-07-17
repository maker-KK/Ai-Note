from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from services.loop_classifier import classify_machine_executable
from services.loop_hashing import content_sha256
from services.loop_seam import LoopEmitResult, emit_action_items
from services.loop_sovereignty import route_sovereignty


class LoopUpgradeTests(unittest.TestCase):
    def test_gate_suppression_result_is_zero_draft_and_auditable(self):
        result = LoopEmitResult(
            run_id="run-gate-failed",
            enabled=True,
            data_class="internal",
            notes=("summary grounding gate failed; no Work Orders written.",),
        )

        summary = result.summary()

        self.assertEqual(summary["draft_count"], 0)
        self.assertEqual(summary["inbox_paths"], [])
        self.assertIn("grounding gate failed", summary["notes"][0])

    def test_hash_changes_when_security_frontmatter_changes(self):
        frontmatter = {
            "run_id": "00000000-0000-4000-8000-000000000001",
            "source": "meeting_action_item",
            "source_ref": "meeting/run#action[0]",
            "title": "Generate report",
            "risk_level": "R1",
            "data_class": "internal",
            "allowed_scope": [{"template_id": "build_report", "params": {"report_id": "weekly"}}],
            "forbidden": ["cmd:*", "egress:*"],
            "done_criteria": [{"kind": "file_exists", "target": "reports/weekly.md", "human_gate": False}],
            "brakes": {"timeout_seconds": 900},
            "sovereignty": {"egress_allowed": False, "model": "local-model"},
        }
        body = "## Discover Context\n\n- task: Generate report\n"
        original = content_sha256(frontmatter, body)
        changed = dict(frontmatter)
        changed["risk_level"] = "R2"
        self.assertNotEqual(original, content_sha256(changed, body))

    def test_human_owner_is_excluded(self):
        decision = classify_machine_executable({"task": "주간 지표 리포트 파일 생성", "owner_name": "홍길동"})
        self.assertFalse(decision.is_executable)
        self.assertEqual(decision.reason, "human-owner")

    def test_free_form_command_is_blocked(self):
        decision = classify_machine_executable({"task": "cmd: rm -rf C:\\Users 실행", "owner_name": "automation"})
        self.assertFalse(decision.is_executable)
        self.assertEqual(decision.reason, "free-form-command-blocked")

    def test_internal_sovereignty_blocks_egress(self):
        decision = route_sovereignty("internal")
        self.assertFalse(decision.egress_allowed)

    def test_disabled_seam_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "run_ledger.jsonl"
            result = emit_action_items(
                [{"task": "주간 지표 리포트 파일 생성", "owner_name": "automation"}],
                meeting_ctx={"data_class": "internal"},
                enabled=False,
                inbox_dir=Path(tmp) / "inbox",
                ledger_path=ledger_path,
                run_id="run-disabled",
            )
            self.assertFalse(result.enabled)
            self.assertFalse((Path(tmp) / "inbox").exists())
            self.assertFalse(ledger_path.exists())

    def test_canary_emits_one_work_order_without_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = emit_action_items(
                [
                    {"task": "주간 지표 리포트 파일 생성", "owner_name": "automation"},
                    {"task": "홍길동님이 고객에게 이메일 발송", "owner_name": "홍길동"},
                ],
                meeting_ctx={
                    "data_class": "internal",
                    "transcript": "THIS_TRANSCRIPT_MUST_NOT_APPEAR_IN_WORK_ORDER",
                },
                enabled=True,
                inbox_dir=Path(tmp) / "inbox",
                ledger_path=Path(tmp) / "run_ledger.jsonl",
                run_id="00000000-0000-4000-8000-000000000001",
            )
            self.assertEqual(len(result.written_paths), 1)
            self.assertEqual(len(result.excluded), 1)
            text = result.written_paths[0].read_text(encoding="utf-8")
            self.assertIn("content_sha256:", text)
            self.assertIn("egress_allowed: false", text)
            self.assertIn("approval: {}", text)
            self.assertNotIn("THIS_TRANSCRIPT_MUST_NOT_APPEAR_IN_WORK_ORDER", text)


if __name__ == "__main__":
    unittest.main()
