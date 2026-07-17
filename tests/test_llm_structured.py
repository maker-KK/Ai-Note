from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

from services import llm


class LlmStructuredTests(unittest.TestCase):
    @patch.dict("services.llm.os.environ", {}, clear=True)
    @patch("services.llm._resolve_node", return_value="node")
    @patch("services.llm.subprocess.run")
    def test_call_codex_defaults_to_gpt_5_6_sol(
        self,
        run: Mock,
        _resolve_node: Mock,
    ) -> None:
        run.return_value = Mock(
            returncode=0,
            stdout='{"finalResponse":"{}","usage":null}',
            stderr="",
        )

        llm._call_codex(system_prompt="system", user_prompt="user")

        payload = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(payload["model"], "gpt-5.6-sol")

    @patch("services.llm._call_codex")
    def test_summarize_preserves_legacy_unstructured_call(self, call: Mock) -> None:
        call.return_value = ('{"meeting":{"title":"주간 회의"},"action_items":[]}', None)

        result = llm.summarize(
            transcript="김대리가 배포를 진행하기로 함",
            meeting_date="2026-07-11",
            participants_csv="김대리",
            project_hint="회의록자동화",
            glossary="",
            prior_context="이전 회의 참고",
        )

        self.assertEqual(result["meeting"]["title"], "주간 회의")
        self.assertEqual(call.call_count, 1)
        self.assertIsNone(call.call_args.kwargs.get("output_schema"))
        self.assertIn("김대리가 배포를 진행하기로 함", call.call_args.kwargs["user_prompt"])

    @patch("services.llm._call_codex")
    def test_summarize_preserves_legacy_json_fence_parsing(self, call: Mock) -> None:
        call.return_value = ('```json\n{"ok": true}\n```', {"input_tokens": 10})

        self.assertEqual(
            llm.summarize(
                transcript="회의 내용",
                meeting_date="2026-07-11",
            ),
            {"ok": True},
        )

    @patch("services.llm._call_codex")
    def test_generate_structured_passes_output_schema(self, call: Mock) -> None:
        call.return_value = ('{"schema_version":"v1","facts":[]}', {"input_tokens": 10})
        schema = {
            "type": "object",
            "properties": {"schema_version": {"type": "string"}},
            "required": ["schema_version"],
            "additionalProperties": False,
        }

        result = llm.generate_structured(
            system_prompt="system",
            user_prompt="user",
            output_schema=schema,
        )

        self.assertEqual(result["schema_version"], "v1")
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.kwargs["output_schema"], schema)

    @patch("services.llm._call_codex")
    def test_generate_structured_rejects_empty_output_schema_before_node(
        self,
        call: Mock,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "output_schema"):
            llm.generate_structured(
                system_prompt="system",
                user_prompt="user",
                output_schema={},
            )

        call.assert_not_called()

    @patch("services.llm._call_codex")
    def test_generate_structured_retries_invalid_json_once_with_same_schema(
        self,
        call: Mock,
    ) -> None:
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        call.side_effect = [("not-json", None), ('{"ok":true}', None)]

        result = llm.generate_structured(
            system_prompt="s",
            user_prompt="u",
            output_schema=schema,
        )

        self.assertEqual(result, {"ok": True})
        self.assertEqual(call.call_count, 2)
        self.assertIs(call.call_args_list[0].kwargs["output_schema"], schema)
        self.assertIs(call.call_args_list[1].kwargs["output_schema"], schema)
        self.assertIn("Return exactly one JSON object", call.call_args_list[1].kwargs["user_prompt"])

    @patch("services.llm._call_codex")
    def test_generate_structured_exposes_retry_json_parse_failure(self, call: Mock) -> None:
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        call.side_effect = [("not-json", None), ("still-not-json", None)]

        with self.assertRaises(json.JSONDecodeError):
            llm.generate_structured(
                system_prompt="s",
                user_prompt="u",
                output_schema=schema,
            )

        self.assertEqual(call.call_count, 2)


if __name__ == "__main__":
    unittest.main()
