import unittest
from copy import deepcopy
from unittest.mock import patch

from services import notion


def _plain_text(block):
    rich_text = block[block["type"]]["rich_text"]
    return "".join(part.get("text", {}).get("content", "") for part in rich_text)


class MeetingNoteBlocksTest(unittest.TestCase):
    def test_default_true_preserves_existing_positional_task_creation(self):
        summary = {
            "meeting": {"title": "기존 호출", "date": "2026-07-11"},
            "page_body_markdown": "## 완료",
            "action_items": [{"task": "기존 작업"}],
            "meta": {"recommended_status": "완료"},
        }
        meeting_schema = {"이름": {"type": "title"}}
        task_schema = {"이름": {"type": "title"}}

        with (
            patch(
                "services.notion.fetch_data_source_schema",
                side_effect=[meeting_schema, task_schema],
            ) as fetch,
            patch(
                "services.notion.create_page",
                side_effect=[
                    {"id": "m1", "url": "https://notion/m1"},
                    {"id": "t1"},
                ],
            ) as create,
        ):
            result = notion.create_meeting_and_tasks(
                "meetings",
                "tasks",
                summary,
                None,
                "기존 positional 메모",
            )

        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(create.call_count, 2)
        self.assertEqual(result["task_ids"], ["t1"])

    def test_truthy_non_bool_task_control_fails_closed(self):
        summary = {
            "meeting": {"title": "정확한 bool 검사", "date": "2026-07-11"},
            "page_body_markdown": "## 검토",
            "action_items": [{"task": "생성되면 안 되는 작업"}],
            "meta": {"recommended_status": "재정리필요"},
        }
        meeting_schema = {"이름": {"type": "title"}}
        task_schema = {"이름": {"type": "title"}}

        for value in ("false", 1, object()):
            with self.subTest(value=value):
                with (
                    patch(
                        "services.notion.fetch_data_source_schema",
                        side_effect=[meeting_schema, task_schema],
                    ) as fetch,
                    patch(
                        "services.notion.create_page",
                        side_effect=[
                            {"id": "m1", "url": "https://notion/m1"},
                            {"id": "task-should-not-exist"},
                        ],
                    ) as create,
                ):
                    result = notion.create_meeting_and_tasks(
                        "meetings",
                        "tasks",
                        summary,
                        allow_task_creation=value,
                    )

                fetch.assert_called_once_with("meetings")
                create.assert_called_once()
                self.assertEqual(result["task_ids"], [])

    def test_meeting_note_is_inserted_as_first_callout(self):
        summary = {"page_body_markdown": "## 요약\n- 결정사항 정리"}

        blocks = notion.build_meeting_page_blocks(
            summary,
            meeting_note="고객은 6월 중순 계약을 원함\n견적서 재확인",
        )

        self.assertEqual(blocks[0]["type"], "callout")
        self.assertIn("회의 중 메모", _plain_text(blocks[0]))
        self.assertIn("고객은 6월 중순 계약을 원함", _plain_text(blocks[0]))
        self.assertEqual(blocks[1]["type"], "heading_2")

    def test_blank_meeting_note_does_not_add_extra_block(self):
        summary = {"page_body_markdown": "## 요약\n- 결정사항 정리"}

        blocks = notion.build_meeting_page_blocks(summary, meeting_note=" \n ")

        self.assertEqual(blocks[0]["type"], "heading_2")

    def test_review_page_forbids_task_schema_fetch_and_preserves_summary(self):
        summary = {
            "meeting": {"title": "검토 회의", "date": "2026-07-11"},
            "page_body_markdown": "## 자동 검토 필요",
            "action_items": [{"task": "생성되면 안 되는 작업"}],
            "meta": {"recommended_status": "완료"},
        }
        original = deepcopy(summary)
        meeting_schema = {
            "이름": {"type": "title"},
            "상태": {"type": "status"},
        }

        with (
            patch(
                "services.notion.fetch_data_source_schema",
                return_value=meeting_schema,
            ) as fetch,
            patch(
                "services.notion.create_page",
                return_value={"id": "m1", "url": "https://notion/m1"},
            ) as create,
        ):
            result = notion.create_meeting_and_tasks(
                "meetings",
                "tasks",
                summary,
                allow_task_creation=False,
                status_override="재정리필요",
            )

        fetch.assert_called_once_with("meetings")
        create.assert_called_once()
        self.assertEqual(
            create.call_args.args[1]["상태"],
            {"status": {"name": "재정리필요"}},
        )
        self.assertEqual(result["task_ids"], [])
        self.assertEqual(summary, original)

    def test_existing_review_page_keeps_note_first_and_creates_no_tasks(self):
        summary = {
            "meeting": {"title": "기존 검토 회의", "date": "2026-07-11"},
            "page_body_markdown": "## 자동 검토 필요\n- 원문 확인",
            "action_items": [{"task": "생성되면 안 되는 작업"}],
            "meta": {"recommended_status": "완료"},
        }
        meeting_schema = {
            "이름": {"type": "title"},
            "상태": {"type": "status"},
        }

        with (
            patch(
                "services.notion.fetch_data_source_schema",
                return_value=meeting_schema,
            ) as fetch,
            patch("services.notion.update_page_properties") as update,
            patch("services.notion.append_children") as append,
            patch("services.notion.create_page") as create,
        ):
            result = notion.create_meeting_and_tasks(
                "meetings",
                "tasks",
                summary,
                existing_page_id="existing-page",
                meeting_note="회의 중 사용자 메모",
                allow_task_creation=False,
                status_override="재정리필요",
            )

        fetch.assert_called_once_with("meetings")
        update.assert_called_once()
        create.assert_not_called()
        blocks = append.call_args.args[1]
        self.assertEqual(blocks[0]["type"], "callout")
        self.assertIn("회의 중 사용자 메모", _plain_text(blocks[0]))
        self.assertEqual(result["task_ids"], [])


if __name__ == "__main__":
    unittest.main()
