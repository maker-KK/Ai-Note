from __future__ import annotations

import math
import unittest

from services.summary_grounding.evidence import (
    build_evidence_chunks,
    build_evidence_ledger,
    evidence_excerpt,
    normalize_evidence_text,
)
from services.summary_grounding.models import LEDGER_SCHEMA_VERSION


class SummaryEvidenceTests(unittest.TestCase):
    def test_ledger_discards_empty_segments_and_is_deterministic(self) -> None:
        segments = [
            {"start": 0.0, "end": 1.0, "text": "  첫 번째 결정  "},
            {"start": 1.0, "end": 2.0, "text": "  "},
            {"start": 2.0, "end": 3.0, "text": "두 번째 실행 항목"},
        ]

        first = build_evidence_ledger(segments)
        second = build_evidence_ledger(segments)

        self.assertEqual(first.schema_version, LEDGER_SCHEMA_VERSION)
        self.assertEqual(
            [unit.evidence_id for unit in first.units],
            ["E000001", "E000002"],
        )
        self.assertEqual(first.transcript_sha256, second.transcript_sha256)
        self.assertEqual(
            first.transcript_sha256,
            "2b335246fc9ad43608460125a6164b86ede4999a10b16c27f10744b27fe43a90",
        )
        self.assertTrue(
            all(unit.transcript_sha256 == first.transcript_sha256 for unit in first.units)
        )

    def test_hash_uses_nfc_text_boundaries_not_timestamp_jitter(self) -> None:
        first = build_evidence_ledger(
            [
                {"start": 0.0001, "end": 1.0001, "text": "g\u0301 나"},
                {"start": 1.0, "end": 2.0, "text": "다"},
            ]
        )
        second = build_evidence_ledger(
            [
                {"start": 0.009, "end": 1.009, "text": "ǵ   나"},
                {"start": 1.01, "end": 2.01, "text": "다"},
            ]
        )
        self.assertEqual(first.transcript_sha256, second.transcript_sha256)

        left = build_evidence_ledger(
            [{"start": 0, "end": 1, "text": "ab"}, {"start": 1, "end": 2, "text": "c"}]
        )
        right = build_evidence_ledger(
            [{"start": 0, "end": 1, "text": "a"}, {"start": 1, "end": 2, "text": "bc"}]
        )
        self.assertNotEqual(left.transcript_sha256, right.transcript_sha256)

    def test_normalizes_unicode_whitespace_and_keeps_timestamps_outside_hash(self) -> None:
        ledger = build_evidence_ledger(
            [
                {"start": 0.0004, "end": 1.23456, "text": "\tA\u00a0 B\nC  "},
                {"start": 1.235, "end": 2.0, "text": "D"},
            ]
        )

        self.assertEqual(normalize_evidence_text("\tg\u0301\u00a0  나\n"), "ǵ 나")
        self.assertEqual([unit.text for unit in ledger.units], ["A B C", "D"])
        self.assertEqual(ledger.units[0].start, 0.0)
        self.assertEqual(ledger.units[0].end, 1.235)
        self.assertEqual(ledger.units[1].start, 1.235)

        jittered = build_evidence_ledger(
            [
                {"start": 0.009, "end": 1.111, "text": "A B C"},
                {"start": 1.222, "end": 2.333, "text": "D"},
            ]
        )
        self.assertEqual(ledger.transcript_sha256, jittered.transcript_sha256)
        self.assertNotEqual(ledger.units[0].start, jittered.units[0].start)

    def test_rejects_invalid_timestamps(self) -> None:
        invalid_cases = [
            [{"start": -0.001, "end": 1.0, "text": "negative"}],
            [{"start": -0.0004, "end": 1.0, "text": "rounded negative"}],
            [{"start": 1.0, "end": 1.0, "text": "zero"}],
            [{"start": 2.0, "end": 1.0, "text": "backwards"}],
            [{"start": 0.0004, "end": 0.00049, "text": "rounded zero"}],
            [{"start": math.nan, "end": 1.0, "text": "nan"}],
            [{"start": 0.0, "end": math.inf, "text": "inf"}],
            [{"start": "soon", "end": 1.0, "text": "bad"}],
        ]

        for segments in invalid_cases:
            with self.subTest(segments=segments):
                with self.assertRaises(ValueError):
                    build_evidence_ledger(segments)

    def test_rejects_non_string_segment_text(self) -> None:
        for text in (None, 42):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    build_evidence_ledger(
                        [{"start": 0.0, "end": 1.0, "text": text}]
                    )

    def test_chunks_overlap_without_splitting_units(self) -> None:
        segments = [{"start": i, "end": i + 1, "text": "가" * 5000} for i in range(10)]
        ledger = build_evidence_ledger(segments)

        chunks = build_evidence_chunks(
            ledger,
            max_chunks=4,
            target_chars=12000,
            overlap_units=1,
        )

        self.assertLessEqual(len(chunks), 4)
        self.assertEqual(chunks[0].units[-1].evidence_id, chunks[1].units[0].evidence_id)
        self.assertEqual(
            {unit.evidence_id for chunk in chunks for unit in chunk.units},
            {unit.evidence_id for unit in ledger.units},
        )

    def test_exact_eight_unit_core_two_overlap_one_chunk_sequence(self) -> None:
        segments = [
            {"start": index, "end": index + 1, "text": "x" * 3}
            for index in range(8)
        ]
        ledger = build_evidence_ledger(segments)

        chunks = build_evidence_chunks(
            ledger,
            max_chunks=4,
            target_chars=6,
            overlap_units=1,
        )

        self.assertEqual(
            [[unit.evidence_id for unit in chunk.units] for chunk in chunks],
            [
                ["E000001", "E000002"],
                ["E000002", "E000003", "E000004"],
                ["E000004", "E000005", "E000006"],
                ["E000006", "E000007", "E000008"],
            ],
        )
        self.assertEqual(
            [chunk.chunk_id for chunk in chunks],
            ["C000001", "C000002", "C000003", "C000004"],
        )

    def test_small_meeting_produces_one_chunk_and_excerpt_preserves_order(self) -> None:
        ledger = build_evidence_ledger(
            [
                {"start": 10, "end": 11, "text": "first"},
                {"start": 11, "end": 12, "text": "second"},
                {"start": 12, "end": 13, "text": "third"},
            ]
        )

        chunks = build_evidence_chunks(ledger, max_chunks=4, target_chars=12000)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(
            [unit.evidence_id for unit in chunks[0].units],
            ["E000001", "E000002", "E000003"],
        )
        self.assertEqual(evidence_excerpt(ledger, ["E000003", "E000001"]), "first\nthird")

    def test_validates_chunk_arguments(self) -> None:
        ledger = build_evidence_ledger([{"start": 0, "end": 1, "text": "one"}])

        for kwargs in (
            {"max_chunks": 0},
            {"max_chunks": 5},
            {"target_chars": 0},
            {"overlap_units": -1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    build_evidence_chunks(ledger, **kwargs)


if __name__ == "__main__":
    unittest.main()
