from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.generation.generate import (
    GenerationContext,
    _normalize_answer_mode,
    _normalize_evidence_selection,
    _selector_candidates_for_prompt,
    generate_answer,
)
from src.generation.prompts import EVIDENCE_SELECTOR_SYSTEM_PROMPT
from src.tools.retrieval import _parse_query_extraction_records


class FixedHyperGraphRAGGenerationTests(unittest.TestCase):
    def test_selector_prompt_names_exact_inspectable_evidence_types(self) -> None:
        prompt = EVIDENCE_SELECTOR_SYSTEM_PROMPT

        for evidence_type in ("picture", "table", "formula", "code"):
            with self.subTest(evidence_type=evidence_type):
                self.assertIn(evidence_type, prompt)
        self.assertIn("linked evidence blocks", prompt)
        self.assertNotIn("figures, formulas", prompt)

    def test_answer_mode_accepts_only_default_or_rq1(self) -> None:
        self.assertEqual(_normalize_answer_mode(None), "default")
        self.assertEqual(_normalize_answer_mode("default"), "default")
        self.assertEqual(_normalize_answer_mode("rq1"), "rq1")

        for alias in ("explain", "explanatory", "short", "evaluation"):
            with self.subTest(alias=alias):
                with self.assertRaises(ValueError):
                    _normalize_answer_mode(alias)

    def test_query_extraction_parser_accepts_original_hypergraphrag_records(self) -> None:
        parsed = _parse_query_extraction_records(
            '("hyper-relation"<|>"BTC prices are organized by month."<|>8)##'
            '("entity"<|>"BTC"<|>"asset"<|>"Bitcoin."<|>95)<|COMPLETE|>'
        )

        self.assertEqual(parsed["high_level_keywords"], ["<hyperedge>BTC prices are organized by month."])
        self.assertEqual(parsed["low_level_keywords"], ["BTC"])

    def test_selector_prompt_context_is_candidate_compact(self) -> None:
        context = _selector_candidates_for_prompt(
            [
                {
                    "evidence_block_id": "eb_000001",
                    "type": "table",
                    "page": 3,
                    "projection_text": "x" * 1000,
                    "linked_hyperedge_ids": ["h_000001"],
                    "linked_hyperedges": [
                        {
                            "hyperedge_id": "h_000001",
                            "type": "table",
                            "description": "y" * 700,
                        }
                    ],
                }
            ]
        )

        self.assertEqual(context[0]["evidence_block_id"], "eb_000001")
        self.assertLessEqual(len(context[0]["projection_text"]), 700)
        self.assertLessEqual(len(context[0]["linked_hyperedges"][0]["description"]), 500)

    def test_selector_validation_accepts_only_retrieved_linked_evidence(self) -> None:
        with _tool_fixture() as tools:
            candidates = [{"evidence_block_id": "eb_000001", "linked_hyperedge_ids": ["h_000001"]}]

            selected = _normalize_evidence_selection(
                {
                    "inspect_requests": [
                        {
                            "evidence_block_id": "eb_000001",
                            "projection_query": "Inspect the BTC monthly price change.",
                            "linked_hyperedge_ids": ["h_000001"],
                            "selection_note": "chart may answer the question",
                        },
                        {
                            "evidence_block_id": "eb_000001",
                            "projection_query": "duplicate request",
                        },
                    ],
                    "selection_notes": {
                        "eb_000001": "chart may answer the question",
                        "eb_000002": "why not selected should be ignored",
                    },
                },
                candidates=candidates,
                context=tools,
            )

            self.assertEqual(selected["inspect_evidence_block_ids"], ["eb_000001"])
            self.assertEqual(
                selected["inspect_requests"][0]["projection_query"],
                "Inspect the BTC monthly price change.",
            )
            self.assertEqual(
                selected["selection_notes"],
                {"eb_000001": "chart may answer the question"},
            )
            with self.assertRaises(RuntimeError):
                _normalize_evidence_selection(
                    {
                        "inspect_requests": [
                            {
                                "evidence_block_id": "eb_000002",
                                "projection_query": "Inspect unretrieved evidence.",
                            }
                        ]
                    },
                    candidates=candidates,
                    context=tools,
                )
            with self.assertRaises(RuntimeError):
                _normalize_evidence_selection(
                    {"inspect_requests": [{"evidence_block_id": "eb_000001"}]},
                    candidates=candidates,
                    context=tools,
                )

    def test_generate_answer_retrieves_selects_inspects_and_answers(self) -> None:
        with _generation_fixture(evidence_count=2) as fixture:
            stages: list[str] = []
            final_prompts: list[str] = []

            def fake_json(_request, *, stage, context=None, **_kwargs):
                stages.append(stage)
                if stage == "generate_evidence_selector":
                    return {
                        "inspect_requests": [
                            {
                                "evidence_block_id": "eb_000001",
                                "projection_query": "Read the BTC monthly price change from the table.",
                                "linked_hyperedge_ids": ["h_000001"],
                                "selection_note": "table may contain the requested value",
                            },
                            {
                                "evidence_block_id": "eb_000002",
                                "projection_query": "Check whether the figure shows the requested comparison.",
                                "linked_hyperedge_ids": ["h_000001"],
                                "selection_note": "figure may contain the requested comparison",
                            },
                        ],
                        "selection_notes": {
                            "eb_000001": "table may contain the requested value",
                            "eb_000002": "figure may contain the requested comparison",
                        },
                    }
                if stage == "generate_invest_evidence_block":
                    return {
                        "items": [
                            {
                                "evidence_block_id": "eb_000001",
                                "relevant": True,
                                "semantic_projection": "The table gives the queried BTC monthly price change.",
                                "answer": "BTC changed by 7.",
                                "support": "visible table value",
                                "note": "The table answers the query.",
                            },
                            {
                                "evidence_block_id": "eb_000002",
                                "relevant": False,
                                "semantic_projection": None,
                                "answer": None,
                                "support": None,
                                "note": "The figure is not needed.",
                            },
                        ]
                    }
                raise AssertionError(stage)

            with _patched_generation(
                fixture,
                json_side_effect=fake_json,
                text_side_effect=lambda request, **_kwargs: (
                    final_prompts.append(request["messages"][-1]["content"])
                    or "BTC changed by 7."
                ),
            ):
                result = generate_answer(
                    question="What is the BTC price change in Figure A?",
                    graph_path=fixture.graph_path,
                    evidence_blocks_path=fixture.evidence_path,
                    model="test-model",
                    vdb_manifest_path=fixture.root / "manifest.json",
                )

            self.assertEqual(
                [call["tool"] for call in result["tool_calls"]],
                [
                    "retrieve",
                    "select_evidence",
                    "invest_evidence_block",
                    "invest_evidence_block",
                    "answer",
                ],
            )
            self.assertEqual(result["tool_calls"][0]["arguments"]["top_hyperedges"], 60)
            self.assertEqual(result["tool_calls"][0]["arguments"]["max_expanded_hyperedges"], 50)
            self.assertEqual(
                result["tool_calls"][2]["arguments"]["projection_query"],
                "Read the BTC monthly price change from the table.",
            )
            self.assertEqual(
                result["tool_calls"][3]["arguments"]["projection_query"],
                "Check whether the figure shows the requested comparison.",
            )
            self.assertEqual(
                result["answer_source_selection"]["crop_ids"],
                ["eb_000001", "eb_000002"],
            )
            interpretations = [
                observation["data"]["crop_interpretation"]
                for observation in result["observations"]
                if observation.get("tool") == "invest_evidence_block"
            ]
            self.assertEqual(
                interpretations[0]["items"][0]["semantic_projection"],
                "The table gives the queried BTC monthly price change.",
            )
            self.assertIn(
                "The table gives the queried BTC monthly price change.",
                final_prompts[0],
            )
            self.assertIn(
                "---Query-conditioned inspected evidence semantic projections---",
                final_prompts[0],
            )
            self.assertEqual(result["used_multimodal"], True)
            self.assertLess(
                stages.index("generate_evidence_selector"),
                stages.index("generate_invest_evidence_block"),
            )

    def test_generate_answer_allows_selector_to_skip_inspection(self) -> None:
        with _generation_fixture(evidence_count=1) as fixture:
            def fake_json(_request, *, stage, context=None, **_kwargs):
                if stage == "generate_evidence_selector":
                    return {
                        "inspect_requests": [],
                        "selection_notes": {},
                    }
                raise AssertionError(stage)

            with _patched_generation(
                fixture,
                json_side_effect=fake_json,
                text_side_effect=["BTC changed as described by the hyperedge."],
            ):
                result = generate_answer(
                    question="What is the BTC price change in Figure A?",
                    graph_path=fixture.graph_path,
                    evidence_blocks_path=fixture.evidence_path,
                    model="test-model",
                    vdb_manifest_path=fixture.root / "manifest.json",
                )

            self.assertEqual(
                [call["tool"] for call in result["tool_calls"]],
                ["retrieve", "select_evidence", "answer"],
            )
            self.assertFalse(result["used_multimodal"])
            self.assertEqual(result["answer_source_selection"]["crop_ids"], [])

    def test_rq1_uses_same_retrieval_selector_and_inspection_trace(self) -> None:
        with _generation_fixture(evidence_count=1) as fixture:
            def fake_json(_request, *, stage, context=None, **_kwargs):
                if stage == "generate_evidence_selector":
                    return {
                        "inspect_requests": [
                            {
                                "evidence_block_id": "eb_000001",
                                "projection_query": "Read the table value needed for the direct answer.",
                                "linked_hyperedge_ids": ["h_000001"],
                                "selection_note": "native table may contain answer",
                            }
                        ],
                        "selection_notes": {"eb_000001": "native table may contain answer"},
                    }
                if stage == "generate_invest_evidence_block":
                    return {
                        "items": [
                            {
                                "evidence_block_id": "eb_000001",
                                "relevant": True,
                                "semantic_projection": "The crop shows the value needed for the direct answer.",
                                "answer": "7",
                                "support": "visible value",
                                "note": "The table supports the answer.",
                            }
                        ]
                    }
                raise AssertionError(stage)

            with _patched_generation(
                fixture,
                json_side_effect=fake_json,
                text_side_effect=["The answer is 7.", "7"],
            ):
                default_result = generate_answer(
                    question="What is the BTC price change in Figure A?",
                    graph_path=fixture.graph_path,
                    evidence_blocks_path=fixture.evidence_path,
                    model="test-model",
                    vdb_manifest_path=fixture.root / "manifest.json",
                )
                rq1_result = generate_answer(
                    question="What is the BTC price change in Figure A?",
                    graph_path=fixture.graph_path,
                    evidence_blocks_path=fixture.evidence_path,
                    model="test-model",
                    answer_mode="rq1",
                    vdb_manifest_path=fixture.root / "manifest.json",
                )

            self.assertEqual(
                [call["tool"] for call in default_result["tool_calls"][:-1]],
                [call["tool"] for call in rq1_result["tool_calls"][:-1]],
            )
            self.assertEqual(rq1_result["answer"], "7")


class _GenerationFixture:
    def __init__(self, root: Path, graph_path: Path, evidence_path: Path) -> None:
        self.root = root
        self.graph_path = graph_path
        self.evidence_path = evidence_path


class _generation_fixture:
    def __init__(self, *, evidence_count: int) -> None:
        self.evidence_count = evidence_count

    def __enter__(self) -> _GenerationFixture:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        graph_path = root / "graph.json"
        evidence_path = root / "evidence_blocks.json"
        blocks = []
        for index in range(1, self.evidence_count + 1):
            crop_path = root / f"crop_{index}.png"
            crop_path.write_bytes(b"png")
            blocks.append(
                {
                    "id": f"eb_{index:06d}",
                    "type": "table" if index == 1 else "picture",
                    "source": f"fixture:p{index}",
                    "page": index,
                    "crop_path": str(crop_path),
                    "bbox": None,
                    "text": f"Figure A evidence crop {index}.",
                    "linked_hyperedge_ids": ["h_000001"],
                    "linked_node_ids": ["n_000001"],
                }
            )
        graph_path.write_text(
            json.dumps(
                {
                    "document_id": "fixture",
                    "nodes": [
                        {
                            "id": "n_000001",
                            "name": "BTC",
                            "entity_type": "asset",
                            "description": "Bitcoin.",
                        }
                    ],
                    "hyperedges": [
                        {
                            "id": "h_000001",
                            "type": "table",
                            "description": "Figure A organizes BTC prices by month.",
                            "nodes": ["n_000001"],
                            "pages": [1],
                            "evidence_block_ids": [block["id"] for block in blocks],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        evidence_path.write_text(
            json.dumps({"document_id": "fixture", "blocks": blocks}),
            encoding="utf-8",
        )
        self.fixture = _GenerationFixture(root, graph_path, evidence_path)
        return self.fixture

    def __exit__(self, exc_type, exc, tb) -> None:
        self.tmp.cleanup()


class _patched_generation:
    def __init__(self, fixture: _GenerationFixture, *, json_side_effect, text_side_effect) -> None:
        self.fixture = fixture
        self.json_side_effect = json_side_effect
        self.text_side_effect = text_side_effect

    def __enter__(self):
        self.patchers = [
            patch("src.generation.generate.usable_vdb_manifest", return_value=True),
            patch("src.generation.generate.call_llm_json", side_effect=self.json_side_effect),
            patch("src.generation.generate.call_llm_text", side_effect=self.text_side_effect),
            patch(
                "src.generation.generate.hypergraphrag_retrieve",
                return_value={
                    "hyperedges": [
                        {
                            "id": "h_000001",
                            "type": "table",
                            "description": "Figure A organizes BTC prices by month.",
                            "nodes": ["n_000001"],
                            "pages": [1],
                            "evidence_block_ids": _evidence_ids(self.fixture.evidence_path),
                            "score": 0.9,
                        }
                    ],
                    "nodes": [
                        {
                            "id": "n_000001",
                            "name": "BTC",
                            "entity_type": "asset",
                            "description": "Bitcoin.",
                        }
                    ],
                },
            ),
        ]
        for patcher in self.patchers:
            patcher.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for patcher in reversed(self.patchers):
            patcher.stop()


def _evidence_ids(evidence_path: Path) -> list[str]:
    data = json.loads(evidence_path.read_text(encoding="utf-8"))
    return [str(block["id"]) for block in data.get("blocks", [])]


class _tool_fixture:
    def __enter__(self) -> GenerationContext:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        crop_1 = root / "crop_1.png"
        crop_2 = root / "crop_2.png"
        crop_1.write_bytes(b"png")
        crop_2.write_bytes(b"png")
        evidence_path = root / "evidence_blocks.json"
        evidence_path.write_text(
            json.dumps(
                {
                    "document_id": "fixture",
                    "blocks": [
                        {
                            "id": "eb_000001",
                            "type": "picture",
                            "source": "fixture:p1",
                            "page": 1,
                            "crop_path": str(crop_1),
                            "bbox": None,
                            "text": "Figure A chart crop.",
                            "linked_hyperedge_ids": ["h_000001"],
                            "linked_node_ids": ["n_000001"],
                        },
                        {
                            "id": "eb_000002",
                            "type": "picture",
                            "source": "fixture:p2",
                            "page": 2,
                            "crop_path": str(crop_2),
                            "bbox": None,
                            "text": "Unretrieved crop.",
                            "linked_hyperedge_ids": ["h_000002"],
                            "linked_node_ids": ["n_000002"],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        graph = {
            "document_id": "fixture",
            "nodes": [
                {
                    "id": "n_000001",
                    "name": "BTC",
                    "entity_type": "asset",
                    "description": "Bitcoin.",
                }
            ],
            "hyperedges": [
                {
                    "id": "h_000001",
                    "type": "picture",
                    "description": "Figure A organizes BTC prices by month.",
                    "nodes": ["n_000001"],
                    "pages": [1],
                    "evidence_id": "eb_000001",
                }
            ],
        }
        self.tools = GenerationContext(
            graph=graph,
            graph_path=root / "graph.json",
            evidence_blocks_path=evidence_path,
            vdb_manifest_path=root / "vdb_manifest.json",
            model="test-model",
        )
        return self.tools

    def __exit__(self, exc_type, exc, tb) -> None:
        self.tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
