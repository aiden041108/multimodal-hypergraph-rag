from __future__ import annotations

import unittest

from src.evaluation.rq1.run import (
    answer_exact_match,
    answer_f1,
    build_hypergraphrag_scores,
    build_multimodal_evaluation,
    build_score_summary,
)
from src.generation.generate import _clean_rq1_answer


class RQ1RunSummaryTests(unittest.TestCase):
    def test_answer_metrics_follow_hypergraphrag_normalization(self) -> None:
        self.assertEqual(answer_exact_match("40%", "40"), 1.0)
        self.assertEqual(answer_f1("All households", "all household"), 0.5)

    def test_clean_rq1_answer_removes_wrappers(self) -> None:
        self.assertEqual(_clean_rq1_answer("<answer>\n- Answer: 40%\n</answer>"), "40%")

    def test_multimodal_evaluation_scores_expected_source_inspection(self) -> None:
        row = {
            "source_path": "PH_2016.06.08_Economy-Final.pdf",
            "source_page_number": 4,
        }
        result = {
            "used_multimodal": True,
            "answer_source_selection": {"crop_ids": ["eb_000001"]},
            "observations": [
                {
                    "tool": "retrieve_hyperedge",
                    "data": {
                        "hyperedges": [
                            {
                                "hyperedge_id": "h_000001",
                                "pages": [4],
                            }
                        ]
                    },
                },
                {
                    "tool": "invest_evidence_block",
                    "data": {
                        "inspected_crops": [
                            {
                                "evidence_block_id": "eb_000001",
                                "page": 4,
                                "source": "PH_2016.06.08_Economy-Final.pdf:p4",
                            }
                        ],
                        "crop_interpretation": {
                            "items": [
                                {
                                    "evidence_block_id": "eb_000001",
                                    "relevant": True,
                                }
                            ]
                        },
                    },
                },
            ],
        }

        evaluation = build_multimodal_evaluation(row=row, result=result)

        self.assertTrue(evaluation["source_page_retrieved"])
        self.assertTrue(evaluation["source_page_inspected"])
        self.assertEqual(evaluation["visual_source_coverage"], 1.0)

    def test_hypergraphrag_scores_include_em_f1_rsim_without_llm(self) -> None:
        row = {
            "gold_answer": "40%",
            "generated_answer": "40",
            "multimodal_evaluation": {"visual_source_coverage": 1.0},
        }

        scores = build_hypergraphrag_scores(row=row, model=None)

        self.assertEqual(scores["em"], 1.0)
        self.assertEqual(scores["f1"], 1.0)
        self.assertEqual(scores["rsim"], 1.0)
        self.assertIsNone(scores["gen"])

    def test_score_summary_exposes_hypergraphrag_style_overalls(self) -> None:
        rows = [
            {
                "category": "FACT",
                "visual_reasoning_type": "visual_extraction",
                "visual_dependency": "high",
                "judge": {
                    "enabled": True,
                    "correct": True,
                    "partial": False,
                    "verdict": "correct",
                    "score": 5,
                },
                "hypergraphrag_scores": {
                    "em": 1.0,
                    "f1": 1.0,
                    "rsim": 0.7,
                    "gen": 0.8,
                },
                "multimodal_evaluation": {
                    "used_multimodal": True,
                    "source_page_retrieved": True,
                    "source_page_inspected": False,
                    "visual_source_coverage": 0.7,
                },
            }
        ]

        summary = build_score_summary(rows, judge_model="judge")

        self.assertEqual(summary["overall_em"], 1.0)
        self.assertEqual(summary["overall_f1"], 1.0)
        self.assertEqual(summary["overall_rsim"], 0.7)
        self.assertEqual(summary["overall_gen"], 0.8)
        self.assertEqual(summary["multimodal_richness"]["used_multimodal_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
