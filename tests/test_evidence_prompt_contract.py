from __future__ import annotations

import unittest

from src.construction.evidence import prompt


class EvidencePromptContractTests(unittest.TestCase):
    def test_projection_prompt_requires_all_information_types(self) -> None:
        text = prompt.SYSTEM_PROMPT + "\n" + prompt.PROMPT_TEMPLATE

        self.assertIn("Retrieval-Friendly Projections", text)
        self.assertIn("every relevant information", text)
        self.assertIn("model names, algorithm names", text)
        self.assertIn("row labels, column labels", text)
        self.assertIn("Avoid exact values", text)
        self.assertIn("Numbers embedded in names or labels", text)

    def test_projection_prompt_rejects_value_level_interpretation(self) -> None:
        text = prompt.SYSTEM_PROMPT + "\n" + prompt.PROMPT_TEMPLATE

        self.assertIn("not a final answer", text)
        self.assertIn("Do not make specific interpretations", text)
        self.assertIn("Do not transcribe exact numeric values", text)
        self.assertIn("do not omit the type of\ninformation", text)

    def test_prompt_uses_crop_then_page_context_steps(self) -> None:
        text = prompt.PROMPT_TEMPLATE

        self.assertIn("1. Analyze IMAGE 1 directly.", text)
        self.assertIn("what entities, categories, metrics, and relationships", text)
        self.assertIn("covering all present without omission", text)
        self.assertIn("Preserve exact readable textual identifiers", text)
        self.assertIn("2. Use IMAGE 2 to identify why the author includes", text)
        self.assertIn("how this image serves that purpose", text)
        self.assertIn("3. Synthesize the direct crop analysis", text)
        self.assertIn("select only the related node IDs", text)

    def test_hypergraph_context_is_before_examples_and_uses_requested_shape(self) -> None:
        built = prompt.build_visual_evidence_prompt(
            candidate_nodes=[
                {
                    "id": "n_1",
                    "name": "Algorithm A",
                    "entity_type": "method",
                    "description": "A compared algorithm.",
                },
                {
                    "id": "n_2",
                    "name": "Accuracy",
                    "entity_type": "metric",
                    "description": "A reported evaluation metric.",
                },
                {
                    "id": "n_unlinked",
                    "name": "Unlinked",
                    "entity_type": "entity",
                    "description": "Should not appear.",
                },
            ],
            candidate_edges=[
                {
                    "id": "he_1",
                    "description": "Compares algorithm cost and accuracy.",
                    "nodes": ["n_1", "n_2"],
                }
            ],
            dla_label="table",
        )

        self.assertLess(built.index("-Same-Page Hypergraph Context-"), built.index("-Examples-"))
        self.assertIn("[he_1: Compares algorithm cost and accuracy.; node ids=n_1, n_2]", built)
        self.assertIn("[n_1: Algorithm A; type=method; description=A compared algorithm.]", built)
        self.assertIn("[n_2: Accuracy; type=metric; description=A reported evaluation metric.]", built)
        self.assertNotIn("n_unlinked", built)

    def test_examples_match_retrieval_friendly_projection_style(self) -> None:
        text = prompt.EXAMPLES

        self.assertIn("revenue and market share information", text)
        self.assertIn("three competing\nretail companies", text)
        self.assertIn("patient age groups and recovery rates", text)
        self.assertIn("causal chain between a policy intervention", text)


if __name__ == "__main__":
    unittest.main()
