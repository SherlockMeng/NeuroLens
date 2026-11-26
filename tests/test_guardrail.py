import unittest

from neurolens.guardrail import apply_lobe_guardrail


def fig(caption="", context=""):
    return {"figure_id": "PMC1_fig_1", "title": "t", "caption": caption, "context": context}


class TestLobeGuardrail(unittest.TestCase):
    def test_replaces_absent_fine_structure(self):
        text, flags = apply_lobe_guardrail(
            "The hippocampus showed a positive effect [FIG:PMC1_fig_1].",
            [fig("A whole-brain contrast.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertIn("medial temporal lobe", body)
        self.assertNotIn("hippocampus", body.lower())
        self.assertEqual(flags[0]["term"], "hippocampus")
        self.assertIn("Guardrail:", text)

    def test_replaces_caption_supported_structure_at_lobe_level(self):
        answer = "The hippocampus showed a positive effect [FIG:PMC1_fig_1]."
        text, flags = apply_lobe_guardrail(answer, [fig("Hippocampal activation increased.")])
        body = text.split("\n\nGuardrail:")[0]
        self.assertIn("medial temporal lobe", body)
        self.assertNotIn("hippocampus", body.lower())
        self.assertEqual(flags[0]["caption_supported"], "true")

    def test_acronym_requires_word_boundary(self):
        answer = "The accuracy was high; ACC was active [FIG:PMC1_fig_1]."
        text, flags = apply_lobe_guardrail(answer, [fig("No region named.")])
        self.assertIn("accuracy", text)
        self.assertIn("cingulate cortex", text)
        self.assertEqual([flag["term"] for flag in flags], ["ACC"])

    def test_multiple_terms_and_no_double_note(self):
        text, flags = apply_lobe_guardrail(
            "The amygdala and hippocampus were active [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertIn("medial temporal lobe", body)
        self.assertNotIn("amygdala", body.lower())
        self.assertNotIn("hippocampus", body.lower())
        self.assertEqual(len(flags), 2)
        self.assertEqual(text.count("Guardrail:"), 1)

    def test_duplicate_parent_and_laterality_cleanup(self):
        text, _ = apply_lobe_guardrail(
            "The anterior cingulate cortex (ACC) and MFG.R were active [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertIn("cingulate cortex", body)
        self.assertNotIn("cingulate cortex (cingulate cortex)", body)
        self.assertIn("right frontal lobe", body)
        self.assertNotIn("frontal lobe.R", body)

    def test_repeated_terms_inside_example_parentheses(self):
        text, _ = apply_lobe_guardrail(
            "Subcortical structures (e.g., thalamus, basal ganglia) were active [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertIn("subcortical structures", body.lower())
        self.assertNotIn("subcortical structures (e.g.", body.lower())

    def test_connectivity_node_labels(self):
        text, _ = apply_lobe_guardrail(
            "Seeds IFGorb.R and LPFC were connected [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertNotIn("IFGorb", body)
        self.assertNotIn("LPFC", body)
        self.assertIn("frontal lobe", body)

    def test_repeated_and_phrase_cleanup(self):
        text, _ = apply_lobe_guardrail(
            "The LPFC and FP were active [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertNotIn("frontal lobe and frontal lobe", body.lower())
        self.assertNotIn("FP", body)
        self.assertNotIn("LPFC", body)

    def test_comma_list_cleanup(self):
        text, _ = apply_lobe_guardrail(
            "Regions included LPFC, dlPFC, and vmPFC [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        body = text.split("\n\nGuardrail:")[0]
        self.assertIn("frontal lobe", body.lower())
        self.assertNotIn("frontal lobe, frontal lobe", body.lower())
        self.assertNotIn(", and frontal lobe", body.lower())

    def test_cleanup_runs_without_new_rewrites(self):
        text, flags = apply_lobe_guardrail(
            "The frontal lobe, frontal lobe, and cingulate cortex were active [FIG:PMC1_fig_1].",
            [fig("No region named.")],
        )
        self.assertEqual(flags, [])
        self.assertNotIn("frontal lobe, frontal lobe", text.lower())

    def test_empty_answer(self):
        self.assertEqual(apply_lobe_guardrail("", []), ("", []))


if __name__ == "__main__":
    unittest.main()
