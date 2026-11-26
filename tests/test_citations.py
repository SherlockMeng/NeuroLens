import unittest

from neurolens.answer.vlm import parse_citations


class TestCitationParsing(unittest.TestCase):
    def test_exact_ids(self):
        ids = ["PMC1_fig_2", "PMC1_fig_3"]
        self.assertEqual(
            parse_citations("See [FIG:PMC1_fig_2] and [FIG:PMC1_fig_3].", ids),
            ids,
        )

    def test_panel_suffix_normalization(self):
        ids = ["PMC1_fig_2", "PMC1_fig_3"]
        self.assertEqual(
            parse_citations("[FIG:PMC1_fig_2A] and [FIG:PMC1_fig_3B].", ids),
            ids,
        )

    def test_combined_marker(self):
        ids = ["PMC1_fig_2", "PMC1_fig_4"]
        self.assertEqual(
            parse_citations("[FIG:PMC1_fig_2, FIG:PMC1_fig_4]", ids),
            ids,
        )

    def test_unknown_id_is_kept_for_audit(self):
        ids = ["PMC1_fig_2"]
        self.assertEqual(parse_citations("[FIG:PMC9_fig_9]", ids), ["PMC9_fig_9"])


if __name__ == "__main__":
    unittest.main()
