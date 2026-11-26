import tempfile
import unittest
from pathlib import Path

from neurolens.ingest.pmc import parse_pmc_article


FIXTURE = Path(__file__).parent / "fixtures" / "sample_jats.xml"


class TestPmcParser(unittest.TestCase):
    def test_parse_figure_and_caption(self):
        paper = parse_pmc_article(FIXTURE, image_dir=Path(tempfile.gettempdir()) / "pmc_images")
        self.assertEqual(paper.paper_id, "PMC1234567")
        self.assertEqual(paper.title, "Hippocampal activation during virtual navigation")
        self.assertEqual(paper.year, 2024)
        self.assertEqual(len(paper.figures), 1)

        figure = paper.figures[0]
        self.assertEqual(figure.figure_id, "PMC1234567_fig_1")
        self.assertIn("Hippocampal activation", figure.caption)
        self.assertTrue(figure.image_path.endswith("fig1.jpg"))
        self.assertEqual(figure.license, "CC BY 4.0")
        self.assertIn("Participants navigated", figure.context)


if __name__ == "__main__":
    unittest.main()
