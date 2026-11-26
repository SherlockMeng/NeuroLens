import json
import unittest
from pathlib import Path


QUESTIONS = Path(__file__).parents[1] / "eval" / "questions.pilot.jsonl"
MANIFEST = Path(__file__).parents[1] / "data" / "processed" / "figures.jsonl"
BRAIN_MAPS = Path(__file__).parents[1] / "data" / "brain_map_figures.csv"


class TestPilotQuestions(unittest.TestCase):
    def setUp(self):
        self.rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_unique_ids(self):
        ids = [row["qid"] for row in self.rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_required_fields(self):
        required = {"qid", "question", "answer", "gold_figure_ids", "answerable"}
        for row in self.rows:
            self.assertTrue(required.issubset(row), row["qid"])

    def test_answerability_matches_gold(self):
        for row in self.rows:
            if row["answerable"]:
                self.assertTrue(row["gold_figure_ids"], row["qid"])
            else:
                self.assertEqual(row["gold_figure_ids"], [], row["qid"])
                self.assertIn("insufficient evidence", row["answer"].lower(), row["qid"])

    def test_gold_ids_exist_in_manifest(self):
        if not MANIFEST.exists():
            self.skipTest("pilot manifest not generated")
        known = {
            json.loads(line)["figure_id"]
            for line in MANIFEST.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for row in self.rows:
            for figure_id in row["gold_figure_ids"]:
                self.assertIn(figure_id, known, row["qid"])

    def test_brain_map_audit_ids_exist(self):
        if not MANIFEST.exists():
            self.skipTest("pilot manifest not generated")
        known = {
            json.loads(line)["figure_id"]
            for line in MANIFEST.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for line in BRAIN_MAPS.read_text(encoding="utf-8").splitlines()[1:]:
            figure_id = line.split(",", 1)[0]
            self.assertIn(figure_id, known)

    def test_brain_map_questions_use_brain_maps(self):
        known = {
            line.split(",", 1)[0]
            for line in BRAIN_MAPS.read_text(encoding="utf-8").splitlines()[1:]
        }
        for row in self.rows:
            if row.get("requires_brain_map"):
                for figure_id in row["gold_figure_ids"]:
                    self.assertIn(figure_id, known, row["qid"])


if __name__ == "__main__":
    unittest.main()
