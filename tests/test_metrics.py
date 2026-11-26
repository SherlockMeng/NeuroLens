import unittest

from neurolens.metrics import (
    abstention_accuracy,
    citation_precision,
    citation_recall,
    mean_recall_at_k,
    recall_at_k,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertEqual(recall_at_k(["a", "b", "c"], ["c"], 3), 1.0)
        self.assertEqual(recall_at_k(["a", "b", "c"], ["c"], 2), 0.0)

    def test_mean_recall_at_k(self):
        retrieved = [["a", "b"], ["x", "y"], ["z"]]
        gold = [["a"], ["q"], ["z"]]
        self.assertAlmostEqual(mean_recall_at_k(retrieved, gold, 1), 2 / 3)

    def test_empty_gold(self):
        self.assertEqual(recall_at_k(["a"], [], 5), 0.0)


class TestCitationMetrics(unittest.TestCase):
    def test_precision(self):
        self.assertEqual(citation_precision(["a", "b", "c"], ["a", "c"]), 2 / 3)
        self.assertEqual(citation_precision([], ["a"]), 0.0)

    def test_recall(self):
        self.assertEqual(citation_recall(["a", "b"], ["a", "b", "c"]), 2 / 3)


class TestAbstention(unittest.TestCase):
    def test_accuracy(self):
        self.assertEqual(abstention_accuracy([True, False, True], [True, False, False]), 2 / 3)

    def test_same_length_required(self):
        with self.assertRaises(ValueError):
            abstention_accuracy([True], [True, False])


if __name__ == "__main__":
    unittest.main()
