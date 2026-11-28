"""Check evaluator alignment and scoring against known examples."""
import copy
import json
from pathlib import Path
import unittest

from evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).parent
        self.taxonomy = json.loads((root / 'taxonomy.json').read_text())
        self.rows = [json.loads(line) for line in (root / 'examples.jsonl').read_text().splitlines()]

    def test_identical_labels_score_perfectly(self):
        result = evaluate(self.rows, copy.deepcopy(self.rows), self.taxonomy)
        self.assertEqual(result['joint_status_domain_topic']['correct'], 6)
        self.assertFalse(result['errors'])

    def test_wrong_topic_changes_joint_score(self):
        predictions = copy.deepcopy(self.rows)
        predictions[0]['annotation']['primary_topic'] = 'math.geometry'
        result = evaluate(self.rows, predictions, self.taxonomy)
        self.assertEqual(result['joint_status_domain_topic']['correct'], 5)
        self.assertEqual(result['field_accuracy']['primary_domain']['correct'], 6)

    def test_misaligned_and_missing_predictions_fail(self):
        with self.assertRaises(ValueError):
            evaluate(self.rows, self.rows[:-1], self.taxonomy)
        with self.assertRaises(ValueError):
            evaluate(self.rows, self.rows[::-1], self.taxonomy)
        with self.assertRaises(ValueError):
            evaluate([], [], self.taxonomy)


if __name__ == '__main__':
    unittest.main()
