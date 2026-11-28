"""Regression checks for annotation consistency and evidence integrity."""
import copy
import json
import unittest
from pathlib import Path

from validate_annotations import validate_annotation


class AnnotationValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent
        cls.taxonomy = json.loads((root / 'taxonomy.json').read_text())
        cls.examples = [json.loads(line) for line in (root / 'examples.jsonl').read_text().splitlines()]

    def test_seed_examples(self):
        for record in self.examples:
            validate_annotation(record, self.taxonomy)

    def test_reject_invalid_annotations(self):
        changes = [
            {'taxonomy_version': 'stale'},
            {'primary_topic': 'physics.mechanics'},
            {'primary_domain': ['math']},
            {'primary_topic': ['math.algebra']},
            {'secondary_topics': ['math.algebra']},
            {'secondary_topics': ['math.geometry', 'math.geometry']},
            {'secondary_topics': ['invented.topic']},
            {'secondary_topics': ['math.geometry', 'math.arithmetic', 'math.linear_algebra']},
            {'status': 'mixed'},
            {'status': 'unknown', 'primary_domain': None, 'primary_topic': None,
             'secondary_topics': ['math.geometry']},
            {'confidence': True}, {'confidence': float('nan')}, {'confidence': 1.1},
            {'evidence': 'Not in original passage'}, {'evidence': ''},
            {'primary_topic': None}, {'review_reason': 7}, {'content_type': 'invented'},
        ]
        for change in changes:
            with self.subTest(change=change):
                record = copy.deepcopy(self.examples[0])
                record['annotation'].update(change)
                with self.assertRaises(ValueError):
                    validate_annotation(record, self.taxonomy)

    def test_broad_domain_requires_review(self):
        record = copy.deepcopy(self.examples[0])
        record['annotation'].update(primary_topic=None, quality='review',
                                    review_reason='Topic requires taxonomy review.')
        validate_annotation(record, self.taxonomy)

    def test_missing_and_extra_fields(self):
        for extra in (False, True):
            record = copy.deepcopy(self.examples[0])
            if extra:
                record['annotation']['expert_id'] = 0
            else:
                del record['annotation']['quality']
            with self.assertRaises(ValueError):
                validate_annotation(record, self.taxonomy)


if __name__ == '__main__':
    unittest.main()
