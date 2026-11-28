"""Exercise annotation requests, recovery, and checkpoint identity offline."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from annotate import annotate


class AnnotationRunnerTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).parent
        self.taxonomy = json.loads((root / 'taxonomy.json').read_text())
        example = json.loads((root / 'examples.jsonl').read_text().splitlines()[0])
        self.label = example['annotation']
        self.record = {'text': example['text'], 'source': {'document_id': 'doc-1', 'start': 0}}
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)

    def response(self, label=None, finish='stop'):
        return io.BytesIO(json.dumps({'model': 'test-model', 'choices': [
            {'finish_reason': finish, 'message': {'content': json.dumps(label or self.label)}}]}).encode())

    def run_annotation(self, record=None):
        return annotate(record or self.record, self.taxonomy, 'http://localhost:8813', 1, 2, self.output)

    def test_provenance_and_resume(self):
        with patch('annotate.urlopen', return_value=self.response()) as api:
            result = self.run_annotation()
            cached = self.run_annotation()
        self.assertEqual(api.call_count, 1)
        self.assertEqual(result, cached)
        self.assertEqual(result['source'], self.record['source'])
        self.assertEqual(result['annotation_run']['status'], 'needs_review')
        self.assertEqual(len(list(self.output.glob('*.response.json'))), 1)

    def test_invalid_evidence_retries(self):
        invalid = {**self.label, 'evidence': 'fabricated evidence'}
        with patch('annotate.urlopen', side_effect=[self.response(invalid), self.response()]) as api:
            self.run_annotation()
        self.assertEqual(api.call_count, 2)

    def test_failed_generation_never_checkpoints(self):
        with patch('annotate.urlopen', side_effect=[self.response(finish='length'), self.response(finish='length')]):
            with self.assertRaises(ValueError):
                self.run_annotation()
        self.assertEqual(len(list(self.output.glob('*.json'))), 2)  # Raw responses only.

    def test_changed_source_invalidates_cache(self):
        changed = copy.deepcopy(self.record)
        changed['source']['document_id'] = 'doc-2'
        with patch('annotate.urlopen', side_effect=[self.response(), self.response()]) as api:
            self.run_annotation()
            result = self.run_annotation(changed)
        self.assertEqual(api.call_count, 2)
        self.assertEqual(result['source']['document_id'], 'doc-2')


if __name__ == '__main__':
    unittest.main()
