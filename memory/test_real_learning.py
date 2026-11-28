"""Real-source conversion, reference metrics, replay, and progress invariants."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from daily import read_progress, replay_rows
from evaluate_adapter import answer_matches
from prepare_real import convert

SOURCE = {'repo': 'fixture/source', 'revision': 'frozen', 'license': 'test-only'}


class RealLearningTests(unittest.TestCase):
    def test_extracts_real_answer_and_checks_offset(self):
        row = {'id': 'one', 'title': 'Article', 'question': 'Where?', 'context': 'In Paris.',
               'answers': {'text': ['Paris'], 'answer_start': [3]}}
        record = convert('squad', row, 'train', SOURCE)
        self.assertEqual(record['target']['route'], 'retrieve')
        self.assertEqual(record['target']['evidence'][0]['text'], 'Paris')
        row['answers']['answer_start'] = [0]
        with self.assertRaises(ValueError):
            convert('squad', row, 'train', SOURCE)

    def test_original_unanswerable_label_becomes_abstention(self):
        row = {'id': 'two', 'title': 'Article', 'question': 'Where?', 'context': 'No location.',
               'answers': {'text': [], 'answer_start': []}}
        record = convert('squad', row, 'validation', SOURCE)
        self.assertEqual(record['target']['route'], 'abstain')
        self.assertEqual(record['target']['evidence'], [])
        self.assertTrue(record['input']['context'])

    def test_original_gsm_solution_preserved(self):
        record = convert('gsm', {'question': 'Two plus two?', 'answer': 'Add 2 and 2.\n#### 4'}, 'train', SOURCE)
        self.assertEqual(record['target']['answer'], '4')
        self.assertEqual(record['target']['derivation'], ['Add 2 and 2.'])
        with self.assertRaises(ValueError):
            convert('gsm', {'question': 'Missing final answer?', 'answer': 'Unknown'}, 'train', SOURCE)

    def test_nq_aliases_preserved(self):
        record = convert('nq', {'question': 'Capital?', 'answer': ['Paris', 'City of Paris']}, 'train', SOURCE)
        self.assertEqual(record['provenance']['reference_answers'], ['Paris', 'City of Paris'])
        self.assertEqual(record['input']['context'], [])

    def test_reference_metrics_aliases_and_numeric_values(self):
        self.assertTrue(answer_matches('The Paris!', ['Paris'], 'fact_recall'))
        self.assertTrue(answer_matches('1000.0', ['1,000'], 'derivation'))
        self.assertFalse(answer_matches('15', ['1.5'], 'derivation'))
        self.assertFalse(answer_matches(None, ['Paris'], 'fact_recall'))

    def test_progress_counts_only_completed_matching_days(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = {'total_training_records': 10, 'eval_sha256': 'eval', 'days': [
                {'day': 1, 'records': 5, 'sha256': 'first'}, {'day': 2, 'records': 5, 'sha256': 'second'}]}
            path = root/'plan.json'
            path.write_text(json.dumps(plan))
            run = root/'runs/day-001'
            run.mkdir(parents=True)
            (run/'run.json').write_text('{}')  # Training alone does not complete daily validation.
            self.assertEqual(read_progress(path,root/'runs')['trained_distinct_examples'],0)
            (run/'daily.json').write_text(json.dumps({'records':5,'training_sha256':'first','eval_sha256':'eval'}))
            self.assertEqual(read_progress(path,root/'runs')['trained_distinct_examples'],5)
            plan['eval_sha256']='changed'
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                read_progress(path,root/'runs')

    def test_replay_is_bounded_deterministic_and_source_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{'id':str(i),'task':'fact_recall'} for i in range(20)]
            path=root/'day.jsonl'
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            plan={'days':[{'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}]}
            first=replay_rows(plan,root,1,per_task=3)
            self.assertEqual(len(first),3)
            self.assertEqual(first,replay_rows(plan,root,1,per_task=3))
            path.write_text('changed')
            with self.assertRaises(ValueError):
                replay_rows(plan,root,1)


if __name__ == '__main__':
    unittest.main()
