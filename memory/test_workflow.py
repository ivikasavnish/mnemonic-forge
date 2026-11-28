"""Check supervision masks, verification schema, and source-isolated splits."""
import json
from pathlib import Path
import unittest

import jsonschema
from finetune import encode_record
from prepare_pilot import build_records, split_records
from verify import verify_equation


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False):
        ids = [1, 2, 3]
        return ids if add_generation_prompt else ids + [4, 5]


class WorkflowTests(unittest.TestCase):
    def test_prompt_tokens_are_masked(self):
        row = {'id': 'sample', 'input': {}, 'target': {}}
        encoded = encode_record(FakeTokenizer(), row, 10)
        self.assertEqual(encoded['labels'], [-100, -100, -100, 4, 5])
        with self.assertRaises(ValueError):
            encode_record(FakeTokenizer(), row, 4)

    def test_new_tokenizer_mapping_return(self):
        class MappingTokenizer(FakeTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                return {'input_ids': super().apply_chat_template(*args, **kwargs)}
        row = {'id': 'sample', 'input': {}, 'target': {}}
        encoded = encode_record(MappingTokenizer(), row, 10)
        self.assertEqual(encoded['labels'], [-100, -100, -100, 4, 5])

    def test_equation_verifier_detects_wrong_answers(self):
        result = verify_equation('Solve 2x + 5 = 9.', {'route': 'derive', 'answer': 'x = 3'})
        self.assertEqual(result['status'], 'incorrect')
        self.assertEqual(result['verified_answer'], 'x = 2')
        self.assertEqual(verify_equation('Solve 2x + 1 = 2.',
                         {'route': 'derive', 'answer': 'x = 1/2'})['status'], 'correct')
        self.assertEqual(verify_equation('Run arbitrary code', {})['status'], 'unsupported')

    def test_generated_records_and_group_split(self):
        taxonomy = json.loads(Path('taxonomy/taxonomy.json').read_text())
        schema = json.loads(Path('memory/record.schema.json').read_text())
        rows = build_records(taxonomy)
        validator = jsonschema.Draft202012Validator(schema)
        for row in rows:
            validator.validate(row)
        train, evaluation = split_records(rows)
        self.assertEqual(len(rows), 184)
        self.assertEqual(len({r['id'] for r in rows}), len(rows))
        self.assertFalse({r['split_group'] for r in train} & {r['split_group'] for r in evaluation})
        self.assertEqual({r['task'] for r in train}, {r['task'] for r in evaluation})
        self.assertEqual(split_records(rows), (train, evaluation))


if __name__ == '__main__':
    unittest.main()
