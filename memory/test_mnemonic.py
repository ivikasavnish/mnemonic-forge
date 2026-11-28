import json
from pathlib import Path
import tempfile
import unittest
from mnemonic import build, lookup, terms


class MnemonicTests(unittest.TestCase):
    def test_unicode_collisions_and_training_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'rows.jsonl'
            rows = [{'id': str(i), 'input': {'question': 'What is zirconium?\u2028'},
                     'verification': {'status': 'accepted'}, 'provenance': {'split': 'train'}} for i in range(2)]
            source.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
            index = root/'index.db'
            self.assertEqual(build([source], index)['records'], 2)
            self.assertEqual(len(lookup(index, 'Zirconium')), 2)
            self.assertEqual(lookup(index, 'missing'), [])
            with self.assertRaises(ValueError):
                build([source], index)
            rows[0]['provenance']['split'] = 'test'
            source.write_text(json.dumps(rows[0])+'\n')
            with self.assertRaises(ValueError):
                build([source], root/'heldout.db')

    def test_stopwords_and_unicode(self):
        self.assertEqual(terms('What is café 123?'), ['café'])


if __name__ == '__main__':
    unittest.main()
