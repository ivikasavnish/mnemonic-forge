import copy
import unittest
from enrichment import fit, enrich_input

TAXONOMY = {'version': 'test', 'domains': [{'id': 'math', 'topics': [
    {'id': 'math.algebra', 'include': 'Equations and polynomials'}]}]}


class EnrichmentTests(unittest.TestCase):
    def test_train_only_fit_and_no_target_leakage(self):
        row = {'id': 'one', 'provenance': {'split': 'train'},
               'input': {'question': 'What are polynomials?', 'context': []},
               'target': {'answer': 'secret-label'}}
        before = copy.deepcopy(row)
        artifact = fit([row], TAXONOMY)
        value = enrich_input(row['input'], artifact)
        self.assertEqual(row, before)
        self.assertEqual(value['memory_cues']['mnemonic_key'], 'polynomials')
        self.assertEqual(value['memory_cues']['taxonomy_candidates'][0]['topic'], 'math.algebra')
        self.assertNotIn('secret-label', str(artifact)+str(value))
        row['provenance']['split'] = 'validation'
        with self.assertRaises(ValueError):
            fit([row], TAXONOMY)

    def test_unknown_and_empty_candidates_are_explicit(self):
        row = {'id': 'one', 'provenance': {'split': 'train'}, 'input': {'question': 'What is zirconium?'}}
        artifact = fit([row], TAXONOMY)
        value = enrich_input({'question': 'What is 1?', 'context': []}, artifact)
        self.assertIsNone(value['memory_cues']['mnemonic_key'])
        self.assertEqual(value['memory_cues']['taxonomy_candidates'], [])
        self.assertEqual(value['memory_cues']['status'], 'unverified_lexical_hints')
