"""Frozen training-only lexical cues shared by training and generation."""
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
from mnemonic import terms


def fit(rows, taxonomy):
    if not rows or any(row['provenance']['split'] != 'train' for row in rows):
        raise ValueError('Fit enrichment on nonempty training-source records only')
    frequency = Counter()
    for row in rows:
        frequency.update(set(terms(row['input']['question'])))
    return {'version': 'lexical-cues-v1', 'documents': len(rows), 'frequency': dict(frequency),
            'training_ids_sha256': hashlib.sha256(json.dumps(sorted(row['id'] for row in rows)).encode()).hexdigest(),
            'taxonomy': taxonomy}


def enrich_input(value, artifact):
    result = copy.deepcopy(value)
    words = Counter(terms(value['question']))
    scores = {word: (1+math.log(count))*(1+math.log((1+artifact['documents']) /
              (1+artifact['frequency'].get(word, 0)))) for word, count in words.items()}
    key = min(scores, key=lambda word: (-scores[word], word)) if scores else None
    candidates = []
    for domain in artifact['taxonomy']['domains']:
        for topic in domain['topics']:
            vocabulary = set(terms(topic['id'].replace('_', ' ')+' '+topic['include']))
            overlap = sorted(set(words) & vocabulary)
            if overlap:
                candidates.append((sum(scores[word] for word in overlap), topic['id'], overlap))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    result['memory_cues'] = {
        'mnemonic_key': key, 'method': 'training-fitted question-word TF-IDF',
        'taxonomy_version': artifact['taxonomy']['version'],
        'taxonomy_candidates': [{'topic': topic, 'matched_words': overlap} for _, topic, overlap in candidates[:2]],
        'status': 'unverified_lexical_hints',
        'instruction': 'Use as organizational hints only; these are not evidence or verified topic labels.'}
    return result


def load(path):
    artifact = json.loads(Path(path).read_text())
    if artifact['version'] != 'lexical-cues-v1':
        raise ValueError('Unsupported enrichment artifact')
    return artifact
