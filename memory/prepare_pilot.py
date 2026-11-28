"""Build a deterministic, source-grouped memory/routing workflow pilot."""
import hashlib
import json
from pathlib import Path


def build_records(taxonomy):
    revision = hashlib.sha256(json.dumps(taxonomy, sort_keys=True).encode()).hexdigest()
    rows = []
    def add(group, task, question, context, target, method):
        rows.append({'id': f'{group}:{task}', 'split_group': group, 'task': task,
                     'input': {'question': question, 'context': context}, 'target': target,
                     'provenance': {'source_id': group, 'revision': revision,
                                    'license': 'local authored pilot; verify before redistribution',
                                    'generation_method': 'deterministic template'},
                     'verification': {'status': 'accepted', 'method': method}})
    for domain in taxonomy['domains']:
        for topic in domain['topics']:
            evidence = [{'source_id': topic['id'], 'text': topic['include']}]
            for task, route, context in [('fact_recall', 'recall', []),
                                         ('evidence_lookup', 'retrieve', evidence)]:
                add(topic['id'], task, f"What does taxonomy topic {topic['id']} include?",
                    context, {'route': route, 'answer': topic['include'],
                              'evidence': evidence if context else [], 'derivation': []},
                    'Exact match to local seed taxonomy; not independent factual review.')
    for a in range(2, 10):
        for x in range(1, 13):
            b = (a + x) % 9 + 1
            c = a * x + b
            assert (c - b) // a == x and (c - b) % a == 0
            add(f'equation:{a}:{b}:{c}', 'derivation', f'Solve {a}x + {b} = {c}.', [],
                {'route': 'derive', 'answer': f'x = {x}', 'evidence': [],
                 'derivation': [f'Subtract {b}: {a}x = {c-b}.', f'Divide by {a}: x = {x}.']},
                'Integer substitution verified programmatically.')
    for i in range(24):
        add(f'missing:{i}', 'insufficient_evidence',
            f'What is the access code of fictional private vault V{i}? No code or records are provided.', [],
            {'route': 'abstain', 'answer': 'Insufficient evidence to determine the access code.',
             'evidence': [], 'derivation': []}, 'No source supplies requested private value.')
    return rows


def split_records(rows):
    train, evaluation = [], []
    for row in rows:
        held_out = int(hashlib.sha256(row['split_group'].encode()).hexdigest()[:8], 16) % 5 == 0
        (evaluation if held_out else train).append(row)
    assert not ({r['split_group'] for r in train} & {r['split_group'] for r in evaluation})
    return train, evaluation


def main():
    taxonomy = json.loads(Path('taxonomy/taxonomy.json').read_text())
    train, evaluation = split_records(build_records(taxonomy))
    output = Path('outputs/memory/pilot')
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('train', train), ('eval', evaluation)]:
        (output / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        print(name, len(rows), {task: sum(r['task'] == task for r in rows)
                               for task in sorted({r['task'] for r in rows})})


if __name__ == '__main__':
    main()
