"""Evaluate aligned annotation JSONL without treating confidence as accuracy."""
import argparse
import hashlib
import json
from pathlib import Path

from validate_annotations import validate_annotation


def evaluate(reference, predictions, taxonomy):
    if len(reference) != len(predictions) or not reference:
        raise ValueError('reference and predictions need equal, nonzero record counts')
    fields = ('status', 'primary_domain', 'primary_topic', 'secondary_topics',
              'content_type', 'difficulty', 'quality')
    correct = dict.fromkeys(fields, 0)
    joint = 0
    errors = []
    for index, (gold, predicted) in enumerate(zip(reference, predictions), 1):
        validate_annotation(gold, taxonomy)
        validate_annotation(predicted, taxonomy)
        if gold['text'] != predicted['text']:
            raise ValueError(f'passage text mismatch at record {index}')
        a, b = gold['annotation'], predicted['annotation']
        differences = {}
        for field in fields:
            expected, actual = a[field], b[field]
            match = set(expected) == set(actual) if field == 'secondary_topics' else expected == actual
            correct[field] += int(match)
            if not match:
                differences[field] = {'reference': expected, 'predicted': actual}
        joint += int(all(a[field] == b[field] for field in ('status', 'primary_domain', 'primary_topic')))
        if differences:
            errors.append({'record': index, 'differences': differences})
    count = len(reference)
    return {'records': count, 'field_accuracy': {
        field: {'correct': value, 'total': count, 'accuracy': value / count}
        for field, value in correct.items()},
        'joint_status_domain_topic': {'correct': joint, 'total': count, 'accuracy': joint / count},
        'errors': errors,
        'limitations': ['Tiny hand-authored smoke test, not an independent representative benchmark.',
                        'Null primary labels count as matches when both reference and prediction are null.',
                        'Structural validity does not establish factual correctness.',
                        'No training, routing improvement, or generalization claim is supported.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--taxonomy', type=Path, default=Path(__file__).with_name('taxonomy.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    result = evaluate(read(args.reference), read(args.predictions), json.loads(args.taxonomy.read_text()))
    result['sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for name, path in [('reference', args.reference), ('predictions', args.predictions),
                                           ('taxonomy', args.taxonomy)]}
    result['models'] = sorted({r.get('annotation_run', {}).get('model') or 'unspecified'
                               for r in read(args.predictions)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k in ('records', 'field_accuracy', 'joint_status_domain_topic')}, indent=2))


if __name__ == '__main__':
    main()
