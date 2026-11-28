"""Validate passage annotation JSONL against the seed taxonomy (no model required)."""
import argparse
import json
import math
from pathlib import Path


def validate_annotation(record, taxonomy):
    if not isinstance(record, dict) or not isinstance(record.get('text'), str):
        raise ValueError('record must contain string text')
    annotation = record.get('annotation')
    fields = taxonomy['annotation_fields']
    if not isinstance(annotation, dict) or set(annotation) != set(fields):
        raise ValueError('annotation fields must exactly match taxonomy annotation_fields')
    if annotation['taxonomy_version'] != taxonomy['version']:
        raise ValueError('taxonomy_version does not match seed')
    for field in ('status', 'content_type', 'difficulty', 'quality'):
        if annotation[field] not in fields[field]:
            raise ValueError(f'invalid {field}')
    domains = {domain['id'] for domain in taxonomy['domains']}
    topics = {topic['id']: domain['id'] for domain in taxonomy['domains']
              for topic in domain['topics']}
    domain, topic = annotation['primary_domain'], annotation['primary_topic']
    secondary = annotation['secondary_topics']
    if not isinstance(secondary, list) or any(not isinstance(item, str) for item in secondary):
        raise ValueError('secondary_topics must be a list of topic IDs')
    if len(secondary) != len(set(secondary)) or any(item not in topics for item in secondary):
        raise ValueError('secondary_topics must contain unique known topic IDs')
    status = annotation['status']
    if status == 'labeled':
        if not isinstance(domain, str) or domain not in domains:
            raise ValueError('labeled annotation requires known primary_domain')
        if topic is not None and (not isinstance(topic, str) or topics.get(topic) != domain):
            raise ValueError('primary_topic must belong to primary_domain')
        if len(secondary) > 2 or topic in secondary:
            raise ValueError('labeled annotation permits at most two secondary topics, excluding primary')
        if topic is None and (annotation['quality'] != 'review' or not annotation['review_reason']):
            raise ValueError('broad-domain annotation requires quality review and review_reason')
    else:
        if domain is not None or topic is not None:
            raise ValueError('mixed and unknown annotations require null primary fields')
        if status == 'mixed' and not 2 <= len(secondary) <= 3:
            raise ValueError('mixed annotation requires two or three secondary topics')
        if status == 'unknown' and secondary:
            raise ValueError('unknown annotation requires empty secondary_topics')
    confidence = annotation['confidence']
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError('confidence must be a finite number between zero and one')
    evidence = annotation['evidence']
    if not isinstance(evidence, str) or evidence not in record['text']:
        raise ValueError('evidence must be a verbatim span from text')
    if status != 'unknown' and not evidence.strip():
        raise ValueError('labeled and mixed annotations require nonempty evidence')
    if not isinstance(annotation['review_reason'], str):
        raise ValueError('review_reason must be a string')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--taxonomy', type=Path, default=Path(__file__).with_name('taxonomy.json'))
    args = parser.parse_args()
    taxonomy = json.loads(args.taxonomy.read_text())
    count = 0
    errors = []
    with args.input.open() as source:
        for line_number, line in enumerate(source, 1):
            try:
                validate_annotation(json.loads(line), taxonomy)
                count += 1
            except (ValueError, TypeError) as error:
                errors.append(f'{args.input}:{line_number}: {error}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'Validated {count} annotations against taxonomy {taxonomy["version"]}')


if __name__ == '__main__':
    main()
