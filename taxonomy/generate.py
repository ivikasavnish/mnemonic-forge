"""Generate resumable taxonomy proposals through the local qpipe service."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def validate(proposal, domain):
    if proposal.get('domain_id') != domain['id']:
        raise ValueError('Invalid domain')
    expected = {topic['id'] for topic in domain['topics']}
    seen = set()
    for topic in proposal.get('topics', []):
        for key in ('id', 'description', 'inclusion_rules', 'exclusion_rules',
                    'positive_example', 'boundary_example'):
            value = topic.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Missing or invalid topic field: {key}')
            if any(marker in value.lower() for marker in ('replace with', 'todo', 'placeholder')):
                raise ValueError(f'Placeholder in topic field: {key}')
        if topic['id'] in seen:
            raise ValueError('Duplicate topic ID')
        seen.add(topic['id'])
    if seen != expected:
        raise ValueError('Topic IDs must exactly match seed domain')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8813')
    parser.add_argument('--output', type=Path, default=Path('outputs/taxonomy'))
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    seed = Path(__file__).with_name('taxonomy.json').read_bytes()
    taxonomy = json.loads(seed)
    fingerprint = hashlib.sha256(seed).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    for domain in taxonomy['domains']:
        target = args.output / (domain['id'] + '.json')
        if target.exists() and json.loads(target.read_text()).get('seed_sha256') == fingerprint:
            try:
                validate(json.loads(target.read_text())['proposal'], domain)
            except ValueError as error:
                print(f"Regenerating {domain['id']}: {error}", flush=True)
            else:
                print(f"Already complete: {domain['id']}", flush=True)
                continue
        prompt = (
            'Design a content taxonomy for local-LLM annotation of educational '
            'web text and scientific papers for affinity-guided mixture-of-experts routing. '
            'Review this seed domain. Return ONLY valid JSON with domain_id, topics, '
            'and review_notes. Each topic must have id, description, inclusion_rules, '
            'exclusion_rules, positive_example, boundary_example. Keep IDs stable '
            'where possible. Topics must describe content, not expert indices. '
            'Discuss overlap with other domains. Do not claim dataset validation. '
            'This output is a proposal requiring human review. Use short string values. '
            'Do not use comments, trailing commas, LaTeX backslashes, or placeholders. '
            'Generate EVERY seed topic, preserving EXACTLY the supplied topic IDs.\n'
            + json.dumps(domain)
            + '\nOther domain IDs: '
            + json.dumps([d['id'] for d in taxonomy['domains']])
            + '\nGenerate ONLY domain_id=' + domain['id']
            + '. Every topic ID MUST start with ' + domain['id'] + '.'
            + ' Each topic MUST contain these nonempty STRING fields: id, description, '
            'inclusion_rules, exclusion_rules, positive_example, boundary_example. '
            'Write a concrete positive_example and boundary_example for EVERY topic.'
        )
        body = {'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 4096, 'temperature': 0, 'stream': False,
                'facts': False, 'entity_bias': 0, 'compact': False}
        print(f"Generating: {domain['id']}", flush=True)
        request = Request(args.endpoint + '/v1/chat/completions',
                          data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=args.timeout) as response:
            result = json.load(response)
        choice = result['choices'][0]
        # Preserve raw response even if generation or validation fails.
        (args.output / (domain['id'] + '.response.json')).write_text(json.dumps(result, indent=2))
        if choice['finish_reason'] != 'stop':
            raise ValueError(f"Incomplete generation: {domain['id']}")
        content = choice['message']['content'].strip()
        if content.startswith('```'):
            content = content.split('\n', 1)[1].rsplit('```', 1)[0].strip()
        proposal = json.loads(content)
        # Accept equivalent field names used in the seed, without inventing content.
        proposal.setdefault('domain_id', proposal.get('id'))
        if proposal.get('domain_id') != domain['id'] or not proposal.get('topics'):
            raise ValueError('Invalid domain or missing topics')
        ids = set()
        for topic in proposal['topics']:
            topic.setdefault('description', topic.get('include'))
            topic.setdefault('inclusion_rules', topic.get('include'))
            topic.setdefault('exclusion_rules', topic.get('exclude'))
            for key in ('id', 'description', 'inclusion_rules', 'exclusion_rules',
                        'positive_example', 'boundary_example'):
                if not isinstance(topic.get(key), str) or not topic[key].strip():
                    raise ValueError(f'Missing or invalid topic field: {key}')
            if not topic['id'].startswith(domain['id'] + '.') or topic['id'] in ids:
                raise ValueError('Invalid or duplicate topic ID')
            ids.add(topic['id'])
        record = {'seed_sha256': fingerprint, 'taxonomy_version': taxonomy['version'],
                  'status': 'needs_review', 'model': result.get('model'), 'proposal': proposal}
        validate(proposal, domain)
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(target)
        print(f"Saved: {target}", flush=True)


if __name__ == '__main__':
    main()
