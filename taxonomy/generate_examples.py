"""Generate example pairs for every seed topic, with resumable checkpoints."""
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

from generate import validate


def main():
    seed = Path(__file__).with_name('taxonomy.json').read_bytes()
    taxonomy = json.loads(seed)
    fingerprint = hashlib.sha256(seed).hexdigest()
    output = Path('outputs/taxonomy/examples')
    output.mkdir(parents=True, exist_ok=True)
    for domain in taxonomy['domains']:
        topics = []
        for topic in domain['topics']:
            target = output / (topic['id'] + '.json')
            if target.exists():
                cached = json.loads(target.read_text())
                if cached.get('seed_sha256') == fingerprint:
                    validate({'domain_id': domain['id'], 'topics': [cached['topic']]},
                             {'id': domain['id'], 'topics': [topic]})
                    topics.append(cached['topic'])
                    continue
            for attempt in range(3):
                prompt = (
                    'Write two educational passages for this topic. Return ONLY a JSON object '
                    'with two STRING fields: positive_example and boundary_example. '
                    'positive_example: a concrete factual passage clearly inside the topic. '
                    'boundary_example: a passage near the topic boundary, followed by a short '
                    'explanation identifying the correct subject and why. '
                    'Do not use placeholders, LaTeX, comments, or trailing commas. '
                    'Each string should be two sentences or fewer. Topic: ' + json.dumps(topic)
                )
                body = {'messages': [{'role': 'user', 'content': prompt}],
                        'temperature': 0.2 if attempt else 0, 'max_tokens': 700,
                        'stream': False, 'facts': False, 'entity_bias': 0, 'compact': False}
                print(f"Generating {topic['id']}, attempt {attempt + 1}", flush=True)
                try:
                    request = Request('http://127.0.0.1:8813/v1/chat/completions',
                                      data=json.dumps(body).encode(),
                                      headers={'Content-Type': 'application/json'})
                    with urlopen(request, timeout=180) as response:
                        raw = json.load(response)
                    (output / f"{topic['id']}.attempt-{attempt + 1}.response.json").write_text(
                        json.dumps(raw, indent=2))
                    choice = raw['choices'][0]
                    if choice['finish_reason'] != 'stop':
                        raise ValueError('Incomplete generation')
                    text = choice['message']['content'].strip()
                    if text.startswith('```'):
                        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
                    # Local models often emit LaTeX escapes in JSON strings.
                    # Preserve them literally; retain escaped quotes and backslashes.
                    text = re.sub(r'\\(?!["\\/])', lambda match: '\\\\', text)
                    examples = json.loads(text)
                    generated = {'id': topic['id'], 'description': topic['include'],
                                 'inclusion_rules': topic['include'],
                                 'exclusion_rules': topic['exclude'],
                                 'positive_example': examples.get('positive_example'),
                                 'boundary_example': examples.get('boundary_example')}
                    validate({'domain_id': domain['id'], 'topics': [generated]},
                             {'id': domain['id'], 'topics': [topic]})
                    record = {'seed_sha256': fingerprint, 'status': 'needs_review',
                              'model': raw.get('model'), 'topic': generated}
                    temporary = target.with_suffix('.tmp')
                    temporary.write_text(json.dumps(record, indent=2) + '\n')
                    temporary.replace(target)
                    topics.append(generated)
                    break
                except (ValueError, KeyError, OSError) as error:
                    print(f"Retry needed: {error}", flush=True)
                    if attempt == 2:
                        raise
                    time.sleep(2)
        proposal = {'domain_id': domain['id'], 'topics': topics}
        validate(proposal, domain)
        record = {'seed_sha256': fingerprint, 'taxonomy_version': taxonomy['version'],
                  'status': 'needs_review', 'proposal': proposal,
                  'method': 'Seed rules preserved; local model generated examples per topic.'}
        target = output.parent / (domain['id'] + '.json')
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.replace(target)
        print(f"Completed {domain['id']}", flush=True)
    (output / 'complete.json').write_text(json.dumps({
        'seed_sha256': fingerprint, 'domains': len(taxonomy['domains']),
        'topics': sum(len(d['topics']) for d in taxonomy['domains']),
        'status': 'needs_review'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
