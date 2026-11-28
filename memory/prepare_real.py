"""Prepare 100k real, reference-labeled QA examples with daily shards."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import time
from urllib.request import urlopen

from finetune import encode_record

SOURCES = {
    'squad': {'repo': 'rajpurkar/squad_v2', 'revision': '3ffb306f725f7d2ce8394bc1873b24868140c412',
              'config': 'squad_v2', 'eval_split': 'validation', 'license': 'CC-BY-SA-4.0'},
    'gsm': {'repo': 'openai/gsm8k', 'revision': '740312add88f781978c0658806c59bc2815b9866',
            'config': 'main', 'eval_split': 'test', 'license': 'MIT'},
    'nq': {'repo': 'google-research-datasets/nq_open', 'revision': None,
           'config': 'nq_open', 'eval_split': 'validation', 'license': 'CC-BY-SA-3.0'},
}
TASKS = ('fact_recall', 'evidence_lookup', 'derivation', 'insufficient_evidence')


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def question_key(text):
    return re.sub(r'\W+', ' ', text.lower()).strip()


def convert(kind, row, split, source):
    question = row['question'].strip()
    context, evidence, steps = [], [], []
    if kind == 'squad':
        passage = row['context']
        identifier = row['id']
        group = 'squad-article:' + fingerprint(row['title'])
        source_id = source['repo'] + ':' + identifier
        context = [{'source_id': source_id, 'text': passage}]
        aliases = list(row['answers']['text'])
        if aliases:
            answer = aliases[0]
            start = int(row['answers']['answer_start'][0])
            if not answer.strip() or passage[start:start+len(answer)] != answer:
                raise ValueError('Reference answer span does not match source passage')
            task, route = 'evidence_lookup', 'retrieve'
            evidence = [{'source_id': source_id, 'text': answer}]
        else:
            task, route = 'insufficient_evidence', 'abstain'
            answer = 'Insufficient evidence in the supplied passage.'
            aliases = [answer]
        displayed_question = 'Answer only from the supplied passage: ' + question
        verification = 'Original SQuAD2 reference label; answer offsets checked where answerable.'
    elif kind == 'gsm':
        solution, answer = row['answer'].rsplit('####', 1)
        answer = answer.strip()
        if not re.fullmatch(r'-?[\d,]+(?:\.\d+)?', answer):
            raise ValueError('Invalid GSM8K final answer')
        identifier = fingerprint(question)
        group = 'question:' + fingerprint(question_key(question))
        source_id = source['repo'] + ':' + identifier
        task, route = 'derivation', 'derive'
        steps = [line.strip() for line in solution.strip().splitlines() if line.strip()]
        if not steps:
            raise ValueError('Missing source-authored solution')
        aliases, displayed_question = [answer], question
        verification = 'Original GSM8K human reference answer and source-authored worked solution; not independently re-solved.'
    else:
        aliases = [answer.strip() for answer in row['answer'] if answer.strip()]
        if not aliases:
            raise ValueError('Missing NQ reference answer')
        answer = aliases[0]
        identifier = fingerprint(question)
        group = 'question:' + fingerprint(question_key(question))
        source_id = source['repo'] + ':' + identifier
        task, route, displayed_question = 'fact_recall', 'recall', question
        verification = 'Original NQ-Open reference answer; accepted as source supervision, not independently fact-checked.'
    return {'id': source_id, 'split_group': group, 'task': task,
            'input': {'question': displayed_question, 'context': context},
            'target': {'route': route, 'answer': answer, 'evidence': evidence, 'derivation': steps},
            'provenance': {'source_id': source_id, 'revision': source['revision'],
                           'license': source['license'], 'generation_method': 'deterministic conversion of original reference labels',
                           'dataset': source['repo'], 'split': split,
                           'original_question': question, 'reference_answers': aliases,
                           'url': f"https://huggingface.co/datasets/{source['repo']}/tree/{source['revision']}"},
            'verification': {'status': 'accepted', 'method': verification}}


def download(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(url, timeout=90) as response, target.with_suffix('.part').open('wb') as dest:
                while chunk := response.read(1024*1024):
                    dest.write(chunk)
            target.with_suffix('.part').replace(target)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Local tokenizer snapshot used for length filtering')
    parser.add_argument('--output', type=Path, default=Path('outputs/memory/real-100k'))
    parser.add_argument('--cache', type=Path, default=Path('outputs/memory/real-sources'))
    parser.add_argument('--total', type=int, default=100000)
    parser.add_argument('--per-day', type=int, default=5000)
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--eval-per-task', type=int, default=64)
    args = parser.parse_args()
    if min(args.total, args.per_day, args.eval_per_task) < 1:
        parser.error('record counts must be positive')
    if (args.output/'plan.json').exists():
        parser.error('curriculum already complete; use a new output directory')
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    import jsonschema
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    schema = json.loads(Path(__file__).with_name('record.schema.json').read_text())
    validator = jsonschema.Draft202012Validator(schema)
    args.cache.mkdir(parents=True, exist_ok=True)
    sources = json.loads(json.dumps(SOURCES))
    pinned = args.cache/'sources.json'
    if pinned.exists():
        sources = json.loads(pinned.read_text())
    else:
        for source in sources.values():
            if source['revision'] is None:
                with urlopen('https://huggingface.co/api/datasets/'+source['repo'], timeout=30) as response:
                    source['revision'] = json.load(response)['sha']
        pinned.write_text(json.dumps(sources, indent=2)+'\n')
    files = {}
    for kind, source in sources.items():
        for split in ('train', source['eval_split']):
            filename = f"{source['config']}/{split}-00000-of-00001.parquet"
            path = args.cache/kind/(split+'.parquet')
            download(f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{filename}", path)
            files[kind, split] = path
        download(f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/README.md", args.cache/kind/'SOURCE_README.md')
        print('Downloaded pinned source:', source['repo'], source['revision'], flush=True)
    rejected = Counter()
    def records(kind, split):
        source = sources[kind]
        for batch in pq.ParquetFile(files[kind, split]).iter_batches(batch_size=1024):
            for raw in batch.to_pylist():
                try:
                    row = convert(kind, raw, split, source)
                    validator.validate(row)
                    encode_record(tokenizer, row, args.max_length)
                    yield row
                except ValueError as error:
                    rejected[str(error).split(';')[0][:100]] += 1
    heldout, final_test = [], []
    reserved_questions, reserved_groups = set(), set()
    counts = {'eval': Counter(), 'test': Counter()}
    # Scan all official held-out rows so their questions never enter training.
    for kind, source in sources.items():
        for row in records(kind, source['eval_split']):
            reserved_questions.add(question_key(row['provenance']['original_question']))
            reserved_groups.add(row['split_group'])
            bucket = 'eval' if int(fingerprint(row['split_group'])[:8],16)%2 == 0 else 'test'
            if counts[bucket][row['task']] < args.eval_per_task:
                (heldout if bucket == 'eval' else final_test).append(row)
                counts[bucket][row['task']] += 1
        print('Reserved source-held-out rows:', kind, dict(counts['eval']), dict(counts['test']), flush=True)
    for bucket in counts.values():
        if any(bucket[task] != args.eval_per_task for task in TASKS):
            raise ValueError('Insufficient source-disjoint evaluation examples')
    pool, seen = [], set(reserved_questions)
    def accept(row):
        key = question_key(row['provenance']['original_question'])
        if key in seen or row['split_group'] in reserved_groups:
            rejected['duplicate question or held-out source group'] += 1
            return False
        seen.add(key)
        pool.append(row)
        return True
    # Keep all fitting real worked problems, then contextual QA, then fill with real factual QA.
    for row in records('gsm', 'train'):
        if len(pool) < args.total:
            accept(row)
    quota = min(52500, max(0, args.total-len(pool)))
    squad_counts = Counter()
    for row in records('squad', 'train'):
        limit = 40000 if row['task'] == 'evidence_lookup' else 12500
        if sum(squad_counts.values()) >= quota:
            break
        if squad_counts[row['task']] >= limit:
            continue
        if accept(row):
            squad_counts[row['task']] += 1
            if len(pool)%5000 == 0:
                print('Accepted real training records:', len(pool), flush=True)
    for row in records('nq', 'train'):
        if len(pool) >= args.total:
            break
        accept(row)
        if len(pool)%5000 == 0:
            print('Accepted real training records:', len(pool), flush=True)
    if len(pool) != args.total:
        raise ValueError(f'Only {len(pool)} eligible real examples; target {args.total}; never padding or fabricating.')
    random.Random(42).shuffle(pool)
    args.output.mkdir(parents=True, exist_ok=True)
    days = []
    for start in range(0,len(pool),args.per_day):
        subset = pool[start:start+args.per_day]
        path = args.output/f'day-{len(days)+1:03d}.jsonl'
        path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in subset))
        days.append({'day':len(days)+1, 'path':path.name, 'records':len(subset),
                     'tasks':dict(Counter(row['task'] for row in subset)),
                     'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    for name, rows in [('eval',heldout),('test',final_test)]:
        (args.output/f'{name}.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    plan = {'version':'real-reference-v1', 'total_training_records':len(pool),'daily_target':args.per_day,
            'days':days,'eval':'eval.jsonl','test':'test.jsonl', 'max_length':args.max_length,
            'eval_sha256':hashlib.sha256((args.output/'eval.jsonl').read_bytes()).hexdigest(),
            'test_sha256':hashlib.sha256((args.output/'test.jsonl').read_bytes()).hexdigest(),
            'sources':sources, 'task_counts':dict(Counter(row['task'] for row in pool)),
            'source_file_sha256':{f'{kind}/{split}':hashlib.sha256(path.read_bytes()).hexdigest()
                                   for (kind,split),path in files.items()},
            'rejected_counts':dict(rejected),'base_model':str(Path(args.model).resolve()),
            'limitations':['Original source answers are supervision, not independent new factual review.',
                           'Known public datasets may overlap base-model pretraining; no contamination-free claim.',
                           'Route labels are deterministic task mappings, not original dataset annotations.',
                           'Final test is reserved; daily scores use development set only.']}
    (args.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'real_training_records':len(pool),'days':len(days),'tasks':plan['task_counts'],
                      'eval':len(heldout),'reserved_test':len(final_test)},indent=2),flush=True)


if __name__ == '__main__':
    main()
