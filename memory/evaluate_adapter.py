"""Compare base and LoRA structured generation on source-held-out pilot records."""
import argparse
from contextlib import nullcontext
import json
import hashlib
import re
import string
from fractions import Fraction
from pathlib import Path
import time

from finetune import SYSTEM


def answer_matches(answer, references, task):
    if not isinstance(answer, str):
        return False
    if task == 'derivation':
        def number(text):
            return Fraction(text.strip().replace(',', '').removeprefix('$'))
        try:
            return any(number(answer) == number(reference) for reference in references)
        except (ValueError, ZeroDivisionError):
            return answer in references
    def normalize(text):
        text = ''.join(c for c in text.lower() if c not in string.punctuation)
        return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())
    return any(normalize(answer) == normalize(reference) for reference in references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, default=Path('outputs/memory/adapter-pilot'))
    parser.add_argument('--eval', type=Path, default=Path('outputs/memory/pilot/eval.jsonl'))
    parser.add_argument('--per-task', type=int, default=1)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--output', type=Path, help='Separate report destination, e.g. reserved final test')
    args = parser.parse_args()
    if args.per_task < 1:
        parser.error('per-task must be positive')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    torch.set_num_threads(4)
    run = json.loads((args.adapter / 'run.json').read_text())
    from enrichment import load, enrich_input
    enrichment = load(args.adapter/'enrichment.json') if (args.adapter/'enrichment.json').exists() else None
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(run['base_model'], local_files_only=True, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    with args.eval.open(encoding='utf-8') as source:
        rows = [json.loads(line) for line in source]
    selected = [row for task in sorted({r['task'] for r in rows})
                for row in [r for r in rows if r['task'] == task][:args.per_task]]
    results, summaries = [], {}
    for mode in ('base', 'adapter'):
        counters = {'records': len(selected), 'valid_json': 0, 'valid_shape': 0,
                    'correct_route': 0, 'exact_answer': 0, 'reference_answer_match': 0}
        start = time.monotonic()
        with model.disable_adapter() if mode == 'base' else nullcontext():
            for row in selected:
                messages = [{'role': 'system', 'content': SYSTEM},
                            {'role': 'user', 'content': json.dumps(enrich_input(row['input'], enrichment) if enrichment else row['input'])}]
                inputs = tokenizer.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, return_tensors='pt', return_dict=True)
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                               do_sample=False, pad_token_id=tokenizer.eos_token_id)
                text = tokenizer.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                parsed = None
                try:
                    parsed = json.loads(text)
                    counters['valid_json'] += 1
                except ValueError:
                    pass
                shape = (isinstance(parsed, dict) and set(parsed) == {'route', 'answer', 'evidence', 'derivation'}
                         and parsed.get('route') in ('recall', 'retrieve', 'derive', 'abstain')
                         and isinstance(parsed.get('answer'), str)
                         and isinstance(parsed.get('evidence'), list)
                         and all(isinstance(e, dict) and set(e) == {'source_id', 'text'}
                                 and all(isinstance(v, str) for v in e.values()) for e in parsed.get('evidence', []))
                         and isinstance(parsed.get('derivation'), list)
                         and all(isinstance(s, str) for s in parsed.get('derivation', [])))
                counters['valid_shape'] += int(shape)
                route = isinstance(parsed, dict) and parsed.get('route') == row['target']['route']
                answer = isinstance(parsed, dict) and parsed.get('answer') == row['target']['answer']
                counters['correct_route'] += int(route)
                counters['exact_answer'] += int(answer)
                references = row.get('provenance', {}).get('reference_answers', [row['target']['answer']])
                reference_match = isinstance(parsed, dict) and answer_matches(parsed.get('answer'), references, row['task'])
                counters['reference_answer_match'] += int(reference_match)
                results.append({'mode': mode, 'id': row['id'], 'task': row['task'],
                                'target': row['target'], 'prediction': text, 'valid_shape': shape,
                                'correct_route': route, 'exact_answer': answer, 'reference_answer_match': reference_match})
                print(f'{mode}: {row["id"]}: shape={shape}, route={route}, exact_answer={answer}', flush=True)
        counters['elapsed_seconds'] = time.monotonic() - start
        summaries[mode] = counters
    report = {'summary': summaries, 'predictions': results,
              'eval_sha256': hashlib.sha256(args.eval.read_bytes()).hexdigest(),
              'adapter_sha256': hashlib.sha256((args.adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),
              'max_new_tokens': args.max_new_tokens, 'per_task': args.per_task,
              'limitations': 'Sampled reference-label evaluation. Normalized reference matching uses source answer aliases. Source quality and pretraining contamination remain limitations; no broad reasoning claim.'}
    destination = args.output or args.adapter/'generation-eval.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(destination)
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
