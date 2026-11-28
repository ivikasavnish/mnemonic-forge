"""Train a local causal-LM LoRA adapter on accepted structured memory records."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

SYSTEM = ('Choose route recall for learned facts, retrieve for supplied evidence, derive for '
          'calculations, abstain when evidence is insufficient. Return only JSON with route, '
          'answer, evidence (list of source_id/text objects), derivation (list of concise '
          'checkable solution steps). Do not invent evidence.')


def encode_record(tokenizer, record, max_length, enrichment=None):
    value = record["input"]
    if enrichment is not None:
        from enrichment import enrich_input
        value = enrich_input(value, enrichment)
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': json.dumps(value)}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [
        {'role': 'assistant', 'content': json.dumps(record['target'])}], tokenize=True)
    if hasattr(prefix, 'keys'):
        prefix = prefix['input_ids']
    if hasattr(full, 'keys'):
        full = full['input_ids']
    if full[:len(prefix)] != prefix:
        raise ValueError('Chat template does not preserve assistant prefix')
    if len(full) > max_length:
        raise ValueError(f"Record {record['id']} exceeds max length; refusing target truncation")
    if len(full) <= len(prefix):
        raise ValueError('No assistant target tokens')
    return {'input_ids': full, 'labels': [-100] * len(prefix) + full[len(prefix):]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Local Hugging Face snapshot directory')
    parser.add_argument('--train', type=Path, default=Path('outputs/memory/pilot/train.jsonl'))
    parser.add_argument('--eval', type=Path, default=Path('outputs/memory/pilot/eval.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('outputs/memory/adapter-pilot'))
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--eval-per-task', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--init-adapter', type=Path, help='Continue adapter weights from earlier curriculum day')
    parser.add_argument('--enrichment', type=Path, help='Frozen training-only lexical enrichment artifact')
    parser.add_argument('--resume', action='store_true', help='Resume completed optimizer checkpoint in output directory')
    parser.add_argument('--checkpoint-every', type=int, default=500)
    parser.add_argument('--log-every', type=int, default=25)
    args = parser.parse_args()
    if min(args.steps, args.eval_per_task, args.checkpoint_every, args.log_every) < 1:
        parser.error('steps and eval-per-task must be positive')
    if (args.output / 'run.json').exists():
        parser.error('run already complete; choose a new output directory')
    if args.output.exists() and not args.resume:
        parser.error('output already exists; use --resume or a new directory')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model, PeftModel
    import jsonschema
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    random.seed(42)
    schema = json.loads(Path(__file__).with_name('record.schema.json').read_text())
    validator = jsonschema.Draft202012Validator(schema)
    def load(path):
        with path.open(encoding='utf-8') as source:
            rows = [json.loads(line) for line in source]
        if not rows:
            raise ValueError('Empty dataset')
        for row in rows:
            validator.validate(row)
            if row['verification']['status'] != 'accepted':
                raise ValueError('Only accepted records may enter training/evaluation')
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate record IDs')
        return rows
    train, evaluation = load(args.train), load(args.eval)
    if {r['split_group'] for r in train} & {r['split_group'] for r in evaluation}:
        raise ValueError('Source group leakage across train/eval')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    enrichment = None
    if args.enrichment:
        from enrichment import load
        enrichment = load(args.enrichment)
    encoded = [encode_record(tokenizer, row, args.max_length, enrichment) for row in train]
    selected = []
    for task in sorted({row['task'] for row in evaluation}):
        selected.extend([r for r in evaluation if r['task'] == task][:args.eval_per_task])
    heldout = [encode_record(tokenizer, row, args.max_length, enrichment) for row in selected]
    dtype = torch.bfloat16 if args.device == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=dtype)
    model.config.use_cache = False
    identity = {'train_sha256': hashlib.sha256(args.train.read_bytes()).hexdigest(),
                'eval_sha256': hashlib.sha256(args.eval.read_bytes()).hexdigest(),
                'model': str(Path(args.model).resolve()), 'steps': args.steps,
                'max_length': args.max_length, 'device': args.device,
                'init_adapter': str(args.init_adapter.resolve()) if args.init_adapter else None,
                'eval_per_task': args.eval_per_task, 'recipe': 'lora-r8-a16-adamw-2e-4-v1'}
    if args.enrichment:
        identity['enrichment_sha256'] = hashlib.sha256(args.enrichment.read_bytes()).hexdigest()
    resumed = None
    adapter = args.init_adapter
    latest = args.output / 'latest.json'
    if args.resume and latest.exists():
        checkpoint = args.output / json.loads(latest.read_text())['checkpoint']
        resumed = torch.load(checkpoint / 'state.pt', map_location='cpu', weights_only=True)
        if resumed['identity'] != identity:
            raise ValueError('Checkpoint inputs or training configuration changed')
        adapter = checkpoint
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True, local_files_only=True)
    else:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                               target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    model.to(args.device)
    model.print_trainable_parameters()
    def batch(row):
        return {k: torch.tensor([v], device=args.device) for k, v in row.items()}
    def evaluate():
        model.eval()
        total, tokens = 0.0, 0
        with torch.no_grad():
            for row in heldout:
                count = sum(label != -100 for label in row['labels'][1:])
                total += model(**batch(row)).loss.item() * count
                tokens += count
        return total / tokens
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    baseline = resumed['baseline'] if resumed else evaluate()
    print(f'Starting held-out target loss: {baseline:.6f}', flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    history = []
    order = list(range(len(encoded)))
    random.shuffle(order)
    start_step = 0
    previous_seconds = 0
    if resumed:
        optimizer.load_state_dict(resumed['optimizer'])
        order, history = resumed['order'], resumed['history']
        start_step = resumed['step']
        previous_seconds = resumed['elapsed_seconds']
        random.setstate(resumed['python_rng'])
        torch.set_rng_state(resumed['torch_rng'])
        if args.device == 'cuda' and resumed.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(resumed['cuda_rng'])
        print(f'Resuming optimizer at step {start_step}', flush=True)
    def save_checkpoint(step):
        checkpoint = args.output / f'checkpoint-{step:07d}'
        checkpoint.mkdir(exist_ok=True)
        model.save_pretrained(checkpoint)
        state = {'identity': identity, 'step': step, 'optimizer': optimizer.state_dict(),
                 'order': order, 'history': history, 'baseline': baseline,
                 'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if args.device == 'cuda' else None,
                 'elapsed_seconds': previous_seconds + time.monotonic() - start}
        torch.save(state, checkpoint / 'state.pt.tmp')
        (checkpoint / 'state.pt.tmp').replace(checkpoint / 'state.pt')
        temporary = latest.with_suffix('.tmp')
        temporary.write_text(json.dumps({'checkpoint': checkpoint.name})+'\n')
        temporary.replace(latest)
    model.train()
    for step in range(start_step, args.steps):
        if step and step % len(order) == 0:
            random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch(encoded[order[step % len(order)]] )).loss
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(loss.item())
        if (step+1) % args.log_every == 0 or step == 0 or step+1 == args.steps:
            print(f'Step {step+1}/{args.steps}, loss={loss.item():.6f}', flush=True)
        if (step+1) % args.checkpoint_every == 0 or step+1 == args.steps:
            save_checkpoint(step+1)
    adapted = evaluate()
    model.save_pretrained(args.output)
    if args.enrichment:
        (args.output/'enrichment.json').write_bytes(args.enrichment.read_bytes())
    tokenizer.save_pretrained(args.output)
    report = {'base_model': str(Path(args.model).resolve()), 'steps': args.steps,
              'init_adapter': identity['init_adapter'], 'resumed_from_step': start_step,
              'enrichment_sha256': identity.get('enrichment_sha256'),
              'seed': 42, 'device': args.device, 'train_records': len(train),
              'eval_records_total': len(evaluation), 'eval_records_measured': len(selected),
              'eval_ids': [r['id'] for r in selected], 'baseline_target_loss': baseline,
              'adapted_target_loss': adapted, 'training_losses': history,
              'elapsed_seconds': previous_seconds + time.monotonic()-start,
              'train_sha256': hashlib.sha256(args.train.read_bytes()).hexdigest(),
              'eval_sha256': hashlib.sha256(args.eval.read_bytes()).hexdigest(),
              'versions': {n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'peft']},
              'limitations': 'Supervision follows input provenance. Loss is not answer accuracy; no broad generalization claim. Optimizer resets when starting a new curriculum day; within-day resume preserves optimizer state.'}
    temporary = args.output / 'run.json.tmp'
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(args.output / 'run.json')
    print(f'Adapted held-out target loss: {adapted:.6f}; saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
