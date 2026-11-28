"""Run one source-verified curriculum day and report distinct trained examples."""
import argparse
import fcntl
import hashlib
import heapq
import json
from pathlib import Path
import subprocess
import sys


def read_progress(plan_path, run_root):
    plan = json.loads(plan_path.read_text())
    completed = []
    for day in plan['days']:
        report = run_root / f"day-{day['day']:03d}" / 'daily.json'
        if not report.exists():
            break
        item = json.loads(report.read_text())
        if (item['training_sha256'] != day['sha256'] or item['records'] != day['records']
                or item['eval_sha256'] != plan['eval_sha256']):
            raise ValueError('Completed day does not match curriculum plan')
        completed.append(item)
    return {'goal': plan['total_training_records'], 'completed_days': len(completed),
            'trained_distinct_examples': sum(r['records'] for r in completed),
            'days_total': len(plan['days']), 'next_day': len(completed)+1 if len(completed)<len(plan['days']) else None,
            'completed': completed}


def replay_rows(plan, plan_root, completed_days, per_task=125):
    buckets = {}
    for day in plan['days'][:completed_days]:
        path = plan_root/day['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != day['sha256']:
            raise ValueError('Replay source hash mismatch')
        with path.open() as source:
            for line in source:
                row = json.loads(line)
                rank = int(hashlib.sha256(row['id'].encode()).hexdigest(), 16)
                heap = buckets.setdefault(row['task'], [])
                item = (-rank, row['id'], row)
                if len(heap) < per_task:
                    heapq.heappush(heap, item)
                elif rank < -heap[0][0]:
                    heapq.heapreplace(heap, item)
    return [item[2] for task in sorted(buckets) for item in sorted(buckets[task], reverse=True)]


def run_day(args):
    args.runs.mkdir(parents=True, exist_ok=True)
    lock = (args.runs/'daily.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another daily training process holds the lock')
    plan = json.loads(args.plan.read_text())
    if plan['version'] != 'real-reference-v1':
        raise ValueError('Daily learner requires real reference-labeled curriculum')
    progress = read_progress(args.plan, args.runs)
    if progress['next_day'] is None:
        print('100% curriculum complete; no further training scheduled by runner')
        return
    day = plan['days'][progress['completed_days']]
    source = args.plan.parent / day['path']
    evaluation = args.plan.parent / plan['eval']
    if hashlib.sha256(source.read_bytes()).hexdigest() != day['sha256']:
        raise ValueError('Daily shard hash mismatch')
    if hashlib.sha256(evaluation.read_bytes()).hexdigest() != plan['eval_sha256']:
        raise ValueError('Fixed evaluation set hash mismatch')
    output = args.runs/f"day-{day['day']:03d}"
    replay = replay_rows(plan, args.plan.parent, progress['completed_days'])
    training = args.runs/f"day-{day['day']:03d}-training.jsonl"
    content = source.read_text() + ''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in replay)
    expected_sha = hashlib.sha256(content.encode()).hexdigest()
    if training.exists() and hashlib.sha256(training.read_bytes()).hexdigest() != expected_sha:
        raise ValueError('Daily training/replay composition changed')
    if not training.exists():
        training.write_text(content)
    exposures = day['records']+len(replay)
    if not (output/'run.json').exists():
        command = [sys.executable, str(Path(__file__).with_name('finetune.py')),
                   '--model', args.model, '--train', str(training), '--eval', str(evaluation),
                   '--output', str(output), '--steps', str(exposures), '--device', args.device,
                   '--checkpoint-every', str(args.checkpoint_every), '--log-every', '50',
                   '--max-length', str(plan['max_length'])]
        if output.exists():
            command.append('--resume')
        previous = args.runs/f"day-{day['day']-1:03d}" if day['day']>1 else args.init_adapter
        if previous:
            command.extend(['--init-adapter', str(previous)])
        print(f"Training day {day['day']}: {day['records']} distinct examples", flush=True)
        subprocess.run(command, check=True)
    trained = json.loads((output/'run.json').read_text())
    if (trained['steps'] != exposures or trained['train_records'] != exposures
            or trained['train_sha256'] != expected_sha or trained['eval_sha256'] != plan['eval_sha256']
            or trained['base_model'] != str(Path(args.model).resolve())):
        raise ValueError('Training completion report does not match daily plan')
    generation = output/'generation-eval.json'
    if not generation.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name('evaluate_adapter.py')),
                        '--adapter', str(output), '--eval', str(evaluation),
                        '--per-task', str(args.eval_per_task), '--max-new-tokens', '512'], check=True)
    generation_report = json.loads(generation.read_text())
    if generation_report.get('eval_sha256') != plan['eval_sha256']:
        raise ValueError('Generation evaluation uses different reference data')
    if generation_report.get('adapter_sha256') != hashlib.sha256((output/'adapter_model.safetensors').read_bytes()).hexdigest():
        raise ValueError('Generation evaluation uses different adapter weights')
    summary = generation_report['summary']['adapter']
    eligible = (summary['valid_shape'] == summary['records']
                and summary['correct_route']/summary['records'] >= 0.9
                and summary['reference_answer_match']/summary['records'] >= 0.8)
    report = {'day': day['day'], 'records': day['records'], 'replay_records': len(replay),
              'training_exposures': exposures, 'combined_training_sha256': expected_sha, 'training_sha256': day['sha256'],
              'eval_sha256': plan['eval_sha256'], 'generation': summary,
              'quality_gate_passed': eligible,
              'status': 'pilot_gate_passed' if eligible else 'needs_review',
              'note': 'New examples plus separately counted replay; not a count of facts reliably learned. Real-source development evaluation; reserved final test remains untouched.'}
    temporary = output/'daily.json.tmp'
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(output/'daily.json')
    current = read_progress(args.plan, args.runs)
    temporary = args.runs/'progress.json.tmp'
    temporary.write_text(json.dumps(current, indent=2)+'\n')
    temporary.replace(args.runs/'progress.json')
    print(json.dumps({key: value for key, value in current.items() if key != 'completed'}, indent=2))
    if not eligible:
        print('Candidate requires review; raw training progress does not establish learning quality.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'status'])
    parser.add_argument('--plan', type=Path, default=Path('outputs/memory/real-100k/plan.json'))
    parser.add_argument('--runs', type=Path, default=Path('outputs/memory/real-daily-runs'))
    parser.add_argument('--model', help='Local base model snapshot directory')
    parser.add_argument('--init-adapter', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--checkpoint-every', type=int, default=500)
    parser.add_argument('--eval-per-task', type=int, default=8)
    args = parser.parse_args()
    if args.command == 'status':
        progress = read_progress(args.plan, args.runs)
        print(json.dumps({key: value for key, value in progress.items() if key != 'completed'}, indent=2))
    else:
        if not args.model:
            parser.error('--model required for run')
        run_day(args)


if __name__ == '__main__':
    main()
