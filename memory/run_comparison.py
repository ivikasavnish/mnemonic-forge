"""Run a matched baseline/enriched smoke comparison on prepared real records."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', type=Path, default=Path('outputs/memory/combined-smoke'))
    args = parser.parse_args()
    script = Path(__file__).resolve().parent
    results = {}
    for mode in ('baseline', 'combined'):
        output = args.data/mode
        command = [sys.executable, '-u', str(script/'finetune.py'), '--model', args.model,
                   '--train', str(args.data/'train.jsonl'), '--eval', str(args.data/'eval.jsonl'),
                   '--output', str(output), '--steps', '32', '--max-length', '1536',
                   '--eval-per-task', '1', '--checkpoint-every', '8', '--log-every', '8']
        if mode == 'combined':
            command += ['--enrichment', str(args.data/'enrichment.json')]
        if not (output/'run.json').exists():
            if output.exists():
                command += ['--resume']
            subprocess.run(command, check=True)
        if not (output/'generation-eval.json').exists():
            subprocess.run([sys.executable, '-u', str(script/'evaluate_adapter.py'),
                            '--adapter', str(output), '--eval', str(args.data/'eval.jsonl'),
                            '--per-task', '1', '--max-new-tokens', '256'], check=True)
        run = json.loads((output/'run.json').read_text())
        generation = json.loads((output/'generation-eval.json').read_text())
        results[mode] = {'target_loss': run['adapted_target_loss'], 'generation': generation['summary']}
    (args.data/'comparison.json').write_text(json.dumps({
        'results': results, 'limitations': '32-update smoke comparison on 4 development records; not evidence of general improvement. Lexical taxonomy candidates are unverified hints, not reviewed labels. Replay belongs to separate daily baseline.'}, indent=2)+'\n')


if __name__ == '__main__':
    main()
