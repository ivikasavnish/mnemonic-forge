"""Experimental lexical mnemonic index; keys are words, not model token IDs."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sqlite3

STOP = set('a an the of in on at to for from by with and or is are was were be been being what which who when where why how do does did can could would should only supplied passage answer'.split())


def terms(text):
    return [word for word in re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", text.casefold())
            if len(word) > 1 and word not in STOP and not word.isdecimal()]


def build(paths, output):
    """Use training questions only for salience; preserve collisions and provenance."""
    if output.exists():
        raise ValueError('Index exists; choose a new output path')
    documents = []
    frequencies = Counter()
    seen = set()
    for path in paths:
        with path.open(encoding='utf-8') as source:
            for line in source:
                row = json.loads(line)
                if row['verification']['status'] != 'accepted' or row['provenance']['split'] != 'train':
                    raise ValueError('Only accepted training-source records may enter index')
                if row['id'] in seen:
                    raise ValueError('Duplicate record ID')
                seen.add(row['id'])
                words = Counter(terms(row['input']['question']))
                frequencies.update(words.keys())
                documents.append((row, words))
    if not documents:
        raise ValueError('Empty corpus')
    output.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(output)
    try:
        with connection:
            connection.execute('CREATE TABLE memories (id TEXT PRIMARY KEY, key TEXT, score REAL, record TEXT)')
            connection.execute('CREATE INDEX mnemonic_key ON memories(key)')
            for row, words in documents:
                scores = {word: (1 + math.log(count)) * (1 + math.log((1 + len(documents))/(1 + frequencies[word])))
                          for word, count in words.items()}
                key = min(scores, key=lambda word: (-scores[word], word)) if scores else None
                connection.execute('INSERT INTO memories VALUES (?, ?, ?, ?)',
                                   (row['id'], key, scores.get(key, 0), json.dumps(row, ensure_ascii=False)))
    finally:
        connection.close()
    return {'records': len(documents), 'method': 'question-word TF-IDF; alphabetical tie break',
            'limitation': 'Lexical heuristic; no learned salience or retrieval accuracy claim.'}


def lookup(path, key, limit=10):
    if limit < 1:
        raise ValueError('limit must be positive')
    connection = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)
    try:
        return [json.loads(row[0]) for row in connection.execute(
            'SELECT record FROM memories WHERE key = ? ORDER BY score DESC, id LIMIT ?',
            (key.casefold(), limit))]
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('build')
    create.add_argument('--plan', type=Path, default=Path('outputs/memory/real-100k/plan.json'))
    create.add_argument('--output', type=Path, required=True)
    query = commands.add_parser('lookup')
    query.add_argument('--index', type=Path, required=True)
    query.add_argument('key')
    args = parser.parse_args()
    if args.command == 'build':
        plan = json.loads(args.plan.read_text())
        result = build([args.plan.parent/day['path'] for day in plan['days']], args.output)
    else:
        result = lookup(args.index, args.key)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
