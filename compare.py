#!/usr/bin/env python3
"""Combine completed benchmark summaries from both laptops into a CSV."""
import argparse
import csv
import json
from pathlib import Path


def collect(roots):
    """Read completed runs, retaining configuration and revision identifiers."""
    rows = []
    for root in roots:
        for path in Path(root).rglob('metadata.json'):
            metadata = json.loads(path.read_text())
            if metadata['status'] != 'complete':
                continue
            for summary in json.loads(path.with_name('summary.json').read_text()):
                rows.append({
                    'host': metadata['hostname'],
                    'profile': metadata['profile'],
                    'quant': metadata['quant'],
                    'context': metadata['context'],
                    'revision': metadata['revision'],
                    'run': path.parent.name,
                    'command': ' '.join(metadata['command']),
                    **summary,
                })
    return rows


def main():
    """Export results without silently averaging unlike configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+')
    parser.add_argument('--output', default='comparison.csv')
    args = parser.parse_args()
    rows = collect(args.roots)
    if not rows:
        parser.error('No completed benchmark runs found.')
    with open(args.output, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} workload summaries to {args.output}')


if __name__ == '__main__':
    main()
