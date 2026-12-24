#!/usr/bin/env python3
"""Foreground-only sequence. Each batch is a separate mandatory launcher invocation."""
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from capture import RESUME, SRC, completed, require, run_name, series


def main():
    root = Path('/home/me/media/foodtracker/macrofactor-baseline/2026-12-24/benchmark')
    repo = SRC.parents[1]
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    apk = Path('/home/me/media/foodtracker/builds') / ('fixed-' + sha + '.apk')
    python = [sys.executable, '-B']
    for batch in sys.argv[1:]:
        require(batch in RESUME, 'only N4-N6 authorized')
        run = run_name(dict(implementation_sha=sha), batch)
        print('Preflight', run, flush=True)
        subprocess.run(python + [root / 'nano_preflight.py', 'run', '--fixed-nutrition5k-pilot',
            '--repo', repo, '--branch', 'bench/nano-nutrition5k-v1', '--sha', sha,
            '--manifest', 'benchmark/nano/manifest.json', '--apk', apk,
            '--serial', '48181FDAP00A1U', '--run-id', run, '--model', 'nano-v3'], check=True)
        folder = series(root, completed(root, run)) / run
        rows = [json.loads(p.read_bytes()) for p in folder.glob('???-picture*.json')]
        if any('failure' not in row for row in rows):
            subprocess.run(python + [SRC / 'publish.py', root, run], check=True)
            subprocess.run(python + ['nano_report.py'], cwd=root, check=True)
        if (folder / 'stop.json').exists():
            raise SystemExit((folder / 'stop.json').read_text())


if __name__ == '__main__':
    main()
