#!/usr/bin/env python3
"""Publish a completed, integrity-checked run. No inference or remote writes."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode = True
from capture import FIELDS, PINS, completed, digest, require, save, series


def main(root, run):
    os.umask(0o077)
    require(re.fullmatch('[A-Za-z0-9_-]{1,64}', run), 'invalid run ID')
    meta = completed(root, run)
    folder = series(root, meta) / run
    index = json.loads((folder / 'index.json').read_bytes())
    require(all(Path(k).name == k and digest((folder/k).read_bytes()) == v
                for k, v in index.items()), 'evidence changed')
    rows = []
    for mode in ('picture', 'picture_name'):
        for key, sha in PINS.items():
            filename = f'{key}-{mode}.json'
            if filename not in index:
                continue
            rec = json.loads((folder / filename).read_bytes())
            require((rec['id'], rec['condition'], rec['sha256']) == (key, mode, sha), 'wrong input')
            values = {field: rec['values'][field] for field in FIELDS}
            if 'failure' not in rec and any(v is not None for v in values.values()):
                rows.append(dict(dataset='Nutrition5k', partition='pilot', id=key, condition=mode,
                                 latency_ms=rec['device_output']['latency_ms'], values=values))
    require(rows, 'no valid estimates')
    directory = root / 'dashboard/nano'
    target = directory / (run + '.json')
    require(not target.exists(), 'already published')
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / 'run'
        save(path, dict(meta, rows=rows))
        os.rename(path, target)
    print(len(rows), 'rows,', 60-len(rows), 'missing')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
