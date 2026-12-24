#!/usr/bin/env python3
"""Physical Nano pilot. Only nano_preflight.py run may start a capture."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import time
from datetime import datetime, timezone

SRC = Path(__file__).resolve().parent
PINS = json.loads((SRC / 'pilot.json').read_bytes())
PACKAGE = 'dev.foodtracker.nanobaseline'
FIELDS = ('Calories', 'Protein', 'Carbs', 'Fat')


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def number(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value
    return None


def normalize(raw):
    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text[3:-3].strip().removeprefix('json').strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError('expected a meal object')
    items = []
    for item in obj.get('items') or []:
        if isinstance(item, dict) and isinstance(item.get('name'), str):
            items.append(dict(name=item['name'], grams=number(item.get('grams'))))
    values = {key: number(obj.get(key)) for key in FIELDS}
    if items and len(items) == len(obj['items']) and all(i['grams'] is not None for i in items):
        values['portion'] = number(sum(i['grams'] for i in items))
    return items, values


def adb(*args, data=None):
    return subprocess.check_output(['adb', '-s', os.environ['ANDROID_SERIAL'], *args],
                                   input=data, timeout=25)


def foreground():
    window = read_device('dumpsys window | grep mCurrentFocus')
    require(any((PACKAGE + '/' + cls + '.Baseline}').encode() in window
                for cls in ('', PACKAGE)), 'Pixel foreground changed; stop')


def read_device(cmd):
    for attempt in range(4):
        try:
            return adb('shell', '-T', cmd)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 3:
                raise
            time.sleep(2)


def infer(image, job):
    foreground()
    token = secrets.token_hex(16)
    path = 'files/' + token
    adb('shell', 'run-as', PACKAGE, 'mkdir', '-p', path)
    for filename, data in [('image.png', image), ('job.json', json.dumps(job).encode())]:
        adb('shell', '-T', f"run-as {PACKAGE} sh -c 'cat > {path}/{filename}'", data=data)
    foreground()
    adb('shell', 'am', 'start', '-W', '-n', PACKAGE + '/.Baseline',
        '-d', 'foodtracker-pilot:job/' + token, '--es', 'job', token)
    output = path + '/output.json'
    deadline = time.monotonic() + 105
    while time.monotonic() < deadline:
        data = read_device(f"run-as {PACKAGE} sh -c 'if test -f {output}; then cat {output}; fi'")
        if data:
            return json.loads(data)
        foreground()
        time.sleep(0.6)
    raise TimeoutError('no device output within 105 seconds')


def completed(root, run_id):
    receipt = root / 'preflight/runs' / (run_id + '.json')
    proof = root / 'preflight/completed' / receipt.name
    require(json.loads(proof.read_bytes())['receipt_sha256'] == digest(receipt.read_bytes()),
            'completion receipt mismatch')
    return json.loads(receipt.read_bytes())['metadata']


def series(root, meta):
    return root / 'nano-evidence' / meta['version'] / meta['implementation_sha'] / meta['apk_sha256']


def interrupted(root, meta):
    # These are exclusion/freeze proofs only. Never import prior rows under a new SHA.
    run = 'n5k-0c3e03f9-01'
    launch = (root / 'preflight/runs' / (run + '.json')).read_bytes()
    require(digest(launch) == '65b754bc73a1ca5455d74a6ae3ebfe2e1f77704c606ddcdb78105372d7d65116', 'wrong predecessor')
    prior = json.loads(launch)['metadata']
    require(all(meta[k] == prior[k] for k in ('version', 'device', 'model')), 'changed pilot')
    folder = series(root, prior) / run
    index = (folder / 'recovered-index.json').read_bytes()
    require(digest(index) == '9c0001e07c1ea27f6e1bffba29c621d186d68eccd6397722d709859a4b492af3', 'changed recovery')
    paths = {}
    for key, sha in json.loads(index).items():
        p = folder / ('009-recovered.json' if key == '009' else key + '-picture.json')
        require(digest(p.read_bytes()) == sha, 'changed original')
        paths[key] = p
    return paths


def main():
    os.umask(0o077)
    receipt = Path(os.environ['BENCHMARK_RUN_RECEIPT'])
    root = receipt.parents[2]
    record = json.loads(receipt.read_bytes())
    meta = record['metadata']
    require(record['scope'] == os.environ['BENCHMARK_SCOPE'] == 'fixed-nutrition5k-pilot-v1'
            and list(PINS) == [f'{i:03}' for i in range(1, 31)], 'wrong scope')
    require(receipt == root / 'preflight/runs' / (meta['run_id'] + '.json')
            and record['identity']['package'] == PACKAGE
            and meta['implementation_sha'] == os.environ['BENCHMARK_GIT_SHA']
            and meta['config'] == os.environ['BENCHMARK_CONFIG_SHA256']
            and meta['model'] == 'nano-v3' and meta['device'] == 'Pixel 9 Pro'
            and meta['physical'] and not meta['dirty'], 'wrong receipt or hardware')
    lock = (root.parent / 'public-pixel.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    folder = series(root, meta)
    directory = folder / meta['run_id']
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / 'identity.json', dict(receipt_sha256=digest(receipt.read_bytes()),
        git=meta['implementation_sha'], config=meta['config'], apk=meta['apk_sha256'],
        aicore=adb('shell', 'dumpsys package com.google.android.aicore | grep versionName').decode().splitlines()[0].strip()))
    previous = interrupted(root, meta)
    records = {k: digest(p.read_bytes()) for k, p in previous.items()}
    save(directory / 'predecessor.json', {k: str(p.relative_to(root)) for k,p in previous.items()})
    names = None
    for condition in ('picture', 'picture_name'):
        if condition == 'picture_name':
            require(set(records) == set(PINS), 'photo evidence incomplete')
            save(directory / 'picture.freeze.json', records)
            require(all(digest(previous.get(key, directory / (key + '-picture.json')).read_bytes()) == sha
                        for key, sha in records.items()), 'freeze changed')
            native = (root / 'external/labels/nutrition5k.json').read_bytes()
            require(digest(native) == '44d58718010295f2928cd1bba5cbdfeff954262fa2e19c6ffe9e7e80ce9afc38',
                    'native labels changed')
            names = json.loads(native)
            require(set(names) == set(PINS) and all(isinstance(n, str) and n.strip() for n in names.values()),
                    'native names incomplete')
        for key, sha in sorted(PINS.items()):
            if condition == 'picture' and key in previous:
                continue
            image = (root.parent / 'open-data-research/pilot/images' / (key + '.png')).read_bytes()
            require(digest(image) == sha, 'photo identity mismatch')
            prompt = (SRC / 'src/main/assets/prompt.txt').read_bytes()
            job = dict(id=key, sha256=sha, model=meta['model'])
            if names is not None:
                job['name'] = names[key]
                prompt += ('Meal name: ' + names[key]).encode()
            result = dict(id=key, condition=condition, sha256=sha, prompt_sha256=digest(prompt),
                          name_sha256=digest(names[key].encode()) if names is not None else None,
                          utc=datetime.now(timezone.utc).isoformat(), items=[], values=dict.fromkeys(FIELDS))
            path = directory / f'{key}-{condition}.json'
            try:
                out = infer(image, job)
                result['device_output'] = out
                require(out.get('id') == key and out.get('sha256') == sha
                        and out.get('model') == meta['model'] and out.get('prompt_sha256') == digest(prompt),
                        'device input or model mismatch')
                if 'error' in out:
                    result['failure'] = 'device inference failed'
                else:
                    try:
                        result['items'], result['values'] = normalize(out['raw'])
                        if all(v is None for v in result['values'].values()):
                            result['failure'] = 'no usable nutrient values'
                    except (ValueError, TypeError, OverflowError) as exc:
                        result['failure'] = str(exc)
            except Exception as exc:
                result['failure'] = type(exc).__name__
                raise
            finally:
                save(path, result)
            if condition == 'picture':
                records[key] = digest(path.read_bytes())
            print(key, condition, out.get('latency_ms'), result.get('failure', 'captured'), flush=True)
            require('ErrorCode 30' not in out.get('error', ''), 'AICore blocked background use')
            foreground()
            if key == '001' and condition == 'picture':
                require('failure' not in result, 'first plate failed; evidence retained')
    save(directory / 'index.json', {p.name: digest(p.read_bytes()) for p in directory.glob('*.json')})


if __name__ == '__main__':
    main()
