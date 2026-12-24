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


BATCHES = {
    'p1': ('picture', '001 002 003 004'),
    'p2': ('picture', '005 006 007 008'),
    'p3': ('picture', '009 028 030'),
    'n1': ('picture_name', '001 002 003 005 006'),
    'n2': ('picture_name', '007 008 009 010 011'),
    'n3': ('picture_name', '012 013 014 015 016'),
    'n4': ('picture_name', '017 018 019 020'),
    'n5': ('picture_name', '021 022 023 025'),
    'n6': ('picture_name', '026 027 029 030'),
}


PRE_PAUSE = 'af7ac39ea6fefb612b4e0fbce61c279b2f10c5bb'
RESUME = ('n4', 'n5', 'n6')


def run_name(meta, batch):
    sha = meta['implementation_sha'] if batch in RESUME else PRE_PAUSE
    return 'n5k-recovery-' + sha[:12] + '-' + batch


def plan(root, meta, directory):
    old = completed(root, 'n5k-6f758e7a-01')
    require(all(old[k] == meta[k] for k in ('version', 'device', 'model')), 'changed cohort')
    orig = series(root, old) / old['run_id']
    raw = (orig / 'index.json').read_bytes()
    require(digest(raw) == 'ea23eb49d242494ca79343e6bac45bdf03c465ebb4540fada226b4f9576f0187', 'original changed')
    index = json.loads(raw)
    prior = interrupted(root, meta)
    frozen = orig / 'picture.freeze.json'
    require(digest(frozen.read_bytes()) == index[frozen.name], 'original freeze changed')
    photos = json.loads(frozen.read_bytes())
    require(set(photos) == set(PINS), 'missing exposure history')
    for key, sha in photos.items():
        path = prior.get(key, orig / (key + '-picture.json'))
        require(digest(path.read_bytes()) == sha, 'original photo evidence changed')
    published = (root / 'dashboard/nano' / (old['run_id'] + '.json')).read_bytes()
    require(digest(published) == 'fa197226967da104c90987ff025585d94edc2247de73eae13612c37ba52ee60e', 'published rows changed')
    scored = {(r['condition'], r['id']) for r in json.loads(published)['rows']}
    missing = [(mode, key) for mode, keys in BATCHES.values() for key in keys.split()]
    require(len(missing) == len(set(missing)) == 38 and not scored.intersection(missing)
            and len(scored) == 22, 'duplicate or scored case')
    save(directory / 'history.json', dict(original=old['run_id'], original_index=digest(raw),
        interrupted='n5k-0c3e03f9-01', earlier_background_failure='n5k-2971e153-01',
        prior_named_attempts=list(PINS), original_freeze=index[frozen.name]))
    recovered = {}
    previous = completed(root, 'n5k-recovery-af7ac39ea6fe-p3')
    require(previous['implementation_sha'] == PRE_PAUSE and
            previous['apk_sha256'] == '1c7ee84e1bd7bb3af7fd6376df504225e98bed33922c9788da656bbc61e51cd3'
            and all(previous[k] == meta[k] for k in ('version','device','model')), 'wrong frozen pilot')
    for batch, (mode, keys) in BATCHES.items():
        run = run_name(meta, batch)
        if meta['run_id'] == run:
            require(batch in RESUME, 'only N4-N6 authorized')
            for publication in (root / 'dashboard/nano').glob('*.json'):
                rows = json.loads(publication.read_bytes())['rows']
                require(not any(r['dataset'] == 'Nutrition5k' and r['partition'] == 'pilot'
                                and r['condition'] == mode and r['id'] in keys.split() for r in rows),
                        'case already published')
            return mode, keys.split(), recovered
        earlier = completed(root, run)
        expected = meta if batch in RESUME else previous
        require(all(earlier[k] == expected[k] for k in ('version','device','model','implementation_sha','apk_sha256','config')),
                'recovery identity changed')
        folder = series(root, earlier) / run
        files = json.loads((folder / 'index.json').read_bytes())
        require('stop.json' not in files, 'prior batch stopped')
        for key in keys.split():
            file = folder / f'{key}-{mode}.json'
            require(digest(file.read_bytes()) == files[file.name], 'batch evidence changed')
            if mode == 'picture':
                recovered[key] = dict(run=run, sha256=files[file.name])
    raise RuntimeError('unregistered recovery batch')


def pause(seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        foreground()
        time.sleep(max(0, min(2, deadline - time.monotonic())))
    foreground()


def measure(directory, key, image, job, prompt):
    for attempt in (1, 2):
        out = infer(image, job)
        save(directory / f'attempt-{key}-{attempt}.json',
             dict(utc=datetime.now(timezone.utc).isoformat(), output=out))
        foreground()
        require(out.get('id') == key and out.get('sha256') == job['sha256']
                and out.get('model') == job['model'] and out.get('prompt_sha256') == digest(prompt),
                'device input or model mismatch')
        require(out.get('foreground_before') and out.get('foreground_after')
                and not out['focus_lost'], 'foreground lost')
        if out.get('code') != 9 or attempt == 2:
            return out
        delay = max(60, out['retry_delay_ms'] / 1000 + 1)
        if delay > 180:
            return out
        print(key, 'BUSY, waiting', delay, 'seconds before sole retry', flush=True)
        pause(delay)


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
    require(os.environ['ANDROID_SERIAL'] == '48181FDAP00A1U', 'wrong Pixel')
    mode, keys, recovered = plan(root, meta, directory)
    names = None
    for condition in (mode,):
        if condition == 'picture_name':
            require(len(recovered) == 11, 'photo recovery incomplete')
            prior_run = run_name(meta, 'p3')
            seal = series(root, completed(root, prior_run)) / prior_run / 'picture.freeze.json'
            require(digest(seal.read_bytes()) == '1fd432250b1248b044d16801a8fbea59634cd5c1fa35aae6867c999a82587342',
                    'pre-pause photo freeze changed')
            require(json.loads(seal.read_bytes()) == recovered, 'recovery freeze changed')
            save(directory / 'freeze-link.json', dict(sha256=digest(seal.read_bytes())))
            native = (root / 'external/labels/nutrition5k.json').read_bytes()
            require(digest(native) == '44d58718010295f2928cd1bba5cbdfeff954262fa2e19c6ffe9e7e80ce9afc38',
                    'native labels changed')
            names = json.loads(native)
            require(set(names) == set(PINS) and all(isinstance(n, str) and n.strip() for n in names.values()),
                    'native names incomplete')
        for key in keys:
            sha = PINS[key]
            pause(15)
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
                out = measure(directory, key, image, job, prompt)
                result['device_output'] = out
                if 'error' in out:
                    result['failure'] = 'device inference failed'
                elif out['finish'] != '0':
                    result['failure'] = 'MAX_TOKENS' if out['finish'] == '1' else 'non-STOP finish'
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
            print(key, condition, out.get('latency_ms'), result.get('failure', 'captured'), flush=True)
            foreground()
            if 'error' in out:
                save(directory / 'stop.json', dict(id=key, reason=out['error'], retry_ms=out.get('retry_delay_ms')))
                break
            if condition == 'picture':
                recovered[key] = dict(run=meta['run_id'], sha256=digest(path.read_bytes()))
        if condition == 'picture' and len(recovered) == 11:
            save(directory / 'picture.freeze.json', recovered)
    save(directory / 'index.json', {p.name: digest(p.read_bytes()) for p in directory.glob('*.json')})


if __name__ == '__main__':
    main()
