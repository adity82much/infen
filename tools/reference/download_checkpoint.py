#!/usr/bin/env python3
"""Download or verify pinned checkpoint assets with Python's standard library.

Large assets use the repository's LFS SHA-256; ordinary Git assets use their
Git blob hash. Partial downloads resume, and existing final files are never
silently replaced. No Hugging Face account, PyTorch or extra package is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

RANGE_BYTES = 64 * 1024 * 1024


def verify(path: Path, expected: dict) -> str:
    size = path.stat().st_size
    if size != expected['size']:
        raise ValueError(f'{path}: size {size} != expected {expected["size"]}')
    sha256 = hashlib.sha256()
    git = hashlib.sha1(f'blob {size}\0'.encode('ascii'))
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha256.update(block)
            git.update(block)
    if 'sha256' in expected:
        if sha256.hexdigest() != expected['sha256']:
            raise ValueError(f'{path}: SHA-256 mismatch; preserving the file')
    elif git.hexdigest() != expected['git_blob']:
        raise ValueError(f'{path}: Git blob hash mismatch; preserving the file')
    return sha256.hexdigest()


def download(base: str, root: Path, expected: dict) -> dict:
    name = expected['path']
    if not name or any(c in name for c in '/\\:') or name in ('.', '..'):
        raise ValueError(f'unsafe manifest filename: {name!r}')
    path = root / name
    partial = root / (name + '.partial')
    if not path.exists():
        failures = 0
        while True:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == expected['size']:
                break
            if offset > expected['size']:
                raise ValueError(f'{partial}: larger than expected; preserving the file')
            url = base.rstrip('/') + '/' + urllib.parse.quote(name)
            # Avoid cached CDN redirects whose signed URLs have expired.
            url += '?download=true&infen=' + str(time.time_ns())
            request = urllib.request.Request(url, headers={'User-Agent': 'Infen-checkpoint-download/1.0'})
            end = min(expected['size'] - 1, offset + RANGE_BYTES - 1)
            request.add_header('Range', f'bytes={offset}-{end}')
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status == 206:
                        if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise ValueError(f'{name}: unexpected resumed Content-Range')
                        mode = 'ab'
                    elif response.status == 200:
                        offset, mode = 0, 'wb'
                    else:
                        raise ValueError(f'{name}: unexpected HTTP {response.status}')
                    last_report = time.monotonic()
                    print(f'Downloading {name} from byte {offset:,}', flush=True)
                    with partial.open(mode) as stream:
                        while block := response.read(4 * 1024 * 1024):
                            stream.write(block)
                            offset += len(block)
                            if offset > expected['size']:
                                raise ValueError(f'{name}: response exceeds expected file size')
                            if time.monotonic() - last_report > 10:
                                print(f'  {name}: {offset:,}/{expected["size"]:,} bytes', flush=True)
                                last_report = time.monotonic()
                if offset < end + 1:
                    raise OSError(f'incomplete response for {name}; resuming from {offset}')
                failures = 0
                continue
            except (OSError, urllib.error.URLError) as error:
                failures += 1
                print(f'Failed request {failures} for {name}: {error}', flush=True)
            if failures == 5:
                raise OSError(f'could not finish {name}; partial file is retained')
            time.sleep(2 ** (failures - 1))
        digest = verify(partial, expected)
        if path.exists():
            raise ValueError(f'{path}: appeared during download; refusing to replace it')
        partial.rename(path)
    else:
        digest = verify(path, expected)
    print(f'Verified {name}: {digest}', flush=True)
    return {'path': name, 'size': expected['size'], 'sha256': digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('qwen3-1.7b-manifest.json'))
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    model = manifest['model']
    root = args.directory or Path(__file__).resolve().parents[2] / 'checkpoints' / model['repository'].split('/')[-1] / model['revision']
    root.mkdir(parents=True, exist_ok=True)
    files = manifest['files']
    if len({f['path'] for f in files}) != len(files):
        raise ValueError('duplicate filenames in manifest')
    print(f'{model["repository"]} at {model["revision"]}\nDestination: {root}', flush=True)
    verified = []
    for expected in files:
        if args.verify_only:
            name = expected['path']
            if not name or any(c in name for c in '/\\:') or name in ('.', '..'):
                raise ValueError(f'unsafe manifest filename: {name!r}')
            digest = verify(root / name, expected)
            verified.append({'path': name, 'size': expected['size'], 'sha256': digest})
            print(f'Verified {name}', flush=True)
        else:
            verified.append(download(model['base_url'], root, expected))
    receipt = {'model': model, 'files': verified}
    (root / 'infen-verified-assets.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(f'Complete: {len(verified)} verified files in {root}', flush=True)


if __name__ == '__main__':
    main()
