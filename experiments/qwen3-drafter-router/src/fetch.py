"""Download pinned model releases and check each file before use."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(dest, relative, spec):
    import requests
    path = dest / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha(path) == spec['sha256']:
        return
    url = spec.get("url") or f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['name']}"
    part = path.with_suffix(path.suffix + '.part')
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=90) as r:
                r.raise_for_status()
                with part.open('wb') as f:
                    for buf in r.iter_content(2**20):
                        f.write(buf)
            if sha(part) != spec['sha256']:
                raise ValueError(f'Checksum failed for {relative}')
            part.replace(path)
            print(relative, path.stat().st_size, flush=True)
            return
        except (requests.RequestException, ValueError) as err:
            print(relative, type(err).__name__, flush=True)
            if attempt == 3:
                raise RuntimeError(f'Cannot download {relative}') from None
            time.sleep(2**attempt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--tokenizer-only', action='store_true')
    args = parser.parse_args()
    files = json.loads((Path(__file__).resolve().parents[1] / 'models.json').read_text())
    if args.tokenizer_only:
        files = {k: v for k, v in files.items() if k == 'tokenizer/tokenizer.json'}
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(fetch, args.destination, key, spec) for key, spec in files.items()]
        for job in jobs:
            job.result()
