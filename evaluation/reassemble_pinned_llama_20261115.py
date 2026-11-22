"""Reconstruct pinned files from cached tensors, accepting exact SHA256 only.

This changes safetensors packaging, never tensor bytes. A nonidentical result
remains .unverified and cannot be used as an experiment checkpoint.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import time
import urllib.request

MANIFEST_SHA = '2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def header(path):
    with Path(path).open('rb') as f:
        first = f.read(8)
        size = struct.unpack('<Q', first)[0]
        assert 0 < size < 1 << 20
        raw = f.read(size)
    assert len(raw) == size
    return first + raw, json.loads(raw)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def prepare(manifest, output):
    import concurrent.futures

    def fetch(r):
        # The response is bounded regardless of whether a server honors Range.
        request = urllib.request.Request(r['url'] + '?download=true&header=' + str(time.time_ns()),
                                         headers={'Range': 'bytes=0-131071', 'Accept-Encoding': 'identity'})
        with urllib.request.urlopen(request, timeout=90) as response:
            assert response.status == 206
            assert response.headers['Content-Range'] == f"bytes 0-131071/{r['bytes']}"
            data = response.read(131073)
        assert len(data) == 131072
        n = struct.unpack('<Q', data[:8])[0]
        assert 0 < n <= 131064
        raw = data[:8+n]
        json.loads(raw[8:])
        print('HEADER', r['path'], len(raw), flush=True)
        return dict(**r, header_base64=base64.b64encode(raw).decode(), header_sha256=hashlib.sha256(raw).hexdigest())

    records = [r for r in manifest['files'] if r['path'].startswith('llm/model-') and r['path'].endswith('.safetensors')]
    assert len(records) == 4
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        records = list(pool.map(fetch, records))
    save(output, dict(manifest_sha256=MANIFEST_SHA, files=records,
                     acceptance='Exact original complete file byte count and SHA256; no approximate equivalence.'))


def rebuild(manifest, recipe, source, dest):
    assert recipe['manifest_sha256'] == MANIFEST_SHA
    pinned = {r['path']: r for r in manifest['files']}
    tensors, source_headers = {}, []
    for path in sorted(source.glob('model-*-of-00009.safetensors')):
        raw, h = header(path)
        source_headers.append(dict(path=path.name, bytes=path.stat().st_size, header_sha256=hashlib.sha256(raw).hexdigest()))
        for name, info in h.items():
            if name == '__metadata__':
                continue
            assert name not in tensors
            a, b = info['data_offsets']
            assert 0 <= a <= b <= path.stat().st_size-len(raw)
            tensors[name] = (path, len(raw)+a, b-a, info['dtype'], info['shape'])
    assert len(source_headers) == 9 and tensors
    dest.mkdir(parents=True, exist_ok=True)
    completed = []
    for record in recipe['files']:
        expected = pinned[record['path']]
        assert all(record[k] == expected[k] for k in ('sha256', 'bytes', 'url'))
        raw = base64.b64decode(record['header_base64'], validate=True)
        assert hashlib.sha256(raw).hexdigest() == record['header_sha256']
        assert struct.unpack('<Q', raw[:8])[0] == len(raw)-8
        entries = json.loads(raw[8:])
        target = dest / Path(record['path']).name
        partial = target.with_suffix(target.suffix+'.unverified')
        start = time.time()
        if not target.exists():
            assert not partial.exists(), 'Preserve prior unverified result: '+str(partial)
            with partial.open('xb') as out:
                out.write(raw)
                cursor = 0
                for name, info in sorted(((k,v) for k,v in entries.items() if k != '__metadata__'), key=lambda kv: kv[1]['data_offsets'][0]):
                    begin, end = info['data_offsets']
                    assert begin == cursor and end > begin
                    src, offset, count, dtype, shape = tensors[name]
                    assert count == end-begin and dtype == info['dtype'] and shape == info['shape'], name
                    with src.open('rb') as f:
                        f.seek(offset)
                        while count:
                            block = f.read(min(count, 8 << 20))
                            assert block
                            out.write(block)
                            count -= len(block)
                    cursor = end
            actual_sha = sha(partial)
            evidence = dict(path=record['path'], expected_sha256=record['sha256'], actual_sha256=actual_sha,
                            bytes=partial.stat().st_size, expected_bytes=record['bytes'], elapsed_seconds=time.time()-start,
                            tensor_count=len(entries)-int('__metadata__' in entries))
            evidence['accepted'] = actual_sha == record['sha256'] and evidence['bytes'] == record['bytes']
            save(dest/(target.name+'.verification.json'), evidence)
            print(json.dumps(evidence), flush=True)
            assert evidence['accepted'], 'Cached tensor bytes differ; no reuse accepted'
            partial.replace(target)
        else:
            assert target.stat().st_size == record['bytes'] and sha(target) == record['sha256']
        completed.append(record['path'])
        save(dest/'reassembly_progress.json', dict(verified=completed, total=4))
    save(dest/'reassembly_complete.json', dict(verified=completed, manifest_sha256=MANIFEST_SHA, source_headers=source_headers,
         recipe_sha256=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest(),
         scope='Complete files byte-identical to frozen model manifest. No tensor transformation or model inference.'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare','rebuild'])
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--recipe', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--dest', type=Path)
    a = p.parse_args()
    assert sha(a.manifest) == MANIFEST_SHA
    manifest = json.loads(a.manifest.read_text())
    if a.action == 'prepare':
        prepare(manifest, a.recipe)
    else:
        assert a.source and a.dest
        rebuild(manifest, json.loads(a.recipe.read_text()), a.source, a.dest)


if __name__ == '__main__':
    main()
