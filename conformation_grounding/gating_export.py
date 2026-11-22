"""Small lossless export for portal recovery; originals remain unchanged."""
import base64
import hashlib
import json
import zlib
from .io import ROOT, dump, load, sha256, stamp


def main():
    root = ROOT/'runs/gating_v1'
    exported = {}
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/'responses.jsonl').exists(): continue
        files = {}
        for name in ('run_config.json','runtime.json','responses.jsonl','scored.jsonl','metrics.json'):
            p = directory/name
            if p.exists():
                payload = p.read_bytes()
                files[name] = {'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload),
                               'zlib_base64': base64.b64encode(zlib.compress(payload, 9)).decode()}
        exported[directory.name] = files
    dump(root/'portal_export.json', {'created_at_utc': stamp(), 'format':'zlib_base64_lossless_v1', 'runs':exported})
    print('EXPORT', sha256(root/'portal_export.json'), flush=True)


if __name__ == '__main__': main()
