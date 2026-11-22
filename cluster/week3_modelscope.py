"""Use the matching Qwen-published ModelScope snapshot for the frozen Week 3 launcher."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


BASE_APP_SHA = 'a2c527d47b29599adbbe57040e3a6c62e28971bbae452e172b66f6055b7d604b'
EXPECTED_SHA = 'ff5ed1739e55bd4f4483d11f79eee57817e974a22a87fa69e2dd370db78f70de'
REPO = 'Qwen/Qwen3.5-27B'
HF_REV = 'fc05daec18b0a78c049392ed2e771dde82bdf654'
MS_REV = '8ee5435f4c700c6d8d4bb69efbf2e60c46b3e23e'
API = 'https://www.modelscope.cn/api/v1/models/' + REPO + '/repo'


def expected(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA:
        raise ValueError('Wrong checkpoint manifest')
    spec = json.loads(raw)
    if spec['repo_id'] != REPO or spec['revision'] != HF_REV or len(spec['files']) != 23:
        raise ValueError('Wrong checkpoint inventory')
    return spec['files']


def url(name):
    return API + '?' + urlencode({'Revision': MS_REV, 'FilePath': name})


def check_listing(document, files):
    if not document.get('Success') or document.get('Code') != 200:
        raise ValueError('Source did not return a file listing')
    listed = document['Data']['Files']
    counts = Counter(item['Path'] for item in listed)
    relevant = {item['Path']: item for item in listed if item['Path'] in files}
    for name, ref in files.items():
        f = relevant.get(name, {})
        if counts[name] != 1 or f.get('Size') != ref['bytes'] or f.get('Sha256') != ref['sha256']:
            raise ValueError('Source differs from frozen checkpoint: ' + name)


def verify_source(files, local_weights=None):
    listing_url = API + '/files?' + urlencode({'Revision': MS_REV, 'Recursive': 'true'})
    with urlopen(listing_url, timeout=30) as reply:
        raw = reply.read(2**20 + 1)
    if len(raw) > 2**20:
        raise ValueError('Unexpected file listing size')
    check_listing(json.loads(raw), files)
    with urlopen(Request(url('LICENSE'), headers={'Accept-Encoding': 'identity'}), timeout=30) as reply:
        license_data = reply.read(files['LICENSE']['bytes'] + 1)
    if len(license_data) != files['LICENSE']['bytes'] or hashlib.sha256(license_data).hexdigest() != files['LICENSE']['sha256']:
        raise ValueError('Source LICENSE content differs')

    report = {'repo': REPO, 'reference_huggingface_revision': HF_REV, 'matching_modelscope_revision': MS_REV,
              'checkpoint_manifest_sha256': EXPECTED_SHA, 'verified_metadata_files': len(files),
              'checkpoint_bytes': sum(v['bytes'] for v in files.values()), 'license_bytes_verified': len(license_data)}
    if local_weights is not None:
        shards = sorted(name for name in files if name.endswith('.safetensors'))

        def sample(name):
            size = files[name]['bytes']
            start = size - 64
            req = Request(url(name), headers={'Range': f'bytes={start}-', 'Accept-Encoding': 'identity'})
            with urlopen(req, timeout=40) as reply:
                if reply.status != 206 or reply.headers.get('Content-Range') != f'bytes {start}-{size-1}/{size}':
                    raise ValueError('Pinned source does not honor resume: ' + name)
                tail = reply.read(65)
            with (local_weights / name).open('rb') as stream:
                stream.seek(start)
                if len(tail) != 64 or stream.read(65) != tail:
                    raise ValueError('Weight shard range differs from local bytes: ' + name)
            return name, hashlib.sha256(tail).hexdigest()

        with ThreadPoolExecutor(3) as pool:
            tails = dict(pool.map(sample, shards))
        report.update(shards_with_exact_tail_match=tails, shard_sample_bytes=64 * len(tails),
                      checked_from='local workstation', cluster_connectivity='not measured here',
                      new_model_responses=0)
    return report


def install_small_file(target, ref):
    """ModelScope raw files can ignore Range. Verify a fresh bounded copy without touching an old prefix."""
    if ref['bytes'] > 16 * 1024**2 or target.name.endswith('.safetensors'):
        raise ValueError('Whole-response path is restricted to small checkpoint metadata')
    req = Request(url(target.name), headers={'Accept-Encoding': 'identity'})
    with urlopen(req, timeout=60) as response:
        data = response.read(ref['bytes'] + 1)
    if len(data) != ref['bytes'] or hashlib.sha256(data).hexdigest() != ref['sha256']:
        raise ValueError('Small source file differs; no file installed: ' + target.name)
    with TemporaryDirectory(dir=target.parent, prefix='.ms-small-') as tmp:
        verified = Path(tmp) / 'verified'
        with verified.open('xb') as output:
            output.write(data); output.flush(); os.fsync(output.fileno())
        os.link(verified, target)  # Atomic publication without replacing a pre-existing target.


def stage_from_modelscope(base):
    from conformation_grounding.stage_strong_20261030 import atomic_json, download_lock, partial_path, resumable_download
    files = expected(base.ROOT / 'checkpoint_expected.json')
    model = base.MODEL
    if model.is_symlink():
        raise ValueError('Refusing symlinked staging directory')
    model.mkdir(exist_ok=True)
    with download_lock(model):
        missing = {}
        for name, spec in files.items():
            target = model / name
            part = partial_path(target)
            if target.is_symlink() or part.is_symlink():
                raise ValueError('Staging member is a symlink: ' + name)
            if not target.exists():
                size = part.stat().st_size if part.exists() else 0
                if size > spec['bytes']:
                    raise ValueError('Partial exceeds pinned size: ' + name)
                missing[name] = (spec['bytes'] if not name.endswith('.safetensors') and size < spec['bytes']
                                 else spec['bytes'] - size)
        if missing and shutil.disk_usage(model).free < sum(missing.values()) + 2 * 1024**3:
            raise RuntimeError('Insufficient space for remaining checkpoint bytes')
        live = verify_source(files) if any(missing.values()) else None
        if live:
            print('MODELSCOPE_PIN_MATCH', len(files), MS_REV, flush=True)
        for name, spec in files.items():
            if name in missing and missing[name] > 0 and not name.endswith('.safetensors'):
                install_small_file(model / name, spec)
            resumable_download(url(name), model / name, spec['bytes'], spec['sha256'], attempts=3, timeout=60)
    audit = base.ROOT / 'submission_audit'
    audit.mkdir(exist_ok=True)
    atomic_json(audit / 'modelscope_weights_verified.json', {
        'verified_files': len(files), 'checkpoint_manifest_sha256': EXPECTED_SHA,
        'source_revision': MS_REV, 'live_source_check': live, 'complete': True})


def build(repo):
    target = repo / 'deliverables/week3_27b_ms.pyz'
    original = (repo / 'deliverables/week3_27b.pyz').read_bytes()
    if hashlib.sha256(original).hexdigest() != BASE_APP_SHA:
        raise ValueError('Prior launcher changed')
    with ZipFile(io.BytesIO(original)) as archive:
        files = {n: archive.read(n) for n in archive.namelist()}
    files['frozen_launcher.py'] = files.pop('__main__.py')
    files['__main__.py'] = Path(__file__).read_bytes()
    with io.BytesIO() as buffer:
        with ZipFile(buffer, 'w') as z:
            for n, data in sorted(files.items()):
                member = ZipInfo(n); member.compress_type = ZIP_DEFLATED
                z.writestr(member, data)
        new = buffer.getvalue()
    if target.exists() and target.read_bytes() != new:
        raise ValueError('Previous mirror launcher at destination differs; use a new filename')
    if not target.exists():
        with target.open('xb') as out:
            out.write(new)
    return {'launcher_bytes': len(new), 'launcher_sha256': hashlib.sha256(new).hexdigest(),
            'base_launcher_sha256': BASE_APP_SHA}


def main():
    if sys.argv[1:2] in (['build'], ['verify-source']):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('action', choices=['build', 'verify-source'])
        parser.add_argument('--output', type=Path)
        args = parser.parse_args()
        repo = Path(__file__).resolve().parents[1]
        if args.action == 'build':
            out = build(repo)
        else:
            files = expected(repo / 'deliverables/week3_strong_20261029/checkpoint_expected.json')
            out = verify_source(files, repo / 'resources/qwen35_27b_20261027')
        if args.output:
            if args.output.exists() and json.loads(args.output.read_text(encoding='utf-8')) != out:
                raise ValueError('Existing source audit differs')
            args.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(out))
        return
    import frozen_launcher as base
    # Only the inbound weight source changes. Use the original packet, Slurm, accounting and retry guards.
    base.stage_weights = lambda: stage_from_modelscope(base)
    base.main()


if __name__ == '__main__':
    main()
