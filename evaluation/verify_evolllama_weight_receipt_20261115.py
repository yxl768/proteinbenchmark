"""Verify a downloaded HPC snapshot against the frozen, complete weight bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SHA = '2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1'
REMOTE = 'native_evolllama_20261115/'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify(snapshot, snapshot_sha):
    assert sha(snapshot) == snapshot_sha, 'Downloaded snapshot SHA mismatch'
    manifest_path = ROOT / 'experiments/evolllama_native_20261115/model_manifest.json'
    assert sha(manifest_path) == MANIFEST_SHA
    manifest = json.loads(manifest_path.read_text())
    bundle = json.loads((ROOT / 'experiments/evolllama_recovery4_20261115/weights_package_receipt.json').read_text())
    assert bundle['model_manifest_sha256'] == MANIFEST_SHA
    assert sha(ROOT / 'deliverables/ew.py') == bundle['installer_sha256']
    with zipfile.ZipFile(snapshot) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(set(archive.namelist()))
        def read(name):
            return json.loads(archive.read(REMOTE + name))
        assert read('model_manifest.json') == manifest
        receipt = read('stage5_weight_verification.json')
        stage = read('stage5_completion.json')
        assert read('stage_completion.json') == stage
        submission = read('stage5_submission.json')
        monitor = json.loads(archive.read('monitor.json'))
    job = submission['job'].split(';')[0]
    assert job.isdecimal() and receipt['job'] == stage['job'] == job
    assert receipt['status'] == stage['status'] == 'complete'
    assert receipt['model_manifest_sha256'] == stage['model_manifest_sha256'] == MANIFEST_SHA
    assert receipt['archive_sha256'] == stage['archive_sha256'] == submission['archive_sha256'] == bundle['archive_sha256']
    assert receipt['archive_bytes'] == bundle['archive_bytes']
    assert stage['script_sha256'] == submission['script_sha256'] == bundle['installer_sha256']
    assert stage['gpu_seconds'] == 0
    expected = {row['path']: row for row in manifest['files']}
    rows = receipt['verified_files']
    assert len(rows) == len(expected) == 17
    assert len({row['path'] for row in rows}) == len(rows)
    assert {row['path'] for row in rows} == set(expected) == set(stage['files'])
    for row in rows:
        frozen = expected[row['path']]
        assert row['passed'] is True
        assert row['expected_bytes'] == row['actual_bytes'] == frozen['bytes']
        assert row['expected_sha256'] == row['actual_sha256'] == frozen['sha256']
    accounting = monitor['runs']['native_evolllama_20261115']['jobs']['stage5_submission.json']['accounting']
    assert accounting['returncode'] == 0
    allocations = [line.split('|') for line in accounting['stdout'].splitlines() if line.strip()]
    matches = [fields for fields in allocations if fields[0] == job]
    assert len(matches) == 1 and matches[0][2:4] == ['COMPLETED', '0:0'], matches
    return dict(status='verified', snapshot_sha256=snapshot_sha, archive_sha256=bundle['archive_sha256'],
                archive_bytes=bundle['archive_bytes'], model_manifest_sha256=MANIFEST_SHA,
                installer_sha256=bundle['installer_sha256'], verification_job=job,
                verified_files=rows, verified_file_count=len(rows),
                verified_model_bytes=sum(row['actual_bytes'] for row in rows),
                scheduler_record=matches[0], versions=stage['versions'], gpu_seconds=0,
                scope='Complete weight upload and remote per-file read-back verification only; no QA completion or accuracy inferred.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--snapshot-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = verify(args.snapshot, args.snapshot_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: record[key] for key in ('status', 'verification_job', 'verified_file_count', 'verified_model_bytes')}, indent=2))
