"""Preserve a browser download only after independent size, SHA-256 and CRC checks."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo
from zipfile import ZipFile
from conformation_grounding.io import ROOT, dump, sha256


def main(source, expected_sha, expected_bytes, stage):
    assert source.is_file() and source.stat().st_size == expected_bytes
    assert sha256(source) == expected_sha
    with ZipFile(source) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        monitor = json.loads(z.read('monitor.json'))
        counts = {e['root']: e['responses'] for e in monitor['entries']}
        assert counts['native_completion_20261116'] == 154
        if stage in {'original_complete', 'complete'}:
            assert counts['aperture_distance_20261116'] == 72
            required = {'native_completion_20261116', 'aperture_distance_20261116'}
            if stage == 'complete':
                assert counts['aperture512_20261116'] == 72
                required.add('aperture512_20261116')
            assert all(line.split('|')[2:4] == ['COMPLETED', '0:0']
                       for e in monitor['entries'] if e['root'] in required
                       for line in e['sacct'].splitlines())
        members = len(z.namelist())
    out = ROOT/'review/guide_completion_20261116'/('received_' + stage)
    out.mkdir(parents=True, exist_ok=True)
    target = out/'guide_completion_snapshot.zip'
    if target.exists():
        assert sha256(target) == expected_sha, 'Preserve previous snapshot; do not overwrite differing bytes.'
    else:
        shutil.copyfile(source, target)
    assert sha256(target) == expected_sha
    receipt = dict(received_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                   source_path=str(source), saved_path=str(target), remote_bytes=expected_bytes,
                   local_bytes=target.stat().st_size, remote_sha256=expected_sha,
                   local_sha256=sha256(target), zip_members=members, zip_crc_passed=True,
                   source='Observed browser file-manager download; original temporary file preserved.',
                   stage=stage, monitor=monitor)
    dump(out/'transfer_receipt.json', receipt)
    print(json.dumps(dict(stage=stage, bytes=expected_bytes, members=members, counts=counts,
                         sha256=expected_sha, archive=str(target)), ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('--sha256', required=True)
    p.add_argument('--bytes', type=int, required=True)
    p.add_argument('--stage', choices=['native_complete', 'original_complete', 'complete'], required=True)
    a = p.parse_args()
    main(a.source, a.sha256, a.bytes, a.stage)
