"""Verify and deploy the audited repair, then submit exactly one Slurm job.

Uses only the existing uploaded v2 archive and an embedded, hashed source overlay.
No network transfer, credential access, deletion, checkpoint edit, or label upload.
"""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

OLD_ARCHIVE_SHA = '02e7e9b04eb66618f3cb67f22b2e40331216c3a99d64b98909d4cd0459f7a9b4'
EXPECTED_LOCK_SHA = '__LOCK_SHA__'
OVERLAY_SHA = '__OVERLAY_SHA__'
OVERLAY_B64 = '__OVERLAY_B64__'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def materialize(old_bytes, overlay_bytes):
    if digest(old_bytes) != OLD_ARCHIVE_SHA:
        raise ValueError('Original uploaded archive hash differs')
    if digest(overlay_bytes) != OVERLAY_SHA:
        raise ValueError('Repair overlay hash differs')
    result = {}
    for raw in (old_bytes, overlay_bytes):
        with ZipFile(io.BytesIO(raw)) as archive:
            if len(archive.namelist()) != len(set(archive.namelist())):
                raise ValueError('Duplicate ZIP member')
            for entry in archive.infolist():
                name = entry.filename
                if entry.is_dir() or name.startswith('/') or '\\' in name or '..' in name.split('/') or ':' in name:
                    raise ValueError('Unsafe ZIP member')
                result[name] = archive.read(name)
    if digest(result['packet.lock.json']) != EXPECTED_LOCK_SHA:
        raise ValueError('Repair packet identity differs')
    spec = json.loads(result['packet.lock.json'])
    if set(result) != set(spec['files']) | {'packet.lock.json'}:
        raise ValueError('Repair packet inventory differs')
    for name, expected in spec['files'].items():
        if digest(result[name]) != expected:
            raise ValueError('Repair member differs: ' + name)
    return result


def main():
    task_home = Path('/public/home/hpc8205250602')
    root = task_home/'formal_coordinates_20261029_v3'
    python = task_home/'proteinvlm_smoke/.venv/bin/python'
    if sys.version_info < (3, 11):
        raise RuntimeError('Use ~/proteinvlm_smoke/.venv/bin/python to execute this file')
    if root.exists():
        raise RuntimeError('Repair directory already exists; inspect the previous attempt before resubmitting')
    queue = subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True)
    if any('pb_formal_coordinates' in line for line in queue.splitlines()):
        raise RuntimeError('A formal evaluation is already queued or running; no duplicate submitted')
    # The known failed allocation must be accounted for before spending again.
    accounting = subprocess.check_output(['sacct','-X','-S','2026-10-27','-j','20447425','-n','-P',
        '--format=JobIDRaw,State,ElapsedRaw,AllocTRES%300'],text=True)
    rows = [line.split('|') for line in accounting.splitlines() if line.startswith('20447425|')]
    if len(rows)!=1 or rows[0][1]!='FAILED' or rows[0][2]!='272':
        raise RuntimeError('Failed-job accounting differs; stop for review')
    members = materialize((task_home/'formal_coordinates_20261027_v2.zip').read_bytes(),base64.b64decode(OVERLAY_B64))
    # Review old inference inventory without exposing any question or response text.
    old_responses = task_home/'formal_coordinates_20261027_v2/runs/qwen35_9b_heldout_coordinates_20261027/responses.jsonl'
    if old_responses.exists() and old_responses.stat().st_size:
        raise RuntimeError('Old run contains responses; recover and audit before a fresh rerun')
    root.mkdir()
    for name, data in members.items():
        path = root/name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Path escapes repair directory')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    subprocess.run([str(python),'-m','conformation_grounding.extension_runner_20261027','verify','--root',str(root)],cwd=root,check=True)
    # Includes all failed/completed allocations and full reservations for active jobs.
    subprocess.run([str(python),str(root/'extension_budget_check_20261027.py'),'--gpus','1','--wall-seconds','23100',
        '--output',str(root/'accounting_before.json')],cwd=root,check=True)
    result = subprocess.run(['sbatch',str(root/'formal_coordinates_20261029.sbatch')],capture_output=True,text=True)
    receipt={'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,'packet_lock_sha256':EXPECTED_LOCK_SHA}
    (root/'submission_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(result.stdout, end='', flush=True)
    if result.stderr: print(result.stderr, file=sys.stderr, end='', flush=True)
    if result.returncode: raise SystemExit(result.returncode)
    print('Keep this job ID. Do not run the installer again.',flush=True)


if __name__ == '__main__':
    main()
