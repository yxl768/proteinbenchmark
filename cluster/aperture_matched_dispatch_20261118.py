"""Bounded, auditable three-wave execution of the seven frozen CPU tasks."""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from zipfile import ZipFile, ZIP_DEFLATED

HOME = Path.home()
ROOT = HOME / 'aperture_matched_extension_20261118'
PY = HOME / 'proteinvlm_smoke/.venv/bin/python'
ARRAYS = ['0-2', '3-5', '6']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=True) + '\n')
    tmp.replace(p)


def accounting(jobs):
    if not jobs:
        return []
    reply = subprocess.check_output(['sacct', '-X', '-nP', '-j', ','.join(jobs),
        '-o', 'JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,Start,End'], text=True)
    return [line.split('|') for line in reply.strip().splitlines() if line]


def package(state):
    destination = HOME / 'am18_results.zip'
    if destination.exists():
        raise RuntimeError('Existing final archive will not be overwritten')
    files = list((ROOT / 'results').rglob('responses/*.json'))
    assert len(files) == 161
    receipt = dict(experiment=ROOT.name, state='COMPLETED', response_count=len(files),
                   sacct=state['accounting'], jobs=state['jobs'], array_tasks=7)
    with ZipFile(destination.with_suffix('.tmp'), 'w', ZIP_DEFLATED) as z:
        z.writestr('receipt.json', json.dumps(receipt))
        for name in ['submission.json', 'packet.lock.json', 'requests.jsonl', 'protocol.json',
                     'plan.json', 'runner.py', 'adapter_loader.py', 'geometry_tools.py',
                     'base.lock.json', 'strong.lock.json', 'dispatch_protocol.json']:
            z.write(ROOT / name, name)
        for p in sorted((ROOT / 'results').rglob('*.json')):
            z.write(p, p.relative_to(ROOT).as_posix())
        for p in sorted(ROOT.glob('wave_*_attempt_*.json')):
            z.write(p, p.name)
    destination.with_suffix('.tmp').replace(destination)
    with ZipFile(destination) as z:
        assert z.testzip() is None
    encoded = base64.b64encode(destination.read_bytes()).decode()
    (HOME / 'am18_results.b64.txt').write_text('\n'.join(encoded[i:i+76] for i in range(0,len(encoded),76)) + '\n')
    state.update(archive=destination.name, archive_bytes=destination.stat().st_size,
                 archive_sha256=sha(destination))


def main():
    guard = (ROOT / 'dispatch.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock = json.loads((ROOT / 'packet.lock.json').read_text())
    for n, h in lock['files'].items():
        assert sha(ROOT / n) == h, n
    if not (ROOT / 'dispatch_protocol.json').exists():
        save(ROOT / 'dispatch_protocol.json', dict(
            first_array_attempt='sbatch --array=0-6%3 rejected QOSMaxSubmitJobPerUserLimit; no job identifier returned',
            waves=ARRAYS, initial_scientific_runner_sha256=lock['files']['runner.py'],
            scientific_files_changed=False, max_wall_hours=24, poll_seconds=60,
            failure_policy='Stop on any failed/timeout/cancelled task; no implicit rerun of outputs.',
            dispatch_sha256=sha(Path(__file__))))
    submission = ROOT / 'submission.json'
    ledger = json.loads(submission.read_text()) if submission.exists() else dict(waves=[], jobs=[])
    assert 'waves' in ledger
    deadline = time.monotonic() + 24 * 3600
    last = None
    while time.monotonic() < deadline:
        acct = accounting(ledger['jobs'])
        pending = []
        if ledger['jobs']:
            # Full user queue tolerates old job identifiers being purged by Slurm.
            queued = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i'], text=True)
            pending = [v for v in queued.split() if v.split('_')[0] in ledger['jobs']]
        wave = len(ledger['waves'])
        state = dict(status='waiting', waves=wave, jobs=ledger['jobs'], accounting=acct,
                     queued=pending, responses=len(list((ROOT / 'results').rglob('responses/*.json'))),
                     updated_unix=time.time())
        bad = [r for r in acct if r[2].split()[0] in {'FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','DEADLINE'}]
        if bad:
            state['status'] = 'stopped_noncompleted_job'
            save(ROOT / 'dispatch_state.json', state)
            print(json.dumps(state), flush=True)
            return 2
        expected_done = 3 * wave if wave < 3 else 7
        prior_done = not pending and len(acct) == expected_done and all(r[2:4] == ['COMPLETED','0:0'] for r in acct)
        if prior_done and wave == len(ARRAYS):
            assert len(list((ROOT / 'results').rglob('completion.json'))) == 7
            state['status'] = 'all_completed'
            package(state)
            save(ROOT / 'dispatch_state.json', state)
            print(json.dumps(state), flush=True)
            return 0
        if prior_done and wave < len(ARRAYS):
            args = ['sbatch', '--parsable', '--account=free', '--partition=freecpuQ', '--qos=normal',
                '--nodes=1', '--ntasks=1', '--array='+ARRAYS[wave], '--cpus-per-task=32', '--mem=148G',
                '--time=06:00:00', '--job-name=pb_ap_matched_20261118', '--chdir='+str(ROOT),
                '--output='+str(ROOT/'slurm.%A_%a.log'),
                '--wrap='+shlex.join([str(PY), '-B', str(ROOT/'runner.py'), 'run'])]
            reply = subprocess.run(args, capture_output=True, text=True)
            attempt = dict(wave=wave, command=args, returncode=reply.returncode, stdout=reply.stdout, stderr=reply.stderr)
            save(ROOT / f'wave_{wave}_attempt_{time.time_ns()}.json', attempt)
            if reply.returncode:
                if 'QOSMaxSubmitJobPerUserLimit' not in reply.stderr:
                    raise RuntimeError(reply.stderr)
                state['status'] = 'waiting_for_submit_capacity'
            else:
                job = reply.stdout.strip().split(';')[0]
                assert job.isdigit()
                ledger['waves'].append(attempt)
                ledger['jobs'].append(job)
                ledger['job'] = ','.join(ledger['jobs'])
                save(submission, ledger)
                state.update(status='wave_submitted', new_job=job, array=ARRAYS[wave])
        save(ROOT / 'dispatch_state.json', state)
        compact = {k:v for k,v in state.items() if k not in ['updated_unix','accounting']}
        if compact != last:
            print(json.dumps(compact), flush=True)
            last = compact
        time.sleep(60)
    save(ROOT / 'dispatch_state.json', dict(status='bounded_24h_dispatch_expired', jobs=ledger['jobs']))
    return 3


if __name__ == '__main__':
    raise SystemExit(main())
