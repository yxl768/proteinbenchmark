"""Build or run the strong-only CSU launcher. The frozen inference packet stays byte-identical."""
import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


PACKET = 'week3_strong_20261029'
PACKET_SHA = '82267f05f37a40a11bc8edad7f76e854cab8165d9333b51c10e80fe62028eef6'
LOCK_SHA = '99094b9a405920f12bce77370c46c978f99e40d10eec97f64a76a14118a89cd4'
REVISION = 'fc05daec18b0a78c049392ed2e771dde82bdf654'
CSU_HOME = Path('/public/home/hpc8205250602')
ROOT = CSU_HOME / PACKET
MODEL = CSU_HOME / 'qwen35_27b_20261027'
PYTHON = CSU_HOME / 'proteinvlm_smoke/.venv/bin/python'
MODES = {'hf': 456, 'hf_fixed_tools': 48, 'hf_agent': 48}
GPU_CAP = 50328


def packet_spec(data):
    if hashlib.sha256(data).hexdigest() != PACKET_SHA:
        raise ValueError('Development packet archive checksum differs')
    with ZipFile(io.BytesIO(data)) as packet:
        locked = packet.read('packet.lock.json')
        if hashlib.sha256(locked).hexdigest() != LOCK_SHA:
            raise ValueError('Development packet lock differs')
        spec = json.loads(locked)
        if len(packet.namelist()) != len(spec['files']) + 1 or set(packet.namelist()) != set(spec['files']) | {'packet.lock.json'}:
            raise ValueError('Packet member inventory differs')
        for name, digest in spec['files'].items():
            if hashlib.sha256(packet.read(name)).hexdigest() != digest:
                raise ValueError('Packet file differs: ' + name)
        if {r['backend']: len(r['request_ids']) for r in spec['runs'].values()} != MODES:
            raise ValueError('Development request roster differs')
        if spec['heldout_requests_in_packet'] or spec['evaluator_labels_in_packet']:
            raise ValueError('Refusing nondevelopment material')
    return spec


def build():
    repo = Path(__file__).resolve().parents[1]
    target = repo / 'deliverables/week3_27b.pyz'
    files = {'__main__.py': Path(__file__), 'csu_deploy.py': repo / 'cluster/week3_deploy_template_20261030.py',
             'packet.zip': repo / 'deliverables' / (PACKET + '.zip')}
    for name in ('__init__.py', 'io.py', 'stage_strong_20261030.py'):
        files['conformation_grounding/' + name] = repo / 'conformation_grounding' / name
    packet_spec(files['packet.zip'].read_bytes())
    with io.BytesIO() as buf:
        with ZipFile(buf, 'w') as archive:
            for name, path in sorted(files.items()):
                member = ZipInfo(name)
                member.compress_type = ZIP_DEFLATED
                archive.writestr(member, path.read_bytes())
        data = buf.getvalue()
    if not target.exists() or target.read_bytes() != data:
        temporary = target.with_suffix('.pyz.building')
        with temporary.open('xb') as stream:
            stream.write(data)
        os.replace(temporary, target)
    print(target, len(data), hashlib.sha256(data).hexdigest())


def embedded_packet():
    with ZipFile(Path(sys.argv[0])) as app:
        data = app.read('packet.zip')
    packet_spec(data)
    return data


def stage_weights():
    from conformation_grounding.stage_strong_20261030 import download_lock, partial_path, resumable_download
    spec = json.loads((ROOT / 'checkpoint_expected.json').read_text())
    if spec['repo_id'] != 'Qwen/Qwen3.5-27B' or spec['revision'] != REVISION:
        raise ValueError('Unexpected checkpoint identity')
    if MODEL.is_symlink():
        raise ValueError('Canonical staging directory is a symlink; refusing to write into its target')
    MODEL.mkdir(exist_ok=True)
    with download_lock(MODEL):
        needed = 0
        for name, record in spec['files'].items():
            path = MODEL / name
            if path.is_symlink() or partial_path(path).is_symlink():
                raise ValueError('Staged member is a symlink: ' + name)
            if not path.exists():
                part = partial_path(path)
                needed += record['bytes'] - (part.stat().st_size if part.exists() else 0)
        if needed and shutil.disk_usage(MODEL).free < needed + 2 * 1024**3:
            raise RuntimeError('Insufficient free space for remaining checkpoint bytes')
        for name, record in spec['files'].items():
            url = f"https://huggingface.co/{spec['repo_id']}/resolve/{REVISION}/{name}"
            resumable_download(url, MODEL / name, record['bytes'], record['sha256'], attempts=3, timeout=60)


def shell(args, cwd=ROOT):
    return subprocess.check_output([str(arg) for arg in args], cwd=cwd, text=True).strip()


def active_jobs():
    lines = shell(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%100j']).splitlines()
    current = os.getenv('SLURM_JOB_ID')
    return [line for line in lines if line.partition('|')[0].strip() != current and
            line.partition('|')[2].strip().startswith(('pb_strong_', 'pb_native_', 'pb_formal_coordinates', 'pb_27b_fetch'))]


def budget(gpus, seconds, filename):
    # Only the frozen accounting_before/after files belong in the results ZIP.
    path = ROOT / 'submission_audit' / filename
    path.parent.mkdir(exist_ok=True)
    print(shell([PYTHON, ROOT / 'extension_budget_check_20261027.py', '--gpus', gpus,
                 '--wall-seconds', seconds, '--output', path]), flush=True)
    info = json.loads(path.read_text())
    known = {r['job_id']: r['GPU_seconds_actual_or_reserved'] for r in info['jobs']}
    if known.get('20447425') != 272 or known.get('20458916') != 19988 or not info['passed']:
        raise ValueError('Known formal allocations missing or changed in live accounting')
    return GPU_CAP - info['total_GPU_seconds_actual_or_reserved']


def submit_once(receipt, command):
    from conformation_grounding.stage_strong_20261030 import atomic_json
    if receipt.exists():
        print('Existing submission; check status:', receipt.read_text(), flush=True)
        return
    with receipt.open('x') as stream:
        json.dump({'status': 'submission_attempted', 'command': [str(a) for a in command]}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    reply = shell(command)
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?', reply):
        raise ValueError('Unknown scheduler reply; inspect queue before retrying: ' + reply)
    job_id = reply.split(';')[0]
    atomic_json(receipt, {'status': 'submitted', 'job_id': job_id})
    print('Submitted batch job', job_id, flush=True)


def run_dir(mode):
    return ROOT / 'runs' / ('week3_qwen35_27b_' + mode + '_20261029')


def counts():
    counts_by_mode = {}
    for mode, target in MODES.items():
        directory = run_dir(mode)
        path = directory / 'responses.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
        progress = directory / 'progress.json'
        counts_by_mode[mode] = {'processed': len(rows), 'expected': target,
            'usable_timings': [r['elapsed_seconds'] for r in rows if not r['error']],
            'errors': sum(bool(r['error']) for r in rows), 'complete': (directory / 'completion.json').is_file(),
            'stop_reason': json.loads(progress.read_text())['stop_reason'] if progress.exists() else None}
    return counts_by_mode


def require_idle():
    running = active_jobs()
    if running:
        raise RuntimeError('Overlapping project jobs: ' + ', '.join(running))


def stage_job():
    import csu_deploy
    stage_weights()
    csu_deploy.stage('strong')
    profile()


def profile():
    import csu_deploy
    receipt = ROOT / 'deployment_profile_submission.json'
    if receipt.exists():
        print('Profile submission record:', receipt.read_text(), flush=True)
        return
    require_idle()
    budget(2, 900, 'accounting_profile_submission.json')
    csu_deploy.submit('strong', profile=True)


def job_record(job_id):
    if not str(job_id).isdigit():
        raise ValueError('Missing Slurm job ID')
    row = shell(['sacct', '-X', '-j', str(job_id), '-nP', '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw'])
    fields = row.strip().rstrip('|').split('|')
    if len(fields) != 4 or fields[0] != str(job_id):
        raise RuntimeError('Missing unambiguous job accounting: ' + row)
    return fields


def completed_job(job_id):
    _, state, code, elapsed = job_record(job_id)
    if state != 'COMPLETED' or code != '0:0':
        row = ' '.join(map(str, (job_id, state, code)))
        raise RuntimeError('Inspect preceding job state and stderr before continuing: ' + row)
    return int(elapsed)


def request_resume():
    require_idle()
    status = counts()
    if all(item['complete'] for item in status.values()):
        print('All three run completion markers present; export and import for verification.')
        return
    receipts = sorted(ROOT.glob('strong_resume_*.json'))
    previous = receipts[-1] if receipts else ROOT / 'deployment_profile_submission.json'
    elapsed = completed_job(json.loads(previous.read_text())['job_id'])
    timings = status['hf']['usable_timings']
    if not timings or any(item['stop_reason'] == 'runtime_error' and not item['complete'] for item in status.values()):
        raise RuntimeError('Profile needs diagnosis; continuation was not submitted')
    available = budget(0, 0, 'accounting_before_resume.json') // 120  # whole minutes at two GPUs
    calls = sum((r['expected'] - r['processed']) * (3 if mode == 'hf_agent' else 1) for mode, r in status.items())
    seconds_per_call = max(statistics.median(timings), elapsed / max(1, len(timings)))
    minutes = min(available, math.ceil((calls * seconds_per_call * 1.2 + 450) / 60))
    if minutes < 5:
        raise ValueError('Insufficient remaining authorized time for another two-GPU run')
    budget(2, minutes * 60, 'accounting_resume_reservation.json')
    wrapper = shlex.join([str(PYTHON), str(Path(sys.argv[0]).resolve()), '_run', str(minutes)])
    index = len(receipts) + 1
    submit_once(ROOT / f'strong_resume_{index:04}.json', ['sbatch', '--parsable', '--account=free',
        '--partition=gpu2Q', '--qos=normal', '--nodes=1', '--ntasks=1', '--cpus-per-task=8',
        '--gres=gpu:tesla:2', '--mem=96G', f'--time={minutes}', '--job-name=pb_strong_week3_resume',
        '--chdir=' + str(ROOT), '--output=' + str(CSU_HOME / 'pb_strong_week3_resume.%j.out'),
        '--error=' + str(CSU_HOME / 'pb_strong_week3_resume.%j.err'), '--wrap=' + wrapper])


def gpu_run(minutes):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_NAME') != 'pb_strong_week3_resume':
        raise RuntimeError('A scheduled resume allocation is required')
    deadline = time.monotonic() + minutes * 60 - 120
    require_idle()
    budget(2, minutes * 60, 'accounting_resume_' + os.environ['SLURM_JOB_ID'] + '.json')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='8', TOKENIZERS_PARALLELISM='false')
    for mode in MODES:
        if counts()[mode]['complete']:
            continue
        left = int(deadline - time.monotonic())
        if left < 60:
            break
        subprocess.run([str(PYTHON), '-m', 'conformation_grounding.week3_strong_20261029', 'execute',
                       '--root', str(ROOT), '--model', str(MODEL), '--mode', mode, '--wall-seconds', str(left)],
                       cwd=ROOT, check=True)
        if not counts()[mode]['complete']:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'inspect', 'start', 'retry-stage', 'status', 'profile', 'resume', '_stage', '_run'))
    parser.add_argument('minutes', type=int, nargs='?')
    args = parser.parse_args()
    if args.action == 'build':
        build()
        return
    data = embedded_packet()
    if args.action == 'inspect':
        print(json.dumps({'archive_sha256': PACKET_SHA, 'packet_lock_sha256': LOCK_SHA,
                          'development_requests': MODES, 'includes_weights': False}))
        return
    if Path.home().resolve() != CSU_HOME or not PYTHON.is_file():
        raise RuntimeError('Run this action from the CSU account terminal using its project Python')
    import csu_deploy
    csu_deploy.PACKETS['strong'] = {'directory': PACKET, 'module': 'conformation_grounding.' + PACKET,
        'sbatch': PACKET + '.sbatch', 'payload': base64.b64encode(data).decode(),
        'packet_lock_sha256': LOCK_SHA, 'archive_sha256': PACKET_SHA}
    csu_deploy.deploy_packet('strong')
    if args.action == 'status':
        for mode, r in counts().items():
            print(mode, r['processed'], '/', r['expected'], 'errors', r['errors'], 'completion marker', r['complete'])
        print('queue:', active_jobs())
        for path in sorted([*ROOT.glob('*submission.json'), *ROOT.glob('strong_fetch_retry_*.json'), *ROOT.glob('strong_resume_*.json')]):
            print(path.name, path.read_text().strip())
        return
    if args.action in ('start', 'retry-stage'):
        receipt = ROOT / 'strong_fetch_submission.json'
        if args.action == 'retry-stage':
            retries = sorted(ROOT.glob('strong_fetch_retry_*.json'))
            previous = retries[-1] if retries else receipt
            job_id = json.loads(previous.read_text())['job_id']
            state = job_record(job_id)[1].split()[0].rstrip('+')
            if state not in ('FAILED', 'TIMEOUT', 'CANCELLED', 'NODE_FAIL', 'PREEMPTED', 'OUT_OF_MEMORY'):
                raise RuntimeError('Retry requires a confirmed terminal unsuccessful CPU job')
            if (ROOT / 'deployment_profile_submission.json').exists():
                raise RuntimeError('A GPU profile submission is already recorded; inspect that job')
            receipt = ROOT / f'strong_fetch_retry_{len(retries) + 1:04}.json'
        elif receipt.exists():
            print('Saved CPU submission:', receipt.read_text())
            return
        require_idle()
        wrapper = shlex.join([str(PYTHON), str(Path(sys.argv[0]).resolve()), '_stage'])
        submit_once(receipt, ['sbatch', '--parsable', '--job-name=pb_27b_fetch', '--account=free',
            '--partition=freecpuQ', '--qos=normal', '--nodes=1', '--ntasks=1', '--cpus-per-task=4',
            '--mem=8G', '--time=02:00:00', '--chdir=' + str(ROOT),
            '--output=' + str(CSU_HOME / 'pb_27b_fetch.%j.out'), '--error=' + str(CSU_HOME / 'pb_27b_fetch.%j.err'),
            '--wrap=' + wrapper])
    elif args.action == '_stage':
        if not os.getenv('SLURM_JOB_ID') or os.getenv('SLURM_JOB_NAME') != 'pb_27b_fetch':
            raise RuntimeError('CPU preparation requires its own allocation')
        stage_job()
    elif args.action == 'profile':
        profile()
    elif args.action == 'resume':
        request_resume()
    elif args.action == '_run' and args.minutes and args.minutes > 0:
        gpu_run(args.minutes)
    else:
        parser.error('A positive allocation length is required')


if __name__ == '__main__':
    main()
