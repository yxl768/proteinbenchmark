"""Bounded continuation under the user's 2026-11-07 30-GPU-hour authorization.

The inference packet, weights, request IDs, decoding and scorer remain frozen.
This external controller only selects a wall-time window and eligible queues.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HOME = Path('/public/home/hpc8205250602')
ROOT = HOME / 'week3_strong_20261029'
PYTHON = HOME / 'proteinvlm_smoke/.venv/bin/python'
MODEL = HOME / 'qwen35_27b_20261027'
LOCK = '99094b9a405920f12bce77370c46c978f99e40d10eec97f64a76a14118a89cd4'
CAP = 108000
NAME = 'pb_strong_continue_20261107'
MODES = ('hf', 'hf_fixed_tools', 'hf_agent')
HISTORY = {'20355919', '20356371', '20356979', '20357098', '20357505', '20366838', '20433962'}
ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'RESIZING'}


def read(path):
    return json.loads(path.read_text())


def command(args, cwd=HOME):
    return subprocess.check_output(list(map(str, args)), cwd=str(cwd), text=True).strip()


def gpu_count(tres):
    match = re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)', tres)
    return int(match.group(1)) if match else sum(map(int, re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)', tres)))


def allocation_seconds(state, elapsed, allocated, requested, limit_minutes):
    count = gpu_count(allocated) or gpu_count(requested)
    if state in ACTIVE and count:
        if not limit_minutes.isdigit():
            raise ValueError('Unbounded active GPU allocation')
        return count * int(limit_minutes) * 60
    return int(elapsed) * gpu_count(allocated)


def budget(minutes, filename):
    raw = command(['sacct', '-X', '-S', '2026-10-01', '-u', os.environ['USER'], '-nP',
                   '--format=JobIDRaw,JobName%80,State,ElapsedRaw,AllocTRES%300,ReqTRES%300,TimelimitRaw'])
    current = os.getenv('SLURM_JOB_ID'); records = []; seen = set()
    for line in raw.splitlines():
        f = line.split('|')
        if len(f) < 7 or not f[0].isdigit() or f[0] == current:
            continue
        if f[0] not in HISTORY and not f[1].startswith(('pb_formal_coordinates', 'pb_native_', 'pb_strong_')):
            continue
        if f[0] in seen:
            raise ValueError('Duplicate accounting record')
        seen.add(f[0]); state = f[2].split()[0].rstrip('+')
        records.append(dict(job_id=f[0], job_name=f[1], state=state,
                            GPU_seconds_actual_or_reserved=allocation_seconds(state, f[3], f[4], f[5], f[6])))
    known = {r['job_id']: r['GPU_seconds_actual_or_reserved'] for r in records}
    if not HISTORY <= seen or sum(known[j] for j in HISTORY) != 17443:
        raise ValueError('Historical accounting incomplete or changed')
    if known.get('20447425') != 272 or known.get('20458916') != 19988:
        raise ValueError('Formal allocation accounting changed')
    total = sum(known.values()) + 2 * minutes * 60
    report = dict(jobs=records, this_job=current, this_job_hard_cap_GPU_seconds=2*minutes*60,
                  total_GPU_seconds_actual_or_reserved=total, authorized_GPU_hours=30,
                  authorized_GPU_seconds=CAP, paid_API_USD=0, passed=total <= CAP,
                  authorization='User explicitly raised cumulative cap to 30 GPU hours on 2026-11-07')
    audit = ROOT / 'submission_audit'; audit.mkdir(exist_ok=True)
    (audit / filename).write_text(json.dumps(report, indent=2)+'\n')
    if total > CAP:
        raise ValueError('Authorized cumulative GPU budget exceeded')
    print('GPU_BUDGET_PASSED', total, '/', CAP, flush=True)
    return report


def verify():
    if Path.home().resolve() != HOME or hashlib.sha256((ROOT/'packet.lock.json').read_bytes()).hexdigest() != LOCK:
        raise ValueError('Wrong account or changed packet')
    stage = read(ROOT/'deployment_stage_receipt.json')
    if not stage['stage_complete'] or stage['packet_lock_sha256'] != LOCK:
        raise ValueError('Verified staging required')
    command([PYTHON, '-m', 'conformation_grounding.week3_strong_20261029', 'verify', '--root', ROOT], ROOT)


def require_idle():
    rows = command(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%100j']).splitlines()
    current = os.getenv('SLURM_JOB_ID')
    if any(r.split('|')[0].strip() != current and r.split('|')[1].strip().startswith('pb_strong_') for r in rows):
        raise ValueError('Another strong-model allocation is active or pending')


def submit(minutes, after):
    verify(); require_idle()
    if not after or not after.isdigit():
        raise ValueError('An explicit preceding successful job is required')
    prior = command(['sacct', '-X', '-j', after, '-nP', '-o', 'JobIDRaw,JobName%80,State,ExitCode']).rstrip('|').split('|')
    if len(prior) != 4 or prior[0] != after or not prior[1].startswith('pb_strong_') or prior[2:] != ['COMPLETED', '0:0']:
        raise ValueError('Inspect preceding unsuccessful or ambiguous job first')
    receipt = ROOT/'submission_audit'/('continue_after_'+after+'_20261107.json')
    if receipt.exists():
        raise ValueError('Submission already attempted; inspect saved receipt and queue')
    budget(minutes, 'accounting_continue_after_'+after+'.json')
    wrapper = shlex.join([str(PYTHON), str(Path(__file__).resolve()), '_run', '--minutes', str(minutes)])
    args = ['sbatch', '--parsable', '--account=free', '--partition=gpu2Q,gpu4Q,gpu8Q', '--qos=gpuq',
            '--nodes=1', '--ntasks=1', '--cpus-per-task=8', '--gres=gpu:tesla:2', '--mem=96G',
            '--time='+str(minutes), '--job-name='+NAME, '--chdir='+str(ROOT),
            '--output='+str(HOME/'pb_strong_continue_20261107.%j.out'),
            '--error='+str(HOME/'pb_strong_continue_20261107.%j.err'), '--wrap='+wrapper]
    with receipt.open('x') as stream:
        json.dump(dict(status='submission_attempted', command=args, after=after), stream)
        stream.flush(); os.fsync(stream.fileno())
    reply = command(args)
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?', reply):
        raise ValueError('Unknown scheduler response; do not resubmit')
    receipt.write_text(json.dumps(dict(status='submitted', job_id=reply.split(';')[0], after=after,
                                      minutes=minutes, authorized_GPU_seconds=CAP), indent=2)+'\n')
    print('SUBMITTED', reply, flush=True)


def run(minutes):
    if not os.getenv('SLURM_JOB_ID', '').isdigit() or os.getenv('SLURM_JOB_NAME') != NAME:
        raise ValueError('This controller requires its scheduled allocation')
    started = time.monotonic(); deadline = started + minutes*60 - 120
    verify(); require_idle(); budget(minutes, 'accounting_continue_'+os.environ['SLURM_JOB_ID']+'.json')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='8', TOKENIZERS_PARALLELISM='false')
    for mode in MODES:
        directory = ROOT/'runs'/('week3_qwen35_27b_'+mode+'_20261029')
        if (directory/'completion.json').exists() and read(directory/'completion.json')['completed']:
            continue
        left = int(deadline-time.monotonic())
        if left < 300:
            break
        subprocess.run([str(PYTHON), '-m', 'conformation_grounding.week3_strong_20261029', 'execute',
                        '--root', str(ROOT), '--model', str(MODEL), '--mode', mode, '--wall-seconds', str(left)],
                       cwd=str(ROOT), check=True)
        if not (directory/'completion.json').exists():
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', '_run', 'budget'))
    parser.add_argument('--minutes', type=int, default=0); parser.add_argument('--after')
    args = parser.parse_args()
    if args.action == 'budget':
        verify(); budget(0, 'accounting_live_20261107.json')
    elif not 5 <= args.minutes <= 240:
        parser.error('Choose a bounded 5-240 minute allocation')
    elif args.action == 'submit':
        submit(args.minutes, args.after)
    else:
        run(args.minutes)
