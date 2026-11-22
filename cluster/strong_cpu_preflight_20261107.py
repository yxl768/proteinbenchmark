"""CPU-only compatibility retry; frozen model inputs and GPU environment stay intact."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HOME = Path('/public/home/hpc8205250602')
ROOT = HOME / 'week3_strong_20261029'
PYTHON = HOME / 'proteinvlm_smoke/.venv/bin/python'
LOCK = '99094b9a405920f12bce77370c46c978f99e40d10eec97f64a76a14118a89cd4'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_accelerator(original, *args, **kwargs):
    try:
        return original(*args, **kwargs)
    except RuntimeError as error:
        if str(error) != 'Cannot access accelerator device when none is available.':
            raise
        return None


def save_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def stage():
    if os.environ.get('SLURM_JOB_PARTITION') != 'freecpuQ' or not os.environ.get('SLURM_JOB_ID', '').isdigit():
        raise RuntimeError('A CPU batch allocation is required')
    if any(os.environ.get(k, '') not in ('', '0') for k in ('SLURM_JOB_GPUS', 'SLURM_GPUS', 'SLURM_GPUS_ON_NODE')):
        raise RuntimeError('Compatibility path is forbidden in GPU allocations')
    if digest(ROOT / 'packet.lock.json') != LOCK:
        raise ValueError('Frozen packet lock changed')
    sys.path.insert(0, str(ROOT))
    import torch
    original = torch.accelerator.current_accelerator
    torch.accelerator.current_accelerator = lambda *a, **kw: cpu_accelerator(original, *a, **kw)
    from conformation_grounding.week3_strong_20261029 import preflight
    result = preflight(ROOT, 'hf', HOME / 'qwen35_27b_20261027')
    audit = {'scope': 'CPU preflight process only', 'fallback': 'known absent-accelerator RuntimeError -> None',
             'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'wrapper_sha256': digest(__file__),
             'job_id': os.environ['SLURM_JOB_ID'], 'packet_lock_sha256': LOCK,
             'requests': len(result['token_audits']), 'max_tokens': result['max_observed_base_prompt_tokens'],
             'model_weights_loaded': False, 'GPU_used': False}
    save_new(ROOT / 'submission_audit/cpu_compatibility_20261107.json', audit)
    save_new(ROOT / 'deployment_stage_receipt.json',
             {'stage_complete': True, 'GPU_used': False, 'packet_lock_sha256': LOCK,
              'cpu_compatibility_audit': 'submission_audit/cpu_compatibility_20261107.json'})
    print('WEEK3_CPU_STAGE_COMPLETE strong', json.dumps(audit), flush=True)


def submit():
    receipt = ROOT / 'deployment_stage_retry_20261107_submission.json'
    if receipt.exists() or (ROOT / 'deployment_stage_receipt.json').exists():
        raise RuntimeError('Retry receipt or successful stage exists; inspect instead of resubmitting')
    previous = subprocess.check_output(['sacct', '-X', '-j', '20503018', '-nP', '-o', 'JobIDRaw,State,ExitCode'], text=True).strip()
    if previous.rstrip('|') != '20503018|FAILED|1:0':
        raise RuntimeError('Prior failure state changed: ' + previous)
    queue = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%j'], text=True)
    if 'pb_strong_week3_' in queue:
        raise RuntimeError('Another strong-track job is active')
    app = Path(__file__).resolve()
    wrap = shlex.join([str(PYTHON), str(app), 'stage'])
    command = ['sbatch', '--parsable', '--account=free', '--partition=freecpuQ', '--qos=normal',
               '--nodes=1', '--ntasks=1', '--cpus-per-task=4', '--mem=8G', '--time=00:20:00',
               '--job-name=pb_strong_week3_stage_cpu_20261107', '--chdir=' + str(HOME),
               '--output=' + str(HOME / 'pb_strong_cpu_retry.%j.out'),
               '--error=' + str(HOME / 'pb_strong_cpu_retry.%j.err'), '--wrap', wrap]
    save_new(receipt, {'status': 'submission_attempted', 'command': command, 'CPU_only': True,
                       'wrapper_sha256': digest(app)})
    reply = subprocess.check_output(command, text=True).strip()
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?', reply):
        raise RuntimeError('Unknown scheduler reply; inspect queue before retrying')
    save_new(ROOT / 'deployment_stage_retry_20261107_job.json',
             {'job_id': reply.split(';')[0], 'CPU_only': True, 'wrapper_sha256': digest(app)})
    print('Submitted CPU compatibility preflight', reply, flush=True)


if __name__ == '__main__':
    if Path.home().resolve() != HOME:
        raise SystemExit('Run on the authorized cluster account')
    if sys.argv[1:] == ['submit']:
        submit()
    elif sys.argv[1:] == ['stage']:
        stage()
    else:
        raise SystemExit('Choose submit or stage')
