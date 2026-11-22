"""Rerun the original CPU job with the project's known torch 2.6 device-discovery fix."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

base = Path.home()
job_dir = base/'heldout_cpu_20261109'
launcher = base/'heldout_cpu_20261109.pyz'
source = base/'strong_cpu_preflight_20261107.py'
py = base/'proteinvlm_smoke/.venv/bin/python'
if hashlib.sha256(launcher.read_bytes()).hexdigest()!='6c207af7d66b49958243420373c608b28aebb7742cbd447afe8e6eb93862b0eb':
    raise ValueError('Original CPU launcher differs')
if sys.argv[1]=='submit':
    history = subprocess.check_output(['sacct','-X','-j','20514746','-nP','-o','JobIDRaw,State,ExitCode'],text=True).strip()
    if history.rstrip('|')!='20514746|FAILED|1:0' or list((job_dir/'runs').glob('*/responses.jsonl')):
        raise ValueError('Prior job state differs or has responses')
    cmd = ['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
           '--cpus-per-task=32','--mem=148G','--time=06:00:00','--job-name=pb_contact_cpu_20261109',
           '--output='+str(job_dir/'slurm.%j.out'),'--error='+str(job_dir/'slurm.%j.err'),
           '--wrap='+shlex.join([str(py),'-B',str(Path(__file__).resolve()),'run'])]
    with (job_dir/'compat_submission.json').open('x') as f:
        reply = subprocess.check_output(cmd,text=True).strip()
        json.dump(dict(job=reply,failed_job='20514746',wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f)
    print('CPU_RETRY_SUBMITTED',reply)
elif sys.argv[1]=='run':
    if os.environ.get('SLURM_JOB_PARTITION')!='freecpuQ':
        raise ValueError('Free CPU allocation required')
    import torch
    # Preserve all errors except torch 2.6 CUDA build detecting its absent device.
    original = torch.accelerator.current_accelerator
    def detect(*args,**kwargs):
        try:
            return original(*args,**kwargs)
        except RuntimeError as exc:
            if str(exc)!='Cannot access accelerator device when none is available.':
                raise
            return None
    torch.accelerator.current_accelerator = detect
    sys.argv = [str(launcher),'run']
    runpy.run_path(str(launcher),run_name='__main__')
