"""Run the existing frozen heldout packets under the authorized 30 GPU hours.

No requests, model adapters, precision, decoding, or scoring rules are changed.
The completed development interface failure is retained as an observed result.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

HOME = Path('/public/home/hpc8205250602')
BUDGET_SHA = '1d6343937badacdeaee111fed1a8f59050549a3964b316cbfcbf9c97defcd98a'
TRACKS = {
    'native': {
        'root': 'native_evaluation_20261027',
        'lock': '4e2357e616c1e11f6b9bbe3e747d153ee61d23055b8530b39a3e7c189936a38e',
        'python': 'conformation_gating_native_20261011/native_venv/bin/python',
        'manifest': 'native_assets_expected.json',
        'runs': ('prot2chat_heldout_native', 'prot2chat_heldout_sequence', 'prot2chat_heldout_controls'),
    },
    'strong': {
        'root': 'strong_evaluation_20261027',
        'lock': '236da332ebdde7e449bfe9546a1ec6beb884cc1c79947e2e2109ae3e3dbf7df4',
        'python': 'proteinvlm_smoke/.venv/bin/python',
        'manifest': 'checkpoint_expected.json',
        'runs': ('qwen35_27b_heldout_diagnostic',),
    },
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def command(args, cwd=HOME):
    return subprocess.check_output(list(map(str, args)), cwd=str(cwd), text=True).strip()


def budget(minutes, name):
    path = HOME/'continue_strong_20261107.py'
    if digest(path) != BUDGET_SHA:
        raise ValueError('Shared budget helper changed')
    spec = importlib.util.spec_from_file_location('authorized_budget', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.budget(minutes, name)


def require_idle(track):
    current = os.getenv('SLURM_JOB_ID')
    for row in command(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%100j']).splitlines():
        job, name = map(str.strip, row.split('|'))
        if job != current and name.startswith('pb_'+track+'_'):
            raise ValueError('Another allocation for this track is active or pending')


def scheduled_seconds(job_description, requested_minutes):
    match = re.search(r'(?:^|\s)TimeLimit=(?:(\d+)-)?(\d+):(\d+):(\d+)(?:\s|$)', job_description)
    if not match:
        raise ValueError('Missing finite scheduler time limit')
    days, hours, minutes, seconds = (int(x or 0) for x in match.groups())
    allocated = days*86400 + hours*3600 + minutes*60 + seconds
    if allocated < 300 or minutes > 59 or seconds > 59:
        raise ValueError('Invalid scheduler time window')
    return min(requested_minutes*60, allocated)


def verify(track):
    settings = TRACKS[track]; root = HOME/settings['root']
    if Path.home().resolve() != HOME or digest(root/'packet.lock.json') != settings['lock']:
        raise ValueError('Wrong cluster account or heldout packet')
    dev = HOME/('week3_'+track+'_20261029')
    if not read(dev/'deployment_stage_receipt.json')['stage_complete']:
        raise ValueError('Completed development preflight required')
    if read(dev/settings['manifest']) != read(root/settings['manifest']):
        raise ValueError('Development and heldout assets differ')
    if track == 'native':
        directory = dev/'runs/prot2chat_week3_development_20261029'
        if not read(directory/'completion.json')['completed']:
            raise ValueError('Native development profile is incomplete')
        audit = read(directory/'encoder_audit.json')
        if not audit['completed'] or len(audit['structures']) != 10:
            raise ValueError('Ten real native encoders must be audited first')
    else:
        for mode in ('hf', 'hf_fixed_tools', 'hf_agent'):
            marker = dev/'runs'/('week3_qwen35_27b_'+mode+'_20261029')/'completion.json'
            if not marker.exists() or not read(marker)['completed']:
                raise ValueError('Complete the frozen 27B development runs first')
    command([HOME/settings['python'], '-m', 'conformation_grounding.extension_runner_20261027',
             'verify', '--root', root], root)
    return settings, root


def save(path, value, exclusive=False):
    path.parent.mkdir(exist_ok=True)
    with path.open('x' if exclusive else 'w') as stream:
        json.dump(value, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def submit(track, minutes, after):
    settings, root = verify(track); require_idle(track)
    if not after or not after.isdigit():
        raise ValueError('Explicit preceding successful job required')
    prior = command(['sacct', '-X', '-j', after, '-nP', '-o', 'JobIDRaw,JobName%80,State,ExitCode']).rstrip('|').split('|')
    if len(prior) != 4 or prior[0] != after or not prior[1].startswith('pb_'+track+'_') or prior[2:] != ['COMPLETED', '0:0']:
        raise ValueError('Inspect preceding unsuccessful or ambiguous job first')
    receipt = HOME/'heldout_audit_20261107'/(track+'_after_'+after+'.json')
    if receipt.exists():
        raise ValueError('Submission already attempted; inspect receipt instead')
    report = budget(minutes, 'accounting_heldout_'+track+'_after_'+after+'.json')
    name = 'pb_'+track+'_heldout_20261107'
    wrapper = shlex.join([str(HOME/settings['python']), str(Path(__file__).resolve()), '_run',
                          '--track', track, '--minutes', str(minutes)])
    args = ['sbatch', '--parsable', '--account=free', '--partition=gpu2Q,gpu4Q,gpu8Q', '--qos=gpuq',
            '--nodes=1', '--ntasks=1', '--cpus-per-task=8', '--gres=gpu:tesla:2', '--mem=96G',
            '--time='+str(minutes), '--job-name='+name, '--chdir='+str(root),
            '--time-min='+str(min(minutes, 60)),
            '--output='+str(HOME/(name+'.%j.out')), '--error='+str(HOME/(name+'.%j.err')),
            '--wrap='+wrapper]
    save(receipt, dict(status='submission_attempted', command=args, after=after,
                       wrapper_sha256=digest(__file__), accounting=report), exclusive=True)
    reply = command(args)
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?', reply):
        raise ValueError('Unknown scheduler reply; inspect before resubmitting')
    save(receipt, dict(status='submitted', job_id=reply.split(';')[0], after=after, minutes=minutes,
                       wrapper_sha256=digest(__file__), accounting=report))
    print('SUBMITTED', track, reply, flush=True)


def stop_on_runtime_failure(directory):
    path = directory/'responses.jsonl'
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        error = json.loads(line).get('error')
        if error and error['type'] not in ('JSONDecodeError', 'ValueError'):
            raise ValueError('Runtime failure needs inspection: '+str(error))


def run(track, minutes):
    name = 'pb_'+track+'_heldout_20261107'
    if not os.getenv('SLURM_JOB_ID', '').isdigit() or os.getenv('SLURM_JOB_NAME') != name:
        raise ValueError('Scheduled allocation required')
    started = time.monotonic()
    actual_seconds = scheduled_seconds(command(['scontrol', 'show', 'job', os.environ['SLURM_JOB_ID'], '-o']), minutes)
    deadline = started+actual_seconds-120
    settings, root = verify(track); require_idle(track)
    report = budget(math.ceil(actual_seconds/60), 'accounting_heldout_'+os.environ['SLURM_JOB_ID']+'.json')
    report.update(controller_sha256=digest(__file__), requested_wall_seconds=minutes*60,
                  effective_wall_seconds=actual_seconds, early_export_margin_seconds=120)
    save(root/'accounting_before.json', report)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='8', TOKENIZERS_PARALLELISM='false')
    for name in settings['runs']:
        directory = root/'runs'/name; stop_on_runtime_failure(directory)
        if (directory/'completion.json').exists() and read(directory/'completion.json')['completed']:
            continue
        remaining = int(deadline-time.monotonic())
        if remaining < 300:
            break
        if track == 'native':
            args = ['-m', 'conformation_grounding.native_run_20261027', '--assets', HOME/'prot2chat_assets_20261027']
        else:
            args = ['-m', 'conformation_grounding.extension_runner_20261027', 'execute', '--model', HOME/'qwen35_27b_20261027']
        subprocess.run(list(map(str, [HOME/settings['python'], *args, '--root', root, '--name', name,
                                     '--wall-seconds', remaining])), cwd=str(root), check=True)
        stop_on_runtime_failure(directory)
        if not (directory/'completion.json').exists():
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', '_run'))
    parser.add_argument('--track', choices=TRACKS, required=True)
    parser.add_argument('--minutes', type=int, required=True); parser.add_argument('--after')
    args = parser.parse_args()
    if not 5 <= args.minutes <= 240:
        parser.error('Choose a bounded 5-240 minute allocation')
    if args.action == 'submit':
        submit(args.track, args.minutes, args.after)
    else:
        run(args.track, args.minutes)
