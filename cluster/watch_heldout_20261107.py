"""One-shot continuation of the two already-authorized frozen heldout jobs.

Only unfinished requests resume, under the existing 108000 GPU-second guard.
No prompts, weights, decoding, labels, or inference runners are modified.
"""
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

HOME = Path('/public/home/hpc8205250602')
CONTROLLER_SHA = '3d5b56549538de277f75e9a556583115948726460510b09171e7e88983d1a231'
INITIAL = {'native': '20503434', 'strong': '20503582'}
TOTALS = {'native': 1168, 'strong': 128}
ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'RESIZING'}
AUDIT = HOME / 'heldout_audit_20261107'
STATUS = AUDIT / 'watch_status.json'
MAX_SECONDS = 36 * 3600


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def command(args, cwd=HOME):
    return subprocess.check_output(list(map(str, args)), cwd=str(cwd), text=True, timeout=90).strip()


def parse_job(raw, expected_id, track):
    lines = raw.splitlines()
    if len(lines) != 1:
        raise ValueError('Missing or ambiguous job accounting')
    fields = lines[0].rstrip('|').split('|')
    if len(fields) != 4 or fields[0] != expected_id or not fields[1].startswith('pb_' + track + '_'):
        raise ValueError('Job identity differs')
    return {'job_id': expected_id, 'state': fields[2].split()[0].rstrip('+'), 'exit_code': fields[3]}


def resume_minutes(accounting):
    if accounting['authorized_GPU_seconds'] != 108000 or not accounting['passed']:
        raise ValueError('Missing authorized live budget')
    remaining = 108000 - accounting['total_GPU_seconds_actual_or_reserved']
    minutes = min(120, remaining // 120)
    if minutes < 10:
        raise ValueError('Insufficient unreserved GPU budget for another bounded run')
    return minutes


def run_inventory(root, names):
    spec = read(root / 'packet.lock.json')
    total, attempted, complete = 0, 0, True
    for name in names:
        expected = set(spec['runs'][name]['request_ids'])
        directory = root / 'runs' / name
        response = directory / 'responses.jsonl'
        rows = [json.loads(line) for line in response.read_text().splitlines()] if response.exists() else []
        ids = [row['request_id'] for row in rows]
        if len(ids) != len(set(ids)) or not set(ids) <= expected:
            raise ValueError('Duplicate or unexpected responses')
        for row in rows:
            error = row.get('error')
            if error and error['type'] != 'JSONDecodeError':
                if error['type'] != 'ValueError' or error['message'] not in {
                    'unterminated_json_fence', 'model_response_is_not_object', 'nonfinite_json'
                }:
                    raise ValueError('Runtime failure needs inspection: ' + str(error))
        marker = directory / 'completion.json'
        if marker.exists():
            done = read(marker)
            if (done['completed'] is not True or set(ids) != expected
                    or done['attempt_records'] != len(ids) or done['selected_requests'] != len(expected)
                    or done['responses_sha256'] != sha(response)
                    or done['config_sha256'] != sha(directory / 'run_config.json')):
                raise ValueError('Invalid completion marker')
        else:
            complete = False
        total += len(expected)
        attempted += len(ids)
    return {'expected': total, 'attempted': attempted, 'complete': complete}


def controller():
    path = HOME / 'continue_heldout_20261107.py'
    if sha(path) != CONTROLLER_SHA:
        raise ValueError('Continuation controller changed')
    spec = importlib.util.spec_from_file_location('frozen_continuation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finish(module, report):
    accounting = module.budget(0, 'accounting_heldout_final_20261107.json')
    output = HOME / 'heldout_results_20261107.zip'
    if output.exists():
        raise ValueError('Final export already exists; inspect it instead of replacing it')
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as archive:
        for track, settings in module.TRACKS.items():
            root = HOME / settings['root']
            save(root / 'accounting_after.json', accounting)
            command([HOME / settings['python'], '-m', 'conformation_grounding.extension_runner_20261027',
                     'export', '--root', root], root)
            manifest = read(root / 'results.manifest.json')
            if sha(root / 'results.zip') != manifest['archive_sha256']:
                raise ValueError('Export digest differs')
            for filename in ('results.zip', 'results.manifest.json'):
                archive.write(root / filename, track + '/' + filename)
        archive.writestr('completion_audit.json', json.dumps({'watch': report, 'accounting': accounting}, indent=2))
    data = output.read_bytes()
    output.with_suffix('.b64.txt').write_text(base64.b64encode(data).decode())
    report.update(status='completed_remote', final_archive=str(output), bytes=len(data),
                  sha256=hashlib.sha256(data).hexdigest(), final_accounting=accounting,
                  local_import_and_scoring_pending=True)
    save(STATUS, report)
    print(json.dumps({'status': report['status'], 'bytes': len(data), 'sha256': report['sha256']}), flush=True)


def run():
    if Path.home().resolve() != HOME or os.getenv('SLURM_JOB_ID'):
        raise ValueError('Run this metadata-only watcher from the authorized login account')
    import fcntl
    AUDIT.mkdir(exist_ok=True)
    lock = (AUDIT / 'watch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if STATUS.exists():
        raise ValueError('Watcher already attempted; inspect status before restarting')
    module = controller()
    jobs = dict(INITIAL)
    report = {'status': 'watching', 'pid': os.getpid(), 'controller_sha256': CONTROLLER_SHA,
              'watcher_sha256': sha(__file__), 'initial_jobs': INITIAL, 'jobs': jobs,
              'history': [], 'started_epoch': time.time(), 'max_watch_seconds': MAX_SECONDS,
              'paid_API_USD': 0, 'authorized_GPU_seconds': 108000}
    started = time.monotonic()
    previous = None
    try:
        for track in jobs:
            module.verify(track)
        while time.monotonic() - started < MAX_SECONDS:
            observed = {}
            for track, job in list(jobs.items()):
                raw = command(['sacct', '-X', '-j', job, '-nP', '-o', 'JobIDRaw,JobName%80,State,ExitCode'])
                state = parse_job(raw, job, track)
                observed[track] = state
                if state['state'] in ACTIVE:
                    continue
                if state['state'] != 'COMPLETED' or state['exit_code'] != '0:0':
                    raise ValueError('Unsuccessful job requires review: ' + str(state))
                settings, root = module.verify(track)
                inventory = run_inventory(root, settings['runs'])
                if inventory['expected'] != TOTALS[track]:
                    raise ValueError('Frozen request count changed')
                state.update(inventory)
                if inventory['complete']:
                    continue
                accounting = module.budget(0, 'accounting_watch_before_' + job + '.json')
                minutes = resume_minutes(accounting)
                module.submit(track, minutes, job)
                receipt = read(AUDIT / (track + '_after_' + job + '.json'))
                if receipt['status'] != 'submitted':
                    raise ValueError('Ambiguous submission receipt; do not retry')
                report['history'].append({'track': track, 'after': job, 'next': receipt['job_id'],
                                          'minutes': minutes, 'previous_inventory': inventory})
                jobs[track] = receipt['job_id']
                state['resumed_as'] = receipt['job_id']
            report.update(observed=observed, updated_epoch=time.time())
            save(STATUS, report)
            signature = json.dumps(observed, sort_keys=True)
            if signature != previous:
                print(signature, flush=True)
                previous = signature
            if all(value.get('complete') for value in observed.values()):
                finish(module, report)
                return
            time.sleep(60)
        raise TimeoutError('36-hour watch window ended; inspect existing jobs before continuation')
    except Exception as error:
        report.update(status='needs_attention', error_type=type(error).__name__, error=str(error), updated_epoch=time.time())
        save(STATUS, report)
        raise


if __name__ == '__main__':
    if sys.argv[1:] != ['run']:
        raise SystemExit('Use run; this is a one-shot watcher, not a recurring service')
    run()
