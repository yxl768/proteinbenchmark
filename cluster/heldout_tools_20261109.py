"""Run the two existing Qwen tool adapters on the archived direct-run request IDs."""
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
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED


DIRECT = 'strong_evaluation_20261027'
DEV = 'week3_strong_20261029'
OUT = 'heldout_tools_20261109'
LOCKS = {DIRECT: '236da332ebdde7e449bfe9546a1ec6beb884cc1c79947e2e2109ae3e3dbf7df4',
         DEV: '99094b9a405920f12bce77370c46c978f99e40d10eec97f64a76a14118a89cd4'}
REV = 'de6eeddefedce3f7f3eba945dabef2c6ec226023c215fe8f930f91a654410db1'
MODES = {'hf_fixed_tools': ('fixed', 'legacy'), 'hf_agent': ('agent', 'strict_json_v2')}
NAME = 'pb_strong_tools_20261109'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inventory(parent):
    for name, expected in LOCKS.items():
        require(sha(parent/name/'packet.lock.json') == expected, 'Changed source packet '+name)
    sys.path.insert(0, str(parent/DEV))
    from conformation_grounding import week3_strong_20261029 as old
    dev, _ = old.verify_development(parent/DEV)
    spec, mapping = old.verify(parent/DIRECT)
    run = spec['runs']['qwen35_27b_heldout_diagnostic']
    rows = [mapping[rid] for rid in run['request_ids']]
    require(len(rows) == 128 and len({r['question_id'] for r in rows}) == 64 and
            len({r['pair_id'] for r in rows}) == 32 and run['pool'] == 'main_heldout' and
            all(r['condition'] == 'coordinates' for r in rows), 'Incorrect diagnostic cohort')
    require(spec['source_plan_sha256'] == dev['source_plan_sha256'] and
            spec['evaluator_labels_in_packet'] is False and
            sha(parent/DIRECT/'checkpoint_expected.json') == sha(parent/DEV/'checkpoint_expected.json'),
            'Checkpoint or pool mismatch')
    return old, spec, rows


def config(old, spec, rows, mode, model, launcher_sha):
    return dict(schema='paper_core_run_v2', backend=mode, is_language_model=True,
                plan_lock_sha256=spec['source_plan_sha256'], pool='main_heldout', conditions=['coordinates'],
                selected_request_ids=[r['request_id'] for r in rows], cohort='diagnostic', model=str(model),
                revision=REV, base_url=None, max_questions=0, max_input_tokens=4096, max_new_tokens=512,
                thinking=False, do_sample=False, input_track='text_local_CA', reviewer_type='AI',
                human_signature_required=False, runner=OUT, packet_lock_sha256=LOCKS[DIRECT],
                adapter_packet_sha256=LOCKS[DEV], launcher_sha256=launcher_sha, tool_protocol=MODES[mode][1],
                max_rounds=3 if mode == 'hf_agent' else 1,
                system_instruction_sha256=hashlib.sha256(old.STRICT_SYSTEM.encode()).hexdigest()
                if mode == 'hf_agent' else None)


def export(out):
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.suffix in {'.json', '.jsonl'})
    archive = out.parent/(OUT+'_results.zip')
    temp = archive.with_suffix('.tmp')
    with ZipFile(temp, 'w', ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(out).as_posix())
    temp.replace(archive)
    print('RESULTS_SHA256', sha(archive), archive, flush=True)


def run(guard, minutes, launcher):
    from fcntl import flock, LOCK_EX, LOCK_NB
    parent = guard.HOME
    out = parent/OUT
    require(os.getenv('SLURM_JOB_NAME') == NAME and os.getenv('SLURM_JOB_ID', '').isdigit(),
            'A named Slurm allocation is required')
    job = os.environ['SLURM_JOB_ID']
    deadline = time.monotonic() + minutes*60 - 75
    with (out/'execution.lock').open('a') as lock:
        flock(lock.fileno(), LOCK_EX | LOCK_NB)
        guard.require_idle()
        accounting = guard.budget(minutes, OUT+'_'+job+'.json')
        old, spec, rows = inventory(parent)
        old.dump(out/('accounting_'+job+'.json'), accounting)
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                          OMP_NUM_THREADS='8')
        model = guard.MODEL
        checkpoint = old.verify_checkpoint(model, old.load(parent/DIRECT/'checkpoint_expected.json'))
        require(checkpoint['checkpoint_identity_sha256'] == REV, 'Checkpoint does not match direct run')
        base = old.HFBackend(SimpleNamespace(model=str(model), revision=None, max_input_tokens=4096,
                                             max_new_tokens=512, thinking=False))
        devices = old.device_metadata(base.model)
        require(all(d.startswith('cuda') for d in devices['parameter_devices']), 'GPU-only profile required')
        require(base.metadata['model_class'] == 'Qwen3_5ForConditionalGeneration' and
                base.metadata['dtype'] == 'torch.bfloat16', 'Direct-run precision or model class differs')
        try:
            for mode, (policy, protocol) in MODES.items():
                directory = out/'runs'/mode
                directory.mkdir(parents=True, exist_ok=True)
                cfg = config(old, spec, rows, mode, model, sha(launcher))
                previous = old.validate_resume(directory, rows, cfg)
                require(all((r.get('error') or {}).get('type') in
                            (None, 'JSONDecodeError', 'ValueError', 'ToolBackendError') for r in previous.values()),
                        'Archived infrastructure failure needs inspection before retry')
                if (directory/'completion.json').is_file():
                    continue
                audited = old.AuditedModel(base)
                backend = old.RequestAuditedBackend(old.ToolBackend(audited, old.extract_json, policy,
                                                                   protocol=protocol), audited)
                backend.runtime_session_id = old.record_runtime(directory, cfg, backend.metadata, devices, minutes*60)
                if not old.run_rows(directory, rows, cfg, backend, deadline):
                    break
        finally:
            export(out)


def submit(guard, minutes, launcher):
    inventory(guard.HOME)
    guard.require_idle()
    out = guard.HOME/OUT
    out.mkdir(exist_ok=True)
    guard.budget(minutes, OUT+'_presubmit.json')
    if all((out/'runs'/mode/'completion.json').is_file() for mode in MODES):
        export(out)
        return
    receipt = out/'submission.json'
    wrapper = shlex.join([str(guard.PYTHON), str(launcher), 'run', '--minutes', str(minutes)])
    args = ['sbatch', '--parsable', '--account=free', '--partition=gpu2Q,gpu4Q,gpu8Q', '--qos=gpuq',
            '--nodes=1', '--ntasks=1', '--cpus-per-task=8', '--gres=gpu:tesla:2', '--mem=96G',
            '--time='+str(minutes), '--job-name='+NAME, '--chdir='+str(out),
            '--output='+str(out/'slurm.%j.out'), '--error='+str(out/'slurm.%j.err'), '--wrap='+wrapper]
    with receipt.open('x') as handle:
        json.dump(dict(status='submission_attempt', minutes=minutes, launcher_sha256=sha(launcher)), handle)
        handle.flush()
        os.fsync(handle.fileno())
    reply = subprocess.check_output(args, text=True).strip()
    require(re.fullmatch(r'\d+(?:;[\w.-]+)?', reply), 'Ambiguous submission, inspect queue')
    receipt.write_text(json.dumps(dict(job_id=reply.split(';')[0], minutes=minutes, launcher_sha256=sha(launcher))))
    print('SUBMITTED', reply, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['pack', 'verify', 'submit', 'run', 'export'])
    parser.add_argument('--packets', type=Path)
    parser.add_argument('--minutes', type=int, default=102, choices=range(5, 103), metavar='5..102')
    args = parser.parse_args()
    launcher = Path(sys.argv[0]).resolve()
    if args.action == 'pack':
        guard = launcher.with_name('continue_strong_20261107.py')
        require(sha(guard) == '1d6343937badacdeaee111fed1a8f59050549a3964b316cbfcbf9c97defcd98a', 'Budget guard changed')
        p = launcher.parent.parent/'deliverables'/(OUT+'.pyz')
        from zipfile import ZipInfo
        with ZipFile(p, 'w') as z:
            for file, name in [(launcher, '__main__.py'), (guard, 'budget_guard.py')]:
                z.writestr(ZipInfo(name, (2026, 11, 9, 0, 0, 0)), file.read_bytes(), compress_type=ZIP_DEFLATED)
        print(p, sha(p), p.stat().st_size)
    elif args.action == 'verify':
        _, _, rows = inventory((args.packets or Path.home()).resolve())
        print('VERIFIED', len(rows), 'single-state inputs, no evaluator records')
    else:
        import budget_guard
        require(Path.home().resolve() == budget_guard.HOME, 'Wrong account')
        if args.action == 'export':
            export(budget_guard.HOME/OUT)
        elif args.action == 'submit':
            submit(budget_guard, args.minutes, launcher)
        else:
            run(budget_guard, args.minutes, launcher)


if __name__ == '__main__':
    main()
