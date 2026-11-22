"""Frozen, resumable extension runner. Evaluator truths are never deployed."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
from .io import ROOT, dump, read_jsonl, sha256, stamp
from .run import HFBackend, extract_json
from .week3 import verify_checkpoint, token_count
from .device_audit_20261029 import device_metadata


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify(root):
    root = Path(root).resolve(); spec = json.loads((root/'packet.lock.json').read_text())
    for name, expected in spec['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256(path) != expected: raise ValueError('Packet changed: '+name)
    rows = read_jsonl(root/'requests.jsonl'); mapping = {r['request_id']: r for r in rows}
    if len(mapping) != len(rows): raise ValueError('Duplicate request IDs')
    for r in rows:
        if hashlib.sha256(r['prompt'].encode()).hexdigest() != r['prompt_sha256']: raise ValueError('Prompt changed')
    for name, run in spec['runs'].items():
        if len(set(run['request_ids'])) != len(run['request_ids']): raise ValueError('Duplicate scheduled IDs')
        selected = [mapping[rid] for rid in run['request_ids']]
        if any(r['pool'] != run['pool'] for r in selected): raise ValueError('Split routing differs')
        if set(r['condition'] for r in selected) != set(run['conditions']): raise ValueError('Condition routing differs')
        units = {}
        for r in selected: units.setdefault((r['question_id'], r['condition']), []).append(r)
        for key, unit in units.items():
            if {r['protocol'] for r in unit} == {'single'}:
                if len(unit) != 2 or {r['state'] for r in unit} != {'A', 'B'}:
                    raise ValueError('Paired unit must include exactly A and B')
            elif {r['protocol'] for r in unit} == {'dual'}:
                expected_state = {'dual':'AB', 'dual_swapped':'BA', 'identical':'AA'}.get(key[1])
                if len(unit) != 1 or unit[0]['state'] != expected_state: raise ValueError('Invalid dual unit')
            else: raise ValueError('Mixed or unknown protocols')
    return spec, mapping


def cache_key(row, config):
    return digest({'prompt': row['prompt_sha256'], 'transport': row.get('transport'), 'config': config})


def export(root):
    files = [p for p in (root/'runs').rglob('*') if p.is_file()]
    files += list(root.glob('accounting*.json'))
    with ZipFile(root/'results.zip', 'w', ZIP_DEFLATED) as z:
        for p in sorted(files): z.write(p, p.relative_to(root).as_posix())
    manifest = {'archive_sha256': sha256(root/'results.zip'), 'bytes': (root/'results.zip').stat().st_size,
                'packet_lock_sha256': sha256(root/'packet.lock.json'),
                'files': {p.relative_to(root).as_posix(): sha256(p) for p in files}}
    dump(root/'results.manifest.json', manifest); print(json.dumps(manifest), flush=True)


def execute(root, name, model, wall_seconds):
    root = Path(root).resolve(); spec, mapping = verify(root); run = spec['runs'][name]
    rows = [mapping[rid] for rid in run['request_ids']]
    directory = root/'runs'/name; directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic(); deadline = started+wall_seconds
    expected = json.loads((root/run['checkpoint_manifest']).read_text())
    checkpoint = verify_checkpoint(Path(model), expected)
    config = {'schema': 'paper_core_run_v2', 'backend': 'hf', 'is_language_model': True,
        'plan_lock_sha256': spec['source_plan_sha256'], 'pool': run['pool'], 'conditions': run['conditions'],
        'selected_request_ids': run['request_ids'], 'cohort': run['cohort'], 'model': str(model),
        'revision': checkpoint['checkpoint_identity_sha256'], 'base_url': None, 'max_questions': 0,
        'max_input_tokens': spec['max_input_tokens'], 'max_new_tokens': spec['max_new_tokens'], 'thinking': False,
        'preflight_status': 'supported', 'input_track': 'text_local_CA', 'reviewer_type': 'AI',
        'human_signature_required': False, 'runner': 'extension_20261027',
        'packet_lock_sha256': sha256(root/'packet.lock.json')}
    config_path = directory/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config: raise ValueError('Resume config changed')
    dump(config_path, config)
    # CPU preflight occurs before loading any inference weights onto a GPU.
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    multi = hasattr(cfg, 'vision_config')
    processor = (transformers.AutoProcessor if multi else transformers.AutoTokenizer).from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    lengths = [{'request_id': r['request_id'], 'tokens': token_count(processor, r['prompt'], multi)} for r in rows]
    preflight = {'checkpoint': checkpoint, 'token_lengths': lengths, 'no_truncation': True,
                 'max_observed': max(r['tokens'] for r in lengths)}
    dump(directory/'preflight.json', preflight)
    if preflight['max_observed'] > spec['max_input_tokens']: raise ValueError('Context overflow; none truncated')
    path = directory/'responses.jsonl'
    old = read_jsonl(path) if path.exists() else []; done = {r['request_id']: r for r in old}
    if len(done) != len(old) or set(done)-set(run['request_ids']): raise ValueError('Bad resume inventory')
    for rid, response in done.items():
        if response['cache_identity_sha256'] != cache_key(mapping[rid], config): raise ValueError('Bad resume identity')
    if len(done) == len(rows): return
    args = SimpleNamespace(model=str(model), revision=None, max_input_tokens=spec['max_input_tokens'], max_new_tokens=spec['max_new_tokens'], thinking=False)
    backend = HFBackend(args)
    dump(directory/'runtime.json', {'started_at': stamp(), 'backend': backend.metadata, 'checkpoint_verified': True,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'max_wall_seconds': wall_seconds,
        **device_metadata(backend.model), 'human_signatures': 0})
    with path.open('a', encoding='utf8') as stream:
        for row in rows:
            if row['request_id'] in done: continue
            if time.monotonic() >= deadline: break
            begin = time.monotonic(); raw = None; usage = {}; error = None; prediction = None
            try:
                raw, usage = backend(row['prompt']); prediction = extract_json(raw)
                json.dumps({'prediction': prediction, 'usage': usage}, allow_nan=False)
            except Exception as exc:
                prediction = None; error = {'type': type(exc).__name__, 'message': str(exc)}
            response = {'request_id': row['request_id'], 'prompt_sha256': row['prompt_sha256'],
                'cache_identity_sha256': cache_key(row, config), 'prediction': prediction, 'raw_response': raw,
                'usage': usage, 'error': error, 'elapsed_seconds': time.monotonic()-begin, 'completed_at_utc': stamp()}
            stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
            done[row['request_id']] = response
            if len(done)%24 == 0: print(name, len(done), '/', len(rows), flush=True)
    completed = len(done) == len(rows)
    dump(directory/('completion.json' if completed else 'progress.json'), {'completed': completed, 'completed_at_utc': stamp(),
         'selected_requests': len(rows), 'attempt_records': len(done), 'responses_sha256': sha256(path),
         'config_sha256': sha256(config_path), 'stop_reason': 'complete' if completed else 'launch_budget_exhausted'})


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('verify', 'execute', 'export'))
    p.add_argument('--root', type=Path, default=ROOT); p.add_argument('--name'); p.add_argument('--model', type=Path)
    p.add_argument('--wall-seconds', type=int, default=22500); args = p.parse_args()
    if args.action == 'verify': print(verify(args.root)[0]['schema'])
    elif args.action == 'export': export(args.root)
    else:
        try: execute(args.root, args.name, args.model, args.wall_seconds)
        finally: export(args.root)


if __name__ == '__main__': main()
