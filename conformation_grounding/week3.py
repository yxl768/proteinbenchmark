"""Portable Week 3 development runs over the unmodified paper-core v2 prompts.

The cluster packet contains prompts and source, never evaluator labels. Scoring
occurs locally against the complete original plan after lossless result import.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from .io import ROOT, dump, read_jsonl, sha256, stamp, write_jsonl
from .prompts import parse_payload
from .baselines import solve, constant
from .run import extract_json

EXPERIMENT = 'paper_core_v2_20261026'
PACKET = 'week3_development_20261026'
JOBS = ('20355919', '20356371', '20356979', '20357098', '20357505', '20366838')
CONDITIONS = ('coordinates', 'facts', 'se3', 'renumber', 'anonymized',
              'sequence_only', 'missing_atom', 'structure_replaced', 'dual', 'dual_swapped', 'identical')
SOURCE = ('__init__.py', 'week3.py', 'io.py', 'baselines.py', 'run.py', 'prompts.py', 'tool_backend.py')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def checked_rows(rows):
    ids = set()
    for row in rows:
        if row['request_id'] in ids: raise ValueError('Duplicate request ID')
        ids.add(row['request_id'])
        if row['prompt_sha256'] != digest(row['prompt']): raise ValueError('Prompt hash mismatch')
        if row['pool'] != 'main_development': raise ValueError('Week 3 packet is development only')
    return rows


def input_identity(prompt, checkpoint_identity, mode):
    """No sequence-only cache key: bind all visible bytes and execution mode."""
    return digest(json.dumps({'prompt_sha256': digest(prompt), 'checkpoint_identity': checkpoint_identity,
                              'backend': mode, 'temperature': 0, 'thinking': False,
                              'max_new_tokens': 512}, sort_keys=True))


def audit_requests(rows):
    """Inspect actual model-visible data on every selected development pair."""
    checked_rows(rows)
    units = {}
    for row in rows: units.setdefault(row['question_id'], {})[(row['condition'], row['state'])] = row
    details = []
    for qid, unit in units.items():
        def payload(c, s): return parse_payload(unit[(c, s)]['prompt'])
        a, b = payload('coordinates', 'A'), payload('coordinates', 'B')
        if set(a['coordinates']) != set(b['coordinates']): raise ValueError('Unequal A/B visibility')
        if a['sequence'] != b['sequence']: raise ValueError('Not same sequence')
        if payload('structure_replaced', 'A') != b or payload('structure_replaced', 'B') != a:
            raise ValueError('Replacement did not use actual opposite structure')
        if unit[('sequence_only', 'A')]['prompt'] != unit[('sequence_only', 'B')]['prompt']:
            raise ValueError('Sequence control carries state metadata')
        for state in ('A', 'B'):
            source = payload('coordinates', state)
            anon = payload('anonymized', state)
            if anon['coordinates'] != source['coordinates'] or set(anon['sequence']) != {'X'}:
                raise ValueError('Anonymization changed geometry or retained sequence')
            for condition in CONDITIONS:
                ss = state if (condition, state) in unit else None
                if ss:
                    p = payload(condition, ss)
                    if set(p) & {'pair_id', 'state', 'pdb_id', 'answer', 'change', 'label'}:
                        raise ValueError('Answer/metadata leak in model input')
            original = solve(unit[('coordinates', state)]['prompt'])
            transformed = solve(unit[('se3', state)]['prompt'])
            if original['answer'] != transformed['answer'] or not math.isclose(
                    original['evidence']['distance_angstrom'], transformed['evidence']['distance_angstrom'], abs_tol=1e-10):
                raise ValueError('SE(3) distance changed')
        ha, hb = digest(json.dumps(a['coordinates'], sort_keys=True)), digest(json.dumps(b['coordinates'], sort_keys=True))
        details.append({'question_id': qid, 'pair_id': next(iter(unit.values()))['pair_id'],
                        'sequence_sha256': digest(a['sequence']), 'visible_structure_A_sha256': ha,
                        'visible_structure_B_sha256': hb, 'same_sequence': True,
                        'same_visible_atom_set': True, 'sequence_prompts_byte_identical': True,
                        'replacement_routes_to_opposite_structure': True, 'anonymization_preserves_geometry': True,
                        'SE3_distance_preserved': True,
                        'same_sequence_different_geometry_has_different_cache_key': ha == hb or
                        input_identity(unit[('coordinates', 'A')]['prompt'], 'checkpoint', 'hf') !=
                        input_identity(unit[('coordinates', 'B')]['prompt'], 'checkpoint', 'hf')})
    if not all(d['same_sequence_different_geometry_has_different_cache_key'] for d in details):
        raise ValueError('Structure cache collision')
    return {'questions': len(details), 'pairs': len({d['pair_id'] for d in details}), 'requests': len(rows),
            'conditions': dict(Counter(r['condition'] for r in rows)), 'all_checks_passed': True,
            'feature_cache': 'none for text track; no protein encoder feature cache is used',
            'response_resume_identity': 'full prompt bytes + model checkpoint + execution mode and generation configuration',
            'encoder_tensor_audit': 'not applicable to text track; native protein model not evaluated', 'details': details}


def prepare(output):
    from .paper_protocol import verify_plan
    plan = ROOT / 'experiments' / EXPERIMENT
    verify_plan(plan)
    output = Path(output).resolve()
    if output.exists(): raise ValueError('Use a new packet path')
    output.mkdir(parents=True)
    cohort = json.loads((plan / 'cohorts.json').read_text())['main_development']['diagnostic_question_ids']
    rows = checked_rows([r for r in read_jsonl(plan / 'contact_requests.jsonl') if r['question_id'] in set(cohort)])
    audit = audit_requests(rows)
    write_jsonl(output / 'requests.jsonl', rows)
    dump(output / 'input_audit.json', audit)
    shutil.copyfile(ROOT / 'runs/pilot_v1/qwen35_checkpoint_sha256.import.json', output / 'checkpoint_expected.json')
    source = output / 'conformation_grounding'; source.mkdir()
    for name in SOURCE: shutil.copyfile(ROOT / 'conformation_grounding' / name, source / name)
    # Generation and selected development units are frozen before any new model outcome.
    spec = {'schema': 'week3_portable_development_v1', 'created_at_utc': stamp(),
            'origin_experiment': EXPERIMENT, 'plan_lock_sha256': sha256(plan / 'experiment.lock.json'),
            'cohort': 'diagnostic', 'pool': 'main_development', 'question_ids': sorted(cohort),
            'is_formal_heldout_evaluation': False, 'evaluator_labels_in_packet': False,
            'conditions': list(CONDITIONS), 'input_track': 'text_local_CA',
            'max_input_tokens': 4096, 'max_new_tokens': 512, 'thinking': False,
            'execution_order': ['geometry', 'constant_contact', 'constant_no_contact', 'hf', 'hf_fixed_tools', 'hf_agent'],
            'model_runs': {'hf': {'conditions': list(CONDITIONS), 'requests': len(rows)},
                           'hf_fixed_tools': {'conditions': ['coordinates'], 'requests': len(cohort) * 2},
                           'hf_agent': {'conditions': ['coordinates'], 'requests': len(cohort) * 2, 'max_rounds': 3}},
            'resource_policy': {'paid_API_cap_USD': 0, 'total_GPU_cap_hours': 8,
                                'historical_GPU_job_ids': list(JOBS), 'new_job_GPUs': 1,
                                'new_job_walltime_seconds': 5400, 'between_request_launch_limit_seconds': 4500},
            'files': {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob('*') if p.is_file()}}
    dump(output / 'packet.lock.json', spec)
    archive = output.parent / (output.name + '.zip')
    if archive.exists(): raise ValueError('Archive exists')
    with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(output).as_posix())
    dump(archive.with_suffix('.manifest.json'), {'archive_sha256': sha256(archive), 'bytes': archive.stat().st_size,
            'packet_lock_sha256': sha256(output / 'packet.lock.json'), 'input_audit_passed': True,
            'questions': audit['questions'], 'pairs': audit['pairs'], 'requests': len(rows)})
    return archive


def verify_packet(root):
    root = Path(root).resolve(); spec = json.loads((root / 'packet.lock.json').read_text())
    for rel, expected in spec['files'].items():
        p = (root / rel).resolve()
        if not p.is_relative_to(root) or sha256(p) != expected: raise ValueError('Packet changed: ' + rel)
    rows = checked_rows(read_jsonl(root / 'requests.jsonl'))
    if {r['question_id'] for r in rows} != set(spec['question_ids']): raise ValueError('Cohort changed')
    return spec, rows


def verify_checkpoint(model, expected):
    """Stream weights; do not read a multi-GB shard into RAM."""
    model = Path(model).resolve(); observed = {}
    expected_weights = {name for name in expected['files'] if name.endswith('.safetensors')}
    if {p.name for p in model.glob('*.safetensors')} != expected_weights: raise ValueError('Checkpoint shard inventory differs')
    for name, record in expected['files'].items():
        p = (model / name).resolve()
        if not p.is_relative_to(model) or p.stat().st_size != record['bytes']: raise ValueError('Checkpoint size differs: ' + name)
        h = hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
        if h.hexdigest() != record['sha256']: raise ValueError('Checkpoint SHA256 differs: ' + name)
        observed[name] = record
    return {'files': observed, 'all_matched': True, 'model_path': str(model),
            'checkpoint_identity_sha256': digest(json.dumps(observed, sort_keys=True)), 'checked_at_utc': stamp()}


def token_count(processor, prompt, multimodal):
    content = [{'type': 'text', 'text': prompt}] if multimodal else prompt
    result = processor.apply_chat_template([{'role': 'user', 'content': content}],
          add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False)
    ids = result['input_ids']
    return len(ids[0]) if ids and isinstance(ids[0], list) else len(ids)


def preflight(root, model):
    import importlib.metadata
    import transformers
    spec, rows = verify_packet(root)
    expected = json.loads((root / 'checkpoint_expected.json').read_text())
    checkpoint = verify_checkpoint(model, expected)
    cfg = transformers.AutoConfig.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    multi = hasattr(cfg, 'vision_config')
    processor = (transformers.AutoProcessor if multi else transformers.AutoTokenizer).from_pretrained(
        str(model), local_files_only=True, trust_remote_code=False)
    lengths = [{'request_id': r['request_id'], 'condition': r['condition'],
                'input_tokens': token_count(processor, r['prompt'], multi)} for r in rows]
    over = [r for r in lengths if r['input_tokens'] > spec['max_input_tokens']]
    report = {'created_at_utc': stamp(), 'checkpoint': checkpoint, 'token_lengths': lengths,
              'max_input_tokens_observed': max(r['input_tokens'] for r in lengths),
              'configured_input_limit': spec['max_input_tokens'], 'over_limit_requests': len(over),
              'input_truncation': False, 'preflight_passed': not over,
              'package_versions': {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'accelerate')},
              'native_structure_model_status': 'not_evaluated; native adapter outside text track'}
    dump(root / 'preflight.json', report)
    if over: raise ValueError('Context preflight failed; no requests dropped, no inference started')
    return report


def run_one(root, spec, requests, mode, model, preflight_record, backend=None, deadline=None):
    conditions = list(CONDITIONS) if mode in ('geometry', 'constant_contact', 'constant_no_contact', 'hf') else ['coordinates']
    rows = [r for r in requests if r['condition'] in conditions]
    is_model = mode.startswith('hf')
    name = 'week3_qwen35_' + mode + '_20261026'
    directory = root / 'runs/paper_core_v2' / name
    directory.mkdir(parents=True, exist_ok=True)
    config = {'schema': 'paper_core_run_v2', 'backend': mode, 'is_language_model': is_model,
              'plan_lock_sha256': spec['plan_lock_sha256'], 'pool': 'main_development',
              'conditions': conditions, 'selected_request_ids': [r['request_id'] for r in rows],
              'cohort': 'diagnostic', 'model': str(model) if is_model else None,
              'revision': preflight_record['checkpoint']['checkpoint_identity_sha256'] if is_model else None,
              'base_url': None, 'max_questions': 0, 'max_input_tokens': spec['max_input_tokens'],
              'max_new_tokens': spec['max_new_tokens'], 'thinking': False,
              'max_wall_seconds': spec['resource_policy']['between_request_launch_limit_seconds'],
              'preflight_status': 'supported', 'reviewer_type': 'AI', 'human_signature_required': False,
              'input_track': 'text_local_CA', 'runner': 'week3_portable_v1',
              'packet_lock_sha256': sha256(root / 'packet.lock.json')}
    config_path = directory / 'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config: raise ValueError('Resume configuration changed')
    dump(config_path, config)
    response_path = directory / 'responses.jsonl'
    previous_rows = read_jsonl(response_path) if response_path.exists() else []
    previous = {r['request_id']: r for r in previous_rows}
    request_map = {r['request_id']: r for r in rows}
    if len(previous) != len(previous_rows) or set(previous) - set(request_map): raise ValueError('Invalid resume IDs')
    for rid, response in previous.items():
        if response['prompt_sha256'] != request_map[rid]['prompt_sha256']: raise ValueError('Resume prompt changed')
        if response['cache_identity_sha256'] != input_identity(request_map[rid]['prompt'], config['revision'], mode):
            raise ValueError('Resume cache identity changed')
    done = directory / 'completion.json'
    if done.exists():
        completion = json.loads(done.read_text())
        if len(previous) != len(rows) or completion['responses_sha256'] != sha256(response_path) or completion['config_sha256'] != sha256(config_path):
            raise ValueError('Completed run changed')
        return directory
    dump(directory / 'runtime.json', {'created_at_utc': stamp(), 'backend': backend.metadata if is_model else {'kind': 'deterministic_control'},
         'checkpoint_verified': is_model, 'preflight_sha256': sha256(root / 'preflight.json') if is_model else None,
         'AI_data_review_used': True, 'human_signatures_created': 0, 'cache_policy': 'no shared answers; exact immutable request resume only'})
    with response_path.open('a', encoding='utf8') as stream:
        for request in rows:
            if request['request_id'] in previous: continue
            if deadline is not None and time.monotonic() >= deadline: break
            started = time.monotonic(); raw = None; usage = {}; prediction = None; error = None
            try:
                if is_model:
                    raw, usage = backend(request['prompt']); prediction = extract_json(raw)
                elif mode == 'geometry': prediction = solve(request['prompt'])
                else: prediction = constant(request['prompt'], mode == 'constant_contact')
                json.dumps({'prediction': prediction, 'usage': usage}, allow_nan=False)
            except Exception as exc:
                prediction = None; error = {'type': type(exc).__name__, 'message': str(exc)}
                raw = getattr(exc, 'raw_response', raw); usage = getattr(exc, 'usage', usage)
                try: json.dumps(usage, allow_nan=False)
                except (ValueError, TypeError): usage = {}
            response = {'request_id': request['request_id'], 'prompt_sha256': request['prompt_sha256'],
                        'cache_identity_sha256': input_identity(request['prompt'], config['revision'], mode),
                        'prediction': prediction, 'raw_response': raw, 'usage': usage, 'error': error,
                        'elapsed_seconds': time.monotonic() - started, 'completed_at_utc': stamp()}
            stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n'); stream.flush()
            previous[request['request_id']] = response
            if len(previous) % 24 == 0: print(mode, len(previous), '/', len(rows), flush=True)
    completed = len(previous) == len(rows)
    dump(directory / ('completion.json' if completed else 'progress.json'), {'completed_at_utc': stamp(),
         'completed': completed, 'selected_requests': len(rows), 'attempt_records': len(previous),
         'responses_sha256': sha256(response_path), 'config_sha256': sha256(config_path),
         'stop_reason': 'complete' if completed else 'launch_budget_exhausted'})
    return directory


def export_results(root):
    files = [p for folder in ('runs',) for p in (root / folder).rglob('*') if p.is_file()]
    files += [root / n for n in ('preflight.json', 'accounting_before.json', 'accounting_after.json', 'job_environment.json') if (root / n).exists()]
    result = root / 'results.zip'
    with ZipFile(result, 'w', ZIP_DEFLATED) as z:
        for p in sorted(files): z.write(p, p.relative_to(root).as_posix())
    dump(root / 'results.manifest.json', {'archive_sha256': sha256(result), 'bytes': result.stat().st_size,
            'packet_lock_sha256': sha256(root / 'packet.lock.json'),
            'files': {p.relative_to(root).as_posix(): sha256(p) for p in files}})
    print('RESULT_EXPORT', sha256(result), result.stat().st_size, flush=True)


def execute(root, model):
    root = Path(root).resolve(); spec, rows = verify_packet(root)
    # The launch deadline includes checkpoint verification and model loading.
    deadline = time.monotonic() + spec['resource_policy']['between_request_launch_limit_seconds']
    placeholder = {'checkpoint': {'checkpoint_identity_sha256': None}}
    for mode in ('geometry', 'constant_contact', 'constant_no_contact'):
        run_one(root, spec, rows, mode, model, placeholder)
    record = preflight(root, Path(model))
    from .run import HFBackend
    from .tool_backend import ToolBackend
    args = SimpleNamespace(model=str(model), revision=None, max_input_tokens=spec['max_input_tokens'],
                           max_new_tokens=spec['max_new_tokens'], thinking=False)
    backend = HFBackend(args)
    try:
        run_one(root, spec, rows, 'hf', model, record, backend, deadline)
        # Fixed mode uses its supported protocol, strict_json_v2 belongs to agent only.
        fixed = ToolBackend(backend, extract_json, 'fixed', protocol='legacy')
        run_one(root, spec, rows, 'hf_fixed_tools', model, record, fixed, deadline)
        agent = ToolBackend(backend, extract_json, 'agent', protocol='strict_json_v2')
        run_one(root, spec, rows, 'hf_agent', model, record, agent, deadline)
    finally:
        export_results(root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('prepare', 'execute', 'verify', 'export'))
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=ROOT / 'deliverables' / PACKET)
    p.add_argument('--model', type=Path)
    args = p.parse_args()
    if args.action == 'prepare': print(prepare(args.output))
    elif args.action == 'verify': print(verify_packet(args.root)[0]['schema'])
    elif args.action == 'export': export_results(args.root)
    else:
        if not args.model: p.error('--model is required for execution')
        execute(args.root, args.model)


if __name__ == '__main__': main()
