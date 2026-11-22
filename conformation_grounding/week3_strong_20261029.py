"""Development-only 27B plain/tool runners; immutable prompts and real-call audits.

No inference or benchmark score is simulated. CPU tests use explicit test doubles.
The deployment packet deliberately contains no heldout prompts or evaluator labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import time
from types import FunctionType, SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from .io import ROOT, dump, load, read_jsonl, write_jsonl, sha256, stamp
from .week3 import audit_requests, verify_checkpoint
from .extension_runner_20261027 import verify, cache_key, export
from .device_audit_20261029 import device_metadata
from .run import HFBackend, extract_json
from .tool_backend import ToolBackend, ToolBackendError, STRICT_SYSTEM, execute_tool
from .prompts import parse_payload

PACKET = 'week3_strong_20261029'
MODES = ('hf', 'hf_fixed_tools', 'hf_agent')
SOURCES = ('__init__.py', 'week3_strong_20261029.py', 'week3.py',
           'extension_runner_20261027.py', 'device_audit_20261029.py',
           'io.py', 'run.py', 'baselines.py', 'prompts.py', 'tool_backend.py')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def name_for(mode):
    if mode not in MODES:
        raise ValueError('Unknown backend')
    return 'week3_qwen35_27b_' + mode + '_20261029'


def prepare(output):
    from .paper_protocol import verify_plan
    plan = ROOT / 'experiments/paper_core_v2_20261026'
    verify_plan(plan)
    output = Path(output).resolve()
    if output.exists() or output.with_suffix('.zip').exists():
        raise ValueError('Use a new immutable packet path')
    # This previously frozen packet records official pinned metadata, not scores.
    prior = ROOT / 'deliverables/strong_evaluation_20261027'
    prior_lock = load(prior / 'packet.lock.json')
    expected = prior / 'checkpoint_expected.json'
    if sha256(expected) != prior_lock['files']['checkpoint_expected.json']:
        raise ValueError('Previously frozen checkpoint identity changed')
    cohort = set(load(plan / 'cohorts.json')['main_development']['diagnostic_question_ids'])
    rows = [r for r in read_jsonl(plan / 'contact_requests.jsonl')
            if r['pool'] == 'main_development' and r['question_id'] in cohort]
    audit = audit_requests(rows)
    if (audit['pairs'], audit['questions'], len(rows)) != (12, 24, 456):
        raise ValueError('Unexpected frozen development cohort')
    output.mkdir(parents=True)
    write_jsonl(output / 'requests.jsonl', rows)
    dump(output / 'input_audit.json', audit)
    shutil.copyfile(expected, output / 'checkpoint_expected.json')
    source = output / 'conformation_grounding'; source.mkdir()
    for file in SOURCES:
        shutil.copyfile(ROOT / 'conformation_grounding' / file, source / file)
    for file in ('week3_strong_20261029.sbatch', 'extension_budget_check_20261027.py'):
        shutil.copyfile(ROOT / 'cluster' / file, output / file)
    runs = {}
    for mode in MODES:
        selected = rows if mode == 'hf' else [r for r in rows if r['condition'] == 'coordinates']
        runs[name_for(mode)] = {'backend': mode, 'pool': 'main_development', 'cohort': 'diagnostic',
            'conditions': sorted({r['condition'] for r in selected}),
            'request_ids': [r['request_id'] for r in selected], 'checkpoint_manifest': 'checkpoint_expected.json'}
    spec = {'schema': 'week3_strong_development_v1', 'created_at_utc': stamp(),
        'source_plan_sha256': sha256(plan / 'experiment.lock.json'), 'runs': runs,
        'max_input_tokens': 4096, 'max_new_tokens': 512, 'thinking': False,
        'evaluator_labels_in_packet': False, 'heldout_requests_in_packet': False,
        'input_track': 'text_local_CA',
        'execution_evidence': {
            'runtime': 'append-only allocation sessions; every response binds one session',
            'import': 'replay frozen model-call prompts and real tool results from raw replies',
            'plain_tokens': 'runtime digest matched to separate checkpoint-verified CPU preflight',
            'tool_round_tokens': 'runtime token digests/counts; independent re-tokenization on import not claimed'},
        'protocol': {'task_prompts': 'original frozen development bytes',
            'agent': 'strict_json_v2, maximum 3 calls; optional real geometry tools',
            'agent_prompt_status': 'existing development interface repair diagnostic; not original preregistration',
            'fixed': 'legacy fixed distance tool followed by model response',
            'zero_agent_tool_calls': 'recorded as no tool use, never successful planning evidence'},
        'resource_policy': {'total_GPU_cap_hours': 13.98, 'paid_API_cap_USD': 0,
            'profile_GPUs': 2, 'profile_wall_seconds': 900, 'profile_launch_seconds': 780,
            'known_GPU_seconds_remaining_at_preparation': 12625,
            'recheck_live_accounting_before_every_submission': True,
            'no_automatic_continuation_submission': True},
        'files': {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob('*') if p.is_file()}}
    dump(output / 'packet.lock.json', spec); verify_development(output)
    archive = output.with_suffix('.zip')
    with ZipFile(archive, 'x', ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file(): z.write(p, p.relative_to(output).as_posix())
    report = {'archive_sha256': sha256(archive), 'bytes': archive.stat().st_size,
        'packet_lock_sha256': sha256(output / 'packet.lock.json'),
        'run_requests': {name: len(run['request_ids']) for name, run in runs.items()},
        'development_pairs': audit['pairs'], 'development_questions': audit['questions'],
        'input_audit_passed': True, 'inference_completed': False,
        'checkpoint_files_downloaded_verified': False}
    dump(archive.with_suffix('.manifest.json'), report)
    return report


def verify_development(root):
    spec, mapping = verify(root)
    if any(r['pool'] != 'main_development' for r in mapping.values()):
        raise ValueError('Development runner refuses heldout input')
    if {r['backend'] for r in spec['runs'].values()} != set(MODES):
        raise ValueError('Backend routing differs')
    for mode in MODES:
        run = spec['runs'][name_for(mode)]
        expected = [r['request_id'] for r in mapping.values()
                    if mode == 'hf' or r['condition'] == 'coordinates']
        if run['request_ids'] != expected or run['backend'] != mode:
            raise ValueError('Backend cohort differs')
    if spec['max_input_tokens'] != 4096 or spec['max_new_tokens'] != 512 or spec['thinking'] is not False:
        raise ValueError('Frozen generation settings changed')
    return spec, mapping


def encode_audit(processor, prompt, multimodal=False, system_instruction=None):
    content = lambda s: [{'type': 'text', 'text': s}] if multimodal else s
    messages = [{'role': 'user', 'content': content(prompt)}]
    if system_instruction:
        messages.insert(0, {'role': 'system', 'content': content(system_instruction)})
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, enable_thinking=False)
    ids = inputs['input_ids']
    if hasattr(ids, 'tolist'): ids = ids.tolist()
    if ids and isinstance(ids[0], list): ids = ids[0]
    return {'input_tokens': len(ids), 'input_ids_sha256': digest(ids),
        'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        'system_instruction_sha256': hashlib.sha256((system_instruction or '').encode()).hexdigest(),
        'truncation': False}


class AuditedModel:
    """Audit the exact system+user sequence for each real model/tool round."""
    def __init__(self, model, max_input_tokens=4096):
        self.base = model; self.metadata = model.metadata; self.system_instruction = None
        self.max_input_tokens = max_input_tokens
        self.round_audits = []

    def __call__(self, prompt):
        audit = encode_audit(self.base.processor, prompt, self.base.multimodal, self.system_instruction)
        self.round_audits.append(audit)
        if audit['input_tokens'] > self.max_input_tokens:
            raise ValueError('input_too_long; no truncation was performed')
        # Agent constructor sets this wrapper's instruction, not the shared model.
        prior = getattr(self.base, 'system_instruction', None)
        self.base.system_instruction = self.system_instruction
        try:
            raw, usage = self.base(prompt)
        finally:
            self.base.system_instruction = prior
        if usage.get('input_tokens') != audit['input_tokens']:
            raise ValueError('Actual runtime and audited token counts differ')
        return raw, {**usage, 'token_audit': audit}


class RequestAuditedBackend:
    def __init__(self, backend, audited_model):
        self.backend, self.audited = backend, audited_model
        self.metadata = backend.metadata

    def __call__(self, prompt):
        self.audited.round_audits = []
        try:
            raw, usage = self.backend(prompt)
        except Exception as exc:
            exc.usage = {**getattr(exc, 'usage', {}), 'token_trace': list(self.audited.round_audits)}
            if 'tool_trace' in exc.usage:
                exc.usage['tool_calls'] = len(exc.usage['tool_trace'])
            if isinstance(exc, ToolBackendError) and isinstance(exc.__cause__, RuntimeError):
                fatal = RuntimeError(str(exc)); fatal.usage = exc.usage
                fatal.raw_response = getattr(exc, 'raw_response', None)
                raise fatal from exc
            raise
        return raw, {**usage, 'token_trace': list(self.audited.round_audits)}


def run_config(root, spec, mode, model, checkpoint):
    run = spec['runs'][name_for(mode)]
    return {'schema': 'paper_core_run_v2', 'backend': mode, 'is_language_model': True,
        'plan_lock_sha256': spec['source_plan_sha256'], 'pool': 'main_development',
        'conditions': run['conditions'], 'selected_request_ids': run['request_ids'], 'cohort': 'diagnostic',
        'model': str(model), 'revision': checkpoint['checkpoint_identity_sha256'], 'base_url': None,
        'max_questions': 0, 'max_input_tokens': 4096, 'max_new_tokens': 512, 'thinking': False,
        'do_sample': False, 'input_track': 'text_local_CA', 'reviewer_type': 'AI',
        'human_signature_required': False, 'runner': 'week3_strong_20261029',
        'packet_lock_sha256': sha256(root / 'packet.lock.json'),
        'tool_protocol': 'strict_json_v2' if mode == 'hf_agent' else 'legacy' if mode == 'hf_fixed_tools' else None,
        'max_rounds': 3 if mode == 'hf_agent' else 1,
        'system_instruction_sha256': hashlib.sha256(STRICT_SYSTEM.encode()).hexdigest() if mode == 'hf_agent' else None}


def validate_resume(directory, rows, config):
    cp = directory / 'run_config.json'
    if cp.exists() and load(cp) != config: raise ValueError('Resume configuration changed')
    path = directory / 'responses.jsonl'
    previous = read_jsonl(path) if path.exists() else []
    if previous and not cp.exists(): raise ValueError('Responses without their original configuration')
    done = {r['request_id']: r for r in previous}; mapping = {r['request_id']: r for r in rows}
    if len(done) != len(previous) or set(done) - set(mapping): raise ValueError('Bad resume inventory')
    if previous:
        if not (directory / 'runtime.json').is_file(): raise ValueError('Resume runtime provenance is missing')
        sessions = validate_runtime(load(directory / 'runtime.json'), config)
        if any(r.get('runtime_session_id') not in sessions for r in previous):
            raise ValueError('Resume runtime allocation differs')
    for rid, r in done.items():
        if r['prompt_sha256'] != mapping[rid]['prompt_sha256'] or r['cache_identity_sha256'] != cache_key(mapping[rid], config):
            raise ValueError('Bad resume identity')
    if (directory / 'completion.json').exists():
        completion = load(directory / 'completion.json')
        if (not completion['completed'] or set(done) != set(mapping) or
            completion['responses_sha256'] != sha256(path) or completion['config_sha256'] != sha256(cp)):
            raise ValueError('Completed run changed')
    return done


def validate_runtime(runtime, config):
    """Bind every allocation to the same immutable model, packet and configuration."""
    if (runtime.get('schema') != 'week3_strong_runtime_sessions_v1' or
        runtime.get('configuration_sha256') != digest(config) or
        runtime.get('packet_lock_sha256') != config['packet_lock_sha256'] or
        runtime.get('checkpoint_identity_sha256') != config['revision']):
        raise ValueError('Runtime execution identity differs')
    sessions = {}
    for item in runtime.get('sessions', []):
        item = dict(item); sid = item.pop('session_id')
        if sid != digest(item) or sid in sessions:
            raise ValueError('Runtime session identity differs')
        if not re.fullmatch(r'\d+', str(item.get('slurm_job_id', ''))):
            raise ValueError('Missing actual scheduler allocation identity')
        meta = item.get('backend', {})
        if not all(isinstance(meta.get(k), str) and meta[k] for k in
                   ('torch', 'transformers', 'model_class', 'cuda', 'gpu', 'dtype')):
            raise ValueError('Missing runtime software/device provenance')
        if (meta.get('local_checkpoint') != config['model'] or
            item.get('checkpoint_verified') is not True or item.get('human_signatures') != 0 or
            not item.get('parameter_devices') or
            any(not d.startswith('cuda') for d in item['parameter_devices'])):
            raise ValueError('Runtime model/device binding differs')
        sessions[sid] = item
    return sessions


def record_runtime(directory, config, metadata, devices, wall_seconds):
    path = directory / 'runtime.json'
    runtime = load(path) if path.exists() else {
        'schema': 'week3_strong_runtime_sessions_v1', 'configuration_sha256': digest(config),
        'packet_lock_sha256': config['packet_lock_sha256'],
        'checkpoint_identity_sha256': config['revision'], 'sessions': []}
    validate_runtime(runtime, config)
    item = {'started_at_utc': stamp(), 'backend': metadata,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'checkpoint_verified': True,
        'max_wall_seconds': wall_seconds, **devices, 'human_signatures': 0}
    sid = digest(item); runtime['sessions'].append({'session_id': sid, **item})
    validate_runtime(runtime, config); dump(path, runtime)
    return sid


def replay_tool_backend(model, mode, protocol, events):
    """Run the frozen adapter, preserving reproducible remote distance spellings.

    The hash covers the exact prompt, including decimal digits. Some Python
    versions sum three squared coordinates differently. Never round the prompt
    or trust an arbitrary recorded value within a tolerance.
    """
    index = 0

    def replay_tool(payload, name, arguments):
        nonlocal index
        i = index
        index += 1  # A failed Agent tool request also occupies a trace entry.
        result = execute_tool(payload, name, arguments)
        current = result.get('distance_angstrom')
        if name != 'measure_distance' or current is None or i >= len(events):
            return result
        event = events[i]
        if not isinstance(event, dict) or not isinstance(event.get('result'), dict):
            raise ValueError('Tool/model trace differs: malformed tool result')
        if event.get('tool') != name or event.get('arguments') != arguments:
            return result  # Exact comparison of the entire trace follows replay.
        recorded = event['result'].get('distance_angstrom')
        if type(recorded) is not float or not math.isfinite(recorded) or recorded == current:
            return result
        xyz = [payload['coordinates'][atom] for atom in arguments['atom_pair']]
        terms = [(a-b)**2 for a,b in zip(*xyz)]
        sequential = math.sqrt((terms[0] + terms[1]) + terms[2])
        accurate = math.sqrt(math.fsum(terms))
        if recorded in (sequential, accurate) and abs(recorded-current) <= 1e-12:
            return {**result, 'distance_angstrom': recorded}
        return result

    # Bind the frozen call logic to a private executor for this replay only:
    # simultaneous replays and the real inference backend remain untouched.
    call = ToolBackend.__call__
    class ReplayBackend(ToolBackend):
        __call__ = FunctionType(call.__code__, {**call.__globals__, 'execute_tool': replay_tool},
                                call.__name__, call.__defaults__, call.__closure__)
    return ReplayBackend(model, extract_json, mode, protocol=protocol)


def replay_context(record, row, config, preflight_audit):
    """Replay prompts and tool calls, not language-model inference or tokenization.

    Plain HF token digests are also matched to the separate CPU preflight.
    Tool-round token IDs remain runtime-captured digests; no independent tokenizer
    replay is claimed by this dependency-free importer.
    """
    usage = record.get('usage', {}); traces = usage.get('token_trace', [])
    mode = config['backend']; model_events = usage.get('model_trace', [])
    error = record.get('error'); successful_calls = len(model_events) if mode == 'hf_agent' else (0 if error and record.get('raw_response') is None else 1)
    limit = config['max_rounds']
    if not traces or len(traces) > limit or successful_calls > len(traces):
        raise ValueError('Missing or excessive actual model-call audit')
    for index, trace in enumerate(traces):
        overflow_rejected_before_generation = (error and index >= successful_calls and
            index == len(traces) - 1 and 'input_too_long' in error.get('message', ''))
        if (type(trace.get('input_tokens')) is not int or trace['input_tokens'] <= 0 or
            (trace['input_tokens'] > config['max_input_tokens'] and not overflow_rejected_before_generation) or trace.get('truncation') is not False or
            not re.fullmatch(r'[0-9a-f]{64}', trace.get('input_ids_sha256', ''))):
            raise ValueError('Invalid runtime token audit')
    if mode == 'hf' and traces[0] != preflight_audit:
        raise ValueError('Plain model input differs from CPU preflight token audit')

    class ReplayModel:
        metadata = {}
        system_instruction = None
        def __init__(self): self.index = 0; self.invalid = None
        def reject(self, message):
            self.invalid = message
            raise AssertionError(message)
        def __call__(self, prompt):
            if self.index >= len(traces): self.reject('Undeclared model call')
            trace = traces[self.index]
            if (trace['prompt_sha256'] != hashlib.sha256(prompt.encode()).hexdigest() or
                trace['system_instruction_sha256'] != hashlib.sha256((self.system_instruction or '').encode()).hexdigest()):
                self.reject('Recorded model context differs from replay')
            idx = self.index; self.index += 1
            if idx >= successful_calls:
                if not error or self.index != len(traces): self.reject('Unexplained missing model reply')
                raise RuntimeError(error['message'])
            if mode == 'hf_agent':
                event = model_events[idx]
                if event['round'] != idx + 1 or event['prompt_sha256'] != trace['prompt_sha256']:
                    self.reject('Model-round identity differs')
                info = event['usage']
                if info.get('token_audit') != trace: self.reject('Nested model/token audit differs')
                raw = event['raw_response']
            else:
                info = {'input_tokens': trace['input_tokens'], 'output_tokens': usage.get('output_tokens', 0),
                    'gpu_peak_allocated_bytes': usage.get('gpu_peak_allocated_bytes', 0)}
                raw = record['raw_response']
            if info.get('input_tokens') != trace['input_tokens'] or type(info.get('output_tokens')) is not int or info['output_tokens'] < 0:
                self.reject('Model-round token accounting differs')
            return raw, info

    model = ReplayModel()
    backend = model if mode == 'hf' else replay_tool_backend(model,
        'fixed' if mode == 'hf_fixed_tools' else 'agent', config['tool_protocol'], usage.get('tool_trace', []))
    replay_raw = None; replay_error = None; replay_usage = {}
    try:
        replay_raw, replay_usage = backend(row['prompt'])
        prediction = extract_json(replay_raw)
    except (ValueError, RuntimeError, AssertionError) as exc:
        replay_error = exc; prediction = None
        replay_usage = getattr(exc, 'usage', replay_usage)
        replay_raw = getattr(exc, 'raw_response', replay_raw)
    if model.invalid: raise ValueError(model.invalid)
    if model.index != len(traces): raise ValueError('Unconsumed or fabricated model rounds')
    if error:
        if record.get('prediction') is not None or replay_error is None or str(replay_error) != error['message']:
            raise ValueError('Recorded failure cannot be replayed')
    elif replay_error is not None or prediction != record['prediction'] or replay_raw != record['raw_response']:
        raise ValueError('Prediction/raw response cannot be replayed')
    if mode != 'hf':
        for key in ('model_calls', 'input_tokens', 'output_tokens'):
            if replay_usage.get(key) != usage.get(key): raise ValueError('Tool/model trace differs: '+key)
        if digest(replay_usage.get('tool_trace')) != digest(usage.get('tool_trace')):
            raise ValueError('Tool/model trace differs: tool_trace')
        if usage.get('tool_calls') != len(usage.get('tool_trace', [])):
            raise ValueError('Tool-call count differs')
    elif not error and usage['input_tokens'] != traces[0]['input_tokens']:
        raise ValueError('Plain model token accounting differs')
    return {'prompt_and_tool_context_replayed': True,
            'plain_token_digest_matches_CPU_preflight': mode == 'hf',
            'token_ids_independently_retokenized_on_import': False}


def run_rows(directory, rows, config, backend, deadline):
    """No loading dependency: allows CPU testing of resume/error/tool record handling."""
    directory.mkdir(parents=True, exist_ok=True)
    done = validate_resume(directory, rows, config)
    cp = directory / 'run_config.json'; dump(cp, config)
    path = directory / 'responses.jsonl'
    stop_reason = 'launch_budget_exhausted'
    with path.open('a', encoding='utf-8') as stream:
        for row in rows:
            if row['request_id'] in done: continue
            if time.monotonic() >= deadline: break
            started = time.monotonic(); prediction = raw = error = None; usage = {}
            try:
                raw, usage = backend(row['prompt']); prediction = extract_json(raw)
                json.dumps({'prediction': prediction, 'usage': usage}, allow_nan=False)
            except Exception as exc:
                prediction = None; error = {'type': type(exc).__name__, 'message': str(exc)}
                usage = getattr(exc, 'usage', usage); raw = getattr(exc, 'raw_response', raw)
                try: json.dumps(usage, allow_nan=False)
                except (ValueError, TypeError): usage = {}
            record = {'request_id': row['request_id'], 'prompt_sha256': row['prompt_sha256'],
                'runtime_session_id': getattr(backend, 'runtime_session_id', None),
                'cache_identity_sha256': cache_key(row, config), 'prediction': prediction,
                'raw_response': raw, 'usage': usage, 'error': error,
                'elapsed_seconds': time.monotonic() - started, 'completed_at_utc': stamp()}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush(); os.fsync(stream.fileno()); done[row['request_id']] = record
            print(config['backend'], len(done), '/', len(rows), flush=True)
            if error and error['type'] not in ('JSONDecodeError', 'ValueError', 'ToolBackendError'):
                stop_reason = 'runtime_error'; break
    completed = len(done) == len(rows)
    dump(directory / ('completion.json' if completed else 'progress.json'), {
        'completed': completed, 'completed_at_utc': stamp(), 'selected_requests': len(rows),
        'attempt_records': len(done), 'responses_sha256': sha256(path), 'config_sha256': sha256(cp),
        'stop_reason': 'complete' if completed else stop_reason})
    tools = sum(r.get('usage', {}).get('tool_calls', 0) for r in done.values())
    dump(directory / 'tool_audit.json', {'backend': config['backend'], 'actual_tool_calls': tools,
        'requests_with_tools': sum(bool(r.get('usage', {}).get('tool_trace')) for r in done.values()),
        'completed': completed, 'planning_effectiveness_claimed': False,
        'interpretation': 'No tool use observed' if config['backend'] == 'hf_agent' and not tools else
                          'Inspect paired performance and actual traces; calls alone do not prove planning benefit'})
    return completed


def preflight(root, mode, model):
    root = Path(root).resolve(); spec, mapping = verify_development(root)
    rows = [mapping[rid] for rid in spec['runs'][name_for(mode)]['request_ids']]
    expected = load(root / 'checkpoint_expected.json')
    checkpoint = verify_checkpoint(model, expected)
    import transformers
    cfg = transformers.AutoConfig.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    multi = hasattr(cfg, 'vision_config')
    processor = (transformers.AutoProcessor if multi else transformers.AutoTokenizer).from_pretrained(
        str(model), local_files_only=True, trust_remote_code=False)
    tokens = [{'request_id': r['request_id'], **encode_audit(processor, r['prompt'], multi)} for r in rows]
    preflight = {'checkpoint': checkpoint, 'token_audits': tokens, 'no_truncation': True,
        'max_observed_base_prompt_tokens': max(r['input_tokens'] for r in tokens),
        'tool_context_policy': 'Exact system + evolving tool-round prompt checked before every actual model call',
        'completed_at_utc': stamp()}
    dump(root / 'runs' / name_for(mode) / 'preflight.json', preflight)
    if preflight['max_observed_base_prompt_tokens'] > 4096:
        raise ValueError('Context overflow; no truncation')
    return preflight


def execute(root, mode, model, wall_seconds):
    root = Path(root).resolve(); spec, mapping = verify_development(root)
    deadline = time.monotonic() + wall_seconds
    selected = spec['runs'][name_for(mode)]
    rows = [mapping[rid] for rid in selected['request_ids']]
    expected = load(root / 'checkpoint_expected.json')
    checkpoint = {'checkpoint_identity_sha256': hashlib.sha256(json.dumps(expected['files'], sort_keys=True).encode()).hexdigest()}
    config = run_config(root, spec, mode, model, checkpoint)
    directory = root / 'runs' / name_for(mode)
    done = validate_resume(directory, rows, config)
    if len(done) == len(rows):
        return run_rows(directory, rows, config, None, deadline)
    preflight(root, mode, model)
    if time.monotonic() >= deadline:
        return run_rows(directory, rows, config, None, deadline)
    model_backend = HFBackend(SimpleNamespace(model=str(model), revision=None,
        max_input_tokens=4096, max_new_tokens=512, thinking=False))
    devices = device_metadata(model_backend.model)
    if any(not device.startswith('cuda') for device in devices['parameter_devices']):
        raise RuntimeError('Model parameters offloaded to CPU/disk; profile unsupported within this GPU protocol')
    audited = AuditedModel(model_backend)
    backend = audited if mode == 'hf' else ToolBackend(audited, extract_json,
        'fixed' if mode == 'hf_fixed_tools' else 'agent', protocol=config['tool_protocol'])
    backend = RequestAuditedBackend(backend, audited)
    backend.runtime_session_id = record_runtime(directory, config, backend.metadata, devices, wall_seconds)
    return run_rows(directory, rows, config, backend, deadline)


def import_results(packet, archive, manifest, observed_sha, output):
    """Authenticate all declared local bytes and execution identities before scoring."""
    from .paper_protocol import verify_plan
    from .paper_evaluate import evaluate
    packet, archive, manifest, output = map(Path, (packet, archive, manifest, output))
    output = output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'review'):
        raise ValueError('Use a new workspace review directory')
    spec, mapping = verify_development(packet); meta = load(manifest)
    if (len(observed_sha) != 64 or sha256(archive) != observed_sha or
        meta['archive_sha256'] != observed_sha or meta['bytes'] != archive.stat().st_size or
        meta['packet_lock_sha256'] != sha256(packet / 'packet.lock.json')):
        raise ValueError('Export identity differs from independent cluster digest')
    allowed = {'run_config.json', 'responses.jsonl', 'completion.json', 'progress.json',
               'preflight.json', 'runtime.json', 'tool_audit.json'}
    data = {}
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(meta['files']):
            raise ValueError('Export inventory differs')
        if sum(i.file_size for i in z.infolist()) > 150_000_000: raise ValueError('Unexpected export size')
        for name in names:
            parts = Path(name).parts
            valid = (len(parts) == 3 and parts[0] == 'runs' and parts[1] in spec['runs'] and parts[2] in allowed)
            if not (valid or name in ('accounting_before.json', 'accounting_after.json')):
                raise ValueError('Unexpected member')
            if not (output / name).resolve().is_relative_to(output): raise ValueError('Unsafe member')
            value = z.read(name)
            if hashlib.sha256(value).hexdigest() != meta['files'][name]: raise ValueError('Member hash differs')
            data[name] = value
    checkpoint_files = load(packet / 'checkpoint_expected.json')['files']
    checkpoint = {'checkpoint_identity_sha256': hashlib.sha256(json.dumps(checkpoint_files, sort_keys=True).encode()).hexdigest()}
    configured = []
    for mode in MODES:
        name = name_for(mode); prefix = 'runs/' + name + '/'
        if prefix + 'run_config.json' not in data:
            if any(n.startswith(prefix) for n in data): raise ValueError('Results without configuration')
            continue
        config = json.loads(data[prefix + 'run_config.json'])
        if config != run_config(packet, spec, mode, config['model'], checkpoint):
            raise ValueError('Frozen execution configuration differs')
        response_bytes = data.get(prefix + 'responses.jsonl', b'')
        records = [json.loads(line) for line in response_bytes.decode('utf-8').splitlines()]
        audits = {}; sessions = {}
        if records:
            if prefix + 'runtime.json' not in data or prefix + 'preflight.json' not in data:
                raise ValueError('Responses require runtime and CPU preflight provenance')
            runtime = json.loads(data[prefix + 'runtime.json'])
            sessions = validate_runtime(runtime, config)
            preflight = json.loads(data[prefix + 'preflight.json'])
            if (preflight['checkpoint']['files'] != checkpoint_files or
                preflight['checkpoint'].get('checkpoint_identity_sha256') != config['revision'] or
                preflight['checkpoint'].get('all_matched') is not True or preflight['no_truncation'] is not True):
                raise ValueError('Checkpoint/token audit differs')
            for audit in preflight['token_audits']:
                audit = dict(audit); rid = audit.pop('request_id')
                if rid in audits or rid not in config['selected_request_ids']:
                    raise ValueError('CPU preflight inventory differs')
                if (audit['prompt_sha256'] != mapping[rid]['prompt_sha256'] or
                    audit['system_instruction_sha256'] != hashlib.sha256(b'').hexdigest()):
                    raise ValueError('CPU preflight prompt identity differs')
                audits[rid] = audit
            if set(audits) != set(config['selected_request_ids']):
                raise ValueError('Incomplete CPU preflight token audit')
        seen = set()
        for record in records:
            rid = record['request_id']
            if rid in seen or rid not in config['selected_request_ids']: raise ValueError('Bad response inventory')
            seen.add(rid)
            if record['prompt_sha256'] != mapping[rid]['prompt_sha256'] or record['cache_identity_sha256'] != cache_key(mapping[rid], config):
                raise ValueError('Response identity differs')
            if record.get('runtime_session_id') not in sessions:
                raise ValueError('Response has no matching runtime allocation')
            replay_context(record, mapping[rid], config, audits[rid])
            usage = record.get('usage', {})
            if not record.get('error'):
                traces = usage.get('token_trace', [])
                if not traces or any(t['input_tokens'] > 4096 or t['truncation'] is not False or
                    len(t['input_ids_sha256']) != 64 for t in traces): raise ValueError('Missing/bad actual token audit')
                if sum(t['input_tokens'] for t in traces) != usage['input_tokens']:
                    raise ValueError('Token total differs')
            tools = usage.get('tool_trace', [])
            if mode != 'hf' and usage.get('tool_calls', 0) != len(tools): raise ValueError('Tool count differs')
            for event in tools:
                try:
                    expected_tool = execute_tool(parse_payload(mapping[rid]['prompt']), event['tool'], event['arguments'])
                except ValueError as exc:
                    expected_tool = {'error': str(exc)}
                actual_tool = dict(event['result'])
                expected_tool = dict(expected_tool)
                distance = expected_tool.pop('distance_angstrom', None)
                actual_distance = actual_tool.pop('distance_angstrom', None)
                if actual_tool != expected_tool or ((distance is None) != (actual_distance is None)):
                    raise ValueError('Tool replay differs')
                if distance is not None and not math.isclose(distance, actual_distance, rel_tol=0, abs_tol=1e-12):
                    raise ValueError('Tool numeric replay differs')
        if prefix + 'completion.json' in data:
            done = json.loads(data[prefix + 'completion.json'])
            if (done['completed'] is not True or seen != set(config['selected_request_ids']) or
                done['attempt_records'] != len(seen) or done['selected_requests'] != len(seen) or
                done['responses_sha256'] != hashlib.sha256(response_bytes).hexdigest() or
                done['config_sha256'] != hashlib.sha256(data[prefix + 'run_config.json']).hexdigest()):
                raise ValueError('False completion')
        configured.append(name)
    plan = ROOT / 'experiments/paper_core_v2_20261026'; verify_plan(plan)
    output.mkdir(parents=True)
    for name, value in data.items():
        p = output / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(value)
    reports = {}
    for name in configured:
        report = evaluate(plan, output / 'runs' / name)
        dump(output / 'scored' / name / 'metrics.json', report); reports[name] = report
    dump(output / 'import_receipt.json', {'archive_sha256': observed_sha, 'verified_runs': configured,
        'packet_lock_sha256': meta['packet_lock_sha256'], 'raw_responses_preserved': True,
        'scoring_recomputed_locally': True, 'heldout_evaluation': False,
        'prompt_and_tool_context_replayed': True,
        'runtime_allocation_binding_checked': True,
        'plain_token_digest_matched_to_CPU_preflight': True,
        'token_ids_independently_retokenized_on_import': False})
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'verify', 'preflight', 'execute', 'export', 'import'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'deliverables' / PACKET)
    parser.add_argument('--mode', choices=MODES, default='hf')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--wall-seconds', type=int, default=780)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--observed-sha256')
    args = parser.parse_args()
    if args.action == 'prepare': print(json.dumps(prepare(args.output), ensure_ascii=False))
    elif args.action == 'verify': print(verify_development(args.root)[0]['schema'])
    elif args.action == 'export': export(args.root)
    elif args.action == 'preflight':
        if not args.model: parser.error('model required')
        print(json.dumps(preflight(args.root, args.mode, args.model)))
    elif args.action == 'import':
        if not all((args.archive, args.manifest, args.observed_sha256)): parser.error('archive, manifest and observed-sha256 required')
        print(json.dumps(import_results(args.root, args.archive, args.manifest, args.observed_sha256, args.output)))
    else:
        if not args.model or args.wall_seconds <= 0: parser.error('model and positive wall-seconds required')
        try: execute(args.root, args.mode, args.model, args.wall_seconds)
        finally: export(args.root)


if __name__ == '__main__': main()
