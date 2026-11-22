"""Run the new frozen paper protocol without changing historical pilot entrypoints."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

from .baselines import solve, constant
from .io import ROOT, dump, read_jsonl, sha256, stamp
from .paper_protocol import CONDITIONS, DEFAULT_OUT, strict_load, unique, verify_plan

BACKENDS = ('geometry', 'constant_contact', 'constant_no_contact', 'hf', 'http',
            'hf_fixed_tools', 'http_fixed_tools', 'hf_agent', 'http_agent', 'prot2chat')


def select_requests(requests, pool, conditions, maximum_questions=0):
    if pool not in {'main_development', 'main_heldout'}: raise ValueError('Unknown contact pool')
    if maximum_questions < 0: raise ValueError('Negative sample size')
    if pool == 'main_heldout' and maximum_questions:
        raise ValueError('Heldout main cohort is fixed; use development for smoke tests')
    if not conditions or set(conditions) - set(CONDITIONS) or len(conditions) != len(set(conditions)):
        raise ValueError('Invalid/duplicate conditions')
    rows = [r for r in requests if r['pool'] == pool and r['condition'] in conditions]
    if maximum_questions:
        qids = sorted({r['question_id'] for r in rows})[:maximum_questions]
        rows = [r for r in rows if r['question_id'] in set(qids)]
    if not rows: raise ValueError('No requests selected')
    units = {}
    for row in rows:
        units.setdefault((row['question_id'], row['condition']), []).append(row)
    for unit in units.values():
        expected = {'A', 'B'} if unit[0]['protocol'] == 'single' else {unit[0]['state']}
        if len(unit) != len(expected) or {r['state'] for r in unit} != expected:
            raise ValueError('Selection split an A/B paired unit')
    return rows


def make_backend(args):
    from .run import HFBackend, HTTPBackend, extract_json
    backend = HFBackend(args) if args.backend.startswith('hf') else HTTPBackend(args)
    if args.backend.endswith(('_fixed_tools', '_agent')):
        from .tool_backend import ToolBackend
        backend = ToolBackend(backend, extract_json,
                              'fixed' if args.backend.endswith('_fixed_tools') else 'agent', protocol='strict_json_v2')
    return backend, extract_json


def run(args):
    if not __debug__: raise RuntimeError('Optimized Python is unsupported')
    plan = args.plan.resolve(); verify_plan(plan)
    protocol = strict_load(plan / 'protocol.json')
    if not protocol['review_policy']['user_authorized_AI_replacement']:
        raise ValueError('AI review admission is not authorized')
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('Use a simple new run name')
    pool = 'main_' + args.split
    conditions = args.conditions.split(',')
    allowed = set(strict_load(plan / 'cohorts.json')[pool][args.cohort + '_question_ids'])
    requests = select_requests([r for r in read_jsonl(plan / 'contact_requests.jsonl') if r['question_id'] in allowed],
                               pool, conditions, args.max_questions)
    is_model = args.backend not in ('geometry', 'constant_contact', 'constant_no_contact')
    if not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds < 0:
        raise ValueError('Execution budget must be finite and nonnegative')
    if args.max_input_tokens <= 0 or args.max_new_tokens <= 0:
        raise ValueError('Token limits must be positive')
    native_unavailable = args.backend == 'prot2chat' and protocol['native_structure_adapter_status'] != 'ready'
    if is_model and not native_unavailable:
        if not args.model: raise ValueError('An explicit model/checkpoint is required')
        if args.max_wall_seconds <= 0:
            raise ValueError('Specify a positive --max-wall-seconds for model execution')
    directory = ROOT / 'runs/paper_core_v2' / args.name
    config = {'schema': 'paper_core_run_v2', 'backend': args.backend, 'is_language_model': is_model,
              'plan_lock_sha256': sha256(plan / 'experiment.lock.json'), 'pool': pool,
              'conditions': conditions, 'selected_request_ids': [r['request_id'] for r in requests],
              'cohort': args.cohort,
              'model': args.model, 'revision': args.revision, 'base_url': args.base_url,
              'max_questions': args.max_questions, 'max_input_tokens': args.max_input_tokens,
              'max_new_tokens': args.max_new_tokens, 'thinking': args.thinking,
              'max_wall_seconds': args.max_wall_seconds,
              'budget_scope': 'between-request launch limit; one in-flight request may exceed it',
              'preflight_status': 'unsupported_input' if native_unavailable else 'supported',
              'reviewer_type': 'AI', 'human_signature_required': False,
              'input_track': protocol['input_track']}
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / 'run_config.json'
    if config_path.exists() and strict_load(config_path) != config:
        raise ValueError('Run identity/configuration changed; use a new name')
    dump(config_path, config)
    if native_unavailable:
        dump(directory / 'preflight.json', {'status': 'not_evaluated', 'reason_code': 'INPUT_ADAPTER_NOT_PREPARED',
             'backend_initialized': False, 'model_calls': 0, 'accuracy': None})
        return directory
    response_path = directory / 'responses.jsonl'
    existing = unique(read_jsonl(response_path), 'request_id') if response_path.exists() else {}
    request_map = unique(requests, 'request_id')
    if set(existing) - set(request_map): raise ValueError('Resume file has unselected request IDs')
    for rid, row in existing.items():
        if row.get('prompt_sha256') != request_map[rid]['prompt_sha256']:
            raise ValueError('Resume prompt changed')
    if (directory / 'completion.json').exists():
        done = strict_load(directory / 'completion.json')
        if done['responses_sha256'] != sha256(response_path) or done['config_sha256'] != sha256(config_path):
            raise ValueError('Completed run changed')
        return directory
    backend, parser = (None, None) if not is_model else make_backend(args)
    start = time.monotonic()
    runtime_path = directory / 'runtime.json'
    if not runtime_path.exists():
        dump(runtime_path, {'created_at_utc': stamp(), 'backend': backend.metadata if backend else {'kind': 'deterministic_control'},
                            'AI_data_review_used': True, 'human_signatures_created': 0})
    exhausted = False
    with response_path.open('a', encoding='utf8') as stream:
        for request in requests:
            if request['request_id'] in existing: continue
            if args.max_wall_seconds > 0 and time.monotonic() - start >= args.max_wall_seconds:
                exhausted = True; break
            began = time.monotonic()
            prediction, error, raw, usage = None, None, None, {}
            try:
                if backend is not None:
                    raw, usage = backend(request['prompt'])
                    prediction = parser(raw)
                elif args.backend == 'geometry': prediction = solve(request['prompt'])
                else: prediction = constant(request['prompt'], args.backend == 'constant_contact')
                json.dumps(prediction, allow_nan=False)
                json.dumps(usage, allow_nan=False)
            except Exception as exception:
                prediction = None
                error = {'type': type(exception).__name__, 'message': str(exception)}
                raw = getattr(exception, 'raw_response', raw)
                usage = getattr(exception, 'usage', usage)
                try: json.dumps(usage, allow_nan=False)
                except (TypeError, ValueError): usage = {}
            response = {'request_id': request['request_id'], 'prompt_sha256': request['prompt_sha256'],
                        'prediction': prediction, 'error': error, 'raw_response': raw, 'usage': usage,
                        'elapsed_seconds': time.monotonic() - began, 'completed_at_utc': stamp()}
            stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n'); stream.flush()
            existing[request['request_id']] = response
    complete = len(existing) == len(requests)
    marker = {'completed_at_utc': stamp(), 'completed': complete,
              'selected_requests': len(requests), 'attempt_records': len(existing),
              'responses_sha256': sha256(response_path), 'config_sha256': sha256(config_path),
              'stop_reason': 'complete' if complete else 'launch_budget_exhausted' if exhausted else 'incomplete'}
    dump(directory / ('completion.json' if complete else 'progress.json'), marker)
    return directory


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, default=DEFAULT_OUT)
    p.add_argument('--name', required=True)
    p.add_argument('--backend', choices=BACKENDS, default='geometry')
    p.add_argument('--split', choices=('development', 'heldout'), default='development')
    p.add_argument('--cohort', choices=('full', 'diagnostic'), default='full')
    p.add_argument('--conditions', default='coordinates')
    p.add_argument('--max-questions', type=int, default=0)
    p.add_argument('--model'); p.add_argument('--revision'); p.add_argument('--base-url')
    p.add_argument('--max-input-tokens', type=int, default=4096)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--thinking', action='store_true')
    p.add_argument('--max-wall-seconds', type=float, default=0)
    return p


if __name__ == '__main__':
    print(run(parser().parse_args()))
