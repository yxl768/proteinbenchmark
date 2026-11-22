"""Gate inference using the existing HF backend and query-scoped centroid tools."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import time
from .io import ROOT, dump, load, read_jsonl, sha256, stamp
from .gating import DIRECTORY, SINGLE, payload_of, solve_prompt, execute_gate_tool, verified_lock
from .run import HFBackend, extract_json
from .tool_backend import ToolBackendError


class GateToolBackend:
    def __init__(self, model, mode):
        self.model, self.mode = model, mode
        self.metadata = {**model.metadata, 'mode': mode, 'maximum_model_calls': 3 if mode == 'agent' else 1,
                         'tools': ['measure_group_distance'], 'tool_scope': 'supplied query coordinates only'}
        if mode == 'agent':
            model.system_instruction = (
                'Return exactly one JSON object, then stop. Either answer in the requested schema or request a tool: '
                '{"action":"call_tool","tool":"measure_group_distance","arguments":{"groups":[[actual atom IDs],[actual atom IDs]]}}. '
                'Wait for the supplied tool result; do not simulate a tool response. No prose or markdown. '
                'At most three model calls, including invalid replies. Use actual groups from the input.'
            )

    def __call__(self, prompt):
        payload = payload_of(prompt)
        if payload['protocol'] != 'single' or 'coordinates' not in payload:
            raise ValueError('Tool arm supports single coordinate requests only')
        usage = {'input_tokens': 0, 'output_tokens': 0, 'model_calls': 0, 'tool_calls': 0,
                 'tool_trace': [], 'model_trace': [], 'gpu_peak_allocated_bytes': 0}
        if self.mode == 'fixed':
            arguments = {'groups': payload['groups']}
            result = execute_gate_tool(payload, 'measure_group_distance', arguments)
            usage['tool_trace'].append({'tool': 'measure_group_distance', 'arguments': arguments, 'result': result})
            usage['tool_calls'] = 1
            facts = {k: v for k,v in payload.items() if k != 'coordinates'}
            facts['distance_fact_angstrom'] = result['distance_angstrom']
            call_prompt = SINGLE+json.dumps(facts, separators=(',', ':'))
        else:
            call_prompt = prompt
        for index in range(1 if self.mode == 'fixed' else 3):
            usage['model_calls'] += 1
            try:
                raw, info = self.model(call_prompt)
            except Exception as error:
                raise ToolBackendError(str(error), usage) from error
            for key in ('input_tokens', 'output_tokens'):
                usage[key] += info.get(key, 0)
            usage['gpu_peak_allocated_bytes'] = max(usage['gpu_peak_allocated_bytes'], info.get('gpu_peak_allocated_bytes', 0))
            usage['model_trace'].append({'prompt_sha256': hashlib.sha256(call_prompt.encode()).hexdigest(), 'raw_response': raw, 'usage': info})
            try:
                output = extract_json(raw)
            except ValueError as error:
                if self.mode == 'agent' and index < 2:
                    call_prompt += '\nProtocol error: return exactly one JSON tool request or final answer; no prose.'
                    continue
                raise ToolBackendError(str(error), usage, raw) from error
            if output.get('action') != 'call_tool':
                return raw, usage
            if self.mode != 'agent' or index == 2:
                raise ToolBackendError('No final answer within model-call budget', usage, raw)
            try:
                result = execute_gate_tool(payload, output.get('tool'), output.get('arguments'))
            except ValueError as error:
                result = {'error': str(error)}
            trace = {'tool': output.get('tool'), 'arguments': output.get('arguments'), 'result': result}
            usage['tool_trace'].append(trace)
            usage['tool_calls'] = len(usage['tool_trace'])
            call_prompt += '\nAssistant tool request:\n'+raw+'\nVerified tool result:\n'+json.dumps(trace)+'\nReturn a final answer or another allowed tool request.'
        raise ToolBackendError('No final answer', usage)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['geometry', 'hf', 'hf_fixed_tools', 'hf_agent', 'prot2chat'], required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--model')
    p.add_argument('--prot2chat-root')
    p.add_argument('--request-set', default='experiments/gating_distance_dev_v1/request_set.lock.json')
    p.add_argument('--variants', default='all')
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--max-input-tokens', type=int, default=4096)
    p.add_argument('--max-questions', type=int, default=0)
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        p.error('Invalid run name')
    args.revision = None
    args.thinking = False
    lock_path = ROOT/args.request_set
    lock = load(lock_path)
    if lock.get('evaluation_authorized') is not True or lock.get('scope') != 'development_only':
        p.error('This runner only admits explicitly authorized development inputs')
    request_path = ROOT/lock['requests_path']
    if sha256(request_path) != lock['sha256']:
        raise ValueError('Input checksum mismatch')
    rows = read_jsonl(request_path)
    if args.variants != 'all':
        variants = set(args.variants.split(','))
        if not variants <= {r['variant'] for r in rows}:
            p.error('Unknown input variant')
        rows = [r for r in rows if r['variant'] in variants]
    if args.backend in ('hf_fixed_tools', 'hf_agent') and any(r['variant'] != 'coordinates' for r in rows):
        p.error('Tool arms must select --variants coordinates')
    if args.max_questions:
        import random
        questions = sorted({r['question_id'] for r in rows})
        random.Random(20261011).shuffle(questions)
        keep = set(questions[:args.max_questions])
        rows = [r for r in rows if r['question_id'] in keep]
    if not rows:
        raise ValueError('No selected requests')
    directory = ROOT/'runs/gating_v1'/args.name
    config = {**vars(args), 'selected_request_ids': [r['request_id'] for r in rows],
              'request_set_sha256': sha256(lock_path), 'temperature': 0, 'seed': 20261011,
              'runner_sha256': sha256(__file__)}
    config_path = directory/'run_config.json'
    if config_path.exists() and load(config_path) != config:
        raise ValueError('Run name/config conflict')
    dump(config_path, config)
    output = directory/'responses.jsonl'
    done = read_jsonl(output) if output.exists() else []
    previous = {r['request_id']: r for r in done}
    if len(previous) != len(done) or set(previous)-set(config['selected_request_ids']):
        raise ValueError('Invalid resume routing')
    for row in rows:
        if row['request_id'] in previous and previous[row['request_id']]['prompt_sha256'] != row['prompt_sha256']:
            raise ValueError('Resume prompt mismatch')
    pending = [r for r in rows if r['request_id'] not in previous]
    backend = None
    if pending and args.backend.startswith('hf'):
        backend = HFBackend(args)
        if args.backend != 'hf':
            backend = GateToolBackend(backend, 'fixed' if args.backend.endswith('fixed_tools') else 'agent')
    elif pending and args.backend == 'prot2chat':
        from .prot2chat_backend import Prot2ChatBackend
        backend = Prot2ChatBackend(args)
    if pending:
        dump(directory/'runtime.json', {'created_at_utc': stamp(), 'backend': backend.metadata if backend else {'type': 'deterministic_geometry_control'},
                                      'source_files': {n: sha256(ROOT/'conformation_grounding'/n) for n in ('gating.py', 'gating_run.py', 'run.py')}})
    with output.open('a', encoding='utf-8') as stream:
        for index, row in enumerate(pending, 1):
            start = time.perf_counter()
            raw, prediction, error, usage = None, None, None, {}
            try:
                if backend:
                    if args.backend == 'prot2chat':
                        raw, usage = backend(row['prompt'], transport=row.get('transport'))
                    else:
                        raw, usage = backend(row['prompt'])
                    prediction = extract_json(raw)
                else:
                    prediction = solve_prompt(row['prompt'])
            except Exception as exc:
                raw = getattr(exc, 'raw_response', raw)
                usage = getattr(exc, 'usage', usage)
                error = {'type': type(exc).__name__, 'message': str(exc)}
            record = {'request_id': row['request_id'], 'prompt_sha256': row['prompt_sha256'], 'prediction': prediction,
                      'raw_response': raw, 'usage': usage, 'error': error, 'elapsed_seconds': time.perf_counter()-start,
                      'completed_at_utc': stamp()}
            stream.write(json.dumps(record, allow_nan=False)+'\n')
            stream.flush()
            print(f'{index}/{len(pending)} {row["variant"]} {row["state"]} error={error}', flush=True)
    from .gating_evaluate import evaluate
    evaluate(directory)


if __name__ == '__main__':
    main()
