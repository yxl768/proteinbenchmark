"""Audit frozen 27B first inputs or exercise scripted Agent tool contexts on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import jinja2
import tokenizers

from conformation_grounding.io import ROOT, dump, load, sha256
from conformation_grounding.prompts import SINGLE_INSTRUCTION, parse_payload
from conformation_grounding.run import extract_json
from conformation_grounding.tool_backend import STRICT_SYSTEM, ToolBackend, ToolBackendError
from conformation_grounding.week3_strong_20261029 import digest, name_for, replay_tool_backend, verify_development


class FirstInputCaptured(Exception):
    pass


class CaptureInput:
    metadata = {}
    system_instruction = None

    def __call__(self, prompt):
        self.prompt = prompt
        raise FirstInputCaptured  # Stop at the model boundary without returning any answer.


def first_input(row, mode):
    if mode == 'hf':
        return row['prompt'], '', []
    capture = CaptureInput()
    is_agent = mode == 'hf_agent'
    adapter = ToolBackend(capture, extract_json, 'agent' if is_agent else 'fixed',
                          protocol='strict_json_v2' if is_agent else 'legacy')
    try:
        adapter(row['prompt'])
    except ToolBackendError as exc:
        if not isinstance(exc.__cause__, FirstInputCaptured) or exc.usage['model_calls'] != 0:
            raise
        trace = exc.usage['tool_trace']
    else:
        raise ValueError('Adapter did not stop before inference')
    if is_agent:
        if capture.system_instruction != STRICT_SYSTEM or trace:
            raise ValueError('Agent first-round context differs')
    else:
        payload = parse_payload(row['prompt'])
        atoms = payload['query_atoms']
        distance = math.dist(*(payload['coordinates'][atom] for atom in atoms))
        if (len(trace) != 1 or trace[0]['tool'] != 'measure_distance' or
            trace[0]['arguments'] != {'atom_pair': atoms} or trace[0]['result']['atom_pair'] != atoms or
            not math.isclose(trace[0]['result']['distance_angstrom'], distance, rel_tol=0, abs_tol=1e-12)):
            raise ValueError('Fixed tool result differs from coordinate distance')
    return capture.prompt, capture.system_instruction or '', trace


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


PACKET = ROOT / 'deliverables/week3_strong_20261029'


def tokenizer_and_template(packet):
    model = ROOT / 'resources/qwen35_27b_20261027'
    expected = load(packet / 'checkpoint_expected.json')['files']
    for name in ('tokenizer.json', 'chat_template.jinja'):
        if sha256(model / name) != expected[name]['sha256']:
            raise ValueError('Frozen tokenizer or template changed')
    tokenizer = tokenizers.Tokenizer.from_file(str(model / 'tokenizer.json'))
    template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        (model / 'chat_template.jinja').read_text(encoding='utf-8'))
    return tokenizer, template


def token_audit(rid, prompt, system, tokenizer, template):
    messages = []
    if system:
        messages.append({'role': 'system', 'content': [{'type': 'text', 'text': system}]})
    messages.append({'role': 'user', 'content': [{'type': 'text', 'text': prompt}]})
    rendered = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    return {'request_id': rid, 'input_tokens': len(ids), 'input_ids_sha256': digest(ids),
            'prompt_sha256': text_hash(prompt), 'system_instruction_sha256': text_hash(system), 'truncation': False}


def run():
    packet = PACKET
    spec, rows = verify_development(packet)
    tokenizer, template = tokenizer_and_template(packet)
    baseline_file = ROOT / 'review/week3_full_20261029/strong_cpu_preflight.json'
    baseline = load(baseline_file)
    if baseline['packet_lock_sha256'] != sha256(packet / 'packet.lock.json'):
        raise ValueError('Reference preflight belongs to a different packet')
    plain = {item['request_id']: item for item in baseline['token_audits']}
    if len(plain) != 456 or set(plain) != set(rows):
        raise ValueError('Reference plain input inventory differs')
    report = {}
    tool_inputs = {}
    for mode in ('hf', 'hf_fixed_tools', 'hf_agent'):
        selected = spec['runs'][name_for(mode)]['request_ids']
        records = []
        for rid in selected:
            prompt, system, trace = first_input(rows[rid], mode)
            audit = token_audit(rid, prompt, system, tokenizer, template)
            if mode == 'hf' and audit != plain[rid]:
                raise ValueError('Plain input differs from original preflight: ' + rid)
            if not 0 < audit['input_tokens'] <= spec['max_input_tokens']:
                raise ValueError('First model input exceeds the frozen window: ' + rid)
            records.append({**audit, 'cpu_tool_events_before_model': len(trace)})
        report[mode] = {'requests': len(records), 'min_tokens': min(r['input_tokens'] for r in records),
                        'max_tokens': max(r['input_tokens'] for r in records), 'records_sha256': digest(records),
                        'cpu_tool_events_before_model': sum(r['cpu_tool_events_before_model'] for r in records)}
        if mode != 'hf':
            tool_inputs[mode] = records
    return {'schema': 'week3_27b_first_input_audit_v1', 'packet_lock_sha256': sha256(packet / 'packet.lock.json'),
            'plain_reference_sha256': sha256(baseline_file), 'plain_reference_matches': len(plain),
            'tokenizers': tokenizers.__version__, 'jinja2': jinja2.__version__, 'context_limit': spec['max_input_tokens'],
            'modes': report, 'model_responses_generated': 0, 'subsequent_agent_rounds': 'require real model replies',
            'tool_first_input_records': tool_inputs}


class ScriptedInterface:
    metadata = {}
    system_instruction = None

    def __init__(self, replies):
        self.replies = replies
        self.prompts = []

    def __call__(self, prompt):
        if self.system_instruction != STRICT_SYSTEM:
            raise ValueError('Agent system instruction missing or changed')
        index = len(self.prompts)
        self.prompts.append(prompt)
        if index == len(self.replies):
            raise FirstInputCaptured  # Save the final input, without supplying a model answer.
        return self.replies[index], {}


def scripted_session(row, retry):
    payload = parse_payload(row['prompt'])
    atoms = payload['query_atoms']
    def action(tool, arguments):
        return json.dumps({'action': 'call_tool', 'tool': tool, 'arguments': arguments}, separators=(',', ':'))
    script = ['{' if retry else action('get_atom', {'atom': atoms[0]}), action('measure_distance', {'atom_pair': atoms})]
    interface = ScriptedInterface(script)
    adapter = ToolBackend(interface, extract_json, 'agent', max_rounds=3, protocol='strict_json_v2')
    try:
        adapter(row['prompt'])
    except ToolBackendError as exc:
        if not isinstance(exc.__cause__, FirstInputCaptured):
            raise
        usage = exc.usage
    else:
        raise ValueError('Adapter ended before capturing round three')
    if (len(interface.prompts) != 3 or usage['model_calls'] != 2 or
            [m['raw_response'] for m in usage['model_trace']] != script or
            ['protocol_error' in m for m in usage['model_trace']] != [retry, False]):
        raise ValueError('Unexpected round accounting for the scripted adapter')
    events = usage['tool_trace']
    if [e['tool'] for e in events] != (['measure_distance'] if retry else ['get_atom', 'measure_distance']):
        raise ValueError('Unexpected tool trace')
    if retry:
        if '\nProtocol error:' not in interface.prompts[1][len(interface.prompts[0]):]:
            raise ValueError('Invalid JSON did not lead to a corrective instruction')
    elif (events[0]['arguments'] != {'atom': atoms[0]} or
            events[0]['result'] != {'atom': atoms[0], 'coordinate_angstrom': payload['coordinates'][atoms[0]]}):
        raise ValueError('First tool did not return its requested coordinate')
    measured = events[-1]
    reference = math.dist(*(payload['coordinates'][atom] for atom in atoms))
    if (measured['arguments'] != {'atom_pair': atoms} or measured['result']['atom_pair'] != atoms or not math.isclose(
            measured['result']['distance_angstrom'], reference, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('Distance does not match the supplied coordinates')
    for index, event in enumerate(events, start=int(retry)):
        prior, following = interface.prompts[index:index+2]
        appended = '\nAssistant tool request:\n' + script[index] + '\nVerified tool result:\n' + json.dumps(event)
        if not following.startswith(prior + appended):
            raise ValueError('Next round does not carry the actual tool request and result')
    return interface.prompts, events


def run_scripted_rounds():
    spec, rows = verify_development(PACKET)
    for name in ('tool_backend.py', 'run.py', 'prompts.py'):
        rel = 'conformation_grounding/' + name
        if sha256(ROOT / rel) != spec['files'][rel]:
            raise ValueError('Live tool implementation differs from the frozen packet')
    tokenizer, template = tokenizer_and_template(PACKET)
    reference_path = ROOT / 'review/week3_full_20261029/strong_first_inputs_20261104.json'
    first = load(reference_path)
    lock_hash = sha256(PACKET / 'packet.lock.json')
    selected = spec['runs'][name_for('hf_agent')]['request_ids']
    refs = {r['request_id']: r for r in first['tool_first_input_records']['hf_agent']}
    if first['packet_lock_sha256'] != lock_hash or set(selected) != set(refs) or len(selected) != 48:
        raise ValueError('Expected the frozen 48 coordinate requests')
    scenarios = {}
    for name, retry in (('get_atom_then_measure_distance', False), ('invalid_JSON_then_measure_distance', True)):
        rounds, calls = [], 0
        for rid in selected:
            prompts, events = scripted_session(rows[rid], retry)
            audits = [token_audit(rid, p, STRICT_SYSTEM, tokenizer, template) for p in prompts]
            if audits[0] != {k: v for k, v in refs[rid].items() if k != 'cpu_tool_events_before_model'}:
                raise ValueError('First call does not match the previous real-tokenizer preflight')
            if any(not 0 < a['input_tokens'] <= spec['max_input_tokens'] for a in audits):
                raise ValueError('Scripted context overflow')
            calls += len(events)
            rounds.append(audits)
        scenarios[name] = {'sessions': len(rounds), 'checked_input_contexts': sum(map(len, rounds)),
            'actual_CPU_tool_calls': calls, 'deliberate_format_retries': len(selected) if retry else 0,
            'max_input_tokens_per_round': [max(session[i]['input_tokens'] for session in rounds) for i in range(3)],
            'ordered_context_audits_sha256': digest(rounds)}
    return {'schema': 'week3_27b_scripted_adapter_rounds_v1', 'packet_lock_sha256': lock_hash,
            'first_input_reference_sha256': sha256(reference_path), 'tokenizers': tokenizers.__version__,
            'jinja2': jinja2.__version__, 'context_limit': spec['max_input_tokens'], 'scenarios': scenarios,
            'new_LM_calls': 0, 'model_answers': 0, 'geometry_accuracy': None, 'uploaded_bytes': 0,
            'scope': 'Two prescribed paths on the frozen Agent interface; final context observed before generation. Real model tool selection and coverage require inference.'}


def run_matched_tools():
    """Join the 27B tool inputs to genuine archived 9B decisions and evaluator-only targets."""
    from collections import Counter
    from conformation_grounding.evaluate import score
    from evaluation.week3_paired_controls import read_experiment, pair_groups

    spec, rows = verify_development(PACKET)
    old_rows, targets, units, runs, hashes = read_experiment()
    selected = spec['runs'][name_for('hf_fixed_tools')]['request_ids']
    if (len(selected) != 48 or selected != spec['runs'][name_for('hf_agent')]['request_ids']
            or set(selected) != set(runs['hf_fixed_tools']) or set(selected) != set(runs['hf_agent'])
            or set(rows) != set(old_rows) or len(rows) != 456):
        raise ValueError('The three configurations do not share the frozen coordinate subset')
    for name in ('tool_backend.py', 'prompts.py', 'run.py'):
        file = 'conformation_grounding/' + name
        if sha256(ROOT / file) != spec['files'][file]:
            raise ValueError('Live tool implementation differs from the packet')
    first_path = ROOT / 'review/week3_full_20261029/strong_first_inputs_20261104.json'
    first = load(first_path)
    lock = sha256(PACKET / 'packet.lock.json')
    if first['packet_lock_sha256'] != lock:
        raise ValueError('First-input reference belongs to another packet')
    refs = {m: {r['request_id']: r for r in records} for m, records in first['tool_first_input_records'].items()}
    tokenizer, template = tokenizer_and_template(PACKET)
    groups = pair_groups(units, targets)
    out = []
    decisions = Counter()
    distance_deltas = []
    for rid in selected:
        row, target = rows[rid], targets[rid]
        if (row['condition'] != 'coordinates' or row['prompt'] != old_rows[rid]['prompt']
                or target['prompt_sha256'] != text_hash(row['prompt'])):
            raise ValueError('Changed coordinate input: ' + rid)
        fact = None
        for mode in ('hf_fixed_tools', 'hf_agent'):
            prompt, system, trace = first_input(row, mode)
            audit = token_audit(rid, prompt, system, tokenizer, template)
            if {**audit, 'cpu_tool_events_before_model': len(trace)} != refs[mode][rid]:
                raise ValueError('First model-call context differs: ' + rid)
            reply = runs[mode][rid]
            usage = reply['usage']
            if reply['error'] is not None or usage['tool_calls'] != len(usage['tool_trace']):
                raise ValueError('Historical request failed or its tool count differs')
            if mode == 'hf_fixed_tools':
                fact, archived = trace[0], usage['tool_trace']
                if (len(archived) != 1 or usage['model_calls'] != 1 or fact['tool'] != archived[0]['tool']
                        or fact['arguments'] != archived[0]['arguments']
                        or fact['result']['atom_pair'] != archived[0]['result']['atom_pair']
                        or set(fact['result']['atom_pair']) != set(target['atom_pair'])
                        or not math.isclose(fact['result']['distance_angstrom'], archived[0]['result']['distance_angstrom'],
                                            rel_tol=0, abs_tol=1e-12)
                        or not math.isclose(fact['result']['distance_angstrom'], target['distance_angstrom'],
                                            rel_tol=0, abs_tol=1e-12)):
                    raise ValueError('Fixed tool does not match the recorded measurement/target: ' + rid)
                capture = CaptureInput()
                adapter = replay_tool_backend(capture, 'fixed', 'legacy', archived)
                try:
                    adapter(row['prompt'])
                except ToolBackendError as exc:
                    if (not isinstance(exc.__cause__, FirstInputCaptured) or exc.usage['model_calls'] != 0
                            or digest(exc.usage['tool_trace']) != digest(archived)):
                        raise ValueError('Historical distance cannot be replayed: ' + rid) from exc
                else:
                    raise ValueError('Replay must stop without generating an answer')
                payload = parse_payload(row['prompt'])
                facts = {k:v for k,v in payload.items() if k != 'coordinates'}
                facts['distance_fact'] = archived[0]['result']
                if capture.prompt != SINGLE_INSTRUCTION + json.dumps(facts, separators=(',', ':')):
                    raise ValueError('Fixed prompt does not preserve the archived distance: ' + rid)
                historical_audit = token_audit(rid, capture.prompt, '', tokenizer, template)
                historical_distance = archived[0]['result']['distance_angstrom']
                distance_deltas.append(abs(fact['result']['distance_angstrom'] - historical_distance))
            else:
                # This accepted 9B archive contains direct final JSON on the first round throughout.
                # Fail if evidence differs; never apply this assumption to 27B.
                events = usage['model_trace']
                if (len(events) != 1 or usage['model_calls'] != 1 or events[0]['round'] != 1
                        or events[0]['prompt_sha256'] != audit['prompt_sha256']
                        or events[0]['raw_response'] != reply['raw_response'] or usage['tool_trace']
                        or extract_json(events[0]['raw_response']).get('action') == 'call_tool'):
                    raise ValueError('The archived 9B Agent decision cannot be classified as direct final: ' + rid)
                decisions['direct_final_without_tool'] += 1
        grades = {}
        for mode in ('hf', 'hf_fixed_tools', 'hf_agent'):
            reply = runs[mode][rid]
            s = score(None if reply['error'] else reply['prediction'], target, .5)
            grades[mode] = {'label_correct': s['correct'], 'label_and_evidence_correct': s['evidence_correct'],
                            'raw_response_sha256': text_hash(reply['raw_response'])}
        out.append({'request_id': rid, 'question_id': row['question_id'], 'pair_id': row['pair_id'],
                    'state': row['state'], 'question_type': groups[row['question_id']], 'base_prompt_sha256': row['prompt_sha256'],
                    'fixed_tool_pre_generation_event': fact,
                    'fixed_27B_first_input_ids_sha256': refs['hf_fixed_tools'][rid]['input_ids_sha256'],
                    'observed_9B_fixed_distance_angstrom': historical_distance,
                    'reconstructed_prompt_with_observed_distance_sha256': historical_audit['prompt_sha256'],
                    'reconstructed_27B_token_ids_sha256_with_observed_distance': historical_audit['input_ids_sha256'],
                    'agent_27B_first_input_ids_sha256': refs['hf_agent'][rid]['input_ids_sha256'],
                    'observed_9B_agent': {'decision': 'direct_final_without_tool',
                        'first_round_prompt_sha256': events[0]['prompt_sha256'], 'actual_tool_events': []},
                    'observed_9B_grades': grades})

    graded = {r['request_id']: r['observed_9B_grades'] for r in out}
    paired = {}
    for mode in ('hf_fixed_tools', 'hf_agent'):
        counts = Counter()
        for unit in units.values():
            ids = (unit['coordinates', 'A'], unit['coordinates', 'B'])
            direct, comparator = (all(graded[r][m]['label_correct'] for r in ids) for m in ('hf', mode))
            counts[{(True, True): 'both_correct', (False, True): 'only_tool_configuration_correct',
                    (True, False): 'only_plain_correct', (False, False): 'neither_correct'}[direct, comparator]] += 1
        paired[mode] = {k: counts[k] for k in ('both_correct', 'only_tool_configuration_correct',
                                               'only_plain_correct', 'neither_correct')}
    return {'schema': 'week3_matched_tool_inputs_and_observed_9B_v2', 'pool': 'main_development',
            'strong_packet_lock_sha256': lock, 'first_input_reference_sha256': sha256(first_path),
            'archive_9B_response_sha256': hashes, 'state_requests': len(out), 'paired_questions': len(units),
            'protein_pairs': len({r['pair_id'] for r in out}), 'verified_fixed_measurements_before_model': len(out),
            'archived_fixed_measurements_replayed_exactly': len(distance_deltas),
            'different_distance_spellings_on_local_recompute': sum(d > 0 for d in distance_deltas),
            'max_abs_distance_difference_angstrom': max(distance_deltas),
            'observed_9B_agent_decisions': dict(decisions), 'observed_9B_pairwise_vs_plain': paired,
            'new_language_model_calls': 0, 'model_27B_generated_here': False, 'model_27B_accuracy': None,
            'model_27B_agent_decisions_or_tool_calls': None, 'records': out}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--scripted-rounds', action='store_true')
    modes.add_argument('--matched-tools', action='store_true')
    args = parser.parse_args()
    result = run_matched_tools() if args.matched_tools else run_scripted_rounds() if args.scripted_rounds else run()
    if args.output.exists() and load(args.output) != result:
        raise ValueError('Use a different output path to retain the earlier audit')
    dump(args.output, result)
    print(result.get('observed_9B_pairwise_vs_plain') or result.get('scenarios') or result['modes'])
