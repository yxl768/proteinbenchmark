"""Scope-aware scoring: unavailable truth and unrun experiments never become zero."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .evaluate import score as score_contact
from .io import ROOT, dump, read_jsonl, sha256, stamp
from .paper_protocol import CONTACT_TIER, POCKET_TIER, contained, strict_load, unique, verify_plan


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def unscored(status, reason, eligible=0):
    return {'status': status, 'reason_code': reason, 'eligible_questions': eligible,
            'accuracy': None, 'pair_acc_micro': None, 'pair_acc_macro_protein': None,
            'pair_acc_macro_group': None, 'pair_acc_ci95': None,
            'technical_failure_rate': None, 'abstain_rate': None,
            'evidence_pair_acc_macro_protein': None}


def score_case(prediction, case, tolerance=.5):
    """Numeric validation for auxiliary geometry; never use an LLM as truth judge."""
    result = {'correct': False, 'evidence_correct': False, 'technical_failure': False, 'abstain': False}
    if (not isinstance(prediction, dict) or not isinstance(prediction.get('abstain'), bool)
            or not finite_number(prediction.get('confidence')) or not 0 <= prediction['confidence'] <= 1):
        result['technical_failure'] = True
        return result
    if prediction['abstain']:
        result['abstain'] = True
        return result
    evidence = prediction.get('evidence')
    if not isinstance(evidence, dict):
        result['technical_failure'] = True
        return result
    fields = ('distance_A_angstrom', 'distance_B_angstrom')
    if not all(finite_number(evidence.get(k)) for k in fields):
        result['technical_failure'] = True
        return result
    if prediction.get('change') not in {'gained', 'lost', 'retained', 'absent', 'increased', 'decreased', 'stable'}:
        result['technical_failure'] = True
        return result
    if case['task'] == 'interface':
        cutoff = 8.0 if case['metric'] == 'CA' else 4.5
        implied = {(False, True): 'gained', (True, False): 'lost', (True, True): 'retained', (False, False): 'absent'}[
            (evidence[fields[0]] < cutoff, evidence[fields[1]] < cutoff)]
    else:
        delta = evidence[fields[1]] - evidence[fields[0]]
        implied = 'stable' if abs(delta) <= .5 else 'increased' if delta > 0 else 'decreased'
    label_ok = prediction['change'] == case['label'] == implied
    numeric_ok = all(abs(evidence[key] - case['distances_angstrom'][state]) <= tolerance
                     for key, state in zip(fields, ('A', 'B')))
    result.update(correct=label_ok and numeric_ok, evidence_correct=label_ok and numeric_ok)
    return result


def group_statistics(paired, field='correct'):
    """Equal-weight proteins; resample blocks joined by homology OR dependencies."""
    if not paired:
        return {'micro': None, 'macro_protein': None, 'macro_group': None, 'ci95': None,
                'proteins': 0, 'statistical_blocks': 0, 'ci_status': 'NO_EVALUABLE_UNITS'}
    per_pair = defaultdict(list)
    metadata = {}
    for row in paired:
        per_pair[row['pair_id']].append(float(row[field])); metadata[row['pair_id']] = row
    parent = {pid: pid for pid in per_pair}
    def find(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]; pid = parent[pid]
        return pid
    seen = {}
    for pid, row in metadata.items():
        for name in ('homology_component_id', 'dependency_group_id'):
            key = (name, row[name])
            if key in seen: parent[find(pid)] = find(seen[key])
            else: seen[key] = pid
    blocks = defaultdict(list)
    means = {pid: sum(values) / len(values) for pid, values in per_pair.items()}
    for pid, mean in means.items(): blocks[find(pid)].append(mean)
    block_means = np.array([np.mean(values) for _, values in sorted(blocks.items())], dtype=float)
    ci = None
    if len(block_means) >= 2:
        rng = np.random.default_rng(20261026)
        boot = block_means[rng.integers(0, len(block_means), size=(2000, len(block_means)))].mean(axis=1)
        ci = np.quantile(boot, [.025, .975]).tolist()
    return {'micro': sum(float(r[field]) for r in paired) / len(paired),
            'macro_protein': sum(means.values()) / len(means), 'macro_group': float(np.mean(block_means)),
            'ci95': ci, 'proteins': len(per_pair), 'statistical_blocks': len(block_means),
            'ci_status': 'CLUSTER_BOOTSTRAP_ESTIMATE' if ci is not None else 'INSUFFICIENT_RESAMPLING_GROUPS'}


def summarize(targets, responses, complete, diagnostic=False):
    target_map = unique(targets, 'request_id')
    response_map = unique(responses, 'request_id')
    if set(response_map) - set(target_map): raise ValueError('Unknown/unselected response ID')
    if not targets: return unscored('not_evaluated', 'NO_ELIGIBLE_CASES')
    if not responses: return unscored('not_run', 'NO_ATTEMPT_RECORDS', len({r['question_id'] for r in targets}))
    if complete and set(response_map) != set(target_map):
        raise ValueError('Completion claimed without attempt/error records for every selected request')
    scored = []
    for target in targets:
        response = response_map.get(target['request_id'])
        if response and response.get('prompt_sha256') != target['prompt_sha256']:
            raise ValueError('Response belongs to a different prompt')
        prediction = response.get('prediction') if response and not response.get('error') else None
        result = score_contact(prediction, target, .5)
        if response is None: result['technical_failure'] = False
        scored.append({**target, **result, 'attempt_status': 'recorded' if response else 'not_attempted'})
    grouped = defaultdict(list)
    for row in scored: grouped[row['question_id']].append(row)
    paired = []
    for qid, rows in grouped.items():
        sample = rows[0]
        expected_states = {'A', 'B'} if sample['protocol'] == 'single' else {sample['state']}
        if {r['state'] for r in rows} != expected_states or len(rows) != len(expected_states):
            raise ValueError('Incomplete A/B unit in the frozen selected cohort')
        paired.append({**{k: sample[k] for k in ('question_id', 'pair_id', 'homology_component_id', 'dependency_group_id')},
                       'correct': all(r['correct'] for r in rows),
                       'evidence_correct': all(r['evidence_correct'] for r in rows),
                       'changed': (rows[0].get('answer') != rows[1].get('answer')) if sample['protocol'] == 'single'
                                  else sample['change'] in {'gained', 'lost'},
                       'reference_changed': rows[0].get('reference_answer') != rows[-1].get('reference_answer')})
    metrics = group_statistics(paired)
    evidence = group_statistics(paired, 'evidence_correct')
    finished = complete and len(response_map) == len(target_map)
    result = {'status': 'completed' if finished else 'incomplete', 'reason_code': None if finished else 'RUN_INCOMPLETE',
              'eligible_questions': len(grouped), 'scheduled_requests': len(targets), 'attempt_records': len(responses),
              'missing_attempt_records': len(targets) - len(responses),
              'denominator': 'all frozen scheduled A/B units; explicit technical failures count as incorrect',
              'accuracy': metrics['macro_group'] if finished and not diagnostic else None,
              'pair_acc_micro': metrics['micro'] if finished and not diagnostic else None,
              'pair_acc_macro_protein': metrics['macro_protein'] if finished and not diagnostic else None,
              'pair_acc_macro_group': metrics['macro_group'] if finished and not diagnostic else None,
              'pair_acc_ci95': metrics['ci95'] if finished and not diagnostic else None,
              'evidence_pair_acc_macro_protein': evidence['macro_protein'] if finished and not diagnostic else None,
              'technical_failure_rate': sum(r['technical_failure'] for r in scored) / len(scored) if finished else None,
              'abstain_rate': sum(r['abstain'] for r in scored) / len(scored) if finished else None,
              'technical_failure_count': sum(r['technical_failure'] for r in scored),
              'abstain_count': sum(r['abstain'] for r in scored),
              'protein_pairs': metrics['proteins'], 'statistical_blocks': metrics['statistical_blocks'],
              'ci_status': metrics['ci_status'],
              'changed_pair_acc': group_statistics([r for r in paired if r['changed']])['macro_protein'] if finished and not diagnostic else None,
              'stable_pair_acc': group_statistics([r for r in paired if not r['changed']])['macro_protein'] if finished and not diagnostic else None,
              'refusal_protocol_accuracy': metrics['macro_protein'] if finished and diagnostic else None,
              'measurement_scope': 'evidence-insufficiency diagnostic' if diagnostic else 'deposited-coordinate contact',
              'provisional_fixed_denominator_accuracy': metrics['macro_protein'] if not finished else None,
              'eligible_for_primary_result_table': finished and not diagnostic}
    return result


def auxiliary_report(cases, responses, completed=False, input_supported=True):
    if not input_supported:
        if responses: raise ValueError('Unsupported-input status cannot be applied after receiving predictions')
        return unscored('not_evaluated', 'INPUT_ADAPTER_NOT_PREPARED', len(cases))
    if not cases:
        return unscored('not_evaluated', 'NO_ELIGIBLE_CASES')
    case_map = unique(cases, 'question_id'); response_map = unique(responses, 'question_id')
    if set(response_map) - set(case_map): raise ValueError('Unexpected auxiliary question')
    if not responses: return unscored('not_run', 'NO_ATTEMPT_RECORDS', len(cases))
    if completed and set(response_map) != set(case_map): raise ValueError('Auxiliary run completion is incomplete')
    rows = []
    for case in cases:
        response = response_map.get(case['question_id'])
        prediction = response.get('prediction') if response and not response.get('error') else None
        result = score_case(prediction, case)
        if response is None: result['technical_failure'] = False
        rows.append({**case, **result})
    metrics = group_statistics(rows)
    result = unscored('completed' if completed else 'incomplete', None if completed else 'RUN_INCOMPLETE', len(cases))
    result.update(accuracy=metrics['macro_protein'] if completed else None,
                  technical_failure_rate=sum(r['technical_failure'] for r in rows) / len(rows) if completed else None,
                  abstain_rate=sum(r['abstain'] for r in rows) / len(rows) if completed else None,
                  provisional_fixed_denominator_accuracy=metrics['macro_protein'] if not completed else None,
                  protein_pairs=metrics['proteins'], statistical_blocks=metrics['statistical_blocks'],
                  inference_scope='auxiliary descriptive only', eligible_for_primary_result_table=False,
                  broad_cross_family_claim_supported=False)
    return result


def display(value):
    return '—' if value is None else f'{value:.2%}'


def consistency_report(targets, responses, completed):
    by_key = {(t['question_id'], t['condition'], t['state']): t for t in targets}
    observed = unique(responses, 'request_id')
    result = {}
    for condition in ('se3', 'renumber', 'anonymized', 'structure_replaced', 'dual_swapped'):
        matches = []
        for target in targets:
            if target['condition'] != condition: continue
            state = {'A': 'B', 'B': 'A'}.get(target['state'], target['state']) if condition == 'structure_replaced' else target['state']
            reference = by_key.get((target['question_id'], 'dual' if condition == 'dual_swapped' else 'coordinates',
                                    'AB' if condition == 'dual_swapped' else state))
            if reference: matches.append((reference, target))
        if not matches or not completed:
            result[condition] = {'status': 'not_evaluated' if not matches else 'incomplete',
                                 'reason_code': 'REFERENCE_CONDITION_NOT_PLANNED' if not matches else 'RUN_INCOMPLETE',
                                 'matched_requests': len(matches), 'answer_consistency': None,
                                 'both_correct_macro_protein': None}
            continue
        indicators, joint = [], []
        for reference, target in matches:
            ra, rb = observed.get(reference['request_id']), observed.get(target['request_id'])
            pa = ra.get('prediction') if ra and not ra.get('error') else None
            pb = rb.get('prediction') if rb and not rb.get('error') else None
            sa, sb = score_contact(pa, reference, .5), score_contact(pb, target, .5)
            valid = not (sa['technical_failure'] or sb['technical_failure'] or sa['abstain'] or sb['abstain'])
            if condition == 'dual_swapped':
                reverse = {'gained': 'lost', 'lost': 'gained', 'retained': 'retained', 'absent': 'absent'}
                agrees = valid and pa['answer_A'] == pb['answer_B'] and pa['answer_B'] == pb['answer_A'] and reverse[pa['change']] == pb['change']
            else: agrees = valid and pa['answer'] == pb['answer']
            indicators.append(bool(agrees))
            joint.append({**{k: target[k] for k in ('pair_id', 'homology_component_id', 'dependency_group_id')},
                          'correct': sa['correct'] and sb['correct']})
        result[condition] = {'status': 'completed', 'reason_code': None,
                             'matched_requests': len(matches), 'answer_consistency': sum(indicators) / len(indicators),
                             'both_correct_macro_protein': group_statistics(joint)['macro_protein']}
    return result


def render_report(report):
    lines = ['# 后续实验状态与计分', '',
             '未评估、未运行与已完成的零分分别显示；辅助任务不并入接触主分数。', '',
             '| 任务/条件 | 状态 | 计分值 | 原因 |', '|---|---|---:|---|']
    names = {'not_evaluated': '未评估', 'not_run': '未运行', 'incomplete': '运行未完成', 'completed': '已完成'}
    for name, value in report['results'].items():
        metric = value.get('refusal_protocol_accuracy') if value.get('measurement_scope') == 'evidence-insufficiency diagnostic' else value.get('accuracy')
        lines.append(f"| {name} | {names[value['status']]} | {display(metric)} | {value.get('reason_code') or ''} |")
    lines += ['', 'sequence_only / missing_atom 的计分值为证据不足时的拒答协议正确率，几何PairAcc保持空值。',
              'not_evaluated / not_run 的准确率为JSON null；真实完成且全错的结果保留0。',
              '固定工具/几何程序是确定性对照，其成绩不能写成模型内部三维能力。', '']
    return '\n'.join(lines)


def evaluate(plan, run=None, output=None):
    plan = Path(plan).resolve(); verify_plan(plan)
    protocol = strict_load(plan / 'protocol.json')
    registry = strict_load(plan / 'task_registry.json')
    results = {}
    for row in registry:
        if row['tier'] == POCKET_TIER:
            results[POCKET_TIER] = unscored('not_evaluated', 'NO_VALIDATED_GROUND_TRUTH')
            results[POCKET_TIER]['quarantined_protocols'] = row['quarantined_protocols']
        elif row['tier'] != CONTACT_TIER:
            count = sum(v['questions'] for k, v in row['by_pool'].items() if k != 'quarantine')
            results[row['tier']] = unscored('not_run', 'AUXILIARY_ADAPTER_OR_RUN_PENDING', count)
            results[row['tier']]['available_by_pool'] = row['by_pool']
    provenance = {'run': None, 'is_language_model': None}; consistency = {}
    if run is None:
        for condition in protocol['conditions']:
            results['contact/' + condition] = unscored('not_run', 'NO_RUN', protocol['main_questions'])
    else:
        run = Path(run).resolve(); config = strict_load(run / 'run_config.json')
        if config['plan_lock_sha256'] != sha256(plan / 'experiment.lock.json'):
            raise ValueError('Run refers to a different reviewed experiment plan')
        requests = unique(read_jsonl(plan / 'contact_requests.jsonl'), 'request_id')
        all_targets = unique(read_jsonl(plan / 'contact_targets_evaluator_only.jsonl'), 'request_id')
        selected = config['selected_request_ids']
        if len(selected) != len(set(selected)) or set(selected) - set(requests): raise ValueError('Invalid run cohort')
        targets = [all_targets[rid] for rid in selected]
        responses = read_jsonl(run / 'responses.jsonl') if (run / 'responses.jsonl').exists() else []
        response_map = unique(responses, 'request_id')
        if set(response_map) - set(selected): raise ValueError('Unexpected responses outside frozen cohort')
        completed = False
        if (run / 'completion.json').exists():
            completion = strict_load(run / 'completion.json')
            if completion['config_sha256'] != sha256(run / 'run_config.json'):
                raise ValueError('Completed run configuration changed')
            if completion['responses_sha256'] != sha256(run / 'responses.jsonl'):
                raise ValueError('Completed response file changed')
            completed = completion['completed']
        unsupported = config.get('preflight_status') == 'unsupported_input'
        if unsupported and responses: raise ValueError('Unsupported input cannot hide attempted outputs')
        if len({r['pool'] for r in targets}) > 1: raise ValueError('Development and heldout cannot be pooled')
        for condition in config['conditions']:
            ts = [t for t in targets if t['condition'] == condition]
            rs = [response_map[t['request_id']] for t in ts if t['request_id'] in response_map]
            results['contact/' + condition] = unscored('not_evaluated', 'INPUT_ADAPTER_NOT_PREPARED', len({t['question_id'] for t in ts})) if unsupported else summarize(ts, rs, completed, condition in protocol['diagnostic_conditions'])
            results['contact/' + condition]['eligible_for_primary_result_table'] = (
                completed and not unsupported and condition not in protocol['diagnostic_conditions']
                and config['pool'] == 'main_heldout'
                and len({t['question_id'] for t in ts}) == protocol['main_questions'])
        consistency = consistency_report(targets, responses, completed) if not unsupported else {}
        provenance = {'run': str(run.relative_to(ROOT)), 'is_language_model': config['is_language_model'],
                      'backend': config['backend'], 'pool': config['pool'],
                      'cohort': config.get('cohort', 'full'),
                      'plan_lock_sha256': config['plan_lock_sha256'],
                      'responses_sha256': sha256(run / 'responses.jsonl') if (run / 'responses.jsonl').exists() else None}
    report = {'created_at_utc': stamp(), 'schema': 'paper_core_score_v1', 'provenance': provenance,
              'results': results, 'consistency': consistency, 'cross_task_total_accuracy': None,
              'cross_task_total_reason': 'Different task meanings and statistical units; no pooled main score',
              'reviewer_type': 'AI', 'human_signature_required': False}
    if output:
        output = Path(output).resolve()
        if not output.is_relative_to(ROOT / 'review') and not output.is_relative_to(ROOT / 'runs'):
            raise ValueError('Report destination must be review or runs')
        if output.exists(): raise ValueError('Use a new report output')
        output.mkdir(parents=True)
        dump(output / 'metrics.json', report)
        (output / 'report.md').write_text(render_report(report), encoding='utf8')
    return report


def evaluate_auxiliary(plan, tier, pool, responses, completed=False, input_supported=True):
    plan = Path(plan).resolve(); verify_plan(plan)
    registry = unique(strict_load(plan / 'task_registry.json'), 'tier')
    if tier not in registry or tier == CONTACT_TIER: raise ValueError('Unknown auxiliary tier')
    if pool not in ('auxiliary_development', 'auxiliary_heldout'): raise ValueError('Invalid auxiliary pool')
    if tier == POCKET_TIER:
        result = unscored('not_evaluated', 'NO_VALIDATED_GROUND_TRUTH')
        result.update(quarantined_protocols=64, unscorable_received_records=len(responses), counts_as_model_failure=False)
    else:
        cases = [r for r in read_jsonl(plan / 'auxiliary_cases_evaluator_only.jsonl') if r['tier'] == tier and r['pool'] == pool]
        result = auxiliary_report(cases, responses, completed, input_supported)
        if not cases: result['reason_code'] = 'NO_ELIGIBLE_CASES_IN_REQUESTED_POOL'
    return {'created_at_utc': stamp(), 'schema': 'paper_auxiliary_score_v1',
            'provenance': {'pool': pool, 'is_language_model': None,
                           'response_origin': 'external records; model/runtime identity must be documented separately'},
            'results': {tier: result}, 'cross_task_total_accuracy': None,
            'reviewer_type': 'AI', 'human_signature_required': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--run', type=Path)
    p.add_argument('--tier')
    p.add_argument('--pool', choices=('auxiliary_development', 'auxiliary_heldout'), default='auxiliary_heldout')
    p.add_argument('--aux-responses', type=Path)
    p.add_argument('--completed', action='store_true')
    p.add_argument('--unsupported-input', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.tier:
        if a.run: p.error('--run and --tier are separate evaluation routes')
        responses = read_jsonl(a.aux_responses) if a.aux_responses else []
        result = evaluate_auxiliary(a.plan, a.tier, a.pool, responses, a.completed, not a.unsupported_input)
        output = a.output.resolve()
        if not output.is_relative_to(ROOT / 'review') and not output.is_relative_to(ROOT / 'runs'):
            p.error('Output must be under review or runs')
        if output.exists(): p.error('Use a new output directory')
        output.mkdir(parents=True)
        dump(output / 'metrics.json', result)
        (output / 'report.md').write_text(render_report(result), encoding='utf8')
    else:
        if a.aux_responses or a.completed or a.unsupported_input: p.error('Auxiliary options require --tier')
        result = evaluate(a.plan, a.run, a.output)
    print({k: {'status': v['status'], 'accuracy': v.get('accuracy')} for k, v in result['results'].items()})
