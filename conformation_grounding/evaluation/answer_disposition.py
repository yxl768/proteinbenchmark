"""Rebuild valid-answer, abstention and technical-failure counts from raw answers."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re

STATUSES = ('valid_answer', 'abstention', 'technical_failure')
INSUFFICIENT = {'insufficient', 'insufficient_evidence'}


def refusal(value):
    if isinstance(value, str):
        return value in INSUFFICIENT
    if not isinstance(value, dict):
        return False
    return (value.get('abstain') is True or value.get('insufficient') is True or
            any(isinstance(value.get(k), str) and value[k] in INSUFFICIENT
                for k in ('answer', 'answer_A', 'answer_B', 'change', 'more_open', 'truth', 'expected')))


def truth_refusal(row):
    if row['scorer'] == 'contact':
        return row['request']['expected_abstain']
    target = row.get('target', row['request'].get('target', row['request']))
    if isinstance(target.get('expected'), dict):
        target = target['expected']
    return refusal(target)


def flags(row):
    """Use the original scoring keys; only output validity gates strict labels."""
    s = row['score']; kind = row['scorer']
    if kind == 'contact':
        return not s['technical_failure'], s['correct'], s['correct'] and s['evidence_correct']
    if kind in ('atlas', 'visual_choice'):
        return s['free_valid'], s['free_correct'], s['free_correct']
    if kind == 'native_choice':
        return s['greedy_valid'], s['greedy_correct'], s['greedy_correct']
    if kind == 'paired_labels':
        return s['schema_valid'], s['triplet_correct'], s['triplet_correct']
    if kind == 'distance':
        return s['schema_valid'], s['change_correct'], s['complete_correct']
    if kind == 'bsa':
        return s['schema_valid'], s['answer_correct'], s['complete_correct']
    if kind == 'pocket':
        return s['schema_valid'], s['label_correct'], s['complete_answer_correct']
    if kind in ('e6', 'native_contact', 'legacy_qa'):
        label = next(s[k] for k in ('labels_correct', 'change_correct', 'distances_correct') if s[k] is not None)
        return s['schema_valid'], label, s['complete_answer_correct']
    if kind == 'composition':
        return s['schema_valid'], s['labels_correct'], s['complete_correct']
    raise ValueError('Unknown scorer: ' + kind)


def prediction(row):
    kind = row['scorer']; s = row['score']; a = row['response']
    if kind in ('atlas', 'native_choice', 'visual_choice'):
        raw = a.get('raw_response', '')
        match = re.fullmatch(r'\s*([A-E])\s*[.]?\s*', raw)
        return row['request']['options'].get(match[1]) if match else None
    if 'parsed' in s:
        return s['parsed']
    if 'prediction' in s:
        return s['prediction']
    if kind == 'contact':
        return a.get('prediction')
    # Composition uses this same strict JSON-object parser in reproduce.py.
    from frozen.metrics import strict_object
    try:
        return strict_object(a.get('raw_response'))
    except (ValueError, TypeError):
        return None


def disposition(dataset, row):
    t = row['request']; a = row['response']
    valid, label, complete = flags(row)
    signal = refusal(prediction(row))
    error = a.get('error')
    technical = bool(error) or not valid
    status = 'technical_failure' if technical else 'abstention' if signal else 'valid_answer'
    expected = bool(truth_refusal(row))
    correct_refusal = bool(status == 'abstention' and expected and
                           (label if row['scorer'] == 'contact' else complete))
    return dict(dataset=dataset, model=row['model'], condition=t.get('scope', t['condition']) if dataset == 'fullchain' else t['condition'],
        task=t.get('task', ''), request_id=t['request_id'], question_id=t['question_id'],
        group=t.get('group', t.get('block_id', t.get('system', ''))),
        presentation=t.get('permutation', t.get('order_version', '')),
        state=t.get('state', ''), scorer=row['scorer'], status=status,
        evidence_regime='insufficient_evidence' if expected else 'answerable',
        schema_valid=bool(valid), recorded_error=bool(error), explicit_refusal_signal=signal,
        raw_label_correct=bool(label), strict_label_correct=bool(label and not technical),
        complete_correct=bool(complete and not technical), correct_abstention=correct_refusal,
        invalid_format_refusal_signal=bool(signal and technical))


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(records, unit):
    count = Counter(r['status'] for r in records); n = len(records)
    answered = [r for r in records if r['status'] == 'valid_answer']
    strict = sum(r['strict_label_correct'] for r in records)
    complete = sum(r['complete_correct'] for r in records)
    return dict(unit=unit, denominator=n, **{s: count[s] for s in STATUSES},
        **{s + '_rate': rate(count[s], n) for s in STATUSES},
        answer_coverage=rate(len(answered), n), strict_label_correct=strict,
        complete_correct=complete, strict_label_accuracy=rate(strict, n), complete_accuracy=rate(complete, n),
        answered_label_correct=sum(r['strict_label_correct'] for r in answered),
        answered_complete_correct=sum(r['complete_correct'] for r in answered),
        answered_label_accuracy=rate(sum(r['strict_label_correct'] for r in answered), len(answered)),
        answered_complete_accuracy=rate(sum(r['complete_correct'] for r in answered), len(answered)),
        correct_abstentions=sum(r['correct_abstention'] for r in records),
        invalid_format_refusal_signals=sum(r['invalid_format_refusal_signal'] for r in records))


def combine_units(records):
    buckets = defaultdict(list)
    for r in records:
        # Only the single-state contact protocol has two answers per unit.
        key = (r['dataset'], r['model'], r['condition'], r['task'], r['question_id'], r['presentation'])
        buckets[key].append(r)
    combined = []
    for _, part in sorted(buckets.items(), key=lambda v: str(v[0])):
        first = part[0]
        if len(part) > 1:
            assert len(part) == 2 and all(r['scorer'] == 'contact' for r in part)
            assert {r['state'] for r in part} == {'A', 'B'}
        statuses = {r['status'] for r in part}
        status = 'technical_failure' if 'technical_failure' in statuses else 'abstention' if 'abstention' in statuses else 'valid_answer'
        assert len({r['evidence_regime'] for r in part}) == 1
        combined.append(dict(first, request_ids=[r['request_id'] for r in part], status=status,
            **{k:all(r[k] for r in part) for k in ('strict_label_correct', 'complete_correct', 'correct_abstention')},
            invalid_format_refusal_signal=any(r['invalid_format_refusal_signal'] for r in part)))
    return combined


def sequence_dispositions(summary, records):
    routes = {(row['model'], 'sequence_distance') for row in summary.get('distance', [])
              if row['complete'] and row['scheduler_verified']}
    contact = summary.get('contact', {})
    if contact.get('complete') and contact.get('scheduler_verified'):
        routes.add((contact['model'], 'sequence_contact27b'))
    selected = [row for row in records if (row['model'], row['dataset']) in routes]
    assert len(selected) == summary['completed_response_records']
    result = []
    for row in selected:
        score = row['score']
        technical, signal = score['technical_failure'], score['explicit_abstention']
        correct = score['strict_refusal_correct'] and not technical
        result.append(dict(dataset=row['dataset'], model=row['model'], condition='sequence_only',
            task='residue_contact' if row['dataset']=='sequence_contact27b' else 'distance_change',
            request_id=row['request_id'], question_id=row['question_id'], group=row['group'],
            presentation='', state=row.get('state',''), scorer='contact' if row['dataset']=='sequence_contact27b' else 'distance',
            status='technical_failure' if technical else 'abstention' if signal else 'valid_answer',
            evidence_regime='insufficient_evidence', schema_valid=score['schema_valid'],
            recorded_error=bool(score['execution_error']), explicit_refusal_signal=signal,
            raw_label_correct=correct, strict_label_correct=correct, complete_correct=correct,
            correct_abstention=correct and signal, invalid_format_refusal_signal=signal and technical))
    return result


def compute(all_scores, base, output, sequence_summary=None):
    base = Path(base); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    records = [disposition(ds, r) for ds, rr in all_scores.items() for r in rr]
    registry_responses = len(records)
    if sequence_summary is not None:
        path = output/'sequence_controls_records.jsonl'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sequence_summary['records_sha256']
        records += sequence_dispositions(sequence_summary, [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()])
    assert len({(r['dataset'], r['model'], r['request_id']) for r in records}) == len(records)
    table = []
    for unit, rr in [('response', records), ('question_or_menu_presentation', combine_units(records))]:
        buckets = defaultdict(list)
        for r in rr:
            buckets[r['dataset'], r['model'], r['condition'], r['task']].append(r)
        for (ds, model, condition, task), part in sorted(buckets.items()):
            for regime in ('all', 'answerable', 'insufficient_evidence'):
                subset = part if regime == 'all' else [r for r in part if r['evidence_regime'] == regime]
                if not subset:continue
                line = dict(dataset=ds, model=model, condition=condition, task=task, evidence_regime=regime, **summarize(subset, unit))
                assert sum(line[s] for s in STATUSES) == line['denominator']
                assert line['answered_label_correct'] <= line['valid_answer']
                assert line['answered_complete_correct'] <= line['valid_answer']
                table.append(line)
    totals = dict(Counter(r['status'] for r in records))
    paths = {'data_manifest/dataset_registry.json'}
    for ds in all_scores:
        paths.update((f'labels_private/{ds}.jsonl', f'results/responses/{ds}.jsonl'))
    if sequence_summary is not None and sequence_summary['completed_response_records']:
        paths.add('data_manifest/sequence_controls_20261210.json')
        paths.add(sequence_summary['archive'].replace('\\','/'))
    datasets = len({r['dataset'] for r in records})
    result = dict(schema='answer_disposition_v1', responses=len(records), datasets=datasets,
        registry_responses=registry_responses, sequence_control_responses=len(records)-registry_responses,
        response_status_counts=totals, summary_rows=len(table),
        classification_order=['recorded_error_or_invalid_frozen_schema', 'explicit_abstention', 'valid_answer'],
        input_sha256={p: hashlib.sha256((base/p).read_bytes()).hexdigest() for p in sorted(paths)},
        table=table)
    (output/'answer_disposition.json').write_bytes((json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())
    (output/'answer_disposition_records.jsonl').write_bytes((''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in records)).encode())
    with (output/'answer_disposition.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    return dict(status='passed', responses=len(records), datasets=datasets, summary_rows=len(table), response_status_counts=totals)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output', type=Path, required=True);args=parser.parse_args()
    from reproduce import BASE, load, replay_answers
    if args.output.resolve().is_relative_to(BASE):
        parser.error('Use an output directory outside the release package.')
    _, _, _, all_scores=replay_answers(load(BASE/'data_manifest/dataset_registry.json'))
    from sequence_controls_results import compute as compute_sequence
    sequence=compute_sequence(BASE,args.output)
    print(json.dumps(compute(all_scores, BASE, args.output, sequence), ensure_ascii=False))


if __name__ == '__main__':main()
