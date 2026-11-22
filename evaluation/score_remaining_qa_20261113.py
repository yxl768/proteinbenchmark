"""Score only verified, actual supplementary CPU generations; no model-as-judge."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.supplementary_metrics_20261113 import (
    strict_object, finite, near, atom_pair, summarize, single_pairs, difference)

EXP = ROOT / 'experiments/remaining_qa_20261111'
OUT = ROOT / 'review/remaining_qa_20261113/scored'


def witness_ok(value, target, side):
    if target['task'] == 'gate':
        expected = target['states'][side]['witness']
        if not isinstance(value, list) or len(value) != 2:
            return False
        if any(not isinstance(x, list) or not all(isinstance(s, str) for s in x)
               or len(x) != len(set(x)) for x in value):
            return False
        return sorted(tuple(sorted(x)) for x in value) == sorted(tuple(sorted(x)) for x in expected)
    if target['condition'] == 'facts':
        return atom_pair(value, target['states'][side]['witness'])
    visible = target['visible'] if target['side'] else target['visible'][side]
    if not isinstance(value, list) or len(value) != 2 or not all(isinstance(s, str) for s in value):
        return False
    groups = visible['query_groups']
    a, b = value
    if not ((a in groups[0] and b in groups[1]) or (b in groups[0] and a in groups[1])):
        return False
    distance = math.dist(visible['coordinates'][a], visible['coordinates'][b])
    # Accept any tied minimum, rather than requiring the oracle's lexical tie-break.
    return abs(distance - target['states'][side]['distance']) <= 1e-4


def score_row(req, target, response):
    parsed = {}
    error = 'missing_response' if response is None else None
    if response is not None:
        try:
            parsed = strict_object(response['raw_response'])
        except (ValueError, TypeError) as exc:
            error = str(exc)
    valid = error is None
    task, condition, side = target['task'], target['condition'], target['side']
    labels, numbers, witnesses = [], [], []
    keys = set()
    type_checks = []
    for s in ([side] if side else ['A', 'B']):
        suffix = '' if side else '_' + s
        absent = condition == 'sequence' or (condition == 'missing' and s == 'B')
        truth = target['states'][s]
        numeric_key, witness_key = 'distance' + suffix, 'witness' + suffix
        keys.update((numeric_key, witness_key))
        if absent:
            numbers.append(numeric_key in parsed and parsed[numeric_key] is None)
            witnesses.append(witness_key in parsed and parsed[witness_key] is None)
            type_checks.extend((numbers[-1], witnesses[-1]))
        else:
            numbers.append(near(parsed.get(numeric_key), truth['distance'], .1 if task == 'heavyatom' else .5))
            witnesses.append(witness_ok(parsed.get(witness_key), target, s))
            type_checks.extend((finite(parsed.get(numeric_key)), isinstance(parsed.get(witness_key), list)))
        if task != 'gate':
            key = 'answer' + suffix
            keys.add(key)
            expected = 'insufficient_evidence' if absent else truth['answer']
            labels.append(parsed.get(key) == expected)
            type_checks.append(parsed.get(key) in ('contact', 'no_contact', 'insufficient_evidence'))
    change = None
    if not side:
        keys.add('change')
        expected = 'insufficient_evidence' if target['insufficient'] else target['change']
        change = parsed.get('change') == expected
        enums = ('increased', 'decreased', 'stable') if task == 'gate' else ('gained', 'lost', 'retained', 'absent')
        type_checks.append(parsed.get('change') in enums + ('insufficient_evidence',))
    schema = valid and set(parsed) == keys and all(type_checks)
    result = {k: req[k] for k in ('request_id', 'question_id', 'pair_id', 'group', 'task', 'condition')}
    result.update(parsed=parsed, parse_error=error, json_valid=valid, schema_valid=schema,
                  labels_correct=bool(valid and all(labels)) if labels else None,
                  change_correct=bool(valid and change) if change is not None else None,
                  distances_correct=bool(valid and all(numbers)), witnesses_correct=bool(valid and all(witnesses)),
                  complete_answer_correct=bool(schema and all(labels + numbers + witnesses) and change is not False),
                  missing=response is None, at_token_limit=response is not None and response['output_tokens'] == 256)
    return result


def main(archive, expected_sha, output=OUT, allow_partial=False, experiment=EXP):
    assert sha256(archive) == expected_sha, 'Archive differs from independent remote checksum'
    experiment=Path(experiment).resolve()
    allowed={EXP.resolve():('remaining_qa_cpu_20261111.py',664),
             (ROOT/'experiments/atcase_qa_20261113').resolve():('atcase_qa_cpu_20261113.py',80)}
    assert experiment in allowed,'Unreviewed evaluation packet'
    runner,expected_count=allowed[experiment]
    lock = load(experiment / 'packet.lock.json')
    assert sha256(experiment / 'requests.jsonl') == lock['requests_sha256']
    assert sha256(experiment / 'protocol.json') == lock['protocol_sha256']
    assert sha256(ROOT / 'cluster'/runner) == lock['runner_sha256']
    requests = read_jsonl(experiment / 'requests.jsonl')
    reqs = {r['request_id']: r for r in requests}
    targets = {r['request_id']: r for r in read_jsonl(experiment / 'targets_private.jsonl')}
    assert len(reqs) == len(requests) == len(targets) == expected_count and reqs.keys() == targets.keys()
    for r in requests:
        assert hashlib.sha256(r['prompt'].encode()).hexdigest() == r['prompt_sha256']
    records = {}
    runtime = completion = submission = None
    with ZipFile(archive) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        assert json.loads(z.read('packet.lock.json')) == lock
        for name in z.namelist():
            if name.startswith('results/responses/') and name.endswith('.json'):
                r = json.loads(z.read(name)); rid = r['request_id']
                assert rid in reqs and rid not in records and Path(name).stem == rid
                assert all(r[k] == reqs[rid][k] for k in ('task', 'condition', 'question_id', 'pair_id', 'group', 'prompt_sha256'))
                assert r['runner_sha256'] == lock['runner_sha256']
                assert 0 < r['input_tokens'] <= 4096 and r['output_tokens'] == len(r['output_ids']) <= 256
                records[rid] = r
            elif name == 'results/runtime.json': runtime = json.loads(z.read(name))
            elif name == 'results/completion.json': completion = json.loads(z.read(name))
            elif name == 'submission.json': submission = json.loads(z.read(name))
    assert runtime and submission
    assert runtime['runner_sha256'] == lock['runner_sha256'] and runtime['requests_sha256'] == lock['requests_sha256']
    assert runtime['base_revision'] == lock['base_revision'] and runtime['device'] == 'cpu' and runtime['dtype'] == 'float32'
    assert runtime['max_new_tokens'] == 256 and all(r['job'] == runtime['job'] == submission['job'] for r in records.values())
    complete = len(records) == expected_count and completion is not None
    if complete:
        assert completion['requests'] == completion['actual_files'] == expected_count and completion['job'] == runtime['job']
    assert allow_partial or complete, 'Incomplete run cannot be reported as completed'
    rows = [score_row(r, targets[r['request_id']], records.get(r['request_id'])) for r in requests]
    experiments = {}; comparisons = {}
    for task in sorted({r['task'] for r in requests}):
        selected = [r for r in rows if r['task'] == task]
        paired = [r for r in selected if r['condition'] == 'paired']
        facts = [r for r in selected if r['condition'] == 'facts']
        experiments[task] = summarize(selected + single_pairs(selected))
        comparisons[task] = {k: difference(paired, facts, k) for k in ('labels_correct', 'change_correct', 'distances_correct', 'complete_answer_correct')}
    write_jsonl(output / 'per_request.jsonl', rows)
    caveats=['Heavy-atom residue contacts are not all-atom pocket QA.',
             'Three natural stable gates cover two existing families.',
             'Heterointerface includes a noncovalent hemoglobin assembly and covalently linked processed insulin chains.'] if expected_count==664 else [
             'ATCase is one additional noncovalent A6B6 family, with ten fixed questions; no family-level confidence interval.',
             'Explicit multichain coordinate-text Qwen QA is separate from native ProteinMPNN representation/readout.']
    report = dict(archive_sha256=expected_sha, actual_generations=len(records), expected_generations=expected_count,
                  complete=complete, provisional=not complete, runtime=runtime, experiments=experiments,
                  facts_minus_paired=comparisons, scorer_sha256=sha256(__file__),
                  limitations=caveats+[
                               'Separate metrics: categorical accuracy does not require numeric or witness correctness; complete-answer accuracy requires all plus strict schema.',
                               'No intervals for fewer than eight independent groups.'])
    dump(output / 'summary.json', report)
    print(json.dumps(dict(actual_generations=len(records), complete=complete, output=str(output))))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path); p.add_argument('--sha256', required=True)
    p.add_argument('--output', type=Path, default=OUT); p.add_argument('--allow-partial', action='store_true')
    p.add_argument('--experiment',type=Path,default=EXP)
    a = p.parse_args(); main(a.archive, a.sha256, a.output, a.allow_partial,a.experiment)
