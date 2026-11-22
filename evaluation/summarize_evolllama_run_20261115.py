"""Post-run accounting and control audit; never repairs or rescores model answers."""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from conformation_grounding.io import dump, read_jsonl, sha256, write_jsonl
from evaluation.control_consistency_20261113 import compare, FIELDS
from evaluation.score_new_experiments_20261115 import read_archive


def accounting(data):
    monitor = data['monitor.json']
    jobs = {}
    for run, run_data in monitor['runs'].items():
        for submission, evidence in run_data['jobs'].items():
            account = evidence['accounting']
            assert account['returncode'] == 0
            for line in account['stdout'].splitlines():
                cols = line.split('|')
                assert len(cols) == 7, cols
                job, array_job, state, exit_code, elapsed, cpus, end = cols
                if '.' in job:
                    continue
                assert state.split()[0] in ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED'), (job, state)
                elapsed, cpus = int(elapsed), int(cpus)
                if '[' in array_job:
                    # Slurm compresses the three never-started, cancelled dependencies.
                    # Preserve the record, but never multiply a compressed running job.
                    assert state.startswith('CANCELLED') and elapsed == 0
                record = dict(run=run, submission=submission, job_id=job,
                    array_job_id=array_job, state=state, exit_code=exit_code,
                    elapsed_seconds=elapsed, allocated_cpus=cpus, end=end,
                    cpu_hours=elapsed * cpus / 3600)
                assert job not in jobs or jobs[job] == record
                jobs[job] = record
    native = [j for j in jobs.values() if j['submission'] == 'qa_v2_submission.json']
    assert len(native) == 3
    assert {j['array_job_id'] for j in native} == {f'20551680_{i}' for i in range(3)}
    assert all(j['state'] == 'COMPLETED' and j['exit_code'] == '0:0' and j['allocated_cpus'] == 32 for j in native)
    command = data['native_evolllama_20261115/qa_v2_submission.json']['command']
    assert '--account=free' in command and '--partition=freecpuQ' in command
    assert not any(a.startswith(('--gres', '--gpus')) for a in command)
    return dict(jobs=list(jobs.values()), complete=True,
        allocated_cpu_hours=sum(j['cpu_hours'] for j in jobs.values()),
        failed_or_cancelled_cpu_hours=sum(j['cpu_hours'] for j in jobs.values() if j['state'] != 'COMPLETED'),
        native_qa_cpu_hours=sum(j['cpu_hours'] for j in native), gpu_seconds=0,
        observed_epoch=monitor['observed_epoch'],
        scope='New Fab attempts, native preparation/environment/verification and the native QA array. Includes failed attempts and zero-time cancelled dependency. Excludes previous composition and historical experiments, local transfers and measured process utilization; batch/extern not duplicated.')


def main(archive, expected_sha, scored, output):
    data = read_archive(archive, expected_sha)
    summary = json.loads((scored / 'summary.json').read_text(encoding='utf-8'))
    assert summary['complete'] and summary['actual_responses'] == 72 and summary['missing'] == 0
    assert summary['archive_sha256'] == expected_sha
    rows = read_jsonl(scored / 'per_request.jsonl')
    assert len(rows) == len({r['request_id'] for r in rows}) == 72
    assert all(not r['missing'] for r in rows)
    raw = {r['request_id']: r for n, r in data.items()
           if n.startswith('native_evolllama_20261115/qa_results_v2/') and '/responses/' in n}
    assert set(raw) == {r['request_id'] for r in rows}
    base = {r['question_id']: r for r in rows if r['condition'] == 'paired'}
    controls = [compare(base[r['question_id']], r) for r in rows if r['condition'] in ('swapped', 'se3')]
    assert len(controls) == 18
    control_summary = {c: {k: dict(correct=sum(r[k] for r in controls if r['control'] == c), n=9)
                          for k in FIELDS} for c in ('swapped', 'se3')}
    condition_quality = {}
    for condition in summary['conditions']:
        rr = [r for r in rows if r['condition'] == condition]
        answers = [raw[r['request_id']] for r in rr]
        assert len(rr) == 9
        condition_quality[condition] = dict(
            requests=9,
            json_valid=sum(r['json_valid'] for r in rr),
            schema_valid=sum(r['schema_valid'] for r in rr),
            at_token_limit=sum(r['at_token_limit'] for r in rr),
            input_tokens_min=min(r['input_tokens'] for r in answers),
            input_tokens_max=max(r['input_tokens'] for r in answers),
            output_tokens_min=min(r['output_tokens'] for r in answers),
            output_tokens_max=max(r['output_tokens'] for r in answers),
            median_inference_seconds=statistics.median(r['inference_seconds'] for r in answers),
            complete_answer_correct=summary['conditions'][condition]['complete_answer_correct'])
    total_quality = {k: sum(r[k] for r in rows) for k in ('json_valid', 'schema_valid', 'at_token_limit')}
    audit = dict(archive_sha256=expected_sha, scored_summary_sha256=sha256(scored / 'summary.json'),
        per_request_sha256=sha256(scored / 'per_request.jsonl'), script_sha256=sha256(__file__),
        requests=72, questions=9, families=1, raw_answers=72,
        distinct_raw_responses=len({r['raw_response'] for r in raw.values()}),
        quality=total_quality, conditions=condition_quality, controls=control_summary,
        request_tasks=dict(Counter(r['task'] for r in rows)),
        input_checks={k: v['input_path_audit'] for k, v in summary['execution'].items()},
        interpretation='Frozen scorer results remain unchanged. Format failures and output-limit cases stay in fixed denominators. Consistency requires valid schemas; identical wrong text is not counted as geometric consistency. One family: no family-bootstrap interval or broad generalization claim.')
    cost = accounting(data)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / 'run_audit.json', audit)
    dump(output / 'cost_audit.json', cost)
    dump(output / 'monitor.json', data['monitor.json'])
    write_jsonl(output / 'per_control.jsonl', controls)
    print(json.dumps(dict(complete=True, requests=72, quality=total_quality,
                         cpu_hours=json.loads((output / 'cost_audit.json').read_text())['allocated_cpu_hours'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('--sha256', required=True)
    p.add_argument('--scored', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    main(a.archive, a.sha256, a.scored, a.output)
