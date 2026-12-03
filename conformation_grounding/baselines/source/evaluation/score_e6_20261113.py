"""Audit and score the four actual E6 training arms, keeping all seeds separate."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from cluster.e6_train_20261111 import ARMS, move_input
from evaluation.supplementary_metrics_20261113 import (
    strict_object, finite, near, atom_pair, summarize, single_pairs, difference)

EXP = ROOT / 'experiments/e6_adapter_20261111'
OUT = ROOT / 'review/e6_adapter_20261113/scored'


def score_row(req, truth, response):
    parsed = {}; error = 'missing_response' if response is None else None
    if response is not None:
        try: parsed = strict_object(response['raw_response'])
        except (ValueError, TypeError) as exc: error = str(exc)
    valid = error is None
    side = req['condition'][-1] if req['condition'].startswith('single_') else None
    data = truth['input']
    if req['condition'] in ('se3', 'renumber'):
        data = move_input(data, motion=req['condition'] == 'se3', renumber=req['condition'] == 'renumber')
    labels = []; distances = []; witnesses = []; types = []; keys = set()
    for s in ([side] if side else ['A', 'B']):
        suffix = '' if side else '_' + s
        a, d, w = 'answer' + suffix, 'distance' + suffix, 'atoms' + suffix
        keys.update((a, d, w))
        labels.append(parsed.get(a) == truth['targets'][s]['answer'])
        distances.append(near(parsed.get(d), truth['targets'][s]['distance'], .5))
        witnesses.append(atom_pair(parsed.get(w), data[s]['query_atoms']))
        types.extend((parsed.get(a) in ('contact', 'no_contact'), finite(parsed.get(d)), isinstance(parsed.get(w), list)))
    change = None
    if not side:
        keys.add('change'); change = parsed.get('change') == truth['change']
        types.append(parsed.get('change') in ('gained', 'lost', 'retained', 'absent'))
    schema = valid and set(parsed) == keys and all(types)
    result = {k: req[k] for k in ('request_id', 'question_id', 'pair_id', 'group', 'condition')}
    result.update(parsed=parsed, parse_error=error, json_valid=valid, schema_valid=schema,
                  labels_correct=bool(valid and all(labels)), change_correct=bool(valid and change) if change is not None else None,
                  distances_correct=bool(valid and all(distances)), witnesses_correct=bool(valid and all(witnesses)),
                  complete_answer_correct=bool(schema and all(labels + distances + witnesses) and change is not False),
                  missing=response is None, at_token_limit=response is not None and response['output_tokens'] == 128)
    return result


def main(receipts_path, output=OUT, allow_partial=False):
    receipts = load(receipts_path)
    assert len(receipts) == 4 and {r['arm'] for r in receipts} == set(ARMS)
    lock = load(EXP / 'packet.lock.json'); protocol = load(EXP / 'protocol.json')
    assert sha256(EXP / 'protocol.json') == lock['files']['protocol.json']
    assert sha256(EXP / 'development.jsonl') == lock['files']['development.jsonl']
    assert sha256(ROOT / 'cluster/e6_train_20261111.py') == lock['files']['runner.py']
    assert sha256(EXP / 'evaluation_requests.jsonl') == lock['files']['evaluation_requests.jsonl']
    assert sha256(EXP / 'schedules.json') == lock['schedule_sha256']
    reqs = read_jsonl(EXP / 'evaluation_requests.jsonl'); reqmap = {r['request_id']: r for r in reqs}
    truth = {r['question_id']: r for r in read_jsonl(EXP / 'evaluation_targets_private.jsonl')}
    assert len(reqmap) == len(reqs) == 224 and len(truth) == 64
    for r in reqs:
        assert hashlib.sha256(r['prompt'].encode()).hexdigest() == r['prompt_sha256']
    schedules = load(EXP / 'schedules.json')
    all_rows = []; summaries = {}; audits = {}; initializations = defaultdict(set)
    complete_arms = []; archive_hashes = {}; arm_jobs = {}; step_total = 0; discarded_steps = 0
    for receipt in receipts:
        arm = receipt['arm']; archive = Path(receipt['archive'])
        assert sha256(archive) == receipt['sha256']
        archive_hashes[arm] = receipt['sha256']
        with ZipFile(archive) as z:
            assert len(z.namelist()) == len(set(z.namelist()))
            assert json.loads(z.read('packet.lock.json')) == lock
            assert json.loads(z.read('protocol.json')) == protocol
            prefix = 'results/' + arm + '/'
            objects = {n[len(prefix):]: json.loads(z.read(n)) for n in z.namelist() if n.startswith(prefix) and n.endswith('.json')}
            assert all(n.startswith(prefix) or n in ('packet.lock.json', 'protocol.json', 'submission.json') for n in z.namelist())
        runtime = objects.get('runtime.json'); status = objects.get('status.json')
        assert runtime and status
        assert runtime['arm'] == arm and runtime['runner_sha256'] == lock['files']['runner.py']
        assert runtime['base_revision'] == lock['base_revision'] and runtime['device'] == 'cpu' and runtime['dtype'] == 'float32'
        assert runtime['trainable_parameters'] == 630784 and status['gpu_seconds'] == 0
        arm_jobs[arm] = runtime['job']; audits[arm] = dict(runtime=runtime, status=status, seeds={})
        allowed_jobs={runtime['job']}; continuation_runtimes={}
        for name, continuation_runtime in objects.items():
            if not name.startswith('continuations/') or not name.endswith('/runtime.json'):continue
            amendment=load(EXP/'continuation_protocol.json')
            prefix_attempt=name.rsplit('/',1)[0]+'/'
            assert objects[prefix_attempt+'protocol.json']==amendment
            assert sha256(ROOT/'cluster/e6_continue_20261113.py')==amendment['runner_sha256']
            assert amendment['original_runner_sha256']==lock['files']['runner.py']
            assert amendment['original_protocol_sha256']==lock['files']['protocol.json']
            cr=continuation_runtime
            assert cr['job']==name.split('/')[1] and cr['arm']==arm
            assert cr['runner_sha256']==amendment['runner_sha256']
            assert cr['continuation_protocol_sha256']==sha256(EXP/'continuation_protocol.json')
            assert cr['base_revision']==runtime['base_revision'] and cr['dtype']==runtime['dtype'] and cr['device']=='cpu'
            assert cr['trainable_parameters']==630784
            attempt_submission=objects[prefix_attempt+'submission.json']
            if 'wrapper_sha256' in attempt_submission:
                assert attempt_submission['wrapper_sha256']==sha256(ROOT/'cluster/e6_queue_guard_20261114.py')
                guard=objects.get(prefix_attempt+'queue_guard.json')
                if not allow_partial or status['status']=='completed':assert guard,'Missing final queue guard audit'
                if guard:
                    assert guard['job']==cr['job'] and guard['wrapper_sha256']==attempt_submission['wrapper_sha256']
                    if guard['fallback_used']:
                        original=guard['original_job'];children=guard['verified_original_children']
                        assert set(children)=={original+'_'+str(i) for i in range(4)}
                        assert all(s.split()[0] in ('COMPLETED','TIMEOUT','FAILED','CANCELLED','OUT_OF_MEMORY') for s in children.values())
            allowed_jobs.add(cr['job']);continuation_runtimes[cr['job']]=cr
            for restart_name,restart in objects.items():
                if restart_name.startswith(prefix_attempt) and restart_name.endswith('_restart.json'):
                    assert restart['action']=='restart_original_seed_without_mixing_checkpoints'
                    assert restart['discarded_updates']==len(restart['discarded_training'].get('updates',[]))
                    discarded_steps+=restart['discarded_updates']
        audits[arm]['continuation_runtimes']=continuation_runtimes
        complete_arm = status['status'] == 'completed'
        tags = (['base'] if arm == 'single_state' else []) + ['seed_' + str(s) for s in protocol['seeds']]
        for tag in tags:
            records = {}
            for name, record in objects.items():
                if not name.startswith(tag + '/responses/'):
                    continue
                rid = record['request_id']
                assert rid in reqmap and rid not in records and Path(name).stem == rid
                assert all(record[k] == reqmap[rid][k] for k in ('question_id', 'pair_id', 'group', 'condition', 'prompt_sha256'))
                assert record['arm'] == arm and record['checkpoint'] == tag and record['job'] in allowed_jobs
                if record['job']!=runtime['job']:
                    assert record['runner_sha256']==continuation_runtimes[record['job']]['runner_sha256']
                    expected_digest='unchanged_base' if tag=='base' else objects[tag+'/trained.json']['final_adapter_sha256']
                    assert record['adapter_sha256']==expected_digest
                assert record['output_tokens'] == len(record['output_ids']) <= 128 and 0 < record['input_tokens'] <= 4096
                records[rid] = record
            completion = objects.get(tag + '/evaluation_completion.json')
            eval_complete = len(records) == 224 and completion is not None
            if eval_complete: assert completion['requests'] == completion['responses'] == 224
            complete_arm &= eval_complete
            if tag != 'base':
                seed = int(tag.split('_')[1]); train = objects.get(tag + '/training.json'); trained = objects.get(tag + '/trained.json')
                seed_done = objects.get(tag + '/completion.json')
                if train is not None:
                    assert train['seed'] == seed and train['arm'] == arm and train['protocol_sha256'] == lock['files']['protocol.json']
                    initializations[seed].add(train['initial_adapter_sha256'])
                    for i, update in enumerate(train['updates']):
                        assert update['update'] == i + 1
                        expected = set(schedules[str(seed)][i])
                        assert {r['question_id'] for r in update['examples']} == expected
                        assert len(update['examples']) == (4 if arm in ('single_state', 'paired_plus_invariance') else 2)
                        assert all(finite(update[k]) for k in ('loss', 'categorical', 'evidence', 'invariance', 'gradient_norm', 'seconds'))
                        assert update['gradient_norm'] > 0
                    step_total += len(train['updates'])
                finished = bool(train and trained and seed_done and len(train['updates']) == 64 and eval_complete)
                if finished:
                    assert trained['updates'] == seed_done['updates'] == 64
                    assert trained['independent_training_questions'] == 128
                    assert trained['initial_adapter_sha256'] == train['initial_adapter_sha256']
                    assert trained['final_adapter_sha256'] != trained['initial_adapter_sha256']
                    assert len(trained['checkpoint_sha256']) == 64 and seed_done['evaluation_requests'] == 224
                complete_arm &= finished
                audits[arm]['seeds'][str(seed)] = dict(complete=finished, updates=len(train['updates']) if train else 0,
                    training=train, trained=trained, generation_count=len(records))
            run = 'base' if tag == 'base' else arm + '/' + tag
            rows = [score_row(r, truth[r['question_id']], records.get(r['request_id'])) | dict(run=run) for r in reqs]
            all_rows.extend(rows)
            summaries[run] = dict(actual_generations=len(records), expected_generations=224,
                                  evaluation_complete=eval_complete, metrics=summarize(rows + single_pairs(rows)))
        if complete_arm: complete_arms.append(arm)
    assert all(len(v) <= 1 for v in initializations.values()), 'Arm initializations differ at the same seed'
    complete = len(complete_arms) == 4
    assert allow_partial or complete, 'Four-arm experiment is incomplete'
    comparisons = {}
    base = [r for r in all_rows if r['run'] == 'base' and r['condition'] == 'paired']
    for run in summaries:
        if run == 'base': continue
        adapted = [r for r in all_rows if r['run'] == run and r['condition'] == 'paired']
        comparisons[run] = {k: difference(base, adapted, k) for k in ('labels_correct', 'change_correct', 'complete_answer_correct')}
    write_jsonl(output / 'per_request.jsonl', all_rows)
    dump(output / 'training_audit.json', audits)
    report = dict(complete=complete, complete_arms=complete_arms, actual_optimizer_updates=step_total,
                  discarded_interrupted_updates=discarded_steps, total_execution_optimizer_updates=step_total+discarded_steps,
                  expected_optimizer_updates=768, actual_generations=sum(r['actual_generations'] for r in summaries.values()),
                  expected_generations=2912, arm_jobs=arm_jobs, archive_hashes=archive_hashes,
                  runs=summaries, adapted_minus_base=comparisons,
                  same_seed_initializations_match=all(len(v) <= 1 for v in initializations.values()),
                  scorer_sha256=sha256(__file__), limitations=[
                      '64-question existing diagnostic set; not a new blind test or the entire 2006-question heldout set.',
                      'Seed results remain separate. Do not choose the best seed after looking at heldout results.',
                      'Gradient updates and categorical objectives are matched; actual compute and supervision token counts differ.',
                      'Checkpoint hashes are recorded in training receipts; parameter files remain on the compute center.'])
    dump(output / 'summary.json', report)
    print(json.dumps(dict(complete=complete, complete_arms=complete_arms, actual_optimizer_updates=step_total)))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipts', type=Path); p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--allow-partial', action='store_true')
    a = p.parse_args(); main(a.receipts, a.output, a.allow_partial)
