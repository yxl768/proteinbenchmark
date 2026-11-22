"""Verify every generation and tool decision before scoring the matched extension."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from transformers import AutoTokenizer
from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.supplementary_metrics_20261113 import summarize, single_pairs, difference
from evaluation.followup_diagnostics_20261117 import stats, consistency
from evaluation.aperture_followup_tools_20261117 import centroid_distance, AGENT_INSTRUCTION

NAME = 'aperture_matched_extension_20261118'
EXP = ROOT / 'experiments' / NAME
OUT = ROOT / 'review' / NAME


def score(archive, expected):
    assert sha256(archive) == expected
    reqs = {r['request_id']: r for r in read_jsonl(EXP / 'requests.jsonl')}
    targets = {r['request_id']: r for r in read_jsonl(EXP / 'targets_private.jsonl')}
    proto, lock, plans = [load(EXP / n) for n in ['protocol.json', 'packet.lock.json', 'plan.json']]
    assert len(reqs) == len(targets) == 161
    assert sha256(EXP / 'targets_private.jsonl') == proto['targets_sha256']
    assert sha256(ROOT / 'evaluation/score_remaining_qa_20261113.py') == proto['scorer_sha256']
    pre = {r['request_id']: r for r in load(OUT / 'preflight.json')['rows']}
    tok = AutoTokenizer.from_pretrained(ROOT / 'resources/qwen35_27b_20261027', local_files_only=True)
    def user(s):
        return dict(role='user', content=[dict(type='text', text=s)])
    def verify_generation(g, messages):
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        assert 0 < len(ids) == g['input_tokens'] <= 4096
        assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == g['input_ids_sha256']
        assert len(g['output_ids']) == g['output_tokens'] <= 512
        assert tok.decode(g['output_ids'], skip_special_tokens=True) == g['raw_response']
    raw, runtimes, checks = {}, {}, []
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        def get(n):
            return json.loads(z.read(n))
        receipt = get('receipt.json')
        assert receipt['experiment'] == NAME and receipt['response_count'] == 161 and receipt['state'] == 'COMPLETED'
        acct = receipt['sacct']
        assert len(acct) == 7 and all(a[2:4] == ['COMPLETED', '0:0'] for a in acct)
        assert len({a[0] for a in acct}) == 7
        assert get('packet.lock.json') == lock
        for n, h in lock['files'].items():
            assert hashlib.sha256(z.read(n)).hexdigest() == h, n
        submission = get('submission.json')
        assert submission['jobs'] == receipt['jobs'] and len(submission['waves']) == 3
        for wave, indices in zip(submission['waves'], ['0-2', '3-5', '6']):
            assert wave['returncode'] == 0 and '--array=' + indices in wave['command']
            assert '--partition=freecpuQ' in wave['command'] and '--cpus-per-task=32' in wave['command']
            assert '--job-name=pb_ap_matched_20261118' in wave['command']
        for shard, plan in enumerate(plans):
            rt = get(f'results/{shard}/runtime.json')
            done = get(f'results/{shard}/completion.json')
            assert rt['shard'] == done['shard'] == shard and rt['plan'] == plan
            assert rt['job'] == done['job'] and rt['job'] in {a[0] for a in acct}
            assert done['requests'] == done['actual_files'] == len(plan['request_ids'])
            assert done['assigned_request_ids'] == plan['request_ids']
            assert rt['device'] == 'cpu' and rt['dtype'] == 'float32' and rt['threads'] == 32
            assert rt['batch'] == 8 and rt['max_new_tokens'] == 512 and rt['max_input_tokens'] == 4096
            assert rt['runner_sha256'] == lock['files']['runner.py'] and rt['all_weights_verified']
            if plan['model'] == 'fold2reason':
                assert rt['adapter_modules'] == rt['adapter_modules_executed'] == 248
            else:
                assert rt['adapter_modules'] == rt['adapter_modules_executed'] == 0
            runtimes[shard] = rt
        for n in z.namelist():
            if not n.startswith('results/') or '/responses/' not in n or not n.endswith('.json'):
                continue
            r = get(n)
            rid = r['request_id']
            assert rid in reqs and rid not in raw and Path(n).stem == rid
            req = reqs[rid]
            assert all(r[k] == v for k, v in req.items() if k != 'prompt')
            assert hashlib.sha256(req['prompt'].encode()).hexdigest() == req['prompt_sha256']
            rt = runtimes[r['shard']]
            assert r['job'] == rt['job'] and r['runner_sha256'] == lock['files']['runner.py']
            assert rid in plans[r['shard']]['request_ids']
            if req['arm'] != 'qwen9b_agent':
                verify_generation(r, [user(req['prompt'])])
                assert r['input_ids_sha256'] == req['expected_input_ids_sha256'] == pre[rid]['initial_input_ids_sha256']
                count = 1
            else:
                assert r['tool_calls'] == len(r['tool_trace']) <= 3
                assert r['generation_count'] == len(r['generations']) <= 4
                data = json.loads(req['prompt'].split('Data: ', 1)[1])
                messages = [user(AGENT_INSTRUCTION + req['prompt'])]
                for i, g in enumerate(r['generations']):
                    verify_generation(g, messages)
                    if i == 0:
                        assert g['input_ids_sha256'] == pre[rid]['initial_input_ids_sha256']
                    if i < len(r['tool_trace']):
                        tr = r['tool_trace'][i]
                        assert json.loads(g['raw_response']) == tr['action'] and tr['turn'] == i + 1
                        assert set(tr['action']) == {'tool', 'state'} and tr['action']['tool'] == 'centroid_distance'
                        try:
                            result = centroid_distance(data, tr['action']['state'])
                        except Exception as exc:
                            result = {'error': str(exc)}
                        assert result == tr['result']
                        messages += [dict(role='assistant', content=g['raw_response']),
                                     user(json.dumps(dict(tool_result=result), separators=(',', ':')))]
                if not r.get('technical_error'):
                    assert r['raw_response'] == r['generations'][-1]['raw_response']
                    assert r['output_ids'] == r['generations'][-1]['output_ids']
                else:
                    assert r['technical_error'] == 'input_budget_exceeded_without_truncation'
                    assert len(tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)) > 4096
                count = len(r['generations'])
            raw[rid] = r
            checks.append(dict(request_id=rid, generations_redecoded=count, input_hashes_reproduced=count))
    assert raw.keys() == reqs.keys()
    rows = []
    for rid, req in reqs.items():
        r = score_row(req, targets[rid], raw[rid])
        r.update(arm=req['arm'], at_token_limit=raw[rid]['output_tokens'] == 512,
                 input_tokens=raw[rid]['input_tokens'], output_tokens=raw[rid]['output_tokens'])
        rows.append(r)
    write_jsonl(OUT / 'per_request.jsonl', rows)
    arms, diagnostics, comparison = {}, {}, {}
    baseline = read_jsonl(ROOT / 'review/cryptobank_aperture_20261118/per_request.jsonl')
    for arm in proto['arms']:
        rr = [r for r in rows if r['arm'] == arm]
        arms[arm] = summarize(rr + (single_pairs(rr) if arm != 'qwen9b_agent' else []))
        diagnostics[arm] = dict(conditions={c:stats([r for r in rr if r['condition']==c], targets, raw)
                                           for c in sorted({r['condition'] for r in rr})},
                                consistency=consistency(rr, targets) if arm != 'qwen9b_agent' else {})
        comparison[arm] = {c:difference([r for r in baseline if r['condition']==c],
                                      [r for r in rr if r['condition']==c], 'complete_answer_correct')
                           for c in ['paired','facts'] if any(r['condition']==c for r in rr)}
    generations = [g for r in raw.values() for g in r.get('generations', [r])]
    result = dict(complete=True, questions=7, groups=4, actual_terminal_records=len(raw),
        actual_model_generations=len(generations), actual_agent_tool_calls=sum(r.get('tool_calls',0) for r in raw.values()),
        metrics=arms, matched_base9b_comparison=comparison,
        input_tokens=sum(g['input_tokens'] for g in generations), output_tokens=sum(g['output_tokens'] for g in generations),
        allocated_cpu_hours=sum(int(a[4])*int(a[5])/3600 for a in acct), gpu_hours=0,
        jobs=receipt['jobs'], accounting=acct, archive_sha256=expected,
        raw_generations_redecoded=sum(r['generations_redecoded'] for r in checks),
        technical_failures=[r['request_id'] for r in raw.values() if r.get('technical_error')],
        original_scoring_changed=False, exploratory=True, prior_9B_threads=24, new_threads=32,
        strict_blind_test=False, per_request_sha256=sha256(OUT / 'per_request.jsonl'))
    dump(OUT / 'scored_summary.json', result)
    dump(OUT / 'generation_audit.json', dict(passed=True, checks=checks, archive_sha256=expected))
    dump(OUT / 'diagnostics.json', diagnostics)
    print(json.dumps({k:result[k] for k in ['complete','actual_terminal_records','actual_model_generations','actual_agent_tool_calls','allocated_cpu_hours']}))
    print(json.dumps({a:{c:m[c]['complete_answer_correct'] for c in ['paired','facts'] if c in m} for a,m in arms.items()}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('--sha256', required=True)
    a = p.parse_args()
    score(a.archive, a.sha256)
