"""Verify recovered BSA generations and grade the frozen 12-request denominator."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
EXP = HERE / 'bsa26'
FIELDS = ('area_A', 'area_B', 'delta_B_minus_A')
KEYS = {'answer', 'convention', *FIELDS}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text(encoding='utf8'))

def jsonl(p, key='request_id'):
    rows = [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines()]
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows)
    return result

def strict_object(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError('duplicate_key')
            d[k] = v
        return d
    def bad_constant(s):
        raise ValueError('nonfinite_constant')
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)
    if not isinstance(result, dict):
        raise ValueError('not_object')
    return result

def finite(x):
    return type(x) in (float, int) and math.isfinite(x)

def grade(raw, target):
    obj = {}
    error = 'missing_response' if raw is None else None
    if raw is not None:
        try:
            obj = strict_object(raw)
        except (ValueError, TypeError) as exc:
            error = str(exc)
    valid = error is None
    schema = (valid and set(obj) == KEYS and obj.get('answer') in ('increased','decreased','stable','insufficient')
              and type(obj.get('convention')) is str and all(obj.get(k) is None or finite(obj[k]) for k in FIELDS))
    label = valid and obj.get('answer') == target['answer']
    convention = valid and obj.get('convention') == 'BSA_total'
    numeric = {k: bool(valid and k in obj and (obj[k] is None if target[k] is None
                   else finite(obj[k]) and abs(obj[k]-target[k]) <= 50 + 1e-10)) for k in FIELDS}
    return dict(parsed=obj, parse_error=error, json_valid=valid, schema_valid=schema,
                answer_correct=label, convention_correct=convention, numeric_correct=numeric,
                absolute_errors={k: abs(obj[k]-target[k]) if target[k] is not None and finite(obj.get(k)) else None for k in FIELDS},
                unsupported_numeric_fields=[k for k in FIELDS if target[k] is None and finite(obj.get(k))],
                complete_correct=bool(schema and label and convention and all(numeric.values())), missing=raw is None)

def score(archive, expected_sha, partial=False):
    from tokenizers import Tokenizer
    assert sha(archive) == expected_sha
    prep = load(EXP/'preparation.json')
    for name, field in [('protocol.selection.json','protocol_sha256'),('requests.jsonl','requests_sha256'),('targets_private.jsonl','targets_sha256')]:
        assert sha(EXP/name) == prep[field]
    lock = load(EXP/'packet.lock.json')
    for name, digest in lock['files'].items():
        assert sha(EXP/name) == digest, name
    tok_audit = load(EXP/'token_audit.json')
    tok_path = HERE/'tokenizer/tokenizer.json'
    assert sha(tok_path) == tok_audit['tokenizer_sha256']
    tok = Tokenizer.from_file(str(tok_path))
    token_rows = {r['request_id']:r for r in tok_audit['rows']}
    reqs = jsonl(EXP/'requests.jsonl'); gold = jsonl(EXP/'targets_private.jsonl')
    assert reqs.keys() == gold.keys() and len(reqs) == 12
    with ZipFile(archive) as z:
        names = set(z.namelist())
        assert len(names) == len(z.namelist()) and z.testzip() is None
        read = lambda n: json.loads(z.read(n))
        assert read('packet.lock.json') == lock
        assert read('protocol.selection.json') == load(EXP/'protocol.selection.json')
        sub = read('submission.json'); assert sub['job'].isdigit()
        assert sub['packet_lock_sha256'] == sha(EXP/'packet.lock.json')
        acct = z.read('accounting.txt').decode()
        jobs = {line.split('|')[0]:line.split('|')[1] for line in acct.splitlines() if line}
        records = {}; tasks = []
        for task in range(3):
            pre = f'results/{task}/'
            rt = read(pre+'runtime.json') if pre+'runtime.json' in names else None
            done = read(pre+'complete.json') if pre+'complete.json' in names else None
            failure = read(pre+'failure.json') if pre+'failure.json' in names else None
            if rt:
                assert rt['task'] == task and rt['runner_sha256'] == lock['files']['runner.py']
                assert rt['dtype'] == 'float32' and rt['device'] == 'cpu' and rt['transformers'] == '5.19.0'
                assert rt['base_revision'] == lock['base_revision'] and rt['packet_lock_sha256'] == sha(EXP/'packet.lock.json')
                assert jobs[rt['job']] == sub['job']+'_'+str(task)
            task_rows = []
            for n in sorted(x for x in names if x.startswith(pre+'responses/') and x.endswith('.json')):
                r = read(n); rid = r['request_id']; q = reqs[rid]
                assert rid not in records and n == pre+'responses/'+rid+'.json'
                assert rt and r['job'] == rt['job'] and r['runner_sha256'] == rt['runner_sha256']
                assert r['packet_lock_sha256'] == sha(EXP/'packet.lock.json')
                assert all(r[k] == v for k,v in q.items() if k != 'prompt')
                assert hashlib.sha256(q['prompt'].encode()).hexdigest() == q['prompt_sha256']
                assert r['output_tokens'] == len(r['output_ids']) and 0 < r['output_tokens'] <= 256
                assert tok.decode(r['output_ids'], skip_special_tokens=True) == r['raw_response']
                assert r['input_tokens'] == token_rows[rid]['input_tokens']
                assert r['input_ids_sha256'] == token_rows[rid]['input_ids_sha256']
                assert r['generation'] == dict(do_sample=False,max_new_tokens=256,use_cache=True,**({'prefill_chunk_size':1024} if task else {}))
                expected_task = 0 if q['condition'] not in ('full_atoms','swapped_atoms','se3_atoms') else (1 if q['question_id']=='hb_ab' else 2)
                assert expected_task == task and finite(r['elapsed_seconds']) and r['elapsed_seconds'] >= 0
                records[rid] = r; task_rows.append(rid)
            if task_rows and task:
                val = read(pre+'prefill_validation.json')
                assert val['passed'] and len(val['checks']) == 2
            if done:
                assert len(task_rows) == done['requests'] == (6 if task==0 else 3)
                assert done['job'] == rt['job'] and not failure
            tasks.append(dict(task=task,actual=len(task_rows),complete=bool(done),failure=failure,runtime=rt))
        result_rows = []
        for rid,q in reqs.items():
            r = records.get(rid)
            result_rows.append({k:q[k] for k in ('request_id','question_id','condition')} |
                grade(r['raw_response'] if r else None,gold[rid]['target']) |
                dict(output_tokens=r['output_tokens'] if r else 0,input_tokens=r['input_tokens'] if r else 0,
                     elapsed_seconds=r['elapsed_seconds'] if r else 0,at_token_limit=bool(r and r['output_tokens']==256)))
        by_condition = []
        for c in load(EXP/'protocol.selection.json')['conditions']:
            rs = [r for r in result_rows if r['condition']==c]
            by_condition.append(dict(condition=c,denominator=len(rs),actual=sum(not r['missing'] for r in rs),
                **{k:sum(bool(r[k]) for r in rs) for k in ('json_valid','schema_valid','answer_correct','convention_correct','complete_correct')},
                numeric={k:dict(correct=sum(r['numeric_correct'][k] for r in rs),
                 available_predictions=sum(r['absolute_errors'][k] is not None for r in rs),
                 conditional_mae=(sum(r['absolute_errors'][k] for r in rs if r['absolute_errors'][k] is not None)/sum(r['absolute_errors'][k] is not None for r in rs)
                                  if any(r['absolute_errors'][k] is not None for r in rs) else None)) for k in FIELDS}))
        complete = len(records)==12 and all(t['complete'] for t in tasks)
        assert partial or complete, 'Incomplete batch: use --allow-partial for a status report, never final results'
        summary = dict(complete=complete,actual=len(records),expected=12,tasks=tasks,by_condition=by_condition,
          cases=2,independent_families=1,new_families=0,bootstrap_ci=None,
          archive=str(archive),archive_sha256=expected_sha,scorer_sha256=sha(__file__),
          generation_seconds=sum(r['elapsed_seconds'] for r in result_rows),accounting=acct,
          limitations=['Two related interfaces from one previously observed family. No family-population CI.',
                       'Isolated pair total protein BSA; not whole-tetramer buried area or ligand-inclusive area.',
                       'Finite surface sampling sensitivity does not represent coordinate uncertainty.',
                       'Missing model outputs remain in the frozen denominator; geometry output is not model output.'])
    out = EXP/'scored'/archive.stem; out.mkdir(parents=True,exist_ok=True)
    (out/'per_request.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in result_rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(complete=complete,actual=len(records),expected=12,by_condition=by_condition)))
    return summary

def selfcheck():
    gold = jsonl(EXP/'targets_private.jsonl')
    for r in gold.values():
        t = r['target']; assert grade(json.dumps(t),t)['complete_correct']
        if t['area_B'] is not None:
            half = {k:(v/2 if k in FIELDS else v) for k,v in t.items()}
            assert not grade(json.dumps(half),t)['complete_correct'], 'Half-area convention must fail'
        if t['area_B'] is None:
            zero = dict(t,area_B=0)
            assert not grade(json.dumps(zero),t)['complete_correct'], 'Unknown is not zero'
        assert not grade(None,t)['complete_correct']
        assert not grade('```json\n'+json.dumps(t)+'\n```',t)['complete_correct']
    t = gold['hb_ab__full_atoms']['target']
    for raw in ['{"answer":"decreased","answer":"decreased"}','{"area_A":NaN}',json.dumps(dict(t,area_A=True))]:
        assert not grade(raw,t)['complete_correct']
    assert not grade(json.dumps(gold['hb_ab__swapped_atoms']['target']),t)['complete_correct']
    print('BSA_SCIENTIFIC_SCORING_CONTROLS_PASS')

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path,nargs='?');p.add_argument('sha256',nargs='?')
    p.add_argument('--allow-partial',action='store_true');p.add_argument('--selfcheck',action='store_true');a=p.parse_args()
    if a.selfcheck:selfcheck()
    else:score(a.archive,a.sha256,a.allow_partial)
