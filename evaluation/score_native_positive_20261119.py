"""Verify original output tokens and score prospective positive-control requests."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile
from tokenizers import Tokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_positive_calibration_20261119'
EXP,OUT=[ROOT/d/NAME for d in ['experiments','review']]
TOKENIZER=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json'
PACKET=OUT/'packet'


def strict_json(raw):
    def obj(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('duplicate key')
            d[k]=v
        return d
    def invalid(v):raise ValueError('non-finite numeric literal')
    try:
        d=json.loads(raw,object_pairs_hook=obj,parse_constant=invalid)
        return d if type(d) is dict else None
    except (ValueError,TypeError):return None


def equal(a,b):
    if type(b) in (float,int):
        return type(a) in (float,int) and math.isfinite(a) and a==b
    if type(a) is not type(b):return False
    if type(b) is dict:return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in b)
    if type(b) is list:return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def freeze_plan():
    assert sha256(TOKENIZER)==next(f['sha256'] for f in load(PACKET/'model_manifest.json')['files'] if f['path']=='llm/tokenizer.json')
    freeze(EXP/'scoring_plan.json',dict(scorer_sha256=sha256(__file__),private_gold_sha256=sha256(EXP/'gold.json'),tokenizer_sha256=sha256(TOKENIZER),
        strict_json='Exactly one JSON object, no duplicate keys or nonfinite constants, no prose/fence or repaired extraction.',
        complete='Exact expected field set and expected values/types; JSON int/float representations of the same finite numeric value are equivalent, bool is distinct. Array order and null are exact. Literal string exactness is a separate diagnostic, not required for semantic complete correctness.',
        denominator='Six controls per mode, split into3literal copies and3visible-fact controls. Twenty-four related requests are not24independent scientific specimens.',
        original_scores_unchanged=True,remote_job='20568856',remote_responses_at_freeze=0,source='Side-bar terminal showed PENDING(Priority), no response files.'))
    # These checks distinguish semantic success from invalid format and incorrect JSON types.
    assert equal(strict_json('{"x":1.0}'),{'x':1})
    for raw in ['prose {"x":1}','{"x":1,"x":1}','{"x":NaN}','[1]','{"x":true}']:
        assert not equal(strict_json(raw),{'x':1})
    dump(OUT/'scorer_contract.json',dict(passed=True,finite_numeric_equivalence=True,malformed_and_boolean_cases_rejected=5))
    print('SCORING_PLAN_FROZEN',flush=True)


def score(archive,expected):
    assert sha256(archive)==expected
    plan=load(EXP/'scoring_plan.json');assert sha256(__file__)==plan['scorer_sha256'] and sha256(EXP/'gold.json')==plan['private_gold_sha256']
    assert sha256(TOKENIZER)==plan['tokenizer_sha256']
    reqs=read_jsonl(PACKET/'requests.jsonl');lookup={r['request_id']:r for r in reqs};gold={r['question_id']:r for r in load(EXP/'gold.json')}
    lock=load(PACKET/'packet.lock.json');tok=Tokenizer.from_file(str(TOKENIZER));scored=[];seen=set()
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        def record(n):return json.loads(z.read(n))
        assert record('packet.lock.json')==lock
        for n,h in lock['files'].items():assert hashlib.sha256(z.read(n)).hexdigest()==h
        receipt=record('receipt.json');acct,=receipt['sacct'].strip().splitlines();a=acct.split('|')
        assert a[0]==a[1]==receipt['job']=='20568856' and a[2:4]==['COMPLETED','0:0']
        assert receipt['response_count']==24
        sub=record('submission.json');assert sub['job'].split(';')[0]==receipt['job']
        prefix='results/0/';run=record(prefix+'runtime.json');audit=record(prefix+'input_audit.json')
        assert run['job']==receipt['job'] and run['device']=='cpu' and run['dtype']=='float32' and run['threads']==24
        assert not run['do_sample'] and run['max_new_tokens']==256 and run['max_input_tokens']==4096 and run['seed']==20261115
        for k,n in [('runner','runner.py'),('requests','requests.jsonl'),('protocol','protocol.json'),('model_manifest','model_manifest.json')]:assert run[k+'_sha256']==lock['files'][n]
        assert hashlib.sha256(z.read(prefix+'input_audit.json')).hexdigest()==run['input_audit_sha256']
        assert audit['passed'] and audit['truncated_rows']==audit['reconstructed_rows']==0 and len(audit['files'])==2
        assert all(r['residues']==558 and len(r['chains'])==2 and r['all_backbone_present'] for r in audit['files'])
        c=record(prefix+'completion.json');assert c['requests']==c['actual_files']==24 and c['job']==receipt['job']
        for n in z.namelist():
            if not n.startswith(prefix+'responses/') or not n.endswith('.json'):continue
            r=record(n);rid=r['request_id'];assert rid==Path(n).stem and rid not in seen;seen.add(rid)
            q=lookup[rid]
            assert all(r[k]==v for k,v in q.items() if k not in ('prompt','sequences'))
            assert r['runner_sha256']==lock['files']['runner.py'] and r['job']==run['job']
            assert r['projection_fusion_flags']==[q['projection_fusion']]*2 and r['native_structure_blocks']==len(q['pdb_files'])
            assert r['input_tokens']<=4096 and r['output_tokens']==len(r['output_ids'])<=256
            raw=PreTrainedTokenizerBase.clean_up_tokenization(tok.decode(r['output_ids'],skip_special_tokens=True));assert raw==r['raw_response']
            parsed=strict_json(raw);g=gold[q['question_id']];valid=parsed is not None
            scored.append(dict(request_id=rid,question_id=q['question_id'],kind=q['kind'],condition=q['condition'],
                json_valid=valid,schema_valid=valid and parsed.keys()==g['expected'].keys(),complete_correct=equal(parsed,g['expected']),
                literal_exact=(raw==g['literal']) if g['literal'] is not None else None,
                at_token_limit=r['output_tokens']==256,input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],parsed=parsed,raw_response=raw))
        assert seen==lookup.keys()
    scored.sort(key=lambda r:(r['condition'],r['question_id']));write_jsonl(OUT/'per_request.jsonl',scored)
    groups=defaultdict(list)
    for r in scored:
        groups[r['condition'],'all'].append(r);groups[r['condition'],r['kind']].append(r)
    counts=[dict(condition=k[0],kind=k[1],n=len(rr),**{m:sum(r[m] is True for r in rr) for m in ['json_valid','schema_valid','complete_correct','literal_exact','at_token_limit']}) for k,rr in sorted(groups.items())]
    summary=dict(complete=True,job=receipt['job'],terminal_requests=24,raw_outputs_redecoded=24,independent_control_prompts=6,new_protein_questions=0,new_families=0,
        historical_scores_unchanged=True,by_condition=counts,input_audit=audit,archive_sha256=expected,
        allocated_cpu_hours=int(a[4])*int(a[5])/3600,gpu_hours=0,sacct=receipt['sacct'],
        limitations=['Synthetic language/format calibration only; no new geometry capability or blind-family result.','Prefix effects remain confounded by prefix length and official preparation; sequence and native comparisons are descriptive.'])
    dump(OUT/'scored_summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze-plan',action='store_true');p.add_argument('--archive',type=Path);p.add_argument('--sha256');a=p.parse_args()
    if a.freeze_plan:freeze_plan()
    if a.archive:score(a.archive,a.sha256)
