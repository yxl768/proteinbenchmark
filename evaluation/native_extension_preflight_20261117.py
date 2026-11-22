"""Check schema, missing evidence, identifiers and input/output budgets before upload."""
import json
from tokenizers import Tokenizer
from conformation_grounding.io import ROOT,load,read_jsonl,dump,sha256
from evaluation.score_native_completion_20261116 import strict_score
from evaluation.score_remaining_qa_20261113 import score_row

EXP=ROOT/'experiments/native_extension_qa_20261117'
OUT=ROOT/'review/native_pool_extension_20261117'
def scoring(r,t,a):return score_row(r,t,a) if t['condition']=='sequence' else strict_score(r,t,a)
def main():
    reqs=read_jsonl(EXP/'requests.jsonl');targets={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    tokpath=ROOT/'resources/native_multichain_20261115/evolllama/models/llm/tokenizer.json';tok=Tokenizer.from_file(str(tokpath));checks=[]
    for r in reqs:
        t=targets[r['request_id']];a={}
        for s in ([t['side']] if t['side'] else ['A','B']):
            suf='' if t['side'] else '_'+s;absent=t['condition']=='sequence' or (t['condition']=='missing' and s=='B')
            a['answer'+suf]='insufficient_evidence' if absent else t['states'][s]['answer']
            a['distance'+suf]=None if absent else t['states'][s]['distance']
            a['witness'+suf]=None if absent else t['states'][s]['witness']
        if not t['side']:a['change']='insufficient_evidence' if t['insufficient'] else t['change']
        answer=json.dumps(a);response=dict(raw_response=answer,output_tokens=1)
        assert scoring(r,t,response)['complete_answer_correct'],r['request_id']
        assert not scoring(r,t,dict(response,raw_response='Explanation '+answer))['complete_answer_correct']
        n=len(tok.encode(answer,add_special_tokens=False).ids);assert n+1<=256
        count=len(tok.encode(r['prompt'],add_special_tokens=False).ids)+sum(len(s) for s in r['sequences'])+128
        assert count<=4096
        for f in r['pdb_files']:assert sha256(EXP/f['path'])==f['sha256']
        checks.append(dict(request_id=r['request_id'],oracle_tokens=n,conservative_input_bound=count,condition=r['condition']))
    assert len(checks)==99
    report=dict(passed=True,oracle_cases=99,malformed_prefix_rejected=99,max_oracle_tokens=max(x['oracle_tokens'] for x in checks),max_conservative_input_bound=max(x['conservative_input_bound'] for x in checks),rows=checks,tokenizer_sha256=sha256(tokpath),strict_scorer_sha256=sha256(ROOT/'evaluation/score_native_completion_20261116.py'),sequence_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),script_sha256=sha256(__file__))
    dump(OUT/'qa_preflight.json',report)
    print({k:report[k] for k in ['passed','oracle_cases','max_oracle_tokens','max_conservative_input_bound']})
if __name__=='__main__':main()
