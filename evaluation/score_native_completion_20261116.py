"""Verify archived execution, then apply the unchanged scientific scoring contract."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.supplementary_metrics_20261113 import single_pairs

EXP = ROOT/'experiments/native_completion_20261116'
OUT = ROOT/'review/native_completion_20261116'
METRICS = ['json_valid','schema_valid','labels_correct','change_correct','distances_correct',
           'witnesses_correct','complete_answer_correct','at_token_limit']


def strict_score(req, target, response):
    result = score_row(req, target, response)
    if target['task'] == 'homointerface':
        for side in ([target['side']] if target['side'] else ['A','B']):
            if target['condition'] == 'missing' and side == 'B':
                continue
            key = 'witness' if target['side'] else 'witness_'+side
            w = result['parsed'].get(key)
            if not isinstance(w,list) or len(w)!=2 or not all(isinstance(x,str) for x in w) or w[0].split(':')[0]==w[1].split(':')[0]:
                result['witnesses_correct'] = result['complete_answer_correct'] = False
    return result


def test_oracles():
    reqs = {r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')}
    n = 0
    for t in read_jsonl(EXP/'targets_private.jsonl'):
        a = {}
        for s in ([t['side']] if t['side'] else ['A','B']):
            suf = '' if t['side'] else '_'+s
            absent = t['condition']=='missing' and s=='B'
            a['answer'+suf] = 'insufficient_evidence' if absent else t['states'][s]['answer']
            a['distance'+suf] = None if absent else t['states'][s]['distance']
            a['witness'+suf] = None if absent else t['states'][s]['witness']
        if not t['side']:a['change']='insufficient_evidence' if t['insufficient'] else t['change']
        r=reqs[t['request_id']];v=dict(raw_response=json.dumps(a),output_tokens=1)
        assert strict_score(r,t,v)['complete_answer_correct'],t['request_id']
        assert not strict_score(r,t,dict(v,raw_response='Explanation '+v['raw_response']))['complete_answer_correct']
        if t['task']=='homointerface':
            k='witness' if t['side'] else 'witness_A'
            broken=json.loads(v['raw_response']);w=broken[k];w[1]=w[0].split(':')[0]+':'+':'.join(w[1].split(':')[1:])
            assert not strict_score(r,t,dict(v,raw_response=json.dumps(broken)))['complete_answer_correct']
        n+=1
    dump(OUT/'scorer_contract_test.json',dict(passed=True,oracle_cases=n,malformed_prefix_rejected=True,
        homomer_same_chain_witness_rejected=True,missing_B_abstention_supported=True,single_state_schema_supported=True,
        scientific_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),wrapper_sha256=sha256(__file__)))
    print('SCORER_CONTRACTS_PASSED',n)


def score(archive, expected_sha):
    assert sha256(archive)==expected_sha
    reqs=read_jsonl(EXP/'requests.jsonl');byid={r['request_id']:r for r in reqs}
    targets={t['request_id']:t for t in read_jsonl(EXP/'targets_private.jsonl')}
    lock=load(EXP/'packet.lock.json');p=load(EXP/'protocol.json');prefix=EXP.name+'/'
    assert len(reqs)==len(byid)==len(targets)==154
    assert sha256(EXP/'targets_private.jsonl')==p['targets_private_sha256']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==p['scientific_scorer_sha256']
    responses={};runtimes={};audits={};completions={}
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert json.loads(z.read(prefix+'packet.lock.json'))==lock
        for name in ['requests.jsonl','protocol.json','runner.py','shared_loader.py','model_manifest.json']:
            assert hashlib.sha256(z.read(prefix+name)).hexdigest()==lock['files'][name]
        for name in ['requests.jsonl','protocol.json']:assert sha256(EXP/name)==lock['files'][name]
        assert sha256(ROOT/'cluster/native_completion_cpu_20261116.py')==lock['files']['runner.py']
        submission=json.loads(z.read(prefix+'submission.json'));job=submission['job'].split(';')[0]
        entry=next(x for x in json.loads(z.read('monitor.json'))['entries'] if x['root']==EXP.name)
        assert entry['job']==job
        acct={x.split('|')[1]:x.split('|') for x in entry['sacct'].splitlines()}
        for shard in range(3):
            sub=prefix+'results/'+str(shard)+'/'
            runtime=json.loads(z.read(sub+'runtime.json'));audit=json.loads(z.read(sub+'input_audit.json'))
            c=json.loads(z.read(sub+'completion.json'));n=sum(r['shard']==shard for r in reqs)
            assert runtime['shard']==shard and runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['gpu_seconds']==0
            for key,name in [('runner_sha256','runner.py'),('requests_sha256','requests.jsonl'),('protocol_sha256','protocol.json'),('model_manifest_sha256','model_manifest.json')]:assert runtime[key]==lock['files'][name]
            assert runtime['max_new_tokens']==256 and runtime['max_input_tokens']==4096 and runtime['seed']==20261115 and not runtime['do_sample']
            assert audit['passed'] and hashlib.sha256(z.read(sub+'input_audit.json')).hexdigest()==runtime['input_audit_sha256']
            account=acct[job+'_'+str(shard)]
            assert account[0]==runtime['job']==c['job'] and account[2:4]==['COMPLETED','0:0']
            assert c['requests']==c['actual_files']==n
            runtimes[shard]=runtime;audits[shard]=audit;completions[shard]=c
            for name in z.namelist():
                if not name.startswith(sub+'responses/') or not name.endswith('.json'):continue
                r=json.loads(z.read(name));rid=r['request_id'];assert rid in byid and rid not in responses
                req=byid[rid]
                for key in ['question_id','pair_id','group','task','condition','shard','prompt_sha256','pdb_files','sequence_sha256','projection_fusion']:assert r[key]==req[key]
                assert r['job']==runtime['job'] and r['runner_sha256']==lock['files']['runner.py']
                assert r['native_structure_blocks']==len(req['pdb_files'])
                assert r['projection_fusion_flags']==[req['projection_fusion']]*2
                assert 0<r['input_tokens']<=4096 and r['output_tokens']==len(r['output_ids'])<=256
                responses[rid]=r
    assert len(responses)==154
    rows=[strict_score(r,targets[r['request_id']],responses[r['request_id']]) for r in reqs]
    counts=[]
    for family in sorted({r['group'] for r in rows}):
        rr=[r for r in rows if r['group']==family]
        for condition in p['conditions']:
            cc=[r for r in rr if r['condition']==condition]
            if cc:counts.append(dict(group=family,condition=condition,n=len(cc),**{k:sum(r[k] is True for r in cc) for k in METRICS}))
    pairs=single_pairs(rows)
    write_jsonl(OUT/'scored/per_request.jsonl',rows);write_jsonl(OUT/'scored/single_pairs.jsonl',pairs)
    report=dict(complete=True,actual_generations=154,expected_generations=154,questions=26,biological_families=3,new_families=0,
        conditions=counts,archive_sha256=expected_sha,submission=submission,slurm=entry,input_audits=audits,
        allocated_cpu_hours=sum(int(a[4])*int(a[5])/3600 for a in acct.values()),gpu_hours=0,
        strict_output_repair=False,scientific_scorer_sha256=p['scientific_scorer_sha256'],wrapper_sha256=sha256(__file__),
        limitations=['Artificial identical_A is not a natural stable pair.','Execution completion is separate from scientific task success.',
                     'Three previously used native families; no new strict-pocket blind family.','No intervals from three biological families.'])
    dump(OUT/'scored/summary.json',report)
    print(json.dumps(dict(complete=True,generations=154,conditions=counts),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--test-oracles',action='store_true');p.add_argument('--archive',type=Path);p.add_argument('--sha256');a=p.parse_args()
    if a.test_oracles:test_oracles()
    if a.archive:score(a.archive,a.sha256)
