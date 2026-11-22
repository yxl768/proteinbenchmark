"""Strict scoring and execution audit of the two new native experiment packets."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256,write_jsonl
from evaluation.score_remaining_qa_20261113 import score_row

PACKETS={'native_controls_20261115':('native_controls_cpu_20261115.py',36),
         'native_family_qa_20261115':('native_family_cpu_20261115.py',68)}
OUT=ROOT/'review/native_supplement_20261115'


def strict_score(req,target,response):
    result=score_row(req,target,response)
    if target['task']=='homointerface' and target['condition']!='sequence':
        for side in ('A','B'):
            w=result['parsed'].get('witness_'+side)
            if not isinstance(w,list) or len(w)!=2 or not all(isinstance(x,str) for x in w) or w[0].split(':')[0]==w[1].split(':')[0]:
                result['witnesses_correct']=False;result['complete_answer_correct']=False
    return result


def test_oracles():
    checked=0
    for packet in PACKETS:
        exp=ROOT/'experiments'/packet
        reqs={r['request_id']:r for r in read_jsonl(exp/'requests.jsonl')}
        for target in read_jsonl(exp/'targets_private.jsonl'):
            absent=target['condition']=='sequence';answer={}
            for side in ('A','B'):
                truth=target['states'][side]
                answer['answer_'+side]='insufficient_evidence' if absent else truth['answer']
                answer['distance_'+side]=None if absent else truth['distance']
                answer['witness_'+side]=None if absent else truth['witness']
            answer['change']='insufficient_evidence' if absent else target['change']
            req=reqs[target['request_id']]
            response=dict(raw_response=json.dumps(answer),output_tokens=1)
            assert strict_score(req,target,response)['complete_answer_correct'],req['request_id']
            malformed=dict(response,raw_response='Explanation: '+response['raw_response'])
            assert not strict_score(req,target,malformed)['complete_answer_correct']
            if target['task']=='homointerface' and not absent:
                broken=json.loads(response['raw_response']);w=broken['witness_A'];w[1]=w[0].split(':')[0]+':'+':'.join(w[1].split(':')[1:])
                assert not strict_score(req,target,dict(response,raw_response=json.dumps(broken)))['complete_answer_correct']
            checked+=1
    dump(OUT/'scorer_contract_test.json',dict(passed=True,oracle_cases=checked,non_JSON_prefix_rejected=True,homomer_same_chain_witness_rejected=True,
        scientific_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),wrapper_sha256=sha256(__file__)))
    print('ORACLE_AND_SCHEMA_CONTRACTS_PASSED',checked)


def score(archive,expected_sha,allow_partial=False):
    assert sha256(archive)==expected_sha,'Remote/local checksum mismatch'
    reports={}
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        monitor=json.loads(z.read('monitor.json'))
        for packet,(runner,expected) in PACKETS.items():
            prefix=packet+'/'
            if prefix+'submission.json' not in z.namelist():continue
            exp=ROOT/'experiments'/packet;lock=load(exp/'packet.lock.json');protocol=load(exp/'protocol.json')
            assert json.loads(z.read(prefix+'packet.lock.json'))==lock
            for name in ['requests.jsonl','protocol.json','runner.py','shared_loader.py','model_manifest.json']:
                assert hashlib.sha256(z.read(prefix+name)).hexdigest()==lock['files'][name],name
            assert sha256(exp/'requests.jsonl')==lock['files']['requests.jsonl']
            assert sha256(ROOT/'cluster'/runner)==lock['files']['runner.py']
            reqs=read_jsonl(exp/'requests.jsonl');targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')};byid={r['request_id']:r for r in reqs}
            assert len(reqs)==len(byid)==len(targets)==expected
            response={};runtimes={};audits={};completion={}
            submission=json.loads(z.read(prefix+'submission.json'));array_job=submission['job'].split(';')[0]
            entry=next(x for x in monitor['entries'] if x['root']==packet);assert entry['job']==array_job
            acct={x.split('|')[1]:x.split('|') for x in entry['sacct'].splitlines()}
            for shard in range(3):
                sub=prefix+'results/'+str(shard)+'/'
                if sub+'runtime.json' in z.namelist():
                    runtime=json.loads(z.read(sub+'runtime.json'));audit=json.loads(z.read(sub+'input_audit.json'))
                    assert runtime['shard']==shard and runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['gpu_seconds']==0
                    assert runtime['runner_sha256']==lock['files']['runner.py'] and runtime['requests_sha256']==lock['files']['requests.jsonl']
                    assert runtime['model_manifest_sha256']==lock['files']['model_manifest.json'] and runtime['protocol_sha256']==lock['files']['protocol.json']
                    assert runtime['max_new_tokens']==256 and runtime['max_input_tokens']==4096 and runtime['seed']==20261115 and not runtime['do_sample']
                    assert audit['passed'] and hashlib.sha256(z.read(sub+'input_audit.json')).hexdigest()==runtime['input_audit_sha256']
                    assert acct[array_job+'_'+str(shard)][0]==runtime['job']
                    runtimes[shard]=runtime;audits[shard]=audit
                if sub+'completion.json' in z.namelist():completion[shard]=json.loads(z.read(sub+'completion.json'))
                for name in z.namelist():
                    if not name.startswith(sub+'responses/') or not name.endswith('.json'):continue
                    r=json.loads(z.read(name));rid=r['request_id'];assert rid in byid and rid not in response
                    request=byid[rid]
                    for key in ['question_id','pair_id','group','condition','task','shard','prompt_sha256','pdb_files','sequence_sha256','projection_fusion']:
                        assert r[key]==request[key],(rid,key)
                    assert r['job']==runtimes[shard]['job'] and r['runner_sha256']==lock['files']['runner.py']
                    assert r['native_structure_blocks']==(0 if r['condition']=='sequence' else 2)
                    assert r['projection_fusion_flags']==[request['projection_fusion']]*2
                    assert 0<r['input_tokens']<=4096 and len(r['output_ids'])==r['output_tokens']<=256
                    response[rid]=r
            finished=len(response)==expected and len(completion)==3
            if finished:
                for shard,c in completion.items():
                    n=sum(r['shard']==shard for r in reqs)
                    assert c['requests']==c['actual_files']==n and c['job']==runtimes[shard]['job']
                    assert acct[array_job+'_'+str(shard)][2:4]==['COMPLETED','0:0']
            assert allow_partial or finished,packet+' incomplete'
            rows=[strict_score(r,targets[r['request_id']],response.get(r['request_id'])) for r in reqs]
            counts={}
            for task in sorted({r['task'] for r in rows}):
                for condition in protocol['conditions']:
                    rr=[r for r in rows if r['task']==task and r['condition']==condition]
                    counts[task+'/'+condition]=dict(n=len(rr),generated=sum(not r['missing'] for r in rr),**{k:sum(r[k] is True for r in rr) for k in ['json_valid','schema_valid','labels_correct','change_correct','distances_correct','witnesses_correct','complete_answer_correct','at_token_limit']})
            diversity=[]
            for condition in protocol['conditions']:
                rr=[r for r in reqs if r['condition']==condition];actual=[response[r['request_id']] for r in rr if r['request_id'] in response]
                diversity.append(dict(condition=condition,questions=len(rr),unique_prompts=len({r['prompt_sha256'] for r in rr}),actual=len(actual),unique_input_embeddings=len({r['input_embeddings_sha256'] for r in actual})))
                assert len({r['prompt_sha256'] for r in rr})==len(rr)
                if finished:assert len({r['input_embeddings_sha256'] for r in actual})==len(rr)
            report=dict(complete=finished,actual_generations=len(response),expected_generations=expected,source_archive_sha256=expected_sha,
                conditions=counts,input_diversity=diversity,input_audits=audits,slurm=entry,submission=submission,
                allocated_cpu_hours=sum(int(v[4])*int(v[5])/3600 for v in acct.values()),gpu_hours=0,
                strict_output_repair=False,independent_families=1 if packet=='native_controls_20261115' else 2,
                caveat='External diagnostic only. Few families, no family-generalization confidence interval. Homomer and heteromer tasks reported separately; same families are not new blind pocket tests.')
            targetout=OUT/'scored'/packet;write_jsonl(targetout/'per_request.jsonl',rows);dump(targetout/'summary.json',report)
            reports[packet]=dict(complete=finished,generations=len(response),conditions=counts)
    dump(OUT/'scored/overview.json',reports);print(json.dumps(reports))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--test-oracles',action='store_true');p.add_argument('--archive',type=Path);p.add_argument('--sha256');p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    if a.test_oracles:test_oracles()
    if a.archive:score(a.archive,a.sha256,a.allow_partial)
