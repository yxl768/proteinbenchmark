"""Frozen deterministic scoring; no LLM judging or post-hoc answer repair."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation.supplementary_metrics_20261113 import strict_object,near,describe,finite
from evaluation.pocket_qa_packet_20261114 import EXP

METRICS=('json_valid','schema_valid','label_correct','apertures_correct','volumes_correct','reachable_counts_correct','complete_answer_correct','missing','at_token_limit')

def score(req,target,response):
    error='missing_response' if response is None else None;obj={}
    if response is not None:
        try:obj=strict_object(response['raw_response'])
        except (TypeError,ValueError) as e:error=str(e)
    expected=target['expected'];schema=error is None and set(obj)==set(expected)
    correct={}
    for k,v in expected.items():
        if v is None:correct[k]=k in obj and obj[k] is None;schema &= correct[k]
        elif k=='more_open':
            correct[k]=obj.get(k)==v;schema &= obj.get(k) in ('A','B','insufficient_evidence')
        elif k.startswith('reachable'):
            correct[k]=type(obj.get(k)) is int and obj[k]==v;schema &= type(obj.get(k)) is int
        else:
            tolerance=.1 if k.startswith('aperture') else max(1,.02*v)
            correct[k]=near(obj.get(k),v,tolerance);schema &= finite(obj.get(k))
    return {k:req[k] for k in ('request_id','question_id','pair_id','group','condition','shard')}|dict(
        json_valid=error is None,schema_valid=bool(schema),label_correct=correct['more_open'],
        apertures_correct=all(correct['aperture_'+s] for s in ('A','B')),volumes_correct=all(correct['volume_'+s] for s in ('A','B')),
        reachable_counts_correct=all(correct['reachable_'+s] for s in ('A','B')),
        complete_answer_correct=bool(schema and all(correct.values())),missing=response is None,
        at_token_limit=response is not None and response['output_tokens']>=256,error=error,
        parsed=obj,correct_fields=correct)

def main(receipts,out,allow_partial=False):
    req=read_jsonl(EXP/'requests.jsonl');targets={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    lock=load(EXP/'packet.lock.json');assert sha256(EXP/'requests.jsonl')==lock['requests_sha256']
    request_map={r['request_id']:r for r in req};found={};completed=set();archive_hashes={};execution={}
    receipts=load(receipts);assert len({r['shard'] for r in receipts})==len(receipts)
    for r in receipts:
        archive=Path(r['archive']);shard=r['shard'];assert sha256(archive)==r['sha256'];archive_hashes[str(shard)]=r['sha256']
        with ZipFile(archive) as z:
            assert json.loads(z.read('packet.lock.json'))==lock
            names=z.namelist();assert len(names)==len(set(names))
            prefix='results/'+str(shard)+'/'
            runtime=json.loads(z.read(prefix+'runtime.json')) if prefix+'runtime.json' in names else None
            if runtime:
                assert runtime['shard']==shard and runtime['device']=='cpu' and runtime['dtype']=='float32'
                assert runtime['base_revision']==lock['base_revision'] and runtime['requests_sha256']==lock['requests_sha256']
                assert runtime['max_input_tokens']==49152 and runtime['max_new_tokens']==256 and runtime['batch']==1
            runner_sha=lock['runner_sha256'];amendment=None
            if 'amendment.json' in names:
                amendment=json.loads(z.read('amendment.json'))
                version='pocket_qa_chunked_v2_20261114' if amendment.get('previous_attempt_job')=='20546435' else 'pocket_qa_chunked_20261114'
                ap=ROOT/'experiments'/version/'amendment.json';assert amendment==load(ap)
                assert amendment['requests_sha256']==lock['requests_sha256'] and amendment['protocol_sha256']==lock['protocol_sha256']
                assert amendment['original_runner_sha256']==runner_sha
                runner_sha=amendment['runner_sha256'];assert runner_sha==sha256(ROOT/'cluster'/(version+'.py'))
                prefix='results/'+str(shard)+'/'
                if any(n.startswith(prefix+'responses/') for n in names):
                    validation=json.loads(z.read(prefix+'prefill_validation.json'))
                    assert validation['passed'] is True and validation['rtol']==1e-4 and validation['atol']==.002
                    assert [c['input_tokens'] for c in validation['checks']]==[2051,3073]
                    assert all(c['greedy_equal'] is True and c['chunk_size']==1024 for c in validation['checks'])
                    runtime=json.loads(z.read(prefix+'runtime.json'))
                    assert runtime['runner_sha256']==runner_sha and runtime['amendment_sha256']==sha256(ap)
                    assert runtime['prefill_chunk_size']==1024 and runtime['device']=='cpu'
                    execution[str(shard)]=dict(validation=validation,runtime=runtime)
            for name in names:
                if not name.startswith('results/'+str(shard)+'/'):continue
                if name.endswith('/completion.json'):
                    completion=json.loads(z.read(name));assert completion['requests']==completion['actual_files']==6
                    assert runtime and completion['job']==runtime['job'] and completion['shard']==shard;completed.add(shard)
                if '/responses/' in name and name.endswith('.json'):
                    row=json.loads(z.read(name));rid=row['request_id'];assert rid not in found
                    expected=request_map[rid];assert all(row[k]==expected[k] for k in expected if k!='prompt')
                    assert row['runner_sha256']==runner_sha
                    assert runtime and row['job']==runtime['job'] and runtime['runner_sha256']==runner_sha
                    assert len(row['output_ids'])==row['output_tokens']<=256 and 0<row['input_tokens']<=49152
                    if amendment:
                        assert row['prefill_chunk_size']==1024 and row['amendment_sha256']==sha256(ap)
                    found[rid]=row
    complete=len(found)==18 and completed=={0,1,2}
    if not allow_partial:assert complete,'Incomplete generation evidence'
    scored=[score(r,targets[r['request_id']],found.get(r['request_id'])) for r in req]
    conditions={c:{k:describe([r for r in scored if r['condition']==c],k) for k in METRICS} for c in load(EXP/'protocol.json')['conditions']}
    pairs=[]
    for q in sorted({r['question_id'] for r in scored}):
        a,b=[next(r for r in scored if r['question_id']==q and r['condition']==c) for c in ('full_atoms','se3_full_atoms')]
        pairs.append(dict(question_id=q,group=a['group'],label_consistent=a['json_valid'] and b['json_valid'] and a['parsed'].get('more_open')==b['parsed'].get('more_open'),both_correct=a['complete_answer_correct'] and b['complete_answer_correct']))
    summary=dict(complete=complete,requests=18,actual_responses=len(found),missing=18-len(found),questions=3,families=2,
        conditions=conditions,se3={k:describe(pairs,k) for k in ('label_consistent','both_correct')},archive_sha256=archive_hashes,
        requests_sha256=lock['requests_sha256'],targets_sha256=sha256(EXP/'targets_private.jsonl'),scorer_sha256=sha256(__file__),execution=execution,
        scope='Full deposited-heavy-atom coordinate-text QA and facts separately. Curation-selected three-pair/two-family diagnostic; not native structural-encoder LLM QA and not a new broad blind test.')
    write_jsonl(out/'per_request.jsonl',scored);dump(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipts',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args();main(a.receipts,a.output,a.allow_partial)
