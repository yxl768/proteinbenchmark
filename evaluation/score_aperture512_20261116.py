"""Score the separately frozen full72 budget correction with unchanged scientific rules."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.supplementary_metrics_20261113 import summarize,single_pairs,difference

EXP=ROOT/'experiments/aperture512_20261116'
PARENT=ROOT/'experiments/aperture_distance_20261116'
OUT=ROOT/'review/aperture512_20261116/scored'


def main(archive,expected_sha):
    assert sha256(archive)==expected_sha
    lock=load(EXP/'packet.lock.json');protocol=load(EXP/'protocol.json')
    for name,key in [('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')]:
        assert sha256(EXP/name)==lock[key]
    assert sha256(ROOT/'cluster/aperture512_cpu_20261116.py')==lock['runner_sha256']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==protocol['scorer_sha256']
    for name,key in [('targets_private.jsonl','targets_private_sha256'),('questions_private.json','questions_sha256'),('family_components.json','family_components_sha256')]:
        assert sha256(EXP/name)==protocol[key] and (EXP/name).read_bytes()==(PARENT/name).read_bytes()
    assert (EXP/'requests.jsonl').read_bytes()==(PARENT/'requests.jsonl').read_bytes()
    assert sha256(PARENT/'protocol.json')==protocol['parent_protocol_sha256']
    reqs=read_jsonl(EXP/'requests.jsonl');byid={r['request_id']:r for r in reqs}
    targets={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    assert len(reqs)==len(byid)==len(targets)==72 and byid.keys()==targets.keys()
    for r in reqs:assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
    prefix=EXP.name+'/';responses={};runtimes=[]
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert json.loads(z.read(prefix+'packet.lock.json'))==lock
        for name,key in [('runner.py','runner_sha256'),('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')]:
            assert hashlib.sha256(z.read(prefix+name)).hexdigest()==lock[key]
        submission=json.loads(z.read(prefix+'submission.json'))
        assert '--partition=freecpuQ' in submission['command'] and '--array=0-2' in submission['command']
        entry=next(e for e in json.loads(z.read('monitor.json'))['entries'] if e['root']==EXP.name)
        job=submission['job'].split(';')[0];assert entry['job']==job and entry['responses']==72
        accounts=[s.split('|') for s in entry['sacct'].splitlines()]
        assert len(accounts)==3 and {s[1] for s in accounts}=={job+'_'+str(i) for i in range(3)}
        assert all(s[2:4]==['COMPLETED','0:0'] for s in accounts)
        parent={r['request_id']:r for name in z.namelist() if name.startswith(PARENT.name+'/results/responses/') and name.endswith('.json') for r in [json.loads(z.read(name))]}
        assert len(parent)==72 and parent.keys()==byid.keys()
        order=sorted(byid,key=lambda rid:(byid[rid]['task'],parent[rid]['input_tokens'],rid))
        batches=[order[i:i+8] for i in range(0,72,8)]
        for shard in range(3):
            rp=prefix+'results/'+str(shard)+'/'
            runtime=json.loads(z.read(rp+'runtime.json'));completion=json.loads(z.read(rp+'completion.json'))
            account=next(s for s in accounts if s[1]==job+'_'+str(shard))
            assert runtime['job']==completion['job']==account[0]
            assert runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['max_new_tokens']==512 and runtime['batch']==8
            for k in ['runner_sha256','requests_sha256','base_revision']:assert runtime[k]==lock[k]
            assigned=[rid for i,b in enumerate(batches) if i%3==shard for rid in b]
            assert runtime['assigned_request_ids']==completion['assigned_request_ids']==assigned
            assert runtime['shard']==completion['shard']==shard and completion['requests']==completion['actual_files']==24
            actual=[]
            for name in z.namelist():
                if not name.startswith(rp+'responses/') or not name.endswith('.json'):continue
                r=json.loads(z.read(name));rid=r['request_id']
                assert rid in assigned and rid not in responses and Path(name).stem==rid
                for k in ['question_id','pair_id','group','task','condition','prompt_sha256']:assert r[k]==byid[rid][k]
                assert r['job']==account[0] and r['runner_sha256']==lock['runner_sha256']
                assert 0<r['input_tokens']<=4096 and len(r['output_ids'])==r['output_tokens']<=512
                assert r['input_ids_sha256']==parent[rid]['input_ids_sha256'] and r['input_tokens']==parent[rid]['input_tokens']
                responses[rid]=r;actual.append(rid)
            assert set(actual)==set(assigned);runtimes.append(runtime)
        assert len(responses)==72
    rows=[score_row(r,targets[r['request_id']],responses[r['request_id']]) for r in reqs]
    for r in rows:r['at_token_limit']=responses[r['request_id']]['output_tokens']==512
    singles=single_pairs(rows);metrics=summarize(rows+singles)
    per_family={g:summarize([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    for c in protocol['conditions']:
        assert len({responses[r['request_id']]['input_ids_sha256'] for r in reqs if r['condition']==c})==8
    paired=[r for r in rows if r['condition']=='paired'];facts=[r for r in rows if r['condition']=='facts']
    write_jsonl(OUT/'per_request.jsonl',rows);write_jsonl(OUT/'single_pairs.jsonl',singles);dump(OUT/'per_family.json',per_family)
    report=dict(complete=True,actual_generations=72,questions=8,families=6,natural_stable_questions=6,changed_questions=2,
        scientific_scope=protocol['scope'],strict_pocket_composite_questions=0,metrics=metrics,
        facts_minus_paired={k:difference(paired,facts,k) for k in ['change_correct','distances_correct','complete_answer_correct']},
        runtimes=runtimes,slurm=entry,archive_sha256=expected_sha,allocated_cpu_hours=sum(int(s[4])*int(s[5]) for s in accounts)/3600,gpu_hours=0,
        scientific_scorer_sha256=protocol['scorer_sha256'],wrapper_sha256=sha256(__file__),output_repair=False,
        confidence_intervals=None,ci_reason='Six connected family groups; descriptive diagnostic only.',
        budget_correction=protocol['correction'],input_token_hash_matches_parent=72,original_batches_preserved=True,
        parent_results_overwritten=False,token_limit_reporting_threshold=512)
    dump(OUT/'summary.json',report)
    print(json.dumps(dict(complete=True,generations=72,conditions={c:{k:v[k] for k in ['json_valid','change_correct','complete_answer_correct']} for c,v in metrics.items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);a=p.parse_args();main(a.archive,a.sha256)
