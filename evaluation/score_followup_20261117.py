"""Verify received execution records and score with the unchanged scientific contract."""
import argparse,hashlib,json,math
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256,write_jsonl
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.native_extension_preflight_20261117 import scoring as native_score
from evaluation.supplementary_metrics_20261113 import summarize,single_pairs
from evaluation.aperture_followup_tools_20261117 import centroid_distance

OUT=ROOT/'review/followup_20261117'
def score(archive,expected):
    assert sha256(archive)==expected
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        monitor=json.loads(z.read('monitor.json'));reports={}
        for name,count,isnative in [('aperture_followup_20261117',168,False),('native_extension_qa_20261117',99,True)]:
            exp=ROOT/'experiments'/name;prefix=name+'/'
            reqs=read_jsonl(exp/'requests.jsonl');targets={r['request_id']:r for r in read_jsonl(exp/'targets_private.jsonl')}
            assert len(reqs)==len(targets)==count;lookup={r['request_id']:r for r in reqs}
            protocol=load(exp/'protocol.json');lock=load(exp/'packet.lock.json');responses={};runtimes={};acct=[]
            assert sha256(exp/'targets_private.jsonl')==protocol['targets_private_sha256' if isnative else 'targets_sha256']
            assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==protocol['scientific_scorer_sha256' if isnative else 'scorer_sha256']
            entry=next((e for e in monitor['entries'] if e['root']==name),None)
            if entry:
                assert json.loads(z.read(prefix+'packet.lock.json'))==lock
                for file,h in lock['files'].items():
                    if isnative and file.startswith('inputs/'):continue
                    assert hashlib.sha256(z.read(prefix+file)).hexdigest()==h,file
                for file in ['requests.jsonl','protocol.json']:assert sha256(exp/file)==lock['files'][file]
                submission=json.loads(z.read(prefix+'submission.json'));acct=[s.split('|') for s in entry['sacct'].splitlines()]
                if isnative:
                    assert '--partition=freecpuQ' in submission['command'] and '--array=0-2' in submission['command']
                else:
                    for w in submission['waves']:
                        assert w['returncode']==0 and '--partition=freecpuQ' in w['command'] and '--cpus-per-task=32' in w['command']
                for file in z.namelist():
                    if file.startswith(prefix+'results/') and file.endswith('/runtime.json'):
                        rt=json.loads(z.read(file));assert rt['device']=='cpu' and rt['dtype']=='float32'
                        assert rt['runner_sha256']==lock['files']['runner.py']
                        assert rt['max_new_tokens']==(256 if isnative else 512) and rt['max_input_tokens']==4096
                        runtimes[rt['shard']]=rt
                for file in z.namelist():
                    if not file.startswith(prefix+'results/') or '/responses/' not in file or not file.endswith('.json'):continue
                    r=json.loads(z.read(file));rid=r['request_id'];assert rid in lookup and rid not in responses and Path(file).stem==rid
                    req=lookup[rid];rt=runtimes[r['shard']]
                    for k in ['question_id','pair_id','group','task','condition','prompt_sha256']:assert r[k]==req[k]
                    assert hashlib.sha256(req['prompt'].encode()).hexdigest()==req['prompt_sha256']
                    assert r['job']==rt['job'] and r['runner_sha256']==lock['files']['runner.py']
                    assert r['output_tokens']==len(r['output_ids'])<=(256 if isnative else 512)
                    if isnative:
                        assert r['native_structure_blocks']==len(req['pdb_files']) and r['projection_fusion_flags']==[req['projection_fusion']]*2
                        assert r['pdb_files']==req['pdb_files'] and r['sequence_sha256']==req['sequence_sha256']
                        audit=json.loads(z.read(prefix+'results/'+str(r['shard'])+'/input_audit.json'))
                        assert audit['passed'] and hashlib.sha256(z.read(prefix+'results/'+str(r['shard'])+'/input_audit.json')).hexdigest()==rt['input_audit_sha256']
                    else:
                        plan=load(exp/'plan.json')[r['shard']];assert rid in plan['request_ids'] and rt['plan']==plan and rt['all_weights_verified']
                        if plan['model']=='fold2reason':assert rt['adapter_modules']==248
                        if 'expected_input_ids_sha256' in req:assert r['input_ids_sha256']==req['expected_input_ids_sha256']
                        if req['arm']=='qwen9b_agent':
                            assert r['generation_count']==len(r['generations'])<=4 and r['tool_calls']==len(r['tool_trace'])<=3
                            data=json.loads(req['prompt'].split('Data: ',1)[1])
                            for tr in r['tool_trace']:
                                try:expected_tool=centroid_distance(data,tr['action']['state'])
                                except Exception as e:expected_tool={'error':str(e)}
                                assert tr['result']==expected_tool
                            if not r.get('technical_error'):assert r['raw_response']==r['generations'][-1]['raw_response']
                    assert r.get('technical_error') or 0<r['input_tokens']<=4096
                    responses[rid]=r
                assert len(responses)==entry['responses']
            rows=[]
            for r in reqs:
                result=(native_score if isnative else score_row)(r,targets[r['request_id']],responses.get(r['request_id']))
                result['arm']=r.get('arm','evolllama');result['at_token_limit']=r['request_id'] in responses and responses[r['request_id']]['output_tokens']==(256 if isnative else 512)
                rows.append(result)
            done=len(responses)==count and len(acct)==(3 if isnative else 8) and all(a[2:4]==['COMPLETED','0:0'] for a in acct)
            if done:
                for shard,rt in runtimes.items():
                    completion=json.loads(z.read(prefix+'results/'+str(shard)+'/completion.json'))
                    n=sum(r['shard']==shard for r in reqs) if isnative else len(load(exp/'plan.json')[shard]['request_ids'])
                    assert completion['requests']==completion['actual_files']==n and completion['job']==rt['job']
                    if not isnative and rt['plan']['model']=='fold2reason':assert rt['adapter_modules_executed']==248
            metrics={arm:summarize(rr+single_pairs(rr)) for arm in sorted({r['arm'] for r in rows}) for rr in [[r for r in rows if r['arm']==arm]]}
            report=dict(complete=done,expected_cases=count,actual_terminal_records=len(responses),actual_model_generations=sum(r.get('generation_count',1) for r in responses.values()),
                actual_agent_tool_calls=sum(r.get('tool_calls',0) for r in responses.values()),questions=9 if isnative else 8,groups=1 if isnative else 6,
                metrics=metrics,slurm=entry,allocated_cpu_hours=sum(int(a[4])*int(a[5])/3600 for a in acct),gpu_hours=0,
                technical_failures=[dict(request_id=k,error=r['technical_error']) for k,r in responses.items() if r.get('technical_error')],
                archive_sha256=expected,scorer_sha256=sha256(__file__),fixed_denominator=True,output_repair=False)
            dump(OUT/name/'summary.json',report);write_jsonl(OUT/name/'per_request.jsonl',rows);reports[name]=report
        dump(OUT/'summary.json',dict(complete=all(r['complete'] for r in reports.values()),cohorts=reports,archive_sha256=expected))
        print(json.dumps({n:{k:r[k] for k in ['complete','expected_cases','actual_terminal_records','actual_model_generations','actual_agent_tool_calls']} for n,r in reports.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);a=p.parse_args();score(a.archive,a.sha256)
