"""Prospective diagnostic extension on all eight already exposed aperture questions."""
import base64,copy,hashlib,json
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from transformers import AutoTokenizer
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.aperture_followup_tools_20261117 import centroid_distance,fixed_workflow,AGENT_INSTRUCTION

EXP=ROOT/'experiments/aperture_followup_20261117'
OUT=ROOT/'review/aperture_followup_20261117'
PARENT=ROOT/'experiments/aperture512_20261116'
ARCHIVE=ROOT/'review/guide_completion_20261116/received_complete/guide_completion_snapshot.zip'
def digest(v):return hashlib.sha256(v.encode()).hexdigest()
def remap(x,m):
    if isinstance(x,str):return m.get(x,x)
    if isinstance(x,list):return [remap(v,m) for v in x]
    if isinstance(x,dict):return {remap(k,m):remap(v,m) for k,v in x.items()}
    return x
def oracle(t):
    a={}
    for s in ([t['side']] if t['side'] else ['A','B']):
        suffix='' if t['side'] else '_'+s
        absent=t['condition']=='sequence' or (t['condition']=='missing' and s=='B')
        a['distance'+suffix]=None if absent else t['states'][s]['distance']
        a['witness'+suffix]=None if absent else t['states'][s]['witness']
    if not t['side']:a['change']='insufficient_evidence' if t['insufficient'] else t['change']
    return a

def main():
    assert sha256(ARCHIVE)=='723eeeea1ae5bb220a5f7dc8ba917525d57cd8f8e34412fe368390d8132bdc01'
    parent=read_jsonl(PARENT/'requests.jsonl');truth={r['request_id']:r for r in read_jsonl(PARENT/'targets_private.jsonl')}
    with ZipFile(ARCHIVE) as z:
        previous={r['request_id']:r for n in z.namelist() if n.startswith(PARENT.name+'/results/') and '/responses/' in n for r in [json.loads(z.read(n))]}
    assert len(parent)==len(previous)==72
    base=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
    strong=ROOT/'deliverables/strong_evaluation_20261027/checkpoint_expected.json'
    assets=ROOT/'resources/qwen35_27b_20261027'
    for n in ['tokenizer.json','chat_template.jinja','tokenizer_config.json']:
        assert sha256(assets/n)==load(base)['files'][n]['sha256']==load(strong)['files'][n]['sha256']
    tok=AutoTokenizer.from_pretrained(assets,local_files_only=True)
    def tokens(text):return tok.apply_chat_template([dict(role='user',content=[dict(type='text',text=text)])],add_generation_prompt=True,enable_thinking=False)
    for r in parent:assert digest(json.dumps(tokens(r['prompt'])))==previous[r['request_id']]['input_ids_sha256']
    requests=[];targets=[];mappings=[];preflight=[];fixed=[];agent_histories=[]
    def add(source,arm,condition,prompt,t):
        rid=digest('aperture_followup_20261117|'+arm+'|'+source['question_id']+'|'+condition)[:24]
        meta={k:source[k] for k in ['question_id','pair_id','group','task']}
        meta.update(request_id=rid,arm=arm,condition=condition,source_request_id=source['request_id'])
        r=dict(meta,prompt=prompt,prompt_sha256=digest(prompt));t=dict(t,**meta)
        if arm in ['fold2reason','qwen27b']:r['expected_input_ids_sha256']=previous[source['request_id']]['input_ids_sha256']
        answer=json.dumps(oracle(t));assert score_row(r,t,dict(raw_response=answer,output_tokens=1))['complete_answer_correct']
        input_ids=tokens((AGENT_INSTRUCTION if arm=='qwen9b_agent' else '')+prompt)
        n=len(tok.encode(answer,add_special_tokens=False));assert n+1<=512 and len(input_ids)<=4096
        preflight.append(dict(request_id=rid,input_tokens=len(input_ids),oracle_tokens=n,input_ids_sha256=digest(json.dumps(input_ids))))
        requests.append(r);targets.append(t);return r,t
    for arm in ['fold2reason','qwen27b']:
        for r in parent:add(r,arm,r['condition'],r['prompt'],copy.deepcopy(truth[r['request_id']]))
    paired=[r for r in parent if r['condition']=='paired'];assert len(paired)==8
    for r in paired:
        t=truth[r['request_id']];prefix,raw=r['prompt'].split('Data: ',1);data=json.loads(raw)
        keys=sorted(set(data['A']['coordinates'])|set(data['B']['coordinates']))
        for c in ['renumber','anonymous']:
            ordered=sorted(keys,key=lambda k:digest(r['question_id']+'|'+k))
            m={k:str(int(k.split(':')[0])+100)+':CA' for k in keys} if c=='renumber' else {k:str(i+1)+':CA' for i,k in enumerate(ordered)}
            assert len(m)==len(set(m.values()))
            tt=remap(copy.deepcopy(t),m);dd=remap(data,m)
            rr,tt=add(r,'qwen9b_controls',c,prefix+'Data: '+json.dumps(dd,separators=(',',':')),tt)
            mappings.append(dict(request_id=rr['request_id'],mapping=m))
            for s in ['A','B']:assert abs(centroid_distance(dd,s)['distance']-t['states'][s]['distance'])<1e-10
            wrong=oracle(tt);wrong['witness_A']=t['states']['A']['witness']
            assert not score_row(rr,tt,dict(raw_response=json.dumps(wrong),output_tokens=1))['complete_answer_correct']
        rr,tt=add(r,'qwen9b_agent','paired',r['prompt'],copy.deepcopy(t))
        answer,trace=fixed_workflow(data)
        assert score_row(r,t,dict(raw_response=json.dumps(answer),output_tokens=1))['complete_answer_correct']
        for s in ['A','B']:
            points=[np.array([data[s]['coordinates'][a] for a in patch],dtype=np.float64).mean(axis=0) for patch in data[s]['query_patches']]
            assert abs(float(np.linalg.norm(points[1]-points[0]))-answer['distance_'+s])<1e-10
        fixed.append(dict(request_id=r['request_id'],question_id=r['question_id'],raw_response=json.dumps(answer),output_tokens=0,tool_trace=trace,score=score_row(r,t,dict(raw_response=json.dumps(answer),output_tokens=0))))
        ms=[dict(role='user',content=[dict(type='text',text=AGENT_INSTRUCTION+r['prompt'])])]
        lengths=[len(tok.apply_chat_template(ms,add_generation_prompt=True,enable_thinking=False))]
        for s in ['A','B','A']:
            ms += [dict(role='assistant',content=json.dumps(dict(tool='centroid_distance',state=s),separators=(',',':'))),dict(role='user',content=[dict(type='text',text=json.dumps(dict(tool_result=centroid_distance(data,s)),separators=(',',':')))])]
            lengths.append(len(tok.apply_chat_template(ms,add_generation_prompt=True,enable_thinking=False)))
        assert max(lengths)<=4096
        agent_histories.append(dict(request_id=rr['request_id'],canonical_three_call_input_lengths=lengths))
    assert len(requests)==len(targets)==168 and len({r['request_id'] for r in requests})==168
    plan=[dict(model='9b',mode='direct',request_ids=[r['request_id'] for r in requests if r['arm']=='qwen9b_controls'])]
    order=sorted(parent,key=lambda r:(r['task'],previous[r['request_id']]['input_tokens'],r['request_id']))
    batches=[order[i:i+8] for i in range(0,72,8)]
    for arm in ['fold2reason','qwen27b']:
        lookup={r['source_request_id']:r['request_id'] for r in requests if r['arm']==arm}
        for shard in range(3):plan.append(dict(model='27b' if arm=='qwen27b' else arm,mode='direct',request_ids=[lookup[r['request_id']] for i,b in enumerate(batches) if i%3==shard for r in b]))
    plan.append(dict(model='9b',mode='agent',request_ids=[r['request_id'] for r in requests if r['arm']=='qwen9b_agent']))
    assert sorted(k for p in plan for k in p['request_ids'])==sorted(r['request_id'] for r in requests)
    freeze(EXP/'requests.jsonl',requests,True);freeze(EXP/'targets_private.jsonl',targets,True);freeze(EXP/'identifier_mappings_private.json',mappings);freeze(EXP/'plan.json',plan)
    protocol=dict(date='2026-11-17',scope='Posthoc same-question diagnostic extension. All eight previously exposed aperture-distance questions, six groups; no new family-blind claim, no composite pocket or functional gating claim.',
        requests=168,direct_model_generations=160,agent_cases=8,agent_generation_limit=32,fixed_tool_cases=8,fixed_actual_tool_calls=16,questions=8,groups=6,
        parent_protocol_sha256=sha256(PARENT/'protocol.json'),parent_requests_sha256=sha256(PARENT/'requests.jsonl'),parent_archive_sha256=sha256(ARCHIVE),
        targets_sha256=sha256(EXP/'targets_private.jsonl'),mappings_sha256=sha256(EXP/'identifier_mappings_private.json'),
        base_model='Qwen/Qwen3.5-9B',base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',strong_model='Qwen/Qwen3.5-27B',strong_revision='fc05daec18b0a78c049392ed2e771dde82bdf654',
        adapter='Existing seed20260729 Fold2Reason; unchanged248 FP32 BA forward hooks; no new training.',
        controls='Renumber all residue IDs by+100; anonymous deterministic permutation to integer aliases. Coordinates, query membership and witnesses mapped together. Baseline already omits protein names, so anonymity measures residue-identifier dependence only.',
        baselines='Both additional models receive byte-identical original72 prompts, including sequence/missing/facts/single and E3 controls; preserve original sorted batches8 modulo3.',
        agent='Optional model-selected centroid_distance calls, max3tools/4generationturns. Tool sees only visible coordinates, not labels. No auto-added facts or repaired answers. Fixed16 calls reported separately from agent.',
        seed=20261117,device='cpu',dtype='float32',batch=8,max_input_tokens=4096,max_new_tokens=512,do_sample=False,output_repair=False,training=False,
        technical_failures='Over-budget continuations retain fixed denominator with explicit technical error, no truncation; no silent retry.',
        scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),builder_sha256=sha256(__file__),freecpuQ_only=True,array_tasks=8,max_concurrent=3,hours_per_task=6)
    freeze(EXP/'protocol.json',protocol)
    runner=ROOT/'cluster/aperture_followup_cpu_20261117.py'
    payload={runner:'runner.py',ROOT/'cluster/original_tasks_20261110.py':'adapter_loader.py',ROOT/'evaluation/aperture_followup_tools_20261117.py':'geometry_tools.py',base:'base.lock.json',strong:'strong.lock.json'}
    for n in ['requests.jsonl','plan.json','protocol.json']:payload[EXP/n]=n
    for p,n in payload.items():
        if p.suffix=='.py':compile(p.read_text(encoding='utf8'),n,'exec')
    lock=dict(files={n:sha256(p) for p,n in payload.items()},adapter_weights_sha256='0636a4e9da024c1b202b1e5612ceb37315f04450a0080c5ff4d22e265d6ff8d5',adapter_config_sha256='f8e43a32971164a2967939b2d4fc1aa394ab2d9a3e57ef41cff7e53e704c931d',evaluator_labels_in_packet=False)
    freeze(EXP/'packet.lock.json',lock);payload[EXP/'packet.lock.json']='packet.lock.json'
    archive=ROOT/'deliverables/aperture_followup_20261117.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p,n in payload.items():z.write(p,n)
    code=('import base64,hashlib,io,pathlib,zipfile,subprocess\n'
        +'b=base64.b64decode('+repr(base64.b64encode(archive.read_bytes()).decode())+')\n'
        +'assert hashlib.sha256(b).hexdigest()=='+repr(sha256(archive))+'\n'
        +"p=pathlib.Path.home()/'aperture_followup_20261117';p.mkdir(exist_ok=True)\n"
        +'z=zipfile.ZipFile(io.BytesIO(b));assert set(z.namelist())=='+repr(set(payload.values()))+'\n'
        +'for n in z.namelist():\n q=p/n\n if q.exists():assert q.read_bytes()==z.read(n),n\n else:q.write_bytes(z.read(n))\n'
        +"if not (p/'submission.json').exists():subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(p/'runner.py'),'submit'])\n"
        +"else:print('ALREADY_SUBMITTED')\n")
    (ROOT/'deliverables/af.py').write_text(code,encoding='utf8',newline='\n')
    dump(OUT/'preflight.json',dict(passed=True,oracle_cases=168,prompt_hash_matches_parent=144,parent_actual_input_token_hash_matches=72,max_input_tokens=max(r['input_tokens'] for r in preflight),max_oracle_tokens=max(r['oracle_tokens'] for r in preflight),preflight=preflight,agent_histories=agent_histories,archive_bytes=archive.stat().st_size,archive_sha256=sha256(archive)))
    freeze(OUT/'fixed_tool_results.json',dict(complete=True,model_generations=0,actual_tool_calls=16,cases=fixed))
    print(json.dumps(dict(frozen=True,requests=168,shards=[len(p['request_ids']) for p in plan],fixed_tool_complete=8,max_oracle_tokens=max(r['oracle_tokens'] for r in preflight),archive_sha256=sha256(archive))))

if __name__=='__main__':main()
