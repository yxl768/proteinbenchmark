"""Freeze, run and score matched models on the experimentally characterized human lipid lid."""
from collections import defaultdict
from copy import deepcopy
import argparse
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

from tokenizers import Tokenizer
from transformers import AutoTokenizer
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import tocopherol_gate_20261121 as geometry
from evaluation import cryptobank_aperture_packet_20261118 as parent
from evaluation.aperture_followup_tools_20261117 import AGENT_INSTRUCTION,centroid_distance,fixed_workflow
from evaluation.native_family_packet_20261115 import freeze
from evaluation.remaining_qa_packet_20261111 import compact,build_question
from evaluation.aperture_followup_packet_20261117 import digest,remap,oracle
from evaluation.score_remaining_qa_20261113 import score_row

NAME='tocopherol_gate_qa_20261121'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
MODELS=['qwen35_9b','fold2reason','qwen35_9b_agent']
ASSETS=ROOT/'resources/qwen35_27b_20261027'
BASE=ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
PARENT=ROOT/'cluster/aperture_followup_cpu_20261117.py'


def build():
    q,=load(geometry.EXP/'questions_private.json')
    tok=AutoTokenizer.from_pretrained(ASSETS,local_files_only=True)
    for n in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']:assert sha256(ASSETS/n)==load(BASE)['files'][n]['sha256']
    user=lambda s:dict(role='user',content=[dict(type='text',text=s)])
    def ids(ms):return tok.apply_chat_template(ms,add_generation_prompt=True,enable_thinking=False)
    requests=[];targets=[];plans=[];preflight=[];fixed=None
    for arm in MODELS:
        ordering=[]
        for c in parent.CONDITIONS if arm!=MODELS[-1] else ['paired']:
            variant=deepcopy(q)
            if c=='identical_A':variant['atoms']['B']=deepcopy(variant['atoms']['A'])
            text,t=build_question(variant,'paired' if c in ('identical_A','renumber','anonymous') else c)
            head,raw=text.split('Data: ',1);data=json.loads(raw)
            if c.startswith('single_'):head=head.replace('Set delta=distance_B-distance_A. change must be exactly increased if delta>0.5, decreased if delta< -0.5, or stable otherwise. ','')
            if c=='sequence':
                data=dict(sequences={'protein':q['sequence']},query_patches=[[str(i)+':CA' for i in pp] for pp in q['positions']]);t['visible']=data
            if c in ('renumber','anonymous'):
                keys=sorted(data['A']['coordinates'],key=lambda k:digest(q['question_id']+'|'+k))
                mapping={k:(str(int(k.split(':')[0])+100) if c=='renumber' else str(i+1))+':CA' for i,k in enumerate(keys)}
                data=remap(data,mapping);t=remap(t,mapping)
            text=head+'Data: '+compact(data)
            meta=dict(request_id=digest(NAME+'|'+arm+'|'+c)[:24],question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],task='gate',condition=c,arm=arm)
            t.update(meta);req=dict(meta,prompt=text,prompt_sha256=digest(text));messages=[user((AGENT_INSTRUCTION if arm==MODELS[-1] else '')+text)]
            input_ids=ids(messages);expected=digest(json.dumps(input_ids));key=digest(q['question_id']+'|'+c)
            if arm!=MODELS[-1]:req['expected_input_ids_sha256']=expected
            answer=compact(oracle(t));correct=score_row(req,t,dict(raw_response=answer,output_tokens=1))
            assert correct['complete_answer_correct'] and len(tok.encode(answer,add_special_tokens=False))<512 and len(input_ids)+512<=4096
            if c=='paired':
                calculated,calls=fixed_workflow(data)
                assert score_row(req,t,dict(raw_response=compact(calculated),output_tokens=1))['complete_answer_correct']
                fixed=dict(answer=calculated,trace=calls,complete_answer_correct=True)
            if arm==MODELS[-1]:
                for side in ('A','B','A'):
                    messages.extend([dict(role='assistant',content=compact(dict(tool='centroid_distance',state=side))),
                                     user(compact(dict(tool_result=centroid_distance(data,side))))])
                    assert len(ids(messages))+512<=4096
            preflight.append(dict(request_id=req['request_id'],condition=c,arm=arm,input_tokens=len(input_ids),input_hash=expected))
            requests.append(req);targets.append(t);ordering.append((len(input_ids),key,req['request_id']))
        plans.append(dict(model='fold2reason' if arm=='fold2reason' else '9b',mode='agent' if arm==MODELS[-1] else 'direct',
                          request_ids=[i[-1] for i in sorted(ordering)]))
    assert len(requests)==len({r['request_id'] for r in requests})==23 and fixed
    assert [r['prompt_sha256'] for r in requests[:11]]==[r['prompt_sha256'] for r in requests[11:22]]
    freeze(EXP/'requests.jsonl',requests,True);freeze(EXP/'targets_private.jsonl',targets,True)
    freeze(EXP/'plan.json',plans);freeze(OUT/'preflight.json',preflight);freeze(OUT/'fixed.json',fixed)
    freeze(EXP/'protocol.json',dict(name=NAME,independent_pairs=1,independent_proteins=1,questions=1,model_conditions=23,
        models=MODELS,conditions=parent.CONDITIONS,geometry_registration=sha256(geometry.EXP/'protocol.json'),
        private_commitment=sha256(EXP/'targets_private.jsonl'),scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        model_revision=load(ROOT/'experiments/aperture_distance_20261116/packet.lock.json')['base_revision'],generation='Greedy FP32; 512 new tokens; exactly matching original experiment group geometry templates and model-visible prompts. Fixed geometry and optional three-call tool condition are included for the same question. Post hoc literature-gate diagnostic with unknown model pretraining exposure, no generalization interval.'))
    code=PARENT.read_text('utf8')
    for old,new in [("NAME='pb_ap_followup_20261117'","NAME='pb_gate_lid21'"),
                    ("shard=int(os.environ['SLURM_ARRAY_TASK_ID'])","shard=int(sys.argv[2])"),
                    ("save(ROOT/'results'/os.environ.get('SLURM_ARRAY_TASK_ID','unknown')/'failure.json'","save(ROOT/'results'/sys.argv[2]/'failure.json'")]:
        assert code.count(old)==1;code=code.replace(old,new)
    runner=OUT/'runner.py';compile(code,'runner.py','exec')
    if runner.is_file():assert runner.read_text('utf8')==code
    else:runner.write_text(code,encoding='utf8',newline='\n')
    files={'runner.py':runner,'job.py':ROOT/'cluster/tocopherol_gate_job_20261121.py','adapter_loader.py':ROOT/'cluster/original_tasks_20261110.py',
           'geometry_tools.py':ROOT/'evaluation/aperture_followup_tools_20261117.py','base.lock.json':BASE}
    files.update({n:EXP/n for n in ('requests.jsonl','protocol.json','plan.json')})
    adapter=load(ROOT/'experiments/aperture_followup_20261117/packet.lock.json')
    freeze(EXP/'packet.lock.json',dict(files={n:sha256(p) for n,p in files.items()},adapter_weights_sha256=adapter['adapter_weights_sha256'],
        adapter_config_sha256=adapter['adapter_config_sha256'],base_revision=load(EXP/'protocol.json')['model_revision'],evaluator_labels_in_packet=False))
    files['packet.lock.json']=EXP/'packet.lock.json';archive=OUT/(NAME+'.zip')
    with ZipFile(archive,'w') as z:
        for n,p in sorted(files.items()):z.writestr(ZipInfo(NAME+'/'+n,(2026,11,21,0,0,0)),p.read_bytes(),compress_type=ZIP_DEFLATED)
    freeze(OUT/'packet_receipt.json',dict(bytes=archive.stat().st_size,sha256=sha256(archive),path=archive.relative_to(ROOT).as_posix(),
        requests=len(requests),private_labels_exported=False,maximum_input_tokens=max(x['input_tokens'] for x in preflight)))
    print('GATE_PACKET',load(OUT/'packet_receipt.json'),flush=True)


def score(name,size,expected):
    dest=OUT/'received'/name;dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        hits=[p for p in (Path.home()/'Downloads').iterdir() if p.is_file() and p.stat().st_size==size and sha256(p)==expected]
        assert hits;shutil.copyfile(hits[0],dest)
    assert dest.stat().st_size==size and sha256(dest)==expected
    rq={r['request_id']:r for r in read_jsonl(EXP/'requests.jsonl')};gold={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    t=Tokenizer.from_file(str(ASSETS/'tokenizer.json'));lock=load(EXP/'packet.lock.json');scores=[];durations=[]
    with ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        get=lambda n:json.loads(z.read(n))
        assert get('protocol.json')==load(EXP/'protocol.json') and get('packet.lock.json')==lock
        job=get('submission.json')['job'];assert get('submission.json')['lock']==sha256(EXP/'packet.lock.json')
        for i,plan in enumerate(get('plan.json')):
            unit='results/'+str(i)+'/';runtime=get(unit+'runtime.json');complete=get(unit+'completion.json')
            assert runtime['job']==complete['job']==job and runtime['runner_sha256']==lock['files']['runner.py'] and runtime['all_weights_verified']
            assert runtime['dtype']=='float32' and runtime['adapter_modules_executed']==(248 if plan['model']=='fold2reason' else 0)
            assert complete['assigned_request_ids']==plan['request_ids'] and complete['actual_files']==len(plan['request_ids'])
            durations.append(complete['end']-runtime['start'])
            for rid in plan['request_ids']:
                r=get(unit+'responses/'+rid+'.json');q=rq[rid];g=gold[rid]
                assert r['job']==job and r['runner_sha256']==lock['files']['runner.py'] and r['prompt_sha256']==q['prompt_sha256']==digest(q['prompt'])
                assert t.decode(r['output_ids'],skip_special_tokens=True)==r['raw_response'] and 0<len(r['output_ids'])<=512
                if 'expected_input_ids_sha256' in q:assert r['input_ids_sha256']==q['expected_input_ids_sha256']
                for turn in r.get('generations',[]):
                    assert t.decode(turn['output_ids'],skip_special_tokens=True)==turn['raw_response']
                for call in r.get('tool_trace',[]):
                    assert call['result']==centroid_distance(json.loads(q['prompt'].split('Data: ',1)[1]),call['action']['state'])
                grade=score_row(q,g,r);grade['at_token_limit']=r['output_tokens']==512
                generations=r.get('generations') or [r]
                scores.append(dict(grade,arm=q['arm'],job=job,raw_response=r['raw_response'],actual_tool_calls=len(r.get('tool_trace',[])),
                    input_tokens=sum(x['input_tokens'] for x in generations),output_tokens=sum(x['output_tokens'] for x in generations)))
    assert len(scores)==len({r['request_id'] for r in scores})==23
    byarm=defaultdict(dict)
    for r in scores:byarm[r['arm']][r['condition']]=dict(full=r['complete_answer_correct'],change=r['change_correct'],distances=r['distances_correct'],witnesses=r['witnesses_correct'])
    path=OUT/'scores.jsonl';write_jsonl(path,scores)
    dump(OUT/'latest_verified.json',dict(complete=True,job=job,archive=dest.relative_to(ROOT).as_posix(),archive_sha256=expected,
        scored_rows_sha256=sha256(path),responses=23,questions=1,by_arm=byarm,tool_calls=sum(r['actual_tool_calls'] for r in scores),
        model_generating_seconds=sum(durations),input_tokens=sum(r['input_tokens'] for r in scores),output_tokens=sum(r['output_tokens'] for r in scores)))
    print('GATE_VERIFIED',[(a,sum(r['full'] for r in v.values()),len(v)) for a,v in byarm.items()],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['build','score']);ap.add_argument('archive',nargs='?')
    ap.add_argument('size',nargs='?',type=int);ap.add_argument('digest',nargs='?');a=ap.parse_args()
    if a.mode=='build':build()
    else:score(a.archive,a.size,a.digest)
