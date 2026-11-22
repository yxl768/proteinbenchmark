"""Audited CPU continuation of the frozen E6 experiment; no changed learning objective.

Completed adapters are hash-checked and loaded before generating missing answers.
An interrupted training seed without a final adapter is archived and restarted
from its original seed. The old runner lacks RNG state, so resume.pt is not used
to pretend an exactly resumed optimization trajectory.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import signal
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
MODEL=Path.home()/'proteinvlm_smoke/models/qwen35_9b'
NAME='pb_e6_continue_20261113'
ARMS=['single_state','paired','paired_plus_invariance','paired_plus_evidence']


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())
def compact(x):return json.dumps(x,separators=(',',':'),ensure_ascii=True,allow_nan=False)


def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(compact(x)+'\n');tmp.replace(p)


def restore_verified_adapter(torch,adapters,checkpoint,trained,digest):
    assert sha(checkpoint)==trained['checkpoint_sha256'],'Final checkpoint file hash mismatch'
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert set(weights)==set(adapters)
    for name,module in adapters.items():
        assert set(weights[name])=={'a','b'}
        for key in ('a','b'):
            assert weights[name][key].shape==getattr(module,key).shape
            assert weights[name][key].dtype==torch.float32 and torch.isfinite(weights[name][key]).all()
    with torch.no_grad():
        for name,module in adapters.items():
            for key in ('a','b'):getattr(module,key).copy_(weights[name][key])
    assert digest()==trained['final_adapter_sha256'],'Restored parameter digest mismatch'


def move_input(data,motion=True,renumber=True):
    result=copy.deepcopy(data)
    for side,s in result.items():
        mapping={a:('chain_7:'+str(int(a.split(':')[1])+503)+':CA' if renumber else a) for a in s['query_atoms']}
        s['coordinates']={mapping[k]:([round(-v[1]+11,4),round(v[0]-7,4),round(v[2]+3,4)] if motion else v) for k,v in s['coordinates'].items()}
        s['query_atoms']=[mapping[a] for a in s['query_atoms']]
    return result


def prompt(data,side=None):
    rule='A contact means the Euclidean distance between the two query CA atoms is strictly less than 8 angstrom. '
    if side is None:
        rule+=('Two conformations A and B have exactly the same sequence and query correspondence. '
            'Return one JSON object: {"answer_A":"contact or no_contact","answer_B":"contact or no_contact",'
            '"change":"gained or lost or retained or absent","distance_A":number,"distance_B":number,'
            '"atoms_A":[two exact atom identifiers],"atoms_B":[two exact atom identifiers]}. '
            'Use exactly one listed enum for each label. gained means A no_contact and B contact; lost means A contact and B no_contact; retained means both contact; absent means both no_contact. ')
        visible=data
    else:
        rule+=('Return one JSON object: {"answer":"contact or no_contact","distance":number,"atoms":[two exact atom identifiers]}. Use exactly one listed enum. ')
        visible=data[side]
    return rule+'Distances use angstrom. ESM3 query tokens are frozen structural codes, not class labels. Data: '+compact(visible)


def target(row,data,side=None):
    if side is not None:
        t=row['targets'][side]
        return dict(answer=t['answer'],distance=t['distance'],atoms=data[side]['query_atoms'])
    return dict(answer_A=row['targets']['A']['answer'],answer_B=row['targets']['B']['answer'],change=row['change'],
        distance_A=row['targets']['A']['distance'],distance_B=row['targets']['B']['distance'],
        atoms_A=data['A']['query_atoms'],atoms_B=data['B']['query_atoms'])


def schedule(rows,seed,updates=64):
    indexes=list(range(len(rows)));rng=random.Random(seed);rng.shuffle(indexes)
    assert updates*2<=len(indexes)
    return [[rows[i] for i in indexes[k:k+2]] for k in range(0,updates*2,2)]


def export(arm):
    tmp=ROOT/(arm+'_results.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted((ROOT/'results'/arm).rglob('*.json')):z.write(p,p.relative_to(ROOT).as_posix())
        for n in ('packet.lock.json','protocol.json','submission.json'):
            if (ROOT/n).exists():z.write(ROOT/n,n)
    tmp.replace(ROOT/(arm+'_results.zip'))


def submit():
    assert not (ROOT/'continuation_submission.json').exists(),'Continuation already submitted'
    original=read(ROOT/'submission.json')['job'].split(';')[0]
    assert original.isdecimal()
    amendment=read(ROOT/'continuation_protocol.json')
    assert amendment['runner_sha256']==sha(__file__)
    assert amendment['original_runner_sha256']==sha(ROOT/'runner.py')
    py=Path.home()/'proteinvlm_smoke/.venv/bin/python'
    args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
          '--cpus-per-task=32','--mem=96G','--time=06:00:00','--array=0-3%4','--signal=USR1@60',
          '--dependency=afterany:'+original,
          '--job-name='+NAME,'--chdir='+str(ROOT),'--output='+str(ROOT/'continuation.%A_%a.log'),
          '--wrap='+shlex.join([str(py),'-B',str(Path(__file__)),'run'])]
    job=subprocess.check_output(args,text=True).strip()
    save(ROOT/'continuation_submission.json',dict(job=job,command=args,expected_gpu_seconds=0,
         original_job=original,protocol_sha256=sha(ROOT/'continuation_protocol.json')))
    print('SUBMITTED',job,flush=True)


def run():
    arm=ARMS[int(os.environ['SLURM_ARRAY_TASK_ID'])];out=ROOT/'results'/arm;out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME']==NAME
    amendment=read(ROOT/'continuation_protocol.json')
    assert amendment['runner_sha256']==sha(__file__)
    assert amendment['original_runner_sha256']==sha(ROOT/'runner.py')
    original_job=read(ROOT/'submission.json')['job'].split(';')[0]
    active=subprocess.check_output(['squeue','-h','-j',original_job,'-o','%i'],text=True).strip()
    assert not active,'Original array is still active; refuse concurrent result writes'
    previous_status=read(out/'status.json')
    if previous_status['status']=='completed':
        print('NOOP_ALREADY_COMPLETED',arm,flush=True);return
    assert previous_status['status'] in ('failed','training_or_evaluating','initializing')
    continuation=out/'continuations'/job
    assert not continuation.exists(),'Attempt ID already used'
    continuation.mkdir(parents=True)
    save(continuation/'previous_status.json',previous_status)
    save(continuation/'protocol.json',amendment)
    save(continuation/'submission.json',read(ROOT/'continuation_submission.json'))
    signal.signal(signal.SIGUSR1,lambda *_:(_ for _ in ()).throw(TimeoutError('Slurm time limit approaching')))
    status=dict(job=job,arm=arm,status='initializing',gpu_seconds=0)
    save(out/'status.json',status)
    try:
        assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
        os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        lock=read(ROOT/'packet.lock.json');protocol=read(ROOT/'protocol.json')
        for n,s in lock['files'].items():assert sha(ROOT/n)==s,n
        for n,s in read(ROOT/'base.lock.json')['files'].items():
            assert (MODEL/n).stat().st_size==s['bytes'] and sha(MODEL/n)==s['sha256'],n
        import torch,transformers
        from torch import nn
        from torch.nn import functional as F
        old=torch.accelerator.current_accelerator
        def detect(*a,**k):
            try:return old(*a,**k)
            except RuntimeError as e:
                if str(e)!='Cannot access accelerator device when none is available.':raise
                return None
        torch.accelerator.current_accelerator=detect
        torch.set_num_threads(32);torch.set_num_interop_threads(1)
        processor=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
        tokenizer=processor.tokenizer
        assert tokenizer.is_fast,'Offset-aware loss masking requires the fast tokenizer'
        model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.float32,
            device_map={'':'cpu'},local_files_only=True,trust_remote_code=False)
        model.requires_grad_(False)
        class LoRA(nn.Module):
            def __init__(self,base):
                super().__init__();self.base=base
                self.a=nn.Parameter(torch.empty(8,base.in_features,dtype=torch.float32))
                self.b=nn.Parameter(torch.zeros(base.out_features,8,dtype=torch.float32))
            def reset(self):nn.init.kaiming_uniform_(self.a,a=math.sqrt(5));nn.init.zeros_(self.b)
            def forward(self,x):return self.base(x)+F.linear(F.linear(x.float(),self.a),self.b)*2
        modules=dict(model.named_modules());ids=sorted({int(n.split('.layers.',1)[1].split('.')[0]) for n in modules if '.layers.' in n})
        adapters={}
        for n,m in modules.items():
            if not isinstance(m,nn.Linear) or '.layers.' not in n:continue
            if int(n.split('.layers.',1)[1].split('.')[0]) not in ids[-4:] or n.rsplit('.',1)[1] not in {'q_proj','v_proj','in_proj_qkv','in_proj_z'}:continue
            parent,key=n.rsplit('.',1);adapters[n]=LoRA(m);setattr(modules[parent],key,adapters[n])
        assert adapters
        parameters=[p for p in model.parameters() if p.requires_grad]
        records=[json.loads(s) for s in (ROOT/'development.jsonl').read_text().splitlines()]
        training=[r for r in records if r['split']=='train']
        evaluation=[json.loads(s) for s in (ROOT/'evaluation_requests.jsonl').read_text().splitlines()]
        save(continuation/'runtime.json',dict(job=job,arm=arm,torch=str(torch.__version__),transformers=transformers.__version__,
            device='cpu',dtype='float32',threads=32,modules=list(adapters),trainable_parameters=sum(p.numel() for p in parameters),
            base_revision=lock['base_revision'],loaded_seconds=time.monotonic()-started,runner_sha256=sha(__file__),
            original_job=original_job,original_runner_sha256=amendment['original_runner_sha256'],
            continuation_protocol_sha256=sha(ROOT/'continuation_protocol.json')))
        status.update(status='training_or_evaluating');save(out/'status.json',status)

        def encode(row,data,side=None):
            pre=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt(data,side)}]}],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            prefix=tokenizer(pre,add_special_tokens=False)['input_ids']
            fields=target(row,data,side);text=compact(fields)
            suffix=tokenizer(text+tokenizer.eos_token,add_special_tokens=False,return_offsets_mapping=True)
            indexes={'categorical':[],'evidence':[]};spans={};cursor=1
            for k,v in fields.items():
                entry=compact(k)+':'+compact(v);start=cursor+len(compact(k))+1
                spans[k]=(start,start+len(compact(v)));cursor+=len(entry)+1
            for i,(a,b) in enumerate(suffix['offset_mapping']):
                if a==b:continue
                for key,(x,y) in spans.items():
                    if a<y and b>x:
                        bucket='categorical' if key.startswith('answer') or key=='change' else 'evidence'
                        indexes[bucket].append(i);break
            assert indexes['categorical'] and indexes['evidence']
            sequence=prefix+suffix['input_ids'];assert len(sequence)<=768
            return dict(ids=torch.tensor([sequence]),prefix=len(prefix),target_ids=suffix['input_ids'],indexes=indexes,
                prompt_sha256=hashlib.sha256(pre.encode()).hexdigest())

        def forward(data):
            logits=model(input_ids=data['ids'],attention_mask=torch.ones_like(data['ids']),use_cache=False).logits[0]
            selected={};losses={}
            for kind,ix in data['indexes'].items():
                selected[kind]=logits[torch.tensor([data['prefix']+i-1 for i in ix])]
                gold=torch.tensor([data['target_ids'][i] for i in ix])
                losses[kind]=F.cross_entropy(selected[kind],gold)
            return selected,losses

        def adapter_digest():
            h=hashlib.sha256()
            for n,m in adapters.items():
                for key in ('a','b'):h.update(n.encode()+key.encode()+getattr(m,key).detach().numpy().tobytes())
            return h.hexdigest()

        def generate(tag):
            model.eval();dest=out/tag/'responses';dest.mkdir(parents=True,exist_ok=True)
            checkpoint_digest=adapter_digest() if tag!='base' else 'unchanged_base'
            ready=[]
            for r in evaluation:
                p=dest/(r['request_id']+'.json')
                if p.exists():
                    prior=read(p)
                    assert prior['prompt_sha256']==r['prompt_sha256'] and prior['arm']==arm and prior['checkpoint']==tag
                    if 'adapter_sha256' in prior:assert prior['adapter_sha256']==checkpoint_digest
                    continue
                tokens=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':r['prompt']}]}],
                    tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt',enable_thinking=False)
                assert tokens['input_ids'].shape[1]<=4096
                ready.append((r,tokens,p))
            ready.sort(key=lambda x:(x[1]['input_ids'].shape[1],x[0]['request_id']))
            for k in range(0,len(ready),8):
                group=ready[k:k+8];width=max(t['input_ids'].shape[1] for _,t,_ in group)
                inputs={key:torch.cat([F.pad(t[key],(width-t[key].shape[1],0),value=tokenizer.pad_token_id if key=='input_ids' else 0) for _,t,_ in group]) for key in group[0][1]}
                with torch.inference_mode():pred=model.generate(**inputs,do_sample=False,max_new_tokens=128,use_cache=True)
                eos=model.generation_config.eos_token_id;ends=set(eos if isinstance(eos,list) else [eos])
                for (r,t,p),ids_out in zip(group,pred[:,width:].tolist()):
                    end=next((i+1 for i,n in enumerate(ids_out) if n in ends),len(ids_out));ids_out=ids_out[:end]
                    save(p,{key:v for key,v in r.items() if key!='prompt'}|dict(raw_response=tokenizer.decode(ids_out,skip_special_tokens=True),
                        output_ids=ids_out,output_tokens=len(ids_out),input_tokens=t['input_ids'].shape[1],job=job,arm=arm,checkpoint=tag,
                        adapter_sha256=checkpoint_digest,runner_sha256=sha(__file__)))
                export(arm)
            save(out/tag/'evaluation_completion.json',dict(requests=len(evaluation),responses=len(list(dest.glob('*.json')))))

        # One unchanged base, shared by all arms; no separately reinitialized or fitted base.
        if arm=='single_state':
            for m in adapters.values():m.reset()
            generate('base')
        for seed in protocol['seeds']:
            tag='seed_'+str(seed);seedout=out/tag
            if (seedout/'completion.json').exists():continue
            if (seedout/'trained.json').exists():
                trained=read(seedout/'trained.json');training_log=read(seedout/'training.json')
                assert trained['seed']==seed and trained['arm']==arm and trained['updates']==64
                assert len(training_log['updates'])==64
                checkpoint=seedout/'adapter.pt'
                restore_verified_adapter(torch,adapters,checkpoint,trained,adapter_digest)
                save(continuation/(tag+'_reuse.json'),dict(action='reuse_verified_final_adapter',
                    checkpoint_sha256=sha(checkpoint),adapter_sha256=adapter_digest(),
                    existing_responses=len(list((seedout/'responses').glob('*.json')))))
                generate(tag)
                save(seedout/'completion.json',dict(job=job,seed=seed,arm=arm,updates=64,evaluation_requests=len(evaluation),
                    training_job=read(out/'runtime.json')['job'],continued_evaluation=True))
                export(arm);continue
            if seedout.exists():
                # All paths derive from this task's fixed arm/seed names; never overwrite
                # or delete the incomplete run. Its costs remain in the audit trail.
                assert not list((seedout/'responses').glob('*.json')),'Responses exist without a verified final adapter'
                archived=ROOT/'interrupted_training'/arm/(tag+'_'+job)
                assert not archived.exists()
                archived.parent.mkdir(parents=True,exist_ok=True)
                assert seedout.resolve().is_relative_to((ROOT/'results'/arm).resolve())
                assert archived.resolve().is_relative_to((ROOT/'interrupted_training').resolve())
                oldlog=read(seedout/'training.json') if (seedout/'training.json').exists() else {}
                seedout.rename(archived)
                save(continuation/(tag+'_restart.json'),dict(action='restart_original_seed_without_mixing_checkpoints',
                    archived_path=archived.relative_to(ROOT).as_posix(),discarded_updates=len(oldlog.get('updates',[])),
                    discarded_training=oldlog))
            torch.manual_seed(seed)
            for m in adapters.values():m.reset()
            initial=adapter_digest();optimizer=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=.01)
            model.train();model.config.use_cache=False
            updates=schedule(training,seed,protocol['optimizer_updates']);log=[]
            for step,examples in enumerate(updates):
                optimizer.zero_grad(set_to_none=True);t=time.monotonic();totals={'loss':0.,'categorical':0.,'evidence':0.,'invariance':0.}
                audit=[]
                for row in examples:
                    if arm=='single_state':
                        for side in ('A','B'):
                            data=encode(row,row['input'],side);_,loss=forward(data)
                            (loss['categorical']/4).backward();totals['loss']+=float(loss['categorical'].detach())/4
                            totals['categorical']+=float(loss['categorical'].detach())/4
                            audit.append(dict(question_id=row['question_id'],state=side,tokens=data['ids'].shape[1],supervised=len(data['indexes']['categorical'])))
                    else:
                        data=encode(row,row['input']);pred,loss=forward(data);total=loss['categorical'];inv=0.
                        if arm=='paired_plus_invariance':
                            aug=encode(row,move_input(row['input']));pred2,loss2=forward(aug)
                            assert [data['target_ids'][i] for i in data['indexes']['categorical']]==[aug['target_ids'][i] for i in aug['indexes']['categorical']]
                            p=F.log_softmax(pred['categorical'],dim=-1);q=F.log_softmax(pred2['categorical'],dim=-1)
                            inv=.5*((p.exp()*(p-q)).sum(-1).mean()+(q.exp()*(q-p)).sum(-1).mean())
                            total=.5*(total+loss2['categorical'])+.1*inv
                            totals['invariance']+=float(inv.detach())/2
                            audit.append(dict(question_id=row['question_id'],state='augmented_pair',tokens=aug['ids'].shape[1],supervised=len(aug['indexes']['categorical'])))
                        if arm=='paired_plus_evidence':total=total+.25*loss['evidence'];totals['evidence']+=float(loss['evidence'].detach())/2
                        (total/2).backward();totals['loss']+=float(total.detach())/2;totals['categorical']+=float(loss['categorical'].detach())/2
                        audit.append(dict(question_id=row['question_id'],state='pair',tokens=data['ids'].shape[1],supervised=len(data['indexes']['categorical'])+(len(data['indexes']['evidence']) if arm=='paired_plus_evidence' else 0)))
                assert all(math.isfinite(x) for x in totals.values())
                assert any(p.grad is not None and p.grad.abs().max()>0 for p in parameters)
                norm=torch.nn.utils.clip_grad_norm_(parameters,1.0,error_if_nonfinite=True);optimizer.step()
                log.append(dict(update=step+1,seconds=time.monotonic()-t,gradient_norm=float(norm),**totals,examples=audit))
                save(seedout/'training.json',dict(seed=seed,arm=arm,initial_adapter_sha256=initial,updates=log,protocol_sha256=sha(ROOT/'protocol.json')))
                if (step+1)%8==0:
                    tmp=seedout/'resume.tmp';torch.save(dict(update=step+1,adapter={n:{k:getattr(m,k).detach().clone() for k in ('a','b')} for n,m in adapters.items()},optimizer=optimizer.state_dict()),tmp);tmp.replace(seedout/'resume.pt')
                    export(arm);print('TRAIN',arm,seed,step+1,round(totals['loss'],5),flush=True)
            checkpoint=seedout/'adapter.pt';torch.save({n:{k:getattr(m,k).detach().clone() for k in ('a','b')} for n,m in adapters.items()},checkpoint)
            save(seedout/'trained.json',dict(updates=len(log),checkpoint_sha256=sha(checkpoint),final_adapter_sha256=adapter_digest(),initial_adapter_sha256=initial,
                independent_training_questions=len({r['question_id'] for step in updates for r in step}),seed=seed,arm=arm))
            generate(tag)
            save(seedout/'completion.json',dict(job=job,seed=seed,arm=arm,updates=len(log),evaluation_requests=len(evaluation)))
            export(arm)
        status.update(status='completed',elapsed_seconds=time.monotonic()-started)
    except BaseException as e:
        status.update(status='failed',error_type=type(e).__name__,error=str(e),elapsed_seconds=time.monotonic()-started);raise
    finally:save(out/'status.json',status);export(arm)


if __name__=='__main__':
    if sys.argv[1]=='submit':submit()
    else:run()
