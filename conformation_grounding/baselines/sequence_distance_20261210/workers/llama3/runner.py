"""Resumable, label-free matched inference on existing CSU checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PYTHON=Path.home()/'native_evolllama_20261115/env/bin/python'


def load(p):return json.loads(Path(p).read_text())
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(obj,allow_nan=False)+'\n');tmp.replace(p)
def verify():
    lock=load(ROOT/'packet.lock.json')
    for n,h in lock['files'].items():
        if digest(ROOT/n)!=h:raise ValueError('packet_changed:'+n)
    return lock


def submit(arm,device,minutes,profile=False,resume=False):
    import fcntl
    verify()
    tag=arm+'_'+device+('_profile' if profile else '')
    jobname='pb_seq10_'+tag+'_'+hashlib.sha256((ROOT.parents[1].name+'_'+ROOT.name).encode()).hexdigest()[:8]
    receipts=ROOT/'submissions';receipts.mkdir(exist_ok=True)
    with (receipts/(tag+'.flock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        active=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'--name='+jobname,'-o','%i'],text=True).strip()
        if active:print('ALREADY_ACTIVE',active);return
        receipt=receipts/(tag+'.json')
        if receipt.exists() and not resume:print('ALREADY_SUBMITTED',receipt.read_text());return
        if receipt.exists():
            old=load(receipt)
            status=subprocess.check_output(['sacct','-X','-nP','-j',old['job'],'-o','State'],text=True).splitlines()
            if not status or any(s.strip('|').split()[0] not in ('COMPLETED','TIMEOUT','FAILED','CANCELLED','OUT_OF_MEMORY','NODE_FAIL') for s in status if s.strip()):
                raise RuntimeError('previous_job_not_confirmed_terminal')
        command=[str(PYTHON),'-B','-u',str(Path(__file__).resolve()),'run','--arm',arm,'--device',device]
        if profile:command.append('--profile')
        args=['sbatch','--parsable','--account=free','--nodes=1','--ntasks=1','--time='+str(minutes),
              '--job-name='+jobname,'--chdir='+str(ROOT),'--output='+str(ROOT/('slurm-'+tag+'-%j.log'))]
        if device=='gpu':
            args+=['--partition=gpu2Q,gpu4Q,gpu8Q','--qos=gpuq','--gres=gpu:tesla:'+('2' if arm=='qwen27b' else '1'),
                   '--cpus-per-task=8','--mem=96G']
        else:args+=['--partition=freecpuQ','--qos=normal','--cpus-per-task=32','--mem=148G']
        args+=['--wrap='+shlex.join(command)]
        job=subprocess.check_output(args,text=True).strip().split(';')[0]
        if not job.isdecimal():raise RuntimeError('no_job_id')
        record=dict(job=job,args=args,tag=tag,packet_sha256=digest(ROOT/'packet.lock.json'),submitted=time.time())
        save(receipts/('job-'+job+'.json'),record);save(receipt,record)
        print('SUBMITTED',tag,job,flush=True)


def run(arm,device,profile=False):
    import fcntl
    lock=verify();config=load(ROOT/'protocol.json')
    if not os.environ.get('SLURM_JOB_ID','').isdigit():raise RuntimeError('Slurm allocation required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS=os.environ.get('SLURM_CPUS_PER_TASK','8'))
    if device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    tag=arm+'_'+device+('_profile' if profile else '')
    out=ROOT/'results'/tag;out.mkdir(parents=True,exist_ok=True)
    guard=(out/'run.flock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    requests=[json.loads(l) for l in (ROOT/'requests.jsonl').read_text().splitlines()]
    if profile:requests=[r for r in requests if r['request_id'] in config['profile_request_ids']]
    runtime_path=out/('runtime-'+os.environ['SLURM_JOB_ID']+'.json')
    start=time.time()
    modelpath=Path.home()/'native_evolllama_20261115/models/llm'
    manifest=load(ROOT/('strong.lock.json' if arm=='qwen27b' else 'base.lock.json'))
    for n,v in manifest['files'].items():
        if (modelpath/n).stat().st_size!=v['bytes'] or digest(modelpath/n)!=v['sha256']:raise ValueError('checkpoint_mismatch:'+n)
    import torch,transformers
    if device=='cpu' and hasattr(torch,'accelerator'):
        original=torch.accelerator.current_accelerator
        def detect(*a,**kw):
            try:return original(*a,**kw)
            except RuntimeError as exc:
                if str(exc)!='Cannot access accelerator device when none is available.':raise
                return None
        torch.accelerator.current_accelerator=detect
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']));torch.set_num_interop_threads(1);torch.manual_seed(20261129)
    from types import SimpleNamespace
    tokenizer=transformers.AutoTokenizer.from_pretrained(modelpath,local_files_only=True,padding_side='left')
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    processor=SimpleNamespace(tokenizer=tokenizer,apply_chat_template=tokenizer.apply_chat_template)
    model=transformers.AutoModelForCausalLM.from_pretrained(modelpath,local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.float16 if device=='gpu' else torch.float32,device_map='auto' if device=='gpu' else {'':'cpu'}).eval()
    if device=='gpu' and any(p.device.type!='cuda' for p in model.parameters()):raise RuntimeError('Unexpected CPU/disk offload')
    hooks=[];observed=set()
    if arm=='fold2reason':
        import adapter_loader as adapter
        adapter.ADAPTER=Path.home()/'original_tasks_20261110/seed-20260729/adapter'
        for name,h in lock['adapter'].items():
            if digest(adapter.ADAPTER/name)!=h:raise ValueError('adapter_changed:'+name)
        hooks,observed=adapter.attach(model)
    runtime=dict(job=os.environ['SLURM_JOB_ID'],tag=tag,arm=arm,device=device,profile=profile,
        dtype='float16' if device=='gpu' else 'float32',host=platform.node(),torch=str(torch.__version__),transformers=transformers.__version__,
        packet_sha256=digest(ROOT/'packet.lock.json'),started=start,loaded=time.time(),weights_verified=True,
        max_input_tokens=config['max_input_tokens'],max_new_tokens=config['max_new_tokens'],batch=4,
        devices=sorted({str(p.device) for p in model.parameters()}),adapter_modules=len(hooks))
    save(runtime_path,runtime)
    from protocol import AGENT,distance
    def user(text):return dict(role='user',content=text)
    def encode(messages):
        return processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
    class FiniteLogits(transformers.LogitsProcessor):
        def __call__(self,input_ids,scores):
            if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(dim=-1).all():
                raise RuntimeError('nonfinite_generation_logits')
            return scores
    def infer(batch):
        enc=[encode(ms) for ms in batch]
        width=max(x['input_ids'].shape[1] for x in enc)
        if width>config['max_input_tokens']:raise ValueError('input_budget_exceeded')
        inputs={k:torch.cat([torch.nn.functional.pad(x[k],(width-x[k].shape[1],0),value=processor.tokenizer.pad_token_id if k=='input_ids' else 0) for x in enc]).to(model.device) for k in enc[0]}
        begin=time.time()
        with torch.inference_mode():pred=model.generate(**inputs,do_sample=False,max_new_tokens=config['max_new_tokens'],logits_processor=transformers.LogitsProcessorList([FiniteLogits()]))
        eos=model.generation_config.eos_token_id;ends=set(eos if isinstance(eos,list) else [eos]);answers=[]
        for e,ids in zip(enc,pred[:,width:].tolist()):
            ids=ids[:next((i+1 for i,v in enumerate(ids) if v in ends),len(ids))]
            answers.append(dict(logits_finite_checked=True,raw_response=processor.tokenizer.decode(ids,skip_special_tokens=True),output_ids=ids,output_tokens=len(ids),
                input_tokens=e['input_ids'].shape[1],input_ids_sha256=hashlib.sha256(json.dumps(e['input_ids'][0].tolist()).encode()).hexdigest(),batch_seconds=time.time()-begin))
        if hooks and len(observed)!=248:raise RuntimeError('adapter_hooks_not_executed')
        return answers
    def persist(r,a):
        path=out/'responses'/(r['request_id']+'.json')
        if path.exists():raise ValueError('refusing_response_overwrite')
        save(path,{k:v for k,v in r.items() if k!='prompt'}|a|dict(arm=arm,device=device,job=os.environ['SLURM_JOB_ID'],packet_sha256=digest(ROOT/'packet.lock.json')))
    pending=[];input_audit=[]
    for r in requests:
        output=out/'responses'/(r['request_id']+'.json')
        if output.exists():
            old=load(output)
            if old['prompt_sha256']!=r['prompt_sha256'] or old['packet_sha256']!=digest(ROOT/'packet.lock.json'):raise ValueError('resume_mismatch')
            continue
        messages=[user((AGENT if r['condition']=='agent' else '')+r['prompt'])]
        n=encode(messages)['input_ids'].shape[1]
        input_audit.append(dict(request_id=r['request_id'],input_tokens=n))
        if n>config['max_input_tokens']:
            persist(r,dict(raw_response='',output_ids=[],output_tokens=0,input_tokens=n,technical_error='input_budget_exceeded_without_truncation'))
        else:pending.append((r,messages))
    save(out/('input_preflight-'+runtime['job']+'.json'),input_audit)
    for offset in range(0,len(pending),4):
        states=[dict(row=r,messages=ms,trace=[],generations=[]) for r,ms in pending[offset:offset+4]]
        for turn in range(4):
            if not states:break
            within=[]
            for s in states:
                n=encode(s['messages'])['input_ids'].shape[1]
                if n>config['max_input_tokens']:
                    persist(s['row'],dict(raw_response='',output_ids=[],output_tokens=0,input_tokens=n,technical_error='agent_input_budget_exceeded',tool_trace=s['trace'],generations=s['generations']))
                else:within.append(s)
            states=within
            if not states:break
            next_states=[]
            for s,a in zip(states,infer([s['messages'] for s in states])):
                s['generations'].append(a)
                try:action=json.loads(a['raw_response'])
                except (ValueError,TypeError):action=None
                call=s['row']['condition']=='agent' and isinstance(action,dict) and set(action)=={'tool','state'} and action['tool']=='centroid_distance'
                if call and turn<3:
                    try:result=distance(json.loads(s['row']['prompt'].split('Data: ',1)[1]),action['state'])
                    except (ValueError,KeyError,TypeError) as e:result=dict(error=str(e))
                    s['trace'].append(dict(turn=turn,action=action,result=result))
                    s['messages']+=[dict(role='assistant',content=a['raw_response']),user(json.dumps(dict(tool_result=result),separators=(',',':')))]
                    next_states.append(s)
                else:persist(s['row'],dict(a,tool_trace=s['trace'],generations=s['generations'],exhausted_tool_budget=bool(call)))
            states=next_states
        print('PROGRESS',tag,len(list((out/'responses').glob('*.json'))),'/',len(requests),flush=True)
    actual={p.stem for p in (out/'responses').glob('*.json')}
    if actual!={r['request_id'] for r in requests}:raise ValueError('completion_denominator_mismatch')
    save(out/'completion.json',dict(job=runtime['job'],tag=tag,request_ids=sorted(actual),count=len(actual),finished=time.time(),packet_sha256=digest(ROOT/'packet.lock.json')))


def collect():
    from zipfile import ZipFile,ZIP_DEFLATED
    verify()
    requests=[json.loads(l) for l in (ROOT/'requests.jsonl').read_text().splitlines()]
    counts={p.parent.parent.name:len(list(p.parent.glob('responses/*.json'))) for p in (ROOT/'results').glob('*/runtime-*.json')}
    jobs={load(p)['job'] for p in (ROOT/'submissions').glob('job-*.json')}
    accounting=subprocess.check_output(['sacct','-X','-nP','-j',','.join(sorted(jobs)),'-o','JobID,State,ExitCode,AllocCPUS,ElapsedRaw,AllocTRES'],text=True) if jobs else ''
    destination=Path.home()/('distance_common_results_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
    with ZipFile(destination,'x',ZIP_DEFLATED) as z:
        for name in ('packet.lock.json','protocol.json'):z.write(ROOT/name,name)
        for folder in ('results','submissions'):
            for p in sorted((ROOT/folder).rglob('*.json')):z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('accounting.txt',accounting)
    print('ARCHIVE',destination.name,destination.stat().st_size,digest(destination),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run','collect']);p.add_argument('--arm',choices=['llama3'])
    p.add_argument('--device',choices=['gpu','cpu'],default='gpu');p.add_argument('--minutes',type=int,default=120);p.add_argument('--profile',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.action=='collect':collect()
    elif not a.arm:p.error('--arm is required for submit/run')
    elif a.action=='submit':submit(a.arm,a.device,a.minutes,a.profile,a.resume)
    else:run(a.arm,a.device,a.profile)
