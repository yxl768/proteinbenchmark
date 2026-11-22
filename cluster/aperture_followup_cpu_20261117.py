"""Frozen CPU-only same-question baseline/control/agent extension."""
import hashlib,json,os,platform,shlex,subprocess,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAME='pb_ap_followup_20261117'

def load(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=True,allow_nan=False)+'\n');t.replace(p)

def run():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']==NAME
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS=os.environ['SLURM_CPUS_PER_TASK'])
    lock=load(ROOT/'packet.lock.json')
    for n,h in lock['files'].items():assert sha(ROOT/n)==h,n
    shard=int(os.environ['SLURM_ARRAY_TASK_ID']);plan=load(ROOT/'plan.json')[shard]
    out=ROOT/'results'/str(shard);out.mkdir(parents=True,exist_ok=True)
    assert not (out/'runtime.json').exists(),'No implicit rerun or output overwrite'
    allrows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines()]
    byid={r['request_id']:r for r in allrows};rows=[byid[k] for k in plan['request_ids']]
    home=Path.home();modelpath=home/('qwen35_27b_20261027' if plan['model']=='27b' else 'proteinvlm_smoke/models/qwen35_9b')
    manifest=load(ROOT/('strong.lock.json' if plan['model']=='27b' else 'base.lock.json'))
    for n,spec in manifest['files'].items():assert (modelpath/n).stat().st_size==spec['bytes'] and sha(modelpath/n)==spec['sha256'],n
    import torch,transformers
    original=torch.accelerator.current_accelerator
    def detect(*a,**kw):
        try:return original(*a,**kw)
        except RuntimeError as exc:
            if str(exc)!='Cannot access accelerator device when none is available.':raise
            return None
    torch.accelerator.current_accelerator=detect
    torch.set_num_threads(32);torch.set_num_interop_threads(1);torch.manual_seed(20261117)
    processor=transformers.AutoProcessor.from_pretrained(modelpath,local_files_only=True)
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(modelpath,dtype=torch.float32,device_map={'':'cpu'},trust_remote_code=False,local_files_only=True).eval()
    assert {p.device.type for p in model.parameters()}=={'cpu'}
    hooks=[];observed=set()
    if plan['model']=='fold2reason':
        import adapter_loader as adapter
        adapter.ADAPTER=home/'original_tasks_20261110/seed-20260729/adapter'
        assert sha(adapter.ADAPTER/'adapter_model.safetensors')==lock['adapter_weights_sha256']
        assert sha(adapter.ADAPTER/'adapter_config.json')==lock['adapter_config_sha256']
        hooks,observed=adapter.attach(model)
        assert len(hooks)==248
    job=os.environ['SLURM_JOB_ID']
    runtime=dict(job=job,shard=shard,plan=plan,device='cpu',dtype='float32',threads=32,batch=8,max_new_tokens=512,max_input_tokens=4096,
        torch=str(torch.__version__),transformers=transformers.__version__,host=platform.node(),runner_sha256=sha(__file__),
        packet_lock_sha256=sha(ROOT/'packet.lock.json'),all_weights_verified=True,adapter_modules=len(hooks),start=time.time())
    save(out/'runtime.json',runtime)
    def infer(messages):
        enc=[]
        for ms in messages:
            t=processor.apply_chat_template(ms,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
            assert t['input_ids'].shape[1]<=4096,'Input exceeds frozen budget; no truncation'
            enc.append(t)
        width=max(t['input_ids'].shape[1] for t in enc)
        inputs={k:torch.cat([torch.nn.functional.pad(t[k],(width-t[k].shape[1],0),value=processor.tokenizer.pad_token_id if k=='input_ids' else 0) for t in enc]) for k in enc[0]}
        start=time.time()
        with torch.inference_mode():pred=model.generate(**inputs,do_sample=False,max_new_tokens=512)
        elapsed=time.time()-start
        if hooks:assert len(observed)==248,'Adapter hooks were not all executed'
        eos=model.generation_config.eos_token_id;ends=set(eos if isinstance(eos,list) else [eos]);result=[]
        for t,ids in zip(enc,pred[:,width:].tolist()):
            ids=ids[:next((i+1 for i,v in enumerate(ids) if v in ends),len(ids))]
            result.append(dict(raw_response=processor.tokenizer.decode(ids,skip_special_tokens=True),output_ids=ids,output_tokens=len(ids),
                input_tokens=t['input_ids'].shape[1],input_ids_sha256=hashlib.sha256(json.dumps(t['input_ids'][0].tolist()).encode()).hexdigest(),batch_wall_seconds=elapsed))
        return result
    def user(text):return dict(role='user',content=[dict(type='text',text=text)])
    def persist(r,answer):
        p=out/'responses'/(r['request_id']+'.json');assert not p.exists()
        save(p,{k:v for k,v in r.items() if k!='prompt'}|answer|dict(job=job,shard=shard,runner_sha256=sha(__file__)))
        save(out/'progress.json',dict(completed=len(list((out/'responses').glob('*.json'))),expected=len(rows)))
    if plan['mode']=='direct':
        for i in range(0,len(rows),8):
            rr=rows[i:i+8]
            for r,a in zip(rr,infer([[user(r['prompt'])] for r in rr])):
                if 'expected_input_ids_sha256' in r:assert a['input_ids_sha256']==r['expected_input_ids_sha256']
                persist(r,a)
            print('COMPLETE',i+len(rr),'/',len(rows),flush=True)
    else:
        from geometry_tools import centroid_distance,AGENT_INSTRUCTION
        active=[dict(row=r,messages=[user(AGENT_INSTRUCTION+r['prompt'])],trace=[],generations=[]) for r in rows]
        for turn in range(4):
            if not active:break
            within=[]
            for state in active:
                tokens=processor.apply_chat_template(state['messages'],add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)['input_ids'].shape[1]
                if tokens>4096:
                    persist(state['row'],dict(raw_response='',output_ids=[],output_tokens=0,input_tokens=tokens,technical_error='input_budget_exceeded_without_truncation',tool_trace=state['trace'],generations=state['generations'],generation_count=len(state['generations']),tool_calls=len(state['trace']),exhausted_budget=True))
                else:within.append(state)
            active=within
            if not active:break
            next_active=[]
            for state,a in zip(active,infer([s['messages'] for s in active])):
                state['generations'].append(a);raw=a['raw_response'];error=None
                try:action=json.loads(raw)
                except (ValueError,TypeError):action=None
                iscall=isinstance(action,dict) and set(action)=={'tool','state'} and action['tool']=='centroid_distance'
                if iscall and turn<3:
                    data=json.loads(state['row']['prompt'].split('Data: ',1)[1])
                    try:result=centroid_distance(data,action['state'])
                    except Exception as exc:result={'error':str(exc)}
                    state['trace'].append(dict(turn=turn+1,action=action,result=result))
                    state['messages'] += [dict(role='assistant',content=raw),user(json.dumps(dict(tool_result=result),separators=(',',':')))]
                    next_active.append(state)
                else:
                    persist(state['row'],dict(a,tool_trace=state['trace'],generations=state['generations'],generation_count=len(state['generations']),tool_calls=len(state['trace']),exhausted_budget=bool(iscall)))
            active=next_active
    runtime['adapter_modules_executed']=len(observed);save(out/'runtime.json',runtime)
    assert len(list((out/'responses').glob('*.json')))==len(rows)
    save(out/'completion.json',dict(job=job,shard=shard,requests=len(rows),actual_files=len(rows),assigned_request_ids=plan['request_ids'],end=time.time()))

def submit():
    assert not (ROOT/'submission.json').exists(),'Already submitted'
    py=Path.home()/'proteinvlm_smoke/.venv/bin/python'
    args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--array=0-7%3',
        '--cpus-per-task=32','--mem=148G','--time=06:00:00','--job-name='+NAME,'--chdir='+str(ROOT),'--output='+str(ROOT/'slurm.%A_%a.log'),
        '--wrap='+shlex.join([str(py),'-B',str(Path(__file__)),'run'])]
    reply=subprocess.check_output(args,text=True).strip();save(ROOT/'submission.json',dict(job=reply,command=args,expected_GPU_seconds=0));print('SUBMITTED',reply)

if __name__=='__main__':
    if sys.argv[1]=='submit':submit()
    else:
        try:run()
        except Exception as exc:
            save(ROOT/'results'/os.environ.get('SLURM_ARRAY_TASK_ID','unknown')/'failure.json',dict(type=type(exc).__name__,message=str(exc)))
            raise
