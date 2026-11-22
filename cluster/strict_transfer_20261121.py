"""Generate held-out pocket responses using the four E6 arms and their actual checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
HOME_DIR = Path.home()
MODEL = HOME_DIR/'proteinvlm_smoke/models/qwen35_9b'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def load(path):return json.loads(Path(path).read_text())


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False)+'\n')
    tmp.replace(path)


def verify():
    plan=load(ROOT/'protocol.json')
    for n,h in plan['files'].items():assert sha(ROOT/n)==h,n
    return plan


def checkpoint(unit):
    path=HOME_DIR/'e6_development100_20261120'/unit['path']
    assert path.is_file() and sha(path)==unit['sha256'],str(path)
    return path


def submit():
    import fcntl
    plan=verify()
    for unit in plan['checkpoints']:
        if unit['path']:checkpoint(unit)
    with (ROOT/'submission.flock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (ROOT/'submission.json').exists():
            print(load(ROOT/'submission.json'));return
        py=HOME_DIR/'proteinvlm_smoke/.venv/bin/python'
        assert py.exists()
        # Four scheduler tasks each keep a single full model resident and cycle checkpoints.
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
              '--cpus-per-task=32','--mem=96G','--time=06:00:00','--array=0-3%3','--job-name=pb_strict21',
              '--chdir='+str(ROOT),'--output='+str(ROOT/'slurm-%A_%a.log'),'--wrap',
              shlex.quote(str(py))+' -B '+shlex.quote(str(ROOT/'runner.py'))+' run']
        job=subprocess.check_output(args,text=True).strip().split(';')[0];assert job.isdigit()
        save(ROOT/'submission.json',dict(job=job,arguments=args,protocol_sha256=sha(ROOT/'protocol.json')));print('SUBMITTED',job,flush=True)


def run():
    import torch, transformers
    from torch import nn
    from torch.nn import functional as F
    import prefill_validation as validation
    plan=verify();task=int(os.environ['SLURM_ARRAY_TASK_ID']);job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']=='pb_strict21'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    for n,s in load(ROOT/'base.lock.json')['files'].items():
        assert (MODEL/n).stat().st_size==s['bytes'] and sha(MODEL/n)==s['sha256']
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']));torch.set_num_interop_threads(1)
    old=torch.accelerator.current_accelerator
    def detect(*args,**kwargs):
        try:return old(*args,**kwargs)
        except RuntimeError as exc:
            if str(exc)!='Cannot access accelerator device when none is available.':raise
            return None
    torch.accelerator.current_accelerator=detect
    processor=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.float32,device_map={'':'cpu'},
        local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').eval()
    assert transformers.__version__=='5.19.0'
    class Adapter(nn.Module):
        def __init__(self,base,weights):
            super().__init__();self.base=base
            for k in ('a','b'):self.register_buffer(k,weights[k].clone())
        def forward(self,x):return self.base(x)+F.linear(F.linear(x.float(),self.a),self.b)*2
    modules=dict(model.named_modules());adapters={}
    ckpts=[u for u in plan['checkpoints'] if u['task']==task]
    first=next(u for u in ckpts if u['path'])
    template=torch.load(checkpoint(first),map_location='cpu',weights_only=True)
    for n,weights in template.items():
        parent,k=n.rsplit('.',1);adapters[n]=Adapter(modules[n],weights);setattr(modules[parent],k,adapters[n])
    assert sum(a.a.numel()+a.b.numel() for a in adapters.values())==630784
    def activate(unit):
        if not unit['path']:
            for a in adapters.values():a.b.zero_()
            return
        state=torch.load(checkpoint(unit),map_location='cpu',weights_only=True)
        assert state.keys()==adapters.keys()
        for n,w in state.items():
            for k in ('a','b'):getattr(adapters[n],k).copy_(w[k])
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines()]
    assert len(rows)==24 and all(hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256'] for r in rows)
    units=ROOT/'results'/str(task)
    save(units/'runtime.json',dict(job=job,task=task,protocol_sha256=sha(ROOT/'protocol.json'),runner_sha256=sha(__file__),
        dtype='float32',model_revision=plan['base_revision'],torch=str(torch.__version__),transformers=transformers.__version__,adapters=sorted(adapters)))
    def generate(u,r,seed=None):
        tag=u['id'] if seed is None else 'base_sample_'+str(seed)
        dest=units/tag/'responses'/(r['request_id']+'.json')
        if dest.exists():
            oldrow=load(dest)
            assert oldrow['prompt_sha256']==r['prompt_sha256'] and oldrow['checkpoint_sha256']==u['sha256'] and oldrow['protocol_sha256']==sha(ROOT/'protocol.json')
            return
        t=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':r['prompt']}]}],add_generation_prompt=True,
                                        enable_thinking=False,tokenize=True,return_dict=True,return_tensors='pt')
        width=t['input_ids'].shape[1]
        assert width<=r['max_input_tokens'] and r['max_input_tokens']+256<=model.config.text_config.max_position_embeddings
        options=dict(do_sample=seed is not None,max_new_tokens=256,use_cache=True)
        if r['condition'] in plan['long_conditions']:options['prefill_chunk_size']=2048 if r['group'].startswith('CATH:') else 1024
        if seed is not None:
            torch.manual_seed(seed);options.update(temperature=.7,top_p=.9,top_k=0)
        start=time.monotonic()
        with torch.inference_mode():out=model.generate(**t,**options)
        ids=out[0,width:].tolist(); raw=processor.tokenizer.decode(ids,skip_special_tokens=True)
        save(dest,dict(request_id=r['request_id'],question_id=r['question_id'],prompt_sha256=r['prompt_sha256'],
            run=tag,seed=seed,checkpoint_sha256=u['sha256'],job=job,protocol_sha256=sha(ROOT/'protocol.json'),
            runner_sha256=sha(__file__),raw_response=raw,output_ids=ids,output_tokens=len(ids),input_tokens=width,
            elapsed_seconds=time.monotonic()-start,generation=options))
        print('SCORED_INPUT_GENERATED',tag,r['request_id'],width,len(ids),flush=True)
    for long in (False,True):
        for u in ckpts:
            activate(u)
            pending=[r for r in rows if (r['condition'] in plan['long_conditions'])==long]
            if long:
                for fab in (False,True):
                    subset=[r for r in pending if r['group'].startswith('CATH:')==fab]
                    folder=units/u['id']/('prefill_fab' if fab else 'prefill_original')
                    validation.CHUNK=2048 if fab else 1024
                    if not (folder/'prefill_validation.json').exists() or not load(folder/'prefill_validation.json')['passed']:
                        validation.validate_prefill(model,processor,subset[0],folder,torch)
            for r in pending:generate(u,r)
            if u['id']=='base' and not long:
                for r in pending:
                    if r['condition'] in plan['sampled_conditions']:
                        for seed in plan['sampling_seeds']:generate(u,r,seed)
    save(units/'complete.json',dict(job=job,task=task,protocol_sha256=sha(ROOT/'protocol.json')))


def collect():
    plan=verify();name='strict_transfer_results_'+time.strftime('%Y%m%d_%H%M%S')+'.zip'
    target=HOME_DIR/name
    with ZipFile(target,'x',ZIP_DEFLATED) as z:
        for n in ('protocol.json','submission.json'):
            if (ROOT/n).is_file():z.write(ROOT/n,n)
        for f in sorted((ROOT/'results').rglob('*.json')):z.write(f,f.relative_to(ROOT).as_posix())
    print('RESULTS',name,target.stat().st_size,sha(target),flush=True)


if __name__=='__main__':{'submit':submit,'run':run,'collect':collect}[sys.argv[1]]()
