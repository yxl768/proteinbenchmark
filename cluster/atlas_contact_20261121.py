"""Run the fixed ATLAS local-coordinate, sequence and distance readouts on Qwen3.5-9B."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
MODEL=Path.home()/'proteinvlm_smoke/models/qwen35_9b'
PY=Path.home()/'proteinvlm_smoke/.venv/bin/python'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda:fp.read(4<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,allow_nan=False)+'\n');temp.replace(path)


def load(path):return json.loads(path.read_text())


def verify():
    protocol=load(ROOT/'protocol.json')
    for name,digest in protocol['files'].items():assert sha(ROOT/name)==digest,name
    return protocol


def submit():
    import fcntl
    verify()
    with (ROOT/'submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);receipt=ROOT/'submission.json'
        if receipt.is_file():print(load(receipt));return
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','-N1','-n1','-c32','--mem=80G',
              '--time=03:00:00','--job-name=pb_atlas21','--output='+str(ROOT/'slurm-%j.log'),'--chdir='+str(ROOT),
              '--wrap',shlex.quote(str(PY))+' -B '+shlex.quote(str(ROOT/'runner.py'))+' run']
        job=subprocess.check_output(args,text=True).strip().split(';')[0];assert job.isdigit()
        save(receipt,dict(job=job,args=args,protocol_sha256=sha(ROOT/'protocol.json')));print('SUBMITTED_ATLAS',job,flush=True)


def run():
    p=verify();job=os.environ['SLURM_JOB_ID'];assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']=='pb_atlas21'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import torch,transformers
    for name,r in load(ROOT/'base.lock.json')['files'].items():
        f=MODEL/name;assert f.stat().st_size==r['bytes'] and sha(f)==r['sha256'],name
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']));torch.set_num_interop_threads(1)
    original=torch.accelerator.current_accelerator
    def detect(*args,**kwargs):
        try:return original(*args,**kwargs)
        except RuntimeError as exc:
            if str(exc)!='Cannot access accelerator device when none is available.':raise
            return None
    torch.accelerator.current_accelerator=detect
    assert transformers.__version__=='5.19.0'
    proc=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.float32,device_map={'':'cpu'},
        local_files_only=True,trust_remote_code=False,attn_implementation='sdpa').eval()
    tok=proc.tokenizer;options={}
    for c in 'ABCDE':
        ids=[]
        for spelling in (c,' '+c):
            ix,=tok.encode(spelling,add_special_tokens=False);assert tok.decode([ix])==spelling;ids.append(ix)
        options[c]=ids
    assert len({i for z in options.values() for i in z})==10
    dest=ROOT/'results';ph=sha(ROOT/'protocol.json')
    save(dest/('runtime-'+job+'.json'),dict(job=job,torch=str(torch.__version__),transformers=transformers.__version__,dtype='float32',
        option_token_ids=options,base_revision=p['model_revision'],protocol_sha256=ph,runner_sha256=sha(ROOT/'runner.py')))
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines()];assert len(rows)==150
    for r in rows:
        path=dest/'responses'/(r['request_id']+'.json')
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        if path.exists():
            saved=load(path);assert saved['prompt_sha256']==r['prompt_sha256'] and saved['protocol_sha256']==ph;continue
        t=proc.apply_chat_template([{'role':'user','content':[{'type':'text','text':r['prompt']}]}],return_tensors='pt',
            tokenize=True,return_dict=True,add_generation_prompt=True,enable_thinking=False)
        width=t['input_ids'].shape[1];assert 0<width<=2048
        start=time.monotonic()
        with torch.inference_mode():
            out=model.generate(**t,do_sample=False,max_new_tokens=8,use_cache=True,return_dict_in_generate=True,output_scores=True)
        ids=out.sequences[0,width:].tolist();assert ids and len(ids)<=8
        logits=out.scores[0][0].float();prob=torch.softmax(logits,dim=-1)
        assert int(logits.argmax())==ids[0]
        save(path,dict(request_id=r['request_id'],prompt_sha256=r['prompt_sha256'],job=job,protocol_sha256=ph,runner_sha256=sha(ROOT/'runner.py'),
            input_tokens=width,output_ids=ids,text=tok.decode(ids,skip_special_tokens=True),first_top_token=ids[0],first_top_probability=float(prob[ids[0]]),
            option_probabilities={c:[float(prob[i]) for i in idx] for c,idx in options.items()},elapsed_seconds=time.monotonic()-start))
    save(dest/'complete.json',dict(requests=150,job=job,protocol_sha256=ph))
    collect()


def collect():
    verify();path=Path.home()/('atlas_contact_results_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
    with ZipFile(path,'x',ZIP_DEFLATED) as z:
        for f in [ROOT/'protocol.json',ROOT/'submission.json',*sorted((ROOT/'results').rglob('*.json'))]:
            z.write(f,f.relative_to(ROOT))
    print('ATLAS_RESULTS',path.name,path.stat().st_size,sha(path),flush=True)


if __name__=='__main__':{'run':run,'submit':submit,'collect':collect}[sys.argv[1]]()
