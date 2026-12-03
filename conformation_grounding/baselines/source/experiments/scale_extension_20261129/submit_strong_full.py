"""Run eight disjoint paired shards with the unchanged 27B BF16 backend."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from zipfile import ZipFile

HOME_DIR=Path.home()
NAME='strong27full_20261129'
ARCHIVE=HOME_DIR/(NAME+'.zip')
ARCHIVE_SHA256='e60c5405bb7136ab2a25e60f25850ac7acf03fbbe87a4cb3167a5a60fdfd311e'
ROOT=HOME_DIR/NAME
MODEL=HOME_DIR/'qwen35_27b_20261027'
PYTHON=HOME_DIR/'proteinvlm_smoke/.venv/bin/python'
JOB='pb_strong_full_20261129'
WALL_MINUTES=180

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def save(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,sort_keys=True)+'\n',encoding='utf8')
    tmp.replace(path)

def stage():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=ARCHIVE_SHA256:
        raise ValueError('Frozen archive digest differs')
    with ZipFile(ARCHIVE) as z:
        if z.testzip() is not None: raise ValueError('Corrupt archive')
        for name in z.namelist():
            path=(HOME_DIR/name).resolve()
            if not path.is_relative_to(ROOT.resolve()): raise ValueError('Unsafe archive member')
            data=z.read(name)
            if path.exists():
                if path.read_bytes()!=data: raise ValueError('Different existing file: '+name)
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb') as f: f.write(data)

def submit(resume=False):
    import fcntl
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'submission.flock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        stage()
        for name,record in load(ROOT/'checkpoint_expected.json')['files'].items():
            if (MODEL/name).stat().st_size!=record['bytes']: raise ValueError('Checkpoint size differs')
        if not PYTHON.is_file(): raise FileNotFoundError(PYTHON)
        active=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'--name='+JOB,'-o','%i'],text=True).strip()
        receipt=ROOT/'latest_submission.json'
        if active or (receipt.exists() and not resume):
            print('ALREADY_SUBMITTED',active or load(receipt)['job'],flush=True);return
        indices=[]
        for i in range(8):
            p=ROOT/'runs'/('qwen35_27b_bf16_full_'+str(i))/'completion.json'
            if not p.exists() or not load(p).get('completed'): indices.append(str(i))
        if not indices:
            print('ALL_SHARDS_COMPLETE',flush=True);return
        args=['sbatch','--parsable','--account=free','--partition=gpu2Q,gpu4Q,gpu8Q','--qos=gpuq',
              '--nodes=1','--ntasks=1','--cpus-per-task=8','--gres=gpu:tesla:2','--mem=96G',
              '--time='+str(WALL_MINUTES),'--job-name='+JOB,'--chdir='+str(ROOT),
              '--array='+','.join(indices)+'%4','--output='+str(ROOT/'slurm-%A_%a.log'),
              '--wrap='+shlex.join([str(PYTHON),'-B','-u',str(Path(__file__).resolve()),'run'])]
        job=subprocess.check_output(args,text=True).strip().split(';')[0]
        if not job.isdecimal(): raise RuntimeError('No scheduler job number')
        data=dict(job=job,arguments=args,archive_sha256=ARCHIVE_SHA256,shards=indices,
                  submitted_at_unix=time.time(),maximum_concurrent_gpus=8)
        save(ROOT/('job-'+job+'.json'),data);save(receipt,data)
        print('FULL_MAIN_SUBMITTED',json.dumps(data),flush=True)

def run():
    started=time.monotonic()
    if os.environ.get('SLURM_JOB_NAME')!=JOB or not os.environ.get('SLURM_JOB_ID','').isdigit():
        raise RuntimeError('Requires its Slurm allocation')
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    if index not in range(8): raise ValueError('Invalid shard')
    name='qwen35_27b_bf16_full_'+str(index)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8')
    sys.path.insert(0,str(ROOT))
    import torch
    import transformers
    from conformation_grounding import extension_runner_20261027 as runner
    if torch.cuda.device_count()!=2 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expected two-GPU BF16 configuration')
    if (str(torch.__version__),transformers.__version__)!=('2.6.0+cu118','5.19.0'):
        raise RuntimeError('Python environment differs from archived run')
    spec,requests=runner.verify(ROOT)
    selected=spec['runs'][name]['request_ids']
    if len(requests)!=3484 or len(selected)!=(436 if index<6 else 434):
        raise ValueError('Wrong frozen request inventory')
    class AuditedBF16Backend(runner.HFBackend):
        def __init__(self,config):
            super().__init__(config)
            params=list(self.model.parameters())
            devices={str(p.device) for p in params};dtypes={str(p.dtype) for p in params}
            if devices!={'cuda:0','cuda:1'} or dtypes!={'torch.bfloat16'}:
                raise RuntimeError('Wrong placement or dtype: '+str((devices,dtypes)))
    runner.HFBackend=AuditedBF16Backend
    remaining=int(WALL_MINUTES*60-(time.monotonic()-started)-150)
    # Each shard writes only its own run directory. Export happens after all jobs.
    runner.execute(ROOT,name,MODEL,remaining)

def collect():
    sys.path.insert(0,str(ROOT))
    from conformation_grounding import extension_runner_20261027 as runner
    spec,_=runner.verify(ROOT)
    for name in spec['runs']:
        path=ROOT/'runs'/name/'completion.json'
        if not path.exists() or not load(path).get('completed'):
            raise RuntimeError('Unfinished shard: '+name)
    runner.export(ROOT)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='submit': submit()
    elif action=='resume': submit(True)
    elif action=='run': run()
    elif action=='collect': collect()
    else: raise SystemExit('Use submit, resume, run or collect')
