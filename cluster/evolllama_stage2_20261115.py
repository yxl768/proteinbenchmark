"""Stage pinned public EvoLlama dependencies on free CPU, without model answers."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def download(record):
    import urllib.request
    path=ROOT/'models'/record['path'];path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'];return record['path']
    part=path.with_suffix(path.suffix+'.partial');total=record['bytes'];failures=0
    while not part.exists() or part.stat().st_size<total:
        start=part.stat().st_size if part.exists() else 0
        stop=min(start+(64<<20),total)-1
        try:
            url=record['url']+('&' if '?' in record['url'] else '?')+'download=true&attempt='+str(time.time_ns())
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{stop}','User-Agent':'proteinbenchmark-reproducibility/1.0'})
            with urllib.request.urlopen(request,timeout=180) as response:
                if response.status==206:
                    assert response.headers.get('Content-Range','').startswith(f'bytes {start}-'),response.headers.get('Content-Range')
                else:assert start==0 and response.status==200,'Server did not honor a resumed byte range'
                with part.open('ab' if start else 'wb') as f:
                    for chunk in iter(lambda:response.read(1<<20),b''):
                        if chunk:f.write(chunk)
            assert part.stat().st_size<=total
            save(ROOT/'download_status'/Path(record['path']).with_suffix('.json'),dict(bytes=part.stat().st_size,total=total,time=time.time()))
        except Exception as exc:
            failures+=1
            save(ROOT/'download_errors'/Path(record['path']).with_suffix('.json'),dict(failures=failures,error=repr(exc)))
            if failures>=5:raise
            time.sleep(min(2*failures,10))
    assert part.stat().st_size==total and sha(part)==record['sha256'],'Downloaded file hash mismatch: '+record['path']
    part.replace(path);print('VERIFIED',record['path'],total,flush=True);return record['path']


def stage():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    assert shutil.disk_usage(ROOT).free>=25*1024**3,'Insufficient free disk; no deletion attempted'
    lock=json.loads((ROOT/'stage2.lock.json').read_text());assert sha(Path(__file__))==lock['stage_script_sha256']
    manifest=json.loads((ROOT/'model_manifest.json').read_text());assert sha(ROOT/'model_manifest.json')==lock['model_manifest_sha256']
    started=time.time();save(ROOT/'stage2_status.json',dict(status='downloading',started_epoch=started,job=os.environ['SLURM_JOB_ID'],gpu_seconds=0))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:verified=list(pool.map(download,manifest['files']))
    save(ROOT/'stage2_status.json',dict(status='installing_isolated_environment',started_epoch=started,job=os.environ['SLURM_JOB_ID'],gpu_seconds=0))
    env=ROOT/'env'
    if not env.exists():subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(env)],check=True)
    python=env/'bin/python'
    subprocess.run([str(python),'-m','pip','install','transformers==4.43.2','accelerate==0.30.1','peft==0.11.1'],check=True)
    versions=subprocess.check_output([str(python),'-c','import torch,transformers,accelerate,peft;print(torch.__version__,transformers.__version__,accelerate.__version__,peft.__version__)'],text=True).strip()
    result=dict(status='complete',job=os.environ['SLURM_JOB_ID'],files=verified,versions=versions,started_epoch=started,ended_epoch=time.time(),gpu_seconds=0,
        model_manifest_sha256=sha(ROOT/'model_manifest.json'),scope='Dependency staging only; no structure encoding or text generation counted here.')
    save(ROOT/'stage2_completion.json',result);save(ROOT/'stage_completion.json',result);save(ROOT/'stage2_status.json',result);print('STAGE_COMPLETE',versions,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='submit':
        p=ROOT/'stage2_submission.json'
        if p.exists():print('ALREADY_SUBMITTED',json.loads(p.read_text())['job']);sys.exit(0)
        import shlex
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=4',
            '--mem=8G','--time=04:00:00','--job-name=pb_evolllama_stage2','--chdir='+str(ROOT),'--output='+str(ROOT/'stage2.%j.log'),
            '--wrap='+shlex.join([sys.executable,'-B',str(Path(__file__)),'stage'])]
        job=subprocess.check_output(args,text=True).strip();save(p,dict(job=job,command=args,expected_gpu_seconds=0));print('SUBMITTED',job)
    else:
        try:stage()
        except BaseException as e:save(ROOT/'stage2_failure.json',dict(error=repr(e),job=os.environ.get('SLURM_JOB_ID')));raise
