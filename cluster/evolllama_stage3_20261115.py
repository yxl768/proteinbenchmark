"""Network transfer on login host; offline validation/QA on allocated free CPUs."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def frozen():
    lock=json.loads((ROOT/'stage3.lock.json').read_text())
    assert sha(__file__)==lock['stage_script_sha256']
    assert sha(ROOT/'model_manifest.json')==lock['model_manifest_sha256']
    return json.loads((ROOT/'model_manifest.json').read_text())


def download(record):
    path=ROOT/'models'/record['path'];path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert path.stat().st_size==record['bytes'] and sha(path)==record['sha256'];return record['path']
    urls=[record['url']]
    if urls[0].startswith('https://huggingface.co/'):
        urls.insert(0,urls[0].replace('https://huggingface.co/','https://hf-mirror.com/',1))
    partial=path.with_suffix(path.suffix+'.partial');total=record['bytes'];failures=0
    while not partial.exists() or partial.stat().st_size<total:
        start=partial.stat().st_size if partial.exists() else 0;stop=min(start+(64<<20),total)-1
        source=urls[failures%len(urls)]
        url=source+('&' if '?' in source else '?')+'download=true&attempt='+str(time.time_ns())
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity','User-Agent':'proteinbenchmark-reproducibility/1.0'})
            with urllib.request.urlopen(request,timeout=120) as response:
                assert response.headers.get('Content-Encoding','identity')=='identity'
                if response.status==206:
                    assert response.headers.get('Content-Range')==f'bytes {start}-{stop}/{total}',response.headers.get('Content-Range')
                else:assert response.status==200 and start==0,'Resumed range not honored'
                with partial.open('ab' if start else 'wb') as f:
                    for block in iter(lambda:response.read(1<<20),b''):
                        f.write(block)
                        assert f.tell()<=total,'Unexpected extra bytes'
            save(ROOT/'download_status_stage3'/Path(record['path']).with_suffix('.json'),dict(bytes=partial.stat().st_size,total=total,source=source,time=time.time()))
        except Exception as exc:
            failures+=1
            save(ROOT/'download_errors_stage3'/Path(record['path']).with_suffix('.json'),dict(failures=failures,error=repr(exc),source=source))
            if failures>=6:raise
            time.sleep(min(2*failures,8))
    assert partial.stat().st_size==total and sha(partial)==record['sha256'],'Pinned file checksum differs: '+record['path']
    partial.replace(path);print('VERIFIED',record['path'],total,flush=True);return record['path']


def transfer():
    manifest=frozen()
    assert not os.environ.get('SLURM_JOB_ID'),'Network staging belongs on the login host'
    assert socket.gethostname().split('.')[0] in ('ln01','ln02')
    lock=(ROOT/'stage3.transfer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert shutil.disk_usage(ROOT).free>=25*1024**3
    dns={}
    for host in ('hf-mirror.com','huggingface.co','raw.githubusercontent.com','pypi.org'):
        try:socket.getaddrinfo(host,443);dns[host]='resolved'
        except OSError as exc:dns[host]=repr(exc)
    save(ROOT/'stage3_dns.json',dns)
    started=time.time()
    save(ROOT/'stage3_transfer_status.json',dict(status='downloading',host=socket.gethostname(),pid=os.getpid(),started_epoch=started,dns=dns,gpu_seconds=0))
    with concurrent.futures.ThreadPoolExecutor(2) as pool:verified=list(pool.map(download,manifest['files']))
    save(ROOT/'stage3_transfer_status.json',dict(status='installing_isolated_environment',pid=os.getpid(),started_epoch=started,gpu_seconds=0))
    env=ROOT/'env';python=env/'bin/python'
    if not env.exists():subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(env)],check=True)
    # A nested venv does not automatically inherit the parent venv's torch.
    import site
    own_site=Path(subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip())
    parent_sites=[p for p in site.getsitepackages() if Path(p).is_dir() and Path(p).resolve()!=own_site.resolve()]
    pth=own_site/'proteinbenchmark_existing_packages.pth';content='\n'.join(parent_sites)+'\n'
    if pth.exists():assert pth.read_text()==content
    else:pth.write_text(content)
    subprocess.run([str(python),'-m','pip','install','transformers==4.43.2','accelerate==0.30.1','peft==0.11.1'],check=True)
    versions=subprocess.check_output([str(python),'-c','import torch,transformers,accelerate,peft;print(torch.__version__,transformers.__version__,accelerate.__version__,peft.__version__)'],text=True).strip()
    record=dict(status='transferred',host=socket.gethostname(),pid=os.getpid(),started_epoch=started,ended_epoch=time.time(),files=verified,
                model_manifest_sha256=sha(ROOT/'model_manifest.json'),versions=versions,gpu_seconds=0,scope='Network transfer and environment setup only; no model inference on login node.')
    save(ROOT/'stage3_transfer_completion.json',record);save(ROOT/'stage3_transfer_status.json',record)
    submit_verify()


def submit_verify():
    dest=ROOT/'stage3_submission.json'
    if dest.exists():job=json.loads(dest.read_text())['job']
    else:
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=8G',
              '--time=00:30:00','--job-name=pb_evolllama_verify','--chdir='+str(ROOT),'--output='+str(ROOT/'stage3.%j.log'),
              '--wrap='+shlex.join([sys.executable,'-B',str(Path(__file__)),'verify'])]
        job=subprocess.check_output(args,text=True).strip();save(dest,dict(job=job,command=args,expected_gpu_seconds=0))
    job=job.split(';')[0];assert job.isdecimal()
    qa=json.loads((ROOT/'qa_submission.json').read_text())['job'].split(';')[0];assert qa.isdecimal()
    queue=subprocess.check_output(['squeue','-h','-j',qa,'-o','%i|%T|%R'],text=True)
    assert queue.strip() and all(line.split('|')[1]=='PENDING' for line in queue.splitlines()),queue
    command=['scontrol','update','JobId='+qa,'Dependency=afterok:'+job]
    result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    save(ROOT/'qa_dependency_recovery.json',dict(original_qa_job=qa,new_stage_job=job,before_queue=queue,command=command,
         returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,updated_epoch=time.time(),stage3_script_sha256=sha(__file__)))
    result.check_returncode();print('OFFLINE_VERIFY_SUBMITTED',job,'QA_DEPENDENCY_UPDATED',qa,flush=True)


def verify():
    manifest=frozen();assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    transfer_record=json.loads((ROOT/'stage3_transfer_completion.json').read_text())
    assert transfer_record['model_manifest_sha256']==sha(ROOT/'model_manifest.json')
    for r in manifest['files']:
        p=ROOT/'models'/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
    versions=subprocess.check_output([str(ROOT/'env/bin/python'),'-c','import torch,transformers,accelerate,peft;assert torch.__version__.startswith("2.6.0");assert transformers.__version__=="4.43.2";assert accelerate.__version__=="0.30.1";assert peft.__version__=="0.11.1";print(torch.__version__,transformers.__version__,accelerate.__version__,peft.__version__)'],text=True).strip()
    record=dict(status='complete',job=os.environ['SLURM_JOB_ID'],files=[r['path'] for r in manifest['files']],versions=versions,
                model_manifest_sha256=sha(ROOT/'model_manifest.json'),ended_epoch=time.time(),gpu_seconds=0,scope='Offline byte/hash and dependency verification; no QA counted.')
    save(ROOT/'stage3_completion.json',record);save(ROOT/'stage_completion.json',record);print('STAGE_COMPLETE',versions,flush=True)


def launch():
    frozen();pid_file=ROOT/'stage3_transfer_submission.json'
    if pid_file.exists():
        print('TRANSFER_ALREADY_LAUNCHED',json.loads(pid_file.read_text()));return
    with (ROOT/'stage3.transfer.log').open('ab') as log:
        proc=subprocess.Popen([sys.executable,'-B',str(Path(__file__)),'transfer'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    record=dict(pid=proc.pid,started_epoch=time.time(),host=socket.gethostname(),script_sha256=sha(__file__),scope='Two-thread public model transfer; no model inference on login host')
    save(pid_file,record);print('TRANSFER_LAUNCHED',json.dumps(record))


if __name__=='__main__':
    action=sys.argv[1]
    try:globals()[action]()
    except BaseException as exc:
        save(ROOT/('stage3_'+action+'_failure.json'),dict(error=repr(exc),job=os.environ.get('SLURM_JOB_ID'),pid=os.getpid(),time=time.time()));raise
