"""Offline isolated dependencies and pinned-weight verification on free CPUs."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def frozen():
    lock=json.loads((ROOT/'stage4.lock.json').read_text())
    assert sha(__file__)==lock['stage_script_sha256']
    assert sha(ROOT/'model_manifest.json')==lock['model_manifest_sha256']
    assert sha(ROOT/'native.py')==lock['native_runner_sha256']
    for name,expected in lock['wheels'].items():assert sha(ROOT/'wheelhouse'/name)==expected,name
    return lock


def versions():
    code='''import json,sys,torch,transformers,accelerate,peft,numpy,tokenizers
assert sys.version_info[:2]==(3,11)
assert torch.__version__.startswith("2.6.0")
assert transformers.__version__=="4.43.2"
assert accelerate.__version__=="0.30.1"
assert peft.__version__=="0.11.1"
from transformers import LlamaForCausalLM,AutoTokenizer,EsmModel
print(json.dumps(dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,accelerate=accelerate.__version__,peft=peft.__version__,numpy=numpy.__version__,tokenizers=tokenizers.__version__)))'''
    return json.loads(subprocess.check_output([str(ROOT/'env/bin/python'),'-c',code],text=True).strip().splitlines()[-1])


def environment():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    assert sys.version_info[:2]==(3,11)
    lock=frozen();started=time.time();env=ROOT/'env';python=env/'bin/python'
    if not env.exists():subprocess.run([sys.executable,'-m','venv',str(env)],check=True)
    site=Path(subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip())
    parent=Path(subprocess.check_output([sys.executable,'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip())
    assert site.is_relative_to(env) and parent.is_relative_to(Path.home()/'proteinvlm_smoke/.venv')
    pth=site/'proteinbenchmark_existing_packages.pth';content=str(parent)+'\n'
    if pth.exists():assert pth.read_text()==content
    else:pth.write_text(content)
    wheels=[str(ROOT/'wheelhouse'/n) for n in sorted(lock['wheels'])]
    subprocess.run([str(python),'-m','pip','install','--no-index','--no-deps','--ignore-installed',*wheels],check=True)
    result=dict(status='complete',job=os.environ['SLURM_JOB_ID'],versions=versions(),started_epoch=started,ended_epoch=time.time(),
                wheels=lock['wheels'],parent_site_read_only=str(parent),gpu_seconds=0,scope='Dependency imports only; no weights, encoding, training or generation.')
    save(ROOT/'stage4_environment_completion.json',result);print('ENVIRONMENT_COMPLETE',json.dumps(result['versions']),flush=True)


def verify():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    frozen();assert json.loads((ROOT/'stage4_environment_completion.json').read_text())['status']=='complete'
    manifest=json.loads((ROOT/'model_manifest.json').read_text())
    for r in manifest['files']:
        p=ROOT/'models'/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
    result=dict(status='complete',job=os.environ['SLURM_JOB_ID'],versions=versions(),files=[r['path'] for r in manifest['files']],
                model_manifest_sha256=sha(ROOT/'model_manifest.json'),ended_epoch=time.time(),gpu_seconds=0,scope='Offline original weight hash and dependency verification; no QA counted.')
    save(ROOT/'stage4_completion.json',result);save(ROOT/'stage_completion.json',result)
    print('STAGE_COMPLETE',json.dumps(result['versions']),flush=True)


def submit(action):
    frozen();assert action in ('environment','verify')
    if action=='verify':
        assert (ROOT/'stage4_environment_completion.json').exists()
        for r in json.loads((ROOT/'model_manifest.json').read_text())['files']:
            assert (ROOT/'models'/r['path']).stat().st_size==r['bytes'],r['path']
    dest=ROOT/('stage4_'+action+'_submission.json')
    if dest.exists():job=json.loads(dest.read_text())['job']
    else:
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=4',
              '--mem=8G','--time=00:30:00','--job-name=pb_evolllama_'+action,'--chdir='+str(ROOT),'--output='+str(ROOT/('stage4_'+action+'.%j.log')),
              '--wrap='+shlex.join([sys.executable,'-B',str(Path(__file__)),action])]
        job=subprocess.check_output(args,text=True).strip();save(dest,dict(job=job,command=args,expected_gpu_seconds=0))
    if action=='verify':
        job=job.split(';')[0];assert job.isdecimal()
        qa=json.loads((ROOT/'qa_submission.json').read_text())['job'].split(';')[0];assert qa.isdecimal()
        queue=subprocess.check_output(['squeue','-h','-j',qa,'-o','%i|%T|%R'],text=True)
        assert queue.strip() and all(line.split('|')[1]=='PENDING' for line in queue.splitlines()),queue
        cmd=['scontrol','update','JobId='+qa,'Dependency=afterok:'+job]
        proc=subprocess.run(cmd,text=True,capture_output=True)
        save(ROOT/'qa_dependency_recovery4.json',dict(original_qa_job=qa,new_stage_job=job,before_queue=queue,command=cmd,
            returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,updated_epoch=time.time(),stage_script_sha256=sha(__file__)))
        proc.check_returncode();print('QA_DEPENDENCY_UPDATED',qa,flush=True)
    print('SUBMITTED',action,job,flush=True)


if __name__=='__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    action=sys.argv[1]
    try:
        if action=='submit':submit(sys.argv[2])
        else:assert action in ('environment','verify');globals()[action]()
    except BaseException as exc:
        save(ROOT/('stage4_'+action+'_failure.json'),dict(error=repr(exc),job=os.environ.get('SLURM_JOB_ID'),time=time.time()));raise
