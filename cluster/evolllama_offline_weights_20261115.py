"""Upload-pinned weights, then replace the unstarted array with CPU v2."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import time
import zipfile

ROOT=Path.home()/'native_evolllama_20261115'
# Filled by the local packager only after full original weight verification.
ARCHIVE_SHA='__ARCHIVE_SHA__'
MANIFEST_SHA='2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1'
V2_SHA='e6d9634acaa3c3517a8bf057dac2e90b935eb728f42fc224b1701a80f2c5fb0e'
ARCHIVE=Path.home()/'evolllama_fixed_weights_20261115.zip'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def save(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)


def frozen():
    assert sha(ROOT/'model_manifest.json')==MANIFEST_SHA
    assert sha(ROOT/'native_cpu_v2.py')==V2_SHA
    lock=json.loads((ROOT/'native_cpu_v2.lock.json').read_text());assert lock['runner_sha256']==V2_SHA
    for p,digest in lock['files'].items():assert sha(ROOT/p)==digest,p
    assert json.loads((ROOT/'stage4_environment_completion.json').read_text())['status']=='complete'
    return json.loads((ROOT/'model_manifest.json').read_text())


def stage():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    started=time.time();manifest=frozen();assert len(ARCHIVE_SHA)==64
    save(ROOT/'stage5_weight_progress.json',dict(status='verifying_uploaded_archive',job=os.environ['SLURM_JOB_ID'],started_epoch=started,verified_files=[]))
    assert sha(ARCHIVE)==ARCHIVE_SHA,'Uploaded archive checksum mismatch'
    expected={'models/'+r['path']:r for r in manifest['files']}
    verified=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        assert len(z.namelist())==len(expected) and set(z.namelist())==set(expected)
        for name,r in expected.items():
            info=z.getinfo(name);assert info.file_size==r['bytes'] and info.compress_type==zipfile.ZIP_STORED
            dest=ROOT/name;assert dest.resolve().is_relative_to((ROOT/'models').resolve())
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():
                actual=sha(dest)
                assert dest.stat().st_size==r['bytes'] and actual==r['sha256']
            else:
                tmp=dest.with_suffix(dest.suffix+'.upload_unverified')
                assert not tmp.exists(),'Preserve unverified previous upload: '+str(tmp)
                h=hashlib.sha256()
                with z.open(name) as src,tmp.open('xb') as out:
                    for block in iter(lambda:src.read(8<<20),b''):out.write(block);h.update(block)
                actual=h.hexdigest()
                assert tmp.stat().st_size==r['bytes'] and actual==r['sha256'],name
                assert sha(tmp)==actual,'Extracted file read-back checksum mismatch: '+name
                tmp.replace(dest)
            verified.append(dict(path=r['path'],expected_bytes=r['bytes'],actual_bytes=dest.stat().st_size,
                                 expected_sha256=r['sha256'],actual_sha256=actual,passed=True))
            save(ROOT/'stage5_weight_progress.json',dict(status='verifying_files',job=os.environ['SLURM_JOB_ID'],
                started_epoch=started,updated_epoch=time.time(),verified_files=verified))
            print('VERIFIED',name,r['bytes'],flush=True)
    helper=runpy.run_path(str(ROOT/'stage4.py'))
    helper['frozen']();versions=helper['versions']()
    record=dict(status='complete',job=os.environ['SLURM_JOB_ID'],versions=versions,files=[r['path'] for r in manifest['files']],
                model_manifest_sha256=MANIFEST_SHA,archive_sha256=ARCHIVE_SHA,script_sha256=sha(__file__),started_epoch=started,ended_epoch=time.time(),
                gpu_seconds=0,scope='Offline upload byte verification and isolated dependency verification; no model questions counted.')
    save(ROOT/'stage5_weight_verification.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],archive_sha256=ARCHIVE_SHA,
        archive_bytes=ARCHIVE.stat().st_size,model_manifest_sha256=MANIFEST_SHA,verified_files=verified,ended_epoch=time.time()))
    save(ROOT/'stage5_weight_progress.json',dict(status='complete',job=os.environ['SLURM_JOB_ID'],verified_files=verified,updated_epoch=time.time()))
    save(ROOT/'stage5_completion.json',record);save(ROOT/'stage_completion.json',record)
    print('STAGE_COMPLETE',json.dumps(versions),flush=True)


def submit():
    frozen();assert len(ARCHIVE_SHA)==64 and ARCHIVE.exists()
    qa_dest=ROOT/'qa_v2_submission.json'
    if qa_dest.exists():print('QA_ALREADY_SUBMITTED',json.loads(qa_dest.read_text())['job']);return
    # The old array has no responses and failed dependencies. Never cancel a running array.
    assert not list((ROOT/'qa_results').glob('*/responses/*.json'))
    old=json.loads((ROOT/'qa_submission.json').read_text())['job'].split(';')[0];assert old.isdecimal()
    queue=subprocess.check_output(['squeue','-h','-j',old,'-o','%i|%T'],text=True)
    if queue.strip():assert all(s.split('|')[1]=='PENDING' for s in queue.splitlines()),queue
    else:
        history=subprocess.check_output(['sacct','-n','-P','-X','-j',old,'-o','State'],text=True)
        assert history.strip() and all(s.startswith(('CANCELLED','FAILED')) for s in history.splitlines()),history
    stage_dest=ROOT/'stage5_submission.json'
    if stage_dest.exists():dependency=json.loads(stage_dest.read_text())['job'].split(';')[0]
    else:
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=4','--mem=8G',
              '--time=02:00:00','--job-name=pb_evolllama_weights','--chdir='+str(ROOT),'--output='+str(ROOT/'stage5.%j.log'),
              '--wrap='+shlex.join([sys.executable,'-B',str(Path(__file__).resolve()),'stage'])]
        dependency=subprocess.check_output(args,text=True).strip().split(';')[0]
        save(stage_dest,dict(job=dependency,command=args,expected_gpu_seconds=0,archive_sha256=ARCHIVE_SHA,script_sha256=sha(__file__)))
    assert dependency.isdecimal()
    if queue.strip():
        subprocess.run(['scancel',old],check=True)
        save(ROOT/'qa_original_pending_cancellation.json',dict(job=old,prior_queue=queue,reason='Replace unstarted original wrapper with audited CPU v2; no original answers exist.',time=time.time()))
    args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=32','--mem=96G','--time=06:00:00',
          '--array=0-2','--job-name=pb_evolllama_native_v2','--dependency=afterok:'+dependency,'--chdir='+str(ROOT),'--output='+str(ROOT/'native_v2.%A_%a.log'),
          '--wrap='+shlex.join([str(ROOT/'env/bin/python'),'-B',str(ROOT/'native_cpu_v2.py'),'run'])]
    job=subprocess.check_output(args,text=True).strip()
    save(qa_dest,dict(job=job,command=args,expected_gpu_seconds=0,stage_job=dependency,runner_sha256=V2_SHA,
                     operational_amendment_sha256=sha(ROOT/'native_cpu_v2_amendment.json')))
    print('WEIGHT_VERIFY_SUBMITTED',dependency,'NATIVE_QA_V2_SUBMITTED',job,flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    try:
        assert action in ('submit','stage');globals()[action]()
    except BaseException as exc:
        save(ROOT/('stage5_'+action+'_failure.json'),dict(error=repr(exc),job=os.environ.get('SLURM_JOB_ID'),time=time.time()));raise
