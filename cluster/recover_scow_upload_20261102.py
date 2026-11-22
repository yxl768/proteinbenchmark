"""Recover only the authorized Prot2Chat archive from observed SCOW chunks.

Standard-library only. Original chunks are retained. No network, GPU, extraction,
credential access or model execution. The default action is metadata inspection.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HOME=Path('/public/home/hpc8205250602')
SOURCE=HOME/'scow/uploadFileTemp/f29ab65e9ccb41fd574b7ec502d31bb0'
TARGET=HOME/'prot2chat_assets_20261027.zip'
SIZE=17479547089
CHUNK_SIZE=5242880
SHA='c06bb71fa3a22f525c8dc643feaf105a7d914d7416c738afd9538d8e7ba224b0'
PATTERN=re.compile(r'([0-9a-f]{64})_([1-9][0-9]*)\.scowuploadtemp')
PREFIX='pb_native_upload_recover_20261102'


def state(path):
    s=path.stat()
    return (s.st_size,s.st_mtime_ns,s.st_ino)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def inventory(source=SOURCE,size=SIZE,chunk_size=CHUNK_SIZE):
    source=Path(source)
    if not source.is_dir() or source.is_symlink() or any(p.is_symlink() for p in source.parents):
        raise ValueError('Observed chunk directory missing or symlinked')
    rows={};unknown=[];duplicate=[]
    for p in sorted(source.iterdir()):
        if p.is_symlink():raise ValueError('Symlinked source refused: '+str(p))
        if not p.is_file():continue
        match=PATTERN.fullmatch(p.name)
        if not match:
            unknown.append(p.name);continue
        expected,index=match.groups();index=int(index)
        if index in rows:duplicate.append(index)
        rows[index]={'path':p,'sha256':expected,'state':state(p)}
    n=math.ceil(size/chunk_size)
    missing=sorted(set(range(1,n+1))-set(rows));extra=sorted(set(rows)-set(range(1,n+1)))
    bad_sizes=[i for i,r in rows.items() if r['state'][0]!=(chunk_size if i<n else size-(n-1)*chunk_size)]
    report={'source':str(source),'expected_parts':n,'found_parts':len(rows),'expected_bytes':size,
            'found_unique_part_bytes':sum(r['state'][0] for r in rows.values()),'expected_last_part_bytes':size-(n-1)*chunk_size,
            'missing_count':len(missing),'missing_first_30':missing[:30],'extra_indices':extra[:30],
            'duplicate_indices':duplicate[:30],'wrong_size_indices':bad_sizes[:30],'unrecognized_files':unknown[:10],
            'metadata_ready':not (missing or extra or duplicate or bad_sizes or unknown)}
    return report,[rows[i] for i in sorted(rows)]


def recover(source=SOURCE,target=TARGET,size=SIZE,chunk_size=CHUNK_SIZE,expected_sha=SHA):
    target=Path(target)
    if target.is_symlink() or any(p.is_symlink() for p in target.parents):raise ValueError('Symlinked destination refused')
    if target.exists():
        if target.stat().st_size==size and digest(target)==expected_sha:
            return {'status':'already_verified','target':str(target),'bytes':size,'sha256':expected_sha}
        raise ValueError('Destination already exists and differs; retained without overwrite')
    info,rows=inventory(source,size,chunk_size)
    print(json.dumps(info),flush=True)
    if not info['metadata_ready']:raise ValueError('Chunks incomplete or ambiguous; no output created')
    if shutil.disk_usage(target.parent).free<size+1024**3:raise ValueError('Need archive size plus 1 GiB free; no source removed')
    partial=target.with_name('.'+target.name+'.recovering_20261102')
    if partial.exists():raise ValueError('A prior recovery partial exists; retain and inspect instead of rerunning')
    combined=hashlib.sha256();total=0
    with partial.open('xb') as out:
        for index,row in enumerate(rows,1):
            p=row['path']
            if p.is_symlink() or state(p)!=row['state']:raise ValueError('Chunk changed before reading: '+p.name)
            part_hash=hashlib.sha256();part_bytes=0
            with p.open('rb') as inp:
                for b in iter(lambda:inp.read(8*1024**2),b''):
                    out.write(b);part_bytes+=len(b);total+=len(b);part_hash.update(b);combined.update(b)
            if state(p)!=row['state'] or part_bytes!=row['state'][0] or part_hash.hexdigest()!=row['sha256']:
                raise ValueError('Chunk identity/SHA mismatch; recovery partial retained: '+p.name)
            if index%100==0 or index==len(rows):print('VERIFIED_PARTS',index,'/',len(rows),'BYTES',total,flush=True)
        out.flush();os.fsync(out.fileno())
    if total!=size or partial.stat().st_size!=size or combined.hexdigest()!=expected_sha:
        raise ValueError('Full archive size/SHA differs; no final ZIP created, partial retained')
    # Atomic no-replace finalization, preserving any concurrently uploaded target.
    os.link(partial,target)
    partial.unlink()
    return {'status':'recovered_verified_stream','target':str(target),'bytes':total,'sha256':combined.hexdigest(),
        'parts_verified':len(rows),'original_chunks_retained':True,'verification':'Each source chunk and complete byte stream SHA256; native staging rehashes final disk archive before use'}


def save_exclusive(path,value):
    with Path(path).open('x',encoding='utf-8') as out:
        json.dump(value,out,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())


def submit():
    info,_=inventory();print(json.dumps(info),flush=True)
    if not info['metadata_ready']:raise ValueError('Metadata not complete; no CPU job submitted')
    if TARGET.exists():raise ValueError('Archive target already exists; inspect it before submitting')
    queue=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True)
    if any(PREFIX in row for row in queue.splitlines()):raise ValueError('Recovery job already active')
    script=Path(__file__).resolve()
    wrap=shlex.join([sys.executable,str(script),'recover'])
    cmd=['sbatch','--parsable','--job-name='+PREFIX,'--account=free','--partition=freecpuQ','--qos=normal',
         '--nodes=1','--ntasks=1','--cpus-per-task=2','--mem=1G','--time=00:30:00','--chdir='+str(HOME),
         '--output='+str(HOME/'pb_native_upload_recover.%j.out'),
         '--error='+str(HOME/'pb_native_upload_recover.%j.err'),'--wrap',wrap]
    receipt=HOME/'scow_upload_recovery_20261102.submission.json'
    save_exclusive(receipt,{'status':'submission_attempted','command':cmd,'CPU_only':True})
    reply=subprocess.check_output(cmd,text=True).strip()
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?',reply):raise ValueError('Unknown scheduler response; inspect queue, do not blindly retry')
    job_id=reply.split(';')[0]
    receipt.write_text(json.dumps({'status':'submitted','job_id':job_id,'CPU_only':True},indent=2)+'\n',encoding='utf-8')
    print('Submitted CPU recovery job '+job_id+'. Keep the job ID; do not submit again.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',choices=('inspect','submit','recover'),default='inspect')
    args=parser.parse_args()
    if os.environ.get('USER')!='hpc8205250602':raise SystemExit('Use only the authorized HPC account')
    if args.action=='inspect':print(json.dumps(inventory()[0],indent=2))
    elif args.action=='submit':submit()
    else:
        if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('Use submit to allocate a CPU recovery job')
        result=recover();result['slurm_job_id']=os.environ['SLURM_JOB_ID']
        save_exclusive(HOME/'scow_upload_recovery_20261102.complete.json',result)
        print(json.dumps(result),flush=True)
