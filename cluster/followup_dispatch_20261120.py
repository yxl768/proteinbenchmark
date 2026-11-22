"""Dispatch distinct free-CPU units, retaining scheduler receipts across retries."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def verify():
    lock=read(ROOT/'packet.lock.json')
    for name,expected in lock['files'].items():
        assert sha(ROOT/name)==expected,name
    return lock


def dispatch(limit=None):
    verify()
    plan=read(ROOT/'units.json')
    receipt=ROOT/'submitted.json'
    with (ROOT/'dispatch.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        sent=read(receipt) if receipt.exists() else {}
        new_jobs=0
        for u in plan:
            if limit is not None and new_jobs >= limit:break
            name=u['name']
            if name in sent:
                continue
            existing=subprocess.check_output(['squeue','--noheader','--user',os.environ['USER'],'--name',name,'--format=%i'],universal_newlines=True).split()
            if existing:
                raise RuntimeError('Existing job without local receipt for '+name+': '+repr(existing))
            py=Path.home()/u['python']
            inner=' '.join(shlex.quote(str(s)) for s in [py,'-B',ROOT/u['runner'],'run',u['unit']])
            args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1',
                  '--ntasks=1','--cpus-per-task='+str(u['cpus']),'--mem='+u['memory'],'--time='+u['wall'],
                  '--job-name='+name,'--chdir='+str(ROOT),'--output='+str(ROOT/(name+'.%j.log')),'--wrap='+inner]
            result=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
            if result.returncode:
                save(ROOT/'last_dispatch_failure.json',dict(unit=u['unit'],stderr=result.stderr,code=result.returncode,submitted=sent))
                print('SUBMIT_STOP',u['unit'],result.stderr.strip(),flush=True)
                break
            job=result.stdout.strip().split(';')[0]
            assert job.isdigit(),result.stdout
            sent[name]=dict(job=job,unit=u['unit'],command=args,submitted_at=datetime.now().isoformat())
            save(receipt,sent)
            new_jobs+=1
            print('SUBMITTED',name,job,flush=True)
        print('RECEIPTS',json.dumps({k:v['job'] for k,v in sent.items()}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['submit','status'])
    parser.add_argument('--limit',type=int)
    options=parser.parse_args()
    if options.limit is not None and options.limit<1:parser.error('limit must be positive')
    if options.action=='submit': dispatch(options.limit)
    else:
        p=ROOT/'submitted.json'
        if p.exists():
            sent=read(p)
            print(json.dumps({k:v['job'] for k,v in sent.items()}))
            subprocess.run(['sacct','-n','-X','-P','-j',','.join(v['job'] for v in sent.values()),
                            '--format=JobIDRaw,JobName%30,State,ExitCode,ElapsedRaw,AllocCPUS'])
