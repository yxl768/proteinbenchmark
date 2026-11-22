"""Submit this finite set of frozen science jobs to the existing free Slurm queue."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED,ZipFile

HOME_DIR=Path.home()
STUDIES=['native_contact_readout_20261120','roi_agent_20261120','e6_development100_20261120']
ROOT=HOME_DIR/'remaining_units_20261120'


def read(p):return json.loads(p.read_text())


def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def capture(args):
    return subprocess.check_output(args,universal_newlines=True).strip()


def receipt(study):
    p=HOME_DIR/study/'submitted.json'
    return read(p) if p.exists() else {}


def snapshot():
    groups={}
    for s in STUDIES:
        root=HOME_DIR/s
        sent=receipt(s)
        units=read(root/'units.json')
        rows=[]
        for unit in units:
            u,name=unit['unit'],unit['name']
            record=sent.get(name,{})
            if s.startswith('e6'):
                d=root/'units'/u/'results'/unit['arm']
                seed=d/('seed_'+str(unit['seed']))
                training=seed/'training.json'
                rows.append(dict(name=name,unit=u,job=record.get('job'),updates=len(read(training)['updates']) if training.exists() else 0,
                    responses=len(list((seed/'responses').glob('*.json'))),base_responses=len(list((d/'base'/'responses').glob('*.json'))),
                    complete=(root/'units'/u/'verified_completion.json').exists()))
            else:
                d=root/'results'/u
                rows.append(dict(name=name,unit=u,job=record.get('job'),responses=len(list((d/'responses').glob('*.json'))),
                    complete=(d/'completion.json').exists()))
        groups[s]=rows
    ids=','.join(r['job'] for rows in groups.values() for r in rows if r['job'])
    return dict(local_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S %z'),by_study=groups,
        queue=capture(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j|%T|%M|%R']).splitlines(),
        accounting=capture(['sacct','-n','-X','-P','-j',ids,'--format=JobIDRaw,JobName%32,State,ExitCode,ElapsedRaw,AllocCPUS,Start,End']).splitlines() if ids else [])


def dispatch():
    with (ROOT/'submitter.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        round_index=0
        while True:
            counts=[len(receipt(s)) for s in STUDIES]
            totals=[len(read(HOME_DIR/s/'units.json')) for s in STUDIES]
            if counts==totals:break
            queued=capture(['squeue','-h','-r','-u',os.environ['USER'],'-o','%i']).splitlines()
            free=max(0,5-len(queued))
            accepted=0
            for _ in range(len(STUDIES)):
                if not free:break
                idx=round_index%len(STUDIES)
                round_index+=1
                if counts[idx]>=totals[idx]:continue
                s=STUDIES[idx];root=HOME_DIR/s
                subprocess.check_call([sys.executable,str(root/'dispatch.py'),'submit','--limit','1'])
                new=len(receipt(s))-counts[idx]
                assert new in (0,1)
                free-=new;accepted+=new
                if not new:break
            state=snapshot();save(ROOT/'latest.json',state)
            print(state['local_time'],[len(receipt(s)) for s in STUDIES],flush=True)
            if all(len(receipt(s))==n for s,n in zip(STUDIES,totals)):break
            time.sleep(15 if accepted and free else 240)
        state=snapshot();save(ROOT/'all_submitted.json',state)


def collect():
    state=snapshot();save(ROOT/'latest.json',state)
    now=datetime.now().strftime('%Y%m%d_%H%M%S')
    archive=HOME_DIR/('remaining_experiments_'+now+'.zip')
    with ZipFile(archive,'x',ZIP_DEFLATED) as z:
        z.writestr('status.json',json.dumps(state,indent=2))
        for s in STUDIES:
            root=HOME_DIR/s
            files=[root/n for n in ['submitted.json','plan.json','units.json','packet.lock.json'] if (root/n).is_file()]
            for row in state['by_study'][s]:
                if not row['job']:continue
                unit=row['unit']
                if s.startswith('e6'):
                    d=root/'units'/unit
                    files.extend(p for p in (d/'results').rglob('*.json') if p.is_file())
                    files.extend((d/'results').rglob('adapter.pt'))
                    files.extend(d/n for n in ('packet.lock.json','protocol.json','verified_completion.json') if (d/n).is_file())
                else:files.extend((root/'results'/unit).rglob('*.json'))
            for p in sorted(set(files)):z.write(p,s+'/'+p.relative_to(root).as_posix())
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    print('ARCHIVE',archive.name,archive.stat().st_size,h.hexdigest(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['dispatch','status','collect'])
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.action=='dispatch':dispatch()
    elif args.action=='collect':collect()
    else:
        state=snapshot();save(ROOT/'latest.json',state)
        for s,rows in state['by_study'].items():
            print(s,'sent',sum(bool(r['job']) for r in rows),'done',sum(r['complete'] for r in rows),
                'outputs',sum(r['responses'] for r in rows),'base',sum(r.get('base_responses',0) for r in rows),
                'updates',sum(r.get('updates',0) for r in rows))
        print('\n'.join(state['queue']))
