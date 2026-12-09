"""Submit the frozen extension packets as free-CPU quota slots become available."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl
import json
import os
import subprocess
import time

HOME=Path.home()
FUNCTIONAL=HOME/'independent_families_20261209'
SECOND=HOME/'independent_functional_t4_20261209'
COMPOSITION=HOME/'independent_interface_composition_20261209'
PYTHON=HOME/'proteinvlm_smoke/.venv/bin/python'
ARMS=('qwen9b','fold2reason','llama3','qwen27b')


def load(p):return json.loads(p.read_text())


def journal(event,**fields):
    row=dict(time=datetime.now(timezone.utc).isoformat(),event=event,**fields)
    with (FUNCTIONAL/'dispatch_actions.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def command(args):
    r=subprocess.run([str(v) for v in args],capture_output=True,text=True)
    journal('command',argv=[str(v) for v in args],returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    return r


def run():
    with (FUNCTIONAL/'dispatch.flock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.monotonic()+5*3600
        last=None
        while time.monotonic()<deadline:
            active=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i'],text=True).splitlines()
            slots=max(0,4-len(active))
            comp_done=all((COMPOSITION/('results_'+str(i))/'completion.json').exists() for i in (0,1))
            packets=(FUNCTIONAL,SECOND) if SECOND.exists() else (FUNCTIONAL,)
            done={(p.name+'/'+a):(p/a/'results'/(a+'_cpu')/'completion.json').exists() for p in packets for a in ARMS}
            state=dict(active=active,free_slots=slots,functional_complete=done,composition_complete=comp_done)
            if state!=last:journal('progress',**state);last=state
            if comp_done and all(done.values()):journal('complete');return
            # The two fixed composition shards take the first two available slots.
            if not (COMPOSITION/'submission.json').exists() and slots>=2:
                r=command([PYTHON,COMPOSITION/'runner.py','submit'])
                if r.returncode==0:slots-=2
            for packet,arm in ((p,a) for p in packets for a in ARMS):
                if done[packet.name+'/'+arm] or slots<1:continue
                root=packet/arm
                receipt_path=root/'submissions'/(arm+'_cpu.json')
                py=HOME/('native_evolllama_20261115/env/bin/python' if arm=='llama3' else 'proteinvlm_smoke/.venv/bin/python')
                if not receipt_path.exists():
                    r=command([py,root/'runner.py','submit','--arm',arm,'--device','cpu','--minutes','180'])
                    if r.returncode==0 and receipt_path.exists():slots-=1
                    continue
                receipt=load(receipt_path)
                previous=str(receipt['job'])
                if previous in active:continue
                # One continuation is permitted only after a scheduler TIMEOUT.
                terminal=subprocess.check_output(['sacct','-X','-nP','-j',previous,'-o','State'],text=True).strip().splitlines()
                if not terminal or terminal[0].split('|')[0].split()[0]!='TIMEOUT':continue
                if len(list((root/'submissions').glob('job-*.json')))>=2:continue
                r=command([py,root/'runner.py','submit','--arm',arm,'--device','cpu','--minutes','180','--resume'])
                if r.returncode==0:slots-=1
            time.sleep(60)
        journal('dispatch_deadline',hours=5)


if __name__=='__main__':run()
