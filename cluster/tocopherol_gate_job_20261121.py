"""Run the three matched gate conditions sequentially on one free CPU allocation."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED,ZipFile

ROOT=Path(__file__).resolve().parent
PY=Path.home()/'proteinvlm_smoke/.venv/bin/python'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    for n,h in json.loads((ROOT/'packet.lock.json').read_text())['files'].items():
        assert sha(ROOT/n)==h,n


def submit():
    verify()
    with (ROOT/'submission.flock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);receipt=ROOT/'submission.json'
        if receipt.exists():print(receipt.read_text());return
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','-N1','-n1','-c32',
              '--mem=80G','--time=03:00:00','--job-name=pb_gate_lid21','--chdir='+str(ROOT),'--output=slurm-%j.log',
              '--wrap='+shlex.join([str(PY),'-B',str(ROOT/'job.py'),'run'])]
        job=subprocess.check_output(args,text=True).strip().split(';')[0];assert job.isdigit()
        receipt.write_text(json.dumps(dict(job=job,args=args,lock=sha(ROOT/'packet.lock.json')))+'\n')
        print('GATE_SUBMITTED',job,flush=True)


def collect():
    verify();dst=Path.home()/('tocopherol_gate_results_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
    with ZipFile(dst,'x',ZIP_DEFLATED) as z:
        for n in ['packet.lock.json','protocol.json','submission.json','plan.json']:z.write(ROOT/n,n)
        for f in sorted((ROOT/'results').rglob('*.json')):z.write(f,f.relative_to(ROOT).as_posix())
    print('GATE_RESULT',dst.name,dst.stat().st_size,sha(dst),flush=True)


def run():
    verify();assert os.environ['SLURM_JOB_NAME']=='pb_gate_lid21'
    for i in range(3):
        if (ROOT/'results'/str(i)/'completion.json').is_file():continue
        subprocess.run([str(PY),'-B',str(ROOT/'runner.py'),'run',str(i)],check=True,cwd=ROOT)
    collect()


if __name__=='__main__':{'submit':submit,'run':run,'collect':collect}[sys.argv[1]]()
