"""Conservative accounting including ongoing project allocations at full limits."""
import argparse,json,os,re,subprocess
from pathlib import Path

HISTORY={'20355919','20356371','20356979','20357098','20357505','20366838','20433962'}
ACTIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING'}

def gpu_count(tres):
    m=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',tres)
    return int(m.group(1)) if m else sum(map(int,re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)',tres)))

def check(gpus,wall_seconds,output):
    raw=subprocess.check_output(['sacct','-X','-S','2026-10-01','-u',os.environ['USER'],'-n','-P',
        '--format=JobIDRaw,JobName%80,State,ElapsedRaw,AllocTRES%300,ReqTRES%300,TimelimitRaw'],text=True)
    current=os.environ.get('SLURM_JOB_ID');records=[];seen=set()
    for line in raw.splitlines():
        f=line.split('|')
        if len(f)<7 or not f[0].isdigit() or f[0]==current:continue
        if f[0] not in HISTORY and not f[1].startswith(('pb_formal_coordinates','pb_native_','pb_strong_')):continue
        if f[0] in seen:raise ValueError('Duplicate allocation record')
        seen.add(f[0]);count=gpu_count(f[4]) or gpu_count(f[5]);state=f[2].split()[0].rstrip('+')
        if state in ACTIVE and count:
            if not f[6].isdigit():raise ValueError('Unbounded active GPU allocation')
            seconds=int(f[6])*60*count
        else:seconds=int(f[3])*gpu_count(f[4])
        records.append({'job_id':f[0],'job_name':f[1],'state':state,'GPU_seconds_actual_or_reserved':seconds})
    if not HISTORY<=seen:raise ValueError('Historical accounting incomplete')
    historical=sum(r['GPU_seconds_actual_or_reserved'] for r in records if r['job_id'] in HISTORY)
    if historical!=17443:raise ValueError('Historical ledger differs')
    total=sum(r['GPU_seconds_actual_or_reserved'] for r in records)+gpus*wall_seconds
    report={'jobs':records,'this_job':current,'this_job_hard_cap_GPU_seconds':gpus*wall_seconds,
            'total_GPU_seconds_actual_or_reserved':total,'authorized_GPU_hours':13.98,'passed':total<=50328,
            'paid_API_USD':0}
    Path(output).write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise ValueError('GPU allocation exceeds authorized remaining budget')
    print('GPU_BUDGET_PASSED',total,'/',50328,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpus',type=int,required=True);p.add_argument('--wall-seconds',type=int,required=True)
    p.add_argument('--output',required=True);a=p.parse_args();check(a.gpus,a.wall_seconds,a.output)
