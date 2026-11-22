"""Allocated CPU time from scheduler accounting, including failed pocket attempts."""
import argparse
from pathlib import Path
from conformation_grounding.io import load,dump,sha256

def seconds(text):
    days=0
    if '-' in text:
        d,text=text.split('-',1);days=int(d)
    parts=[int(x) for x in text.split(':')]
    if len(parts)==2:parts=[0]+parts
    assert len(parts)==3
    return days*86400+parts[0]*3600+parts[1]*60+parts[2]

def main(snapshot,out):
    paths=[snapshot/'extended/progress_extended.json',snapshot/'prefill_v1/progress.json',snapshot/'prefill_v2/progress.json']
    jobs={};sources=[]
    for p in paths:
        r=load(p);assert r['accounting']['code']==0
        sources.append(dict(path=str(p),sha256=sha256(p),snapshot_utc=r['time_utc']))
        for line in r['accounting']['stdout'].splitlines():
            cols=line.split('|')
            if len(cols)<6 or '.' in cols[0]:continue
            job,state,exitcode,elapsed,cpus,tres=cols[:6]
            assert 'gpu' not in tres.lower(),'Unexpected GPU allocation'
            if not cpus or state=='PENDING':continue
            record=dict(job=job,state=state,exit_code=exitcode,elapsed_seconds=seconds(elapsed),allocated_cpus=int(cpus),allocated_tres=tres)
            if job in jobs:assert jobs[job]==record
            jobs[job]=record
    complete=all(r['state'].split()[0] in ('COMPLETED','FAILED','TIMEOUT','CANCELLED') for r in jobs.values())
    result=dict(complete=complete,jobs=list(jobs.values()),sources=sources,
        allocated_cpu_hours=sum(r['elapsed_seconds']*r['allocated_cpus'] for r in jobs.values())/3600,
        summed_job_wall_hours=sum(r['elapsed_seconds'] for r in jobs.values())/3600,
        failed_or_timeout_cpu_hours=sum(r['elapsed_seconds']*r['allocated_cpus'] for r in jobs.values() if r['state'].split()[0] in ('FAILED','TIMEOUT','CANCELLED'))/3600,
        new_gpu_seconds=0,scope='Only the monitored new cluster jobs: E6 four-arm array, all recorded continuations and CPU migrations,664 QA,80 ATCase QA, original and two retry pocket arrays with the v2 shard0 migration. Includes launch failures and cancelled attempts. Allocated CPU hours, not measured process CPU utilization, local curation time, GPU hours, money, or the entire historical project. Running-job values are lower bounds. Array children counted once; batch/extern substeps excluded.',
        script_sha256=sha256(__file__))
    dump(out,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=main(a.snapshot,a.output);print({k:r[k] for k in ('complete','allocated_cpu_hours','new_gpu_seconds')})
