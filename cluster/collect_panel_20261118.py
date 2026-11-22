"""Archive verified raw data for either follow-up after Slurm reaches a terminal state."""
import argparse,hashlib,json,os,subprocess,time
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

PANELS={'cdk':('native_cdk2_qa_20261117',99,'cdk17_results.zip'),'gate':('cryptobank_aperture_qa_20261118',77,'ca18_results.zip')}
def collect(panel,wait):
    name,n,filename=PANELS[panel];root=Path.home()/name
    job=json.loads((root/'submission.json').read_text())['job'].split(';')[0]
    assert job.isdigit()
    until=time.monotonic()+7*24*3600
    while True:
        acct=subprocess.check_output(['sacct','-X','-nP','-j',job,'-o','JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,Start,End'],universal_newlines=True)
        rows=[line.split('|') for line in acct.strip().splitlines() if line]
        state=rows[0][2] if len(rows)==1 else ''
        if state.split(' ')[0] in {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','DEADLINE'}:break
        if not wait or time.monotonic()>=until:print(job,state or 'accounting_pending',flush=True);return
        time.sleep(60)
    responses=list((root/'results').rglob('responses/*.json'));completions=list((root/'results').rglob('completion.json'))
    if state=='COMPLETED':assert len(responses)==n and len(completions)==1
    metadata=dict(experiment=name,job=job,state=state,response_count=len(responses),sacct=acct,at=datetime.now().isoformat())
    dest=Path.home()/filename
    if dest.exists():
        with ZipFile(dest) as z:
            old=json.loads(z.read('receipt.json'))
            assert all(old[k]==metadata[k] for k in ('experiment','job','state','response_count'))
    else:
        tmp=dest.with_suffix('.'+str(os.getpid())+'.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            z.writestr('receipt.json',json.dumps(metadata))
            for f in ['submission.json','packet.lock.json','requests.jsonl','protocol.json','runner.py','shared_loader.py','model_manifest.json','base.lock.json']:
                if (root/f).is_file():z.write(root/f,f)
            for p in sorted((root/'results').rglob('*.json')):z.write(p,p.relative_to(root).as_posix())
        with ZipFile(tmp) as z:assert z.testzip() is None
        tmp.replace(dest)
    print(job,state,len(responses),filename,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=PANELS);p.add_argument('--wait',action='store_true');a=p.parse_args();collect(a.panel,a.wait)
