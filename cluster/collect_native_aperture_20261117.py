"""Small read-only Slurm watcher. Publish the final archive only after a terminal state."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile, ZIP_DEFLATED

def collect(wait):
    root=Path.home()/'native_aperture_20261117'
    output=Path.home()/'na17_results.zip'
    job=json.loads((root/'submission.json').read_text())['job'].split(';')[0]
    assert job.isdecimal()
    until=time.monotonic()+48*3600
    while True:
        text=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,Start,End'],text=True)
        rows=[line.split('|') for line in text.strip().splitlines() if line.strip()]
        state=rows[0][2] if len(rows)==1 else None
        if state and state.split()[0] in {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE'}:
            break
        if not wait or time.monotonic()>=until:
            print(job,state or 'accounting_pending',flush=True);return
        time.sleep(60)
    responses=sorted((root/'results/0/responses').glob('*.json'))
    if state=='COMPLETED':
        assert len(responses)==11 and (root/'results/0/completion.json').is_file()
    metadata=dict(job=job,state=state,response_count=len(responses),sacct=text,timestamp=datetime.now().astimezone().isoformat())
    if output.exists():
        with ZipFile(output) as zipped:
            old=json.loads(zipped.read('receipt.json'));assert old['job']==job and old['response_count']==len(responses) and old['state']==state
    else:
        tmp=output.with_suffix('.'+str(os.getpid())+'.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as zipped:
            zipped.writestr('receipt.json',json.dumps(metadata))
            for name in ['submission.json','protocol.json','packet.lock.json','requests.jsonl','model_manifest.json','runner.py','shared_loader.py']:
                zipped.write(root/name,name)
            for f in sorted((root/'results').rglob('*.json')):zipped.write(f,f.relative_to(root).as_posix())
        with ZipFile(tmp) as zipped:assert zipped.testzip() is None
        tmp.replace(output)
    checksum=hashlib.sha256(output.read_bytes()).hexdigest()
    print(job,state,len(responses),output.name,output.stat().st_size,checksum,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');collect(parser.parse_args().wait)
