"""Submit the staged family array only after the matched-control array succeeds."""
import json
from pathlib import Path
import subprocess
import time

root=Path.home();old=root/'native_controls_20261115';new=root/'native_family_qa_20261115'
job=json.loads((old/'submission.json').read_text())['job'].split(';')[0];assert job.isdecimal()
status=root/'native_dispatch_status.json'
for attempt in range(240):
    if (new/'submission.json').exists():
        result=dict(status='submitted',submission=json.loads((new/'submission.json').read_text()),epoch=time.time());status.write_text(json.dumps(result));print(result,flush=True);break
    lines=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'--format=JobID,State,ExitCode'],universal_newlines=True).strip().splitlines()
    rows=[line.split('|') for line in lines]
    if len(rows)==3 and all(r[1:3]==['COMPLETED','0:0'] for r in rows):
        proc=subprocess.run([str(root/'native_evolllama_20261115/env/bin/python'),str(new/'runner.py'),'submit'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,universal_newlines=True)
        print(proc.stdout,flush=True)
        if proc.returncode and 'QOSMaxSubmitJobPerUserLimit' not in proc.stdout:
            status.write_text(json.dumps(dict(status='submit_failed',message=proc.stdout,epoch=time.time())));break
    elif any(r[1].split()[0] in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'] for r in rows):
        status.write_text(json.dumps(dict(status='dependency_failed',rows=rows,epoch=time.time())));break
    status.write_text(json.dumps(dict(status='waiting_for_completed_controls_or_capacity',parent_job=job,attempt=attempt,epoch=time.time())))
    time.sleep(60)
else:
    status.write_text(json.dumps(dict(status='dispatch_wait_expired',parent_job=job,epoch=time.time())))
