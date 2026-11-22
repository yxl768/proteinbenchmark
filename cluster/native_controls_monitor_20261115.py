"""Read task-scoped Slurm receipts and export original result files (Python3.6)."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

base=Path.home()
roots=[base/'native_controls_20261115',base/'native_family_qa_20261115']
entries=[]
for root in roots:
    if not (root/'submission.json').exists():continue
    receipt=json.loads((root/'submission.json').read_text());job=receipt['job'].split(';')[0]
    assert job.isdecimal()
    acct=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'--format=JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,End'],universal_newlines=True).strip()
    print('JOB',root.name,job,acct)
    count=0
    for shard in sorted((root/'results').glob('*')):
        if not shard.is_dir():continue
        status=json.loads((shard/'status.json').read_text()) if (shard/'status.json').exists() else {}
        n=len(list((shard/'responses').glob('*.json')));count+=n
        audit=json.loads((shard/'input_audit.json').read_text()) if (shard/'input_audit.json').exists() else {}
        failure=json.loads((shard/'failure.json').read_text()) if (shard/'failure.json').exists() else None
        print('RESULT',root.name,shard.name,n,status.get('status'),audit.get('passed'),failure)
    entries.append(dict(root=root.name,job=job,responses=count,sacct=acct))
monitor=dict(epoch=time.time(),entries=entries)
output=base/'native_supplement_snapshot.zip'
with zipfile.ZipFile(str(output),'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('monitor.json',json.dumps(monitor))
    for root in roots:
        if not root.exists():continue
        paths=list(root.glob('*.json'))+list(root.glob('*.jsonl'))+list(root.glob('*.py'))+list(root.glob('*.log'))+list((root/'results').rglob('*.json'))
        for p in paths:
            if p.is_file():z.write(str(p),root.name+'/'+str(p.relative_to(root)).replace('\\','/'))
raw=output.read_bytes();h=hashlib.sha256(raw).hexdigest()
print('EXPORT',output.name,len(raw));print('SHA256_FIRST32',h[:32]);print('SHA256_LAST32',h[32:])
