"""Read only the original and budget-corrected guide-completion jobs and export their original artifacts."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

base=Path.home()
roots=[base/'native_completion_20261116',base/'aperture_distance_20261116',base/'aperture512_20261116']
entries=[]
for root in roots:
    if not (root/'submission.json').exists():
        print('NOT_SUBMITTED',root.name)
        continue
    receipt=json.loads((root/'submission.json').read_text());job=receipt['job'].split(';')[0]
    assert job.isdecimal()
    acct=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'--format=JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,End'],universal_newlines=True).strip()
    print('JOB',root.name,job,acct)
    count=0
    locations=[root/'results'] if root.name.startswith('aperture_') else [root/'results'/str(i) for i in range(3)]
    for p in locations:
        status=json.loads((p/'status.json').read_text()) if (p/'status.json').exists() else {}
        n=len(list((p/'responses').glob('*.json')));count+=n
        audit=json.loads((p/'input_audit.json').read_text()) if (p/'input_audit.json').exists() else {}
        failure=json.loads((p/'failure.json').read_text()) if (p/'failure.json').exists() else None
        completed=(p/'completion.json').exists()
        print('RESULT',root.name,p.name,n,status.get('status'),audit.get('passed'),completed,failure)
    entries.append(dict(root=root.name,job=job,responses=count,sacct=acct))
monitor=dict(epoch=time.time(),entries=entries)
output=base/'guide_completion_512_snapshot.zip'
with zipfile.ZipFile(str(output),'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('monitor.json',json.dumps(monitor))
    for root in roots:
        if not root.exists():continue
        paths=list(root.glob('*.json'))+list(root.glob('*.jsonl'))+list(root.glob('*.py'))+list(root.glob('*.log'))+list((root/'results').rglob('*.json'))
        for p in paths:
            if p.is_file():z.write(str(p),root.name+'/'+str(p.relative_to(root)).replace('\\','/'))
raw=output.read_bytes();h=hashlib.sha256(raw).hexdigest()
print('EXPORT',output.name,len(raw));print('SHA256_FIRST32',h[:32]);print('SHA256_LAST32',h[32:])
