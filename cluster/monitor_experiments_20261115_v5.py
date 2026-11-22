"""Read-only combined experiment monitoring and JSON/log evidence export."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile, ZIP_DEFLATED

base=Path.home()
names=['fab_pocket_qa_20261115','fab_pocket_retry_20261115','fab_pocket_retry2_20261115','native_evolllama_20261115']
record={'observed_epoch':time.time(),'runs':{}}
for name in names:
    root=base/name
    if not root.exists():continue
    r={'jobs':{},'results':{}};record['runs'][name]=r
    for f in ['submission.json','stage_submission.json','stage2_submission.json','stage3_submission.json','stage4_environment_submission.json','stage4_verify_submission.json','stage5_submission.json','qa_submission.json','qa_v2_submission.json']:
        path=root/f
        if not path.exists():continue
        sub=json.loads(path.read_text());job=sub['job'].split(';')[0];assert job.isdecimal()
        result={}
        for key,args in [('queue',['squeue','-h','-j',job,'-o','%i|%T|%M|%R']),('accounting',['sacct','-n','-P','-X','-j',job,'-o','JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,End'])]:
            p=subprocess.run(args,universal_newlines=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            result[key]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
        r['jobs'][f]=result
        print('JOB',name,f,job,result['queue']['stdout'].strip() or result['accounting']['stdout'].strip())
    for results in ['results','qa_results','qa_results_v2']:
        for d in sorted((root/results).glob('*')):
            if not d.is_dir():continue
            status=json.loads((d/'status.json').read_text()) if (d/'status.json').exists() else {}
            complete=json.loads((d/'completion.json').read_text()) if (d/'completion.json').exists() else None
            fail=json.loads((d/'failure.json').read_text()) if (d/'failure.json').exists() else None
            count=len(list((d/'responses').glob('*.json')))
            r['results'][results+'/'+d.name]={'status':status,'completion':complete,'failure':fail,'responses':count}
            print('RESULT',name,d.name,count,status.get('status'),status.get('condition'),bool(complete),'FAILED' if fail else '')
    if name=='native_evolllama_20261115':
        r['stage']={p.name:json.loads(p.read_text()) for p in root.glob('stage*.json')}
        lock=json.loads((root/'model_manifest.json').read_text())
        done=sum((root/'models'/x['path']).stat().st_size for x in lock['files'] if (root/'models'/x['path']).exists())
        partial=sum(p.stat().st_size for p in (root/'models').rglob('*.partial'))
        print('STAGE_BYTES',done,partial,'OF',sum(x['bytes'] for x in lock['files']),'COMPLETE',(root/'stage_completion.json').exists(),'FAIL',(root/'stage_failure.json').exists())

snapshot=base/'experiments_snapshot_v5.zip';temp=snapshot.with_suffix('.tmp')
with ZipFile(temp,'w',ZIP_DEFLATED) as z:
    z.writestr('monitor.json',json.dumps(record,indent=2)+'\n')
    for name in names:
        root=base/name
        paths=list(root.glob('*.json'))+list(root.glob('*.log'))
        for subdir in ['results','qa_results','qa_results_v2','download_status','download_errors','download_status_stage3','download_errors_stage3']:paths+=list((root/subdir).rglob('*.json'))
        for p in sorted(set(paths)):
            z.write(p,name+'/'+p.relative_to(root).as_posix())
temp.replace(snapshot)
digest=hashlib.sha256(snapshot.read_bytes()).hexdigest()
print('EXPORT',snapshot.name,snapshot.stat().st_size)
print('SHA256_FIRST32',digest[:32])
print('SHA256_LAST32',digest[32:])
