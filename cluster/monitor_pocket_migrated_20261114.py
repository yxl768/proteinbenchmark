"""Collect the predeclared v2 shards and retain the discarded slow-node attempt."""
import hashlib,json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from zipfile import ZipFile,ZIP_STORED

def read(p):return json.loads(p.read_text()) if p.exists() else None
def state(p):
    return dict(status=read(p/'status.json'),responses=len(list((p/'responses').glob('*.json'))),
        validation=read(p/'prefill_validation.json'),completion=read(p/'completion.json'),failure=read(p/'failure.json'))
def main():
    root=Path.home()/'pocket_qa_chunked_v2_20261114'
    migrated=Path.home()/'pocket_qa_chunked_v2_migrate_20261114'
    out=Path.home()/'remaining_monitor_20261113'
    migration=read(out/'cpu_migration_20261114.json')
    active=migration and migration.get('pocket')
    roots={i:(migrated if i==0 and active else root) for i in range(3)}
    report=dict(time_utc=datetime.now(timezone.utc).isoformat(),submission=read(root/'submission.json'),
        migration=migration,shards={str(i):state(roots[i]/'results'/str(i)) for i in range(3)})
    if active:report['discarded_shard0']=state(root/'results/0')
    ids=[report['submission']['job'].split(';')[0]]
    if active:ids.append(active['job'].split(';')[0])
    for label,cmd in [('queue',['squeue','-h','-j',','.join(ids),'-o','%i|%T|%M|%R']),
        ('accounting',['sacct','-n','-P','-j',','.join(ids),'--format=JobID,State,ExitCode,Elapsed,AllocCPUS,AllocTRES'])]:
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
        report[label]=dict(code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    raw=json.dumps(report,allow_nan=False);(out/'pocket_chunked_v2_progress.json').write_text(raw+'\n')
    print(raw,flush=True)
    if '--bundle' in sys.argv:
        tmp=out/'pocket_chunked_v2_results.tmp';receipts=[];discarded=[]
        with ZipFile(tmp,'w',ZIP_STORED) as z:
            for i in range(3):
                p=roots[i]/('shard_'+str(i)+'_results.zip')
                if p.exists():
                    data=p.read_bytes();name='pocket_shard_'+str(i)+'_results.zip';z.writestr(name,data)
                    receipts.append(dict(shard=i,name=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            if active:
                p=root/'shard_0_results.zip'
                if p.exists():
                    data=p.read_bytes();name='discarded_original_v2_shard0.zip';z.writestr(name,data)
                    discarded.append(dict(name=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),job='20546454'))
                z.writestr('migration.json',json.dumps(migration))
                z.writestr('discarded_receipts.json',json.dumps(discarded))
            z.writestr('progress.json',raw);z.writestr('archive_receipts.json',json.dumps(receipts))
        dest=out/'pocket_chunked_v2_results.zip';tmp.replace(dest)
        print('POCKET_BUNDLE',dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
