"""Read-only monitor and evidence archive for the CPU prefill retry."""
import hashlib,json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from zipfile import ZipFile,ZIP_STORED

def read(p): return json.loads(p.read_text()) if p.exists() else None

def main():
    root=Path.home()/'pocket_qa_chunked_v2_20261114'
    out=Path.home()/'remaining_monitor_20261113'
    report=dict(time_utc=datetime.now(timezone.utc).isoformat(),submission=read(root/'submission.json'),shards={})
    for i in range(3):
        p=root/'results'/str(i)
        report['shards'][str(i)]=dict(status=read(p/'status.json'),responses=len(list((p/'responses').glob('*.json'))),
            validation=read(p/'prefill_validation.json'),completion=read(p/'completion.json'),failure=read(p/'failure.json'))
    if report['submission']:
        job=report['submission']['job'].split(';')[0]
        for label,cmd in [('queue',['squeue','-h','-j',job,'-o','%i|%T|%M|%R']),
            ('accounting',['sacct','-n','-P','-j',job,'--format=JobID,State,ExitCode,Elapsed,AllocCPUS,AllocTRES'])]:
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
            report[label]=dict(code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    raw=json.dumps(report,allow_nan=False);(out/'pocket_chunked_v2_progress.json').write_text(raw+'\n')
    print(raw,flush=True)
    if '--bundle' in sys.argv:
        tmp=out/'pocket_chunked_v2_results.tmp';receipts=[]
        with ZipFile(tmp,'w',ZIP_STORED) as z:
            for i in range(3):
                p=root/('shard_'+str(i)+'_results.zip')
                if p.exists():
                    data=p.read_bytes();name='pocket_shard_'+str(i)+'_results.zip';z.writestr(name,data)
                    receipts.append(dict(shard=i,name=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            z.writestr('progress.json',raw);z.writestr('archive_receipts.json',json.dumps(receipts))
        dest=out/'pocket_chunked_v2_results.zip';tmp.replace(dest)
        print('POCKET_BUNDLE',dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__': main()
