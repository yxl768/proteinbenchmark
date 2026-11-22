"""Read-only progress, accounting, and atomic evidence bundles for the authorized jobs."""
import hashlib,json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from zipfile import ZipFile,ZIP_STORED
HOME_BASE=Path.home();OUT=HOME_BASE/'remaining_monitor_20261113'
ARMS=['single_state','paired','paired_plus_invariance','paired_plus_evidence']
def read(p):return json.loads(p.read_text()) if p.exists() else None
def files(p):return len(list(p.glob('*.json')))
def main():
    report=dict(time_utc=datetime.now(timezone.utc).isoformat(),e6={},qa={},submissions={})
    base=HOME_BASE/'e6_four_arms_20261111';archives=[]
    for arm in ARMS:
        p=base/'results'/arm
        report['e6'][arm]=dict(status=read(p/'status.json'),base_responses=files(p/'base/responses'),
            seeds={str(seed):dict(updates=len((read(p/('seed_'+str(seed))/'training.json') or {}).get('updates',[])),
                responses=files(p/('seed_'+str(seed))/'responses'),completed=(p/('seed_'+str(seed))/'completion.json').exists()) for seed in (7,17,27)})
        archives.append((base/(arm+'_results.zip'),arm+'_results.zip'))
    report['submissions']['e6']=read(base/'submission.json');report['submissions']['e6_continuation']=read(base/'continuation_submission.json')
    for p in sorted((base/'submission_history').glob('*.json')):
        report['submissions']['e6_history_'+p.stem]=read(p)
    for key,dirname,archive in [('remaining','remaining_qa_20261111','remaining_qa_results.zip'),('atcase','atcase_qa_20261113','atcase_qa_results.zip')]:
        p=HOME_BASE/dirname;report['qa'][key]=dict(responses=files(p/'results/responses'),complete=read(p/'results/completion.json'),runtime=read(p/'results/runtime.json'))
        report['submissions'][key]=read(p/'submission.json');archives.append((p/'remaining_qa_results.zip',archive))
    p=HOME_BASE/'pocket_qa_20261114';report['submissions']['pocket']=read(p/'submission.json')
    report['pocket']={str(i):dict(status=read(p/'results'/str(i)/'status.json'),responses=files(p/'results'/str(i)/'responses'),
        completion=read(p/'results'/str(i)/'completion.json'),failure=read(p/'results'/str(i)/'failure.json')) for i in range(3)}
    archives += [(p/('shard_'+str(i)+'_results.zip'),'pocket_shard_'+str(i)+'_results.zip') for i in range(3)]
    ids=','.join(str(v['job']).split(';')[0] for v in report['submissions'].values() if v)
    for label,cmd in [('queue',['squeue','-h','-j',ids,'-o','%i|%T|%M|%R']),('accounting',['sacct','-n','-P','-j',ids,'--format=JobID,State,ExitCode,Elapsed,AllocCPUS,AllocTRES'])]:
        pr=subprocess.run(cmd,capture_output=True,text=True,timeout=20);report[label]=dict(code=pr.returncode,stdout=pr.stdout,stderr=pr.stderr)
    OUT.mkdir(exist_ok=True);raw=json.dumps(report,ensure_ascii=True,allow_nan=False)
    (OUT/'progress_extended.json').write_text(raw+'\n')
    compact=dict(time_utc=report['time_utc'],queue=report['queue']['stdout'],e6=report['e6'],
        qa={k:dict(responses=v['responses'],completed=v['complete'] is not None) for k,v in report['qa'].items()},pocket=report['pocket'])
    print(json.dumps(compact,ensure_ascii=True,allow_nan=False),flush=True)
    if '--bundle' in sys.argv:
        tmp=OUT/'results_extended.tmp';receipts=[]
        with ZipFile(tmp,'w',ZIP_STORED) as z:
            for path,name in archives:
                if path.exists():
                    data=path.read_bytes();z.writestr(name,data);receipts.append(dict(name=name,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
            z.writestr('progress_extended.json',raw);z.writestr('archive_receipts.json',json.dumps(receipts))
            z.writestr('submission_receipts.json',json.dumps(report['submissions']))
        dst=OUT/'results_extended.zip';tmp.replace(dst)
        digest=hashlib.sha256(dst.read_bytes()).hexdigest();(OUT/'results_extended.sha256').write_text(digest+'\n')
        print('EVIDENCE_BUNDLE',str(dst),dst.stat().st_size,digest,flush=True)

if __name__=='__main__':main()
