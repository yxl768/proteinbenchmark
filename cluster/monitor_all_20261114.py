"""One read-only snapshot of E6, completed QA, and all three pocket attempts."""
import contextlib,hashlib,importlib.util,io,json,sys
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parent

def main():
    bundle='--bundle' in sys.argv
    parts=[('extended','monitor_remaining_20261114.py','progress_extended.json','results_extended.zip'),
        ('prefill_v1','monitor_pocket_chunked_20261114.py','pocket_chunked_progress.json','pocket_chunked_results.zip'),
        ('prefill_v2','monitor_pocket_migrated_20261114.py','pocket_chunked_v2_progress.json','pocket_chunked_v2_results.zip')]
    reports={}
    for key,script,progress,archive in parts:
        spec=importlib.util.spec_from_file_location(key,ROOT/script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with contextlib.redirect_stdout(io.StringIO()):module.main()
        reports[key]=json.loads((ROOT/progress).read_text())
    e6=reports['extended'];brief=dict(time_utc=datetime.now(timezone.utc).isoformat(),e6={
        a:dict(status=v['status'],base=v['base_responses'],seeds=v['seeds']) for a,v in e6['e6'].items()},
        queue=e6['queue']['stdout'],pockets={})
    brief['pockets']['original']=e6['pocket']
    for key in ('prefill_v1','prefill_v2'):
        r=reports[key]
        brief['pockets'][key]=dict(queue=r.get('queue',{}).get('stdout'),shards={i:dict(status=s['status'],responses=s['responses'],
            validation_passed=(s['validation'] or {}).get('passed'),validation_checks=(s['validation'] or {}).get('checks'),
            completed=s['completion'] is not None,failure=s['failure']) for i,s in r['shards'].items()})
    (ROOT/'all_progress.json').write_text(json.dumps(brief)+'\n')
    light=dict(time_utc=brief['time_utc'],e6={a:dict(status=v['status']['status'],job=v['status']['job'],
        seeds={s:[n['updates'],n['responses'],n['completed']] for s,n in v['seeds'].items()}) for a,v in brief['e6'].items()},
        pocket_original_answers=sum(s['responses'] for s in e6['pocket'].values()),
        pocket_v1_answers=sum(s['responses'] for s in reports['prefill_v1']['shards'].values()),pocket_v2={})
    for i,s in reports['prefill_v2']['shards'].items():
        status=s['status'] or {};validation=s['validation'] or {}
        light['pocket_v2'][i]=dict(job=status.get('job'),status=status.get('status'),condition=status.get('condition'),
            answers=s['responses'],validation=validation.get('passed'),completed=s['completion'] is not None,failure=s['failure'])
    print(json.dumps(light),flush=True)
    if bundle:
        receipts=[];tmp=ROOT/'all_results.tmp'
        with ZipFile(tmp,'w',ZIP_STORED) as z:
            for key,script,progress,archive in parts:
                data=(ROOT/archive).read_bytes();z.writestr(archive,data)
                receipts.append(dict(name=archive,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            z.writestr('all_progress.json',json.dumps(brief));z.writestr('bundle_receipts.json',json.dumps(receipts))
        dst=ROOT/'all_results.zip';tmp.replace(dst)
        print('ALL_EVIDENCE_BUNDLE',dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
