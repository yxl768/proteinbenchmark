"""Archive only complete research outputs, with independent scheduler evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile,ZIP_DEFLATED


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def main(mode):
    home=Path.home()
    if mode=='native_position':
        root=home/'native_position_ablation_20261119';expected=42;shards=[0];job='20569634';stem='np19_position_results'
    else:
        root=home/'fixed_roi_blind_qa_20261119';expected=36;shards=list(range(6));stem='roi19_continuous_results'
        job=json.loads((root/'submission.json').read_text())['job'].split(';')[0]
    lock=json.loads((root/'packet.lock.json').read_text())
    for name,h in lock['files'].items():assert sha(root/name)==h,name
    requests=[json.loads(s) for s in (root/'requests.jsonl').read_text().splitlines()]
    assert len(requests)==expected
    request_ids={r['request_id'] for r in requests};found=set();runtimes=[]
    for shard in shards:
        out=root/'results'/str(shard)
        status=json.loads((out/'status.json').read_text());assert status['status']=='completed'
        completion=json.loads((out/'completion.json').read_text())
        wanted=sum(r.get('shard',0)==shard for r in requests)
        assert completion['requests']==completion['actual_files']==wanted
        runtime=json.loads((out/'runtime.json').read_text());runtimes.append(runtime)
        for p in (out/'responses').glob('*.json'):
            r=json.loads(p.read_text());assert r['request_id']==p.stem and p.stem not in found
            assert r['job']==runtime['job'];found.add(p.stem)
        assert not (out/'failure.json').exists()
    assert found==request_ids
    runtime_ids={str(r['job']) for r in runtimes}
    columns=['JobIDRaw','JobID','State','ExitCode','ElapsedRaw','AllocCPUS','Start','End','TimelimitRaw']
    command=['sacct','-j',job,'-X','-n','-P','--format=JobIDRaw,JobID%32,State,ExitCode,ElapsedRaw,AllocCPUS,Start,End,TimelimitRaw']
    for attempt in range(12):
        raw=subprocess.check_output(command,universal_newlines=True)
        records=[dict(zip(columns,line.strip().split('|'))) for line in raw.splitlines() if line.strip()]
        own=[r for r in records if r['JobIDRaw'] in runtime_ids]
        if len(own)==len(runtime_ids) and all(r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in own):break
        time.sleep(5)
    else:raise RuntimeError('Persistent scheduler completion evidence not yet available: '+raw)
    receipt=dict(job=job,mode=mode,response_count=expected,shards=shards,sacct=raw,sacct_command=command,accounting=own,
        allocated_cpu_hours=sum(int(r['ElapsedRaw'])*int(r['AllocCPUS'])/3600 for r in own),gpu_hours=0,
        collector_job=os.environ.get('SLURM_JOB_ID'),collector_sha256=sha(__file__),complete=True)
    (root/'collection_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    files={}
    for name in lock['files']:files[name]=root/name
    files['packet.lock.json']=root/'packet.lock.json'
    files['collection_receipt.json']=root/'collection_receipt.json'
    files['collector.py']=Path(__file__)
    for name in ['submission.json','stage_completion.json']:
        if (root/name).exists():files[name]=root/name
    for p in sorted((root/'results').rglob('*.json')):files[p.relative_to(root).as_posix()]=p
    if mode=='native_position':
        for ext in ['log','err']:
            p=home/('position.'+job+'.'+ext)
            if p.exists():files['logs/'+p.name]=p
    else:
        for p in sorted(root.glob('slurm.'+job+'_*.log')):files['logs/'+p.name]=p
    manifest={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in files.items()}
    archive=home/(stem+'.zip');tmp=home/(stem+'.tmp')
    assert not archive.exists(),'Do not silently replace an already delivered archive'
    with ZipFile(str(tmp),'w',ZIP_DEFLATED) as z:
        for n,p in sorted(files.items()):z.write(str(p),n)
        z.writestr('archive_manifest.json',json.dumps(dict(files=manifest),indent=2)+'\n')
    with ZipFile(str(tmp)) as z:assert z.testzip() is None
    tmp.rename(archive)
    final=dict(receipt,archive=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),files=len(files)+1)
    (home/(stem+'.receipt.json')).write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps(final),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['native_position','roi']);a=p.parse_args();main(a.mode)
