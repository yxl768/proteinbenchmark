"""Resumable parallel public downloads; accept frozen complete hashes only."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import urllib.request

from evaluation.reassemble_pinned_llama_20261115 import MANIFEST_SHA, sha, save


def run(manifest_path, root, workers):
    assert sha(manifest_path) == MANIFEST_SHA
    manifest = json.loads(manifest_path.read_text())
    records = manifest['files']
    root.mkdir(parents=True, exist_ok=True)
    # This operational transfer never edits prompts, targets, runner, or weights.
    guard = threading.Lock()
    jobs, states = [], {}
    begin = time.time()
    status = dict(status='downloading', started_epoch=begin, pid=os.getpid(), workers=workers,
                  expected_bytes=sum(r['bytes'] for r in records), manifest_sha256=MANIFEST_SHA)
    save(root/'range_status.json', status)
    for record in records:
        dest = root/'models'/record['path']
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists():
            assert dest.stat().st_size == record['bytes'] and sha(dest) == record['sha256']
            continue
        part = dest.with_suffix(dest.suffix+'.range_partial')
        ledger = dest.with_suffix(dest.suffix+'.ranges.json')
        state = dict(record=record, part=part, ledger=ledger)
        if ledger.exists():
            log = json.loads(ledger.read_text())
            assert log['expected_sha256'] == record['sha256'] and part.stat().st_size == record['bytes']
            with part.open('rb') as f:
                for key, digest in log['completed'].items():
                    a,b = map(int,key.split(':'));f.seek(a)
                    assert hashlib.sha256(f.read(b-a)).hexdigest() == digest
        else:
            assert not part.exists(), 'Untracked partial is preserved: '+str(part)
            assert shutil.disk_usage(root).free > record['bytes']+(1<<30)
            with part.open('xb') as f:
                f.truncate(record['bytes'])
            log = dict(expected_sha256=record['sha256'], completed={}, initial_prefix=0)
            previous = dest.with_suffix(dest.suffix+'.partial')
            if previous.exists():
                # Never trust the prefix as a model; the final original hash remains mandatory.
                n = previous.stat().st_size
                assert n <= record['bytes']
                h = hashlib.sha256()
                with previous.open('rb') as src, part.open('r+b') as out:
                    for data in iter(lambda:src.read(8<<20), b''):
                        out.write(data);h.update(data)
                if n:log['completed'][f'0:{n}'] = h.hexdigest()
                log['initial_prefix'] = n
            save(ledger,log)
        state['log'] = log
        states[record['path']] = state
        for a in range(log['initial_prefix'], record['bytes'], 32<<20):
            b = min(record['bytes'],a+(32<<20));key=f'{a}:{b}'
            if key not in log['completed']:jobs.append((state,a,b))

    def fetch(task):
        state,a,b = task;r=state['record'];failures=[];offset=a
        for attempt in range(6):
            url = r['url']
            if attempt%2:url=url.replace('https://huggingface.co/','https://hf-mirror.com/',1)
            url += ('&' if '?' in url else '?') + f'download=true&range_nonce={time.time_ns()}'
            try:
                req=urllib.request.Request(url,headers={'Range':f'bytes={offset}-{b-1}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(req,timeout=180) as response:
                    if response.status==206:
                        expected_range=f"bytes {offset}-{b-1}/{r['bytes']}"
                        assert response.headers.get('Content-Range')==expected_range,(response.headers.get('Content-Range'),expected_range)
                    else:
                        assert response.status==200 and offset==0 and b==r['bytes'],response.status
                    assert response.headers.get('Content-Encoding','identity')=='identity'
                    with state['part'].open('r+b') as f:
                        f.seek(offset)
                        while offset<b:
                            block=response.read(min(1<<20,b-offset))
                            if not block:raise IOError(f'Premature range EOF at {offset}, expected {b}; retry only remaining bytes')
                            f.write(block);offset+=len(block)
                        f.flush()
                with state['part'].open('rb') as f:
                    f.seek(a);digest=hashlib.sha256(f.read(b-a)).hexdigest()
                with guard:
                    state['log']['completed'][f'{a}:{b}']=digest
                    save(state['ledger'],state['log'])
                    status['completed_bytes']=sum(x['bytes'] for x in records if x['path'] not in states)+sum(sum(int(k.split(':')[1])-int(k.split(':')[0]) for k in s['log']['completed']) for s in states.values())
                    status['updated_epoch']=time.time()
                    status['last_completed']=dict(path=r['path'],start=a,end=b)
                    save(root/'range_status.json',status)
                return
            except Exception as exc:
                failures.append(repr(exc))
                with guard:save(root/'range_errors'/Path(r['path']+f'.{a}.json'),dict(errors=failures,start=a,end=b,resumable_offset=offset))
                time.sleep(min(attempt+1,5))
        raise RuntimeError((r['path'],a,b,failures))

    # Interleave files so one unavailable URL cannot occupy the whole transfer.
    jobs.sort(key=lambda job:(job[1]//(32<<20),job[0]['record']['path']))
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(fetch,jobs):pass
    for state in states.values():
        r=state['record'];p=state['part'];dest=root/'models'/r['path']
        actual=sha(p)
        evidence=dict(path=r['path'],bytes=p.stat().st_size,sha256=actual,accepted=actual==r['sha256'] and p.stat().st_size==r['bytes'])
        save(root/'range_verification'/Path(r['path']+'.json'),evidence)
        assert evidence['accepted'], 'Pinned full-file checksum failed: '+r['path']
        p.replace(dest)
        print('VERIFIED',r['path'],r['bytes'],flush=True)
    status.update(status='verified',ended_epoch=time.time(),files=[r['path'] for r in records])
    save(root/'range_completion.json',status);save(root/'range_status.json',status)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=12)
    args=p.parse_args();assert 1<=args.workers<=16
    try:run(args.manifest,args.root,args.workers)
    except BaseException as exc:
        save(args.root/'range_failure.json',dict(error=repr(exc),time=time.time()));raise
