"""Bounded, resumable HTTP-range retrieval of the official RCSB cluster file."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time
import requests
from conformation_grounding.io import ROOT, dump, load, sha256

URL='https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-100.txt'
DIR=ROOT/'resources/development_anchor_extension_20261119'
TOTAL=22625071
ETAG='"e3f3b385b69aa0dd4b11b34f0d4d2665"'
SIZE=1<<20


def one(start):
    end=min(TOTAL-1,start+SIZE-1)
    p=DIR/'cluster_parts'/f'{start:09d}-{end:09d}.part'
    if p.exists():
        info=load(p.with_suffix('.json'))
        assert len(p.read_bytes())==end-start+1 and sha256(p)==info['sha256']
        return p
    errors=[]
    for retry in range(3):
        try:
            r=requests.get(URL,headers={'Range':f'bytes={start}-{end}','If-Range':ETAG},timeout=(15,30),stream=True)
            assert r.status_code==206 and r.headers['etag']==ETAG
            assert r.headers['content-range']==f'bytes {start}-{end}/{TOTAL}'
            chunks=[];before=time.monotonic()
            for b in r.iter_content(65536):
                chunks.append(b)
                if time.monotonic()-before>65:raise TimeoutError('range wall-time cap')
            raw=b''.join(chunks);assert len(raw)==end-start+1
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            dump(p.with_suffix('.json'),dict(url=URL,range=[start,end],etag=ETAG,sha256=sha256(p),bytes=len(raw),errors=errors))
            print('CLUSTER_PART',start,end,flush=True);return p
        except Exception as e:
            errors.append(repr(e))
            if retry==2:
                dump(DIR/'cluster_parts'/f'{start:09d}.failure.json',dict(errors=errors));raise
        finally:
            if 'r' in locals():r.close()


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(one,range(0,TOTAL,SIZE)))
    body=b''.join(p.read_bytes() for p in parts)
    assert len(body)==TOTAL
    # This source version supplies a nonmultipart MD5 ETag; check the complete object too.
    assert hashlib.md5(body).hexdigest()==ETAG.strip('"')
    target=DIR/'clusters-by-entity-100.txt';target.write_bytes(body)
    dump(target.with_suffix('.txt.source.json'),dict(url=URL,bytes=len(body),etag=ETAG,sha256=sha256(target),
         parts={str(p.relative_to(ROOT)):sha256(p) for p in parts}))
    print('COMPLETE',len(body),sha256(target),flush=True)


if __name__=='__main__':main()
