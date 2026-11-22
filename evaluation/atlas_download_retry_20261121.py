"""Recover interrupted official ATLAS downloads in verified HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor
import re
from time import sleep
from zipfile import ZipFile

import requests
from conformation_grounding.io import load,sha256
from evaluation import atlas_stress_20261121 as atlas
from evaluation.pocket_family_blind_20261115 import freeze


def recover(pdb):
    dest=atlas.RES/(pdb+'.zip');rec=dest.with_suffix('.source.json')
    if dest.exists():
        assert sha256(dest)==load(rec)['sha256'];return
    part=dest.with_suffix('.ranges')
    url='https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/'+pdb
    src='https://www.dsimb.inserm.fr/ATLAS/database/ATLAS/'+pdb+'/'+pdb+'_analysis.zip'
    for attempt in range(8):
        first=part.stat().st_size if part.is_file() else 0
        try:
            with requests.Session() as session:
                session.trust_env=attempt%3!=2
                with session.get(src if attempt%3!=1 else url,params={'range_start':first,'attempt':attempt},
                        headers={'Accept-Encoding':'identity','Range':f'bytes={first}-'},stream=True,timeout=(15,90)) as resp:
                    resp.raise_for_status();total=None
                    if resp.status_code==206:
                        match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',resp.headers['Content-Range'])
                        assert match and int(match[1])==first
                        total=int(match[3]);mode='ab'
                    else:
                        assert resp.status_code==200
                        mode='wb'
                        if 'Content-Length' in resp.headers:total=int(resp.headers['Content-Length'])
                    with part.open(mode) as f:
                        for chunk in resp.iter_content(1<<17):f.write(chunk)
                    if total is not None:assert part.stat().st_size==total
                    with ZipFile(part) as z:assert z.testzip() is None and sum(n.lower().endswith('.xtc') for n in z.namelist())==3
                    receipt=dict(url=url,resolved_url=resp.url,size=part.stat().st_size,sha256=sha256(part),retrieval='verified complete ZIP after ranged retry')
            part.replace(dest);freeze(rec,receipt);print('RECOVERED',pdb,receipt['size'],flush=True);return
        except Exception as exc:
            print(pdb,attempt,type(exc).__name__,str(exc)[:130],flush=True)
            if attempt==7:raise
            sleep(attempt+1)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as workers:list(workers.map(recover,load(atlas.EXP/'protocol.json')['ids']))
    atlas.run()
