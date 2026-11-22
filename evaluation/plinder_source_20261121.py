"""Read the authors' pinned PLINDER index. Preserve each raw file and its digest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import sleep

import requests
from conformation_grounding.io import ROOT,load,sha256
from evaluation.pocket_family_blind_20261115 import freeze

RES=ROOT/'resources/strict_plinder_20261121'
URL='https://cameo3d.org/plinder/PLINDER-2026-09/index/'
sys.path.insert(0,str(ROOT/'resources/md_reaudit_20261114/parquet_reader'))
import pyarrow.parquet as pq


def get_table(name):
    path=RES/(name+'.parquet');receipt=path.with_suffix('.source.json')
    url=URL+path.name
    if path.is_file():
        provenance=load(receipt)
        assert provenance['url']==url and sha256(path)==provenance['sha256']
        return path
    RES.mkdir(exist_ok=True,parents=True)
    partial=path.with_suffix('.partial')
    for attempt in range(4):
        try:
            with requests.Session() as session:
                session.trust_env=attempt%2==0
                with session.get(url,params={'download':'1'},headers={'Accept-Encoding':'identity'},stream=True,timeout=(12,90)) as response:
                    response.raise_for_status()
                    assert response.status_code==200 and 'Content-Range' not in response.headers
                    with partial.open('wb') as f:
                        for chunk in response.iter_content(1024*1024):f.write(chunk)
                    size=partial.stat().st_size
                    if 'Content-Length' in response.headers:assert size==int(response.headers['Content-Length'])
                    etag=response.headers.get('ETag');modified=response.headers.get('Last-Modified')
            file=pq.ParquetFile(partial)
            rows=file.metadata.num_rows;columns=file.schema_arrow.names
            assert rows>0 and columns
            del file
            freeze(receipt,dict(url=url,release='2026-09',bytes=size,sha256=sha256(partial),
                etag=etag,last_modified=modified,rows=rows,columns=columns))
            partial.replace(path)
            return path
        except (requests.RequestException,ValueError,OSError,AssertionError):
            if attempt==3:raise
            sleep(1+attempt)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as workers:
        for path in workers.map(get_table,('linked_apo_structures','entry_chains','entry_metadata')):
            f=pq.ParquetFile(path)
            print(path.name,f.metadata.num_rows,f.schema_arrow.names,flush=True)
