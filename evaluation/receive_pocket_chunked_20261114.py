"""Verify the retry transport and individual shards, then score unchanged requests."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import dump,sha256
from evaluation.score_pocket_qa_20261114 import main as score

def main(source,expected,out,allow_partial=False):
    assert sha256(source)==expected
    assert not out.exists(),'Use a new snapshot directory'
    with ZipFile(source) as z:
        names=z.namelist();migration_names={'migration.json','discarded_receipts.json','discarded_original_v2_shard0.zip'}
        allowed={'progress.json','archive_receipts.json'}|{'pocket_shard_'+str(i)+'_results.zip' for i in range(3)}|migration_names
        assert len(names)==len(set(names)) and set(names).issubset(allowed)
        receipts=json.loads(z.read('archive_receipts.json'))
        assert {r['name'] for r in receipts}==set(names)-{'progress.json','archive_receipts.json'}-migration_names
        assert len({r['shard'] for r in receipts})==len(receipts)
        for r in receipts:
            assert r['name']=='pocket_shard_'+str(r['shard'])+'_results.zip' and r['shard'] in (0,1,2)
            data=z.read(r['name']);assert len(data)==r['bytes']
            import hashlib
            assert hashlib.sha256(data).hexdigest()==r['sha256']
        if 'migration.json' in names:
            migration=json.loads(z.read('migration.json'));assert migration['pocket']['previous_attempt']=='20546454'
            assert migration['pocket']['expected_gpu_seconds']==0
            import io
            for r in receipts:
                with ZipFile(io.BytesIO(z.read(r['name']))) as inner:
                    prefix='results/'+str(r['shard'])+'/'
                    if prefix+'runtime.json' in inner.namelist():
                        runtime=json.loads(inner.read(prefix+'runtime.json'))
                        expected_job=migration['pocket']['job'].split(';')[0] if r['shard']==0 else {1:'20546455',2:'20546453'}[r['shard']]
                        assert runtime['job']==expected_job,'Selected execution attempt differs from predeclared migration'
            discarded=json.loads(z.read('discarded_receipts.json'))
            assert len(discarded)==1 and discarded[0]['name']=='discarded_original_v2_shard0.zip'
            for r in discarded:
                data=z.read(r['name']);assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256']
                with ZipFile(io.BytesIO(data)) as old:
                    assert json.loads(old.read('results/0/runtime.json'))['job']=='20546454'
        else:assert not set(names)&migration_names
        out.mkdir(parents=True)
        for n in names:(out/n).write_bytes(z.read(n))
    scoring=[dict(shard=r['shard'],archive=str((out/r['name']).resolve()),sha256=r['sha256']) for r in receipts]
    dump(out/'scoring_receipts.json',scoring)
    dump(out/'transfer_receipt.json',dict(source=str(source.resolve()),sha256=expected,bytes=source.stat().st_size,all_inner_hashes_verified=True))
    score(out/'scoring_receipts.json',out/'scored',allow_partial)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-partial',action='store_true')
    a=p.parse_args();main(a.source,a.sha256,a.output,a.allow_partial)
