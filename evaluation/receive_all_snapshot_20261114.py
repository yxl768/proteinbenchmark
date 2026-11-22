"""Verify all archived execution attempts without mixing attempts' answers."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import dump,sha256
from evaluation.receive_extended_snapshot_20261114 import main as extended
from evaluation.receive_pocket_chunked_20261114 import main as pocket

def main(archive,expected,out):
    assert sha256(archive)==expected;assert not out.exists()
    allowed={'all_progress.json','bundle_receipts.json','results_extended.zip','pocket_chunked_results.zip','pocket_chunked_v2_results.zip'}
    with ZipFile(archive) as z:
        assert len(z.namelist())==5 and set(z.namelist())==allowed
        receipts=json.loads(z.read('bundle_receipts.json'))
        assert len(receipts)==3 and {r['name'] for r in receipts}=={n for n in allowed if n.endswith('.zip')}
        for r in receipts:
            data=z.read(r['name']);assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256']
        out.mkdir(parents=True)
        for name in allowed:(out/name).write_bytes(z.read(name))
    dump(out/'transfer_receipt.json',dict(source=str(archive.resolve()),bytes=archive.stat().st_size,sha256=expected,all_bundles_verified=True))
    byname={r['name']:r for r in receipts}
    extended(out/'results_extended.zip',byname['results_extended.zip']['sha256'],out/'extended')
    for version,name in [('prefill_v1','pocket_chunked_results.zip'),('prefill_v2','pocket_chunked_v2_results.zip')]:
        pocket(out/name,byname[name]['sha256'],out/version,allow_partial=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.archive,a.sha256,a.output)
