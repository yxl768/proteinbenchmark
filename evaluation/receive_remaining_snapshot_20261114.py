"""Validate and score a versioned evidence bundle copied from the HPC file manager."""
import argparse,json
from zipfile import ZipFile
from pathlib import Path
from conformation_grounding.io import ROOT,sha256,dump,load
from evaluation.score_e6_20261113 import main as score_e6
from evaluation.score_remaining_qa_20261113 import main as score_qa
ARMS=['single_state','paired','paired_plus_invariance','paired_plus_evidence']

def main(archive,expected,out):
    assert sha256(archive)==expected
    allowed={a+'_results.zip' for a in ARMS}|{'remaining_qa_results.zip','progress.json','submission_receipts.json','archive_receipts.json'}
    out.mkdir(parents=True,exist_ok=False)
    with ZipFile(archive) as z:
        assert set(z.namelist())==allowed and len(z.namelist())==8
        for name in sorted(allowed):(out/name).write_bytes(z.read(name))
    receipts=load(out/'archive_receipts.json');assert len(receipts)==5
    for r in receipts:
        p=out/r['name'];assert p.parent==out and p.stat().st_size==r['bytes'] and sha256(p)==r['sha256']
    rr=[dict(arm=a,archive=str(out/(a+'_results.zip')),sha256=sha256(out/(a+'_results.zip'))) for a in ARMS]
    dump(out/'e6_receipts.json',rr)
    dump(out/'transfer_receipt.json',dict(archive=str(archive),bytes=archive.stat().st_size,sha256=expected,all_member_hashes_pass=True))
    score_e6(out/'e6_receipts.json',out/'e6_scored',allow_partial=True)
    qa=out/'remaining_qa_results.zip'
    score_qa(qa,sha256(qa),out/'qa_scored',allow_partial=not bool(load(out/'progress.json')['qa']['completion']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.archive,a.sha256,a.output)
