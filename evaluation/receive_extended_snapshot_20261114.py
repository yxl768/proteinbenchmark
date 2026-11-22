"""Verify the extended HPC bundle and score only its observed generations."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation.score_e6_20261113 import main as score_e6
from evaluation.score_remaining_qa_20261113 import main as score_qa
from evaluation.score_pocket_qa_20261114 import main as score_pocket
from evaluation.control_consistency_20261113 import main as controls
ARMS=['single_state','paired','paired_plus_invariance','paired_plus_evidence']

def main(archive,expected,out):
    assert sha256(archive)==expected
    allowed={a+'_results.zip' for a in ARMS}|{'remaining_qa_results.zip','atcase_qa_results.zip','progress_extended.json','archive_receipts.json','submission_receipts.json'}|{'pocket_shard_'+str(i)+'_results.zip' for i in range(3)}
    out.mkdir(parents=True,exist_ok=False)
    with ZipFile(archive) as z:
        names=z.namelist();assert len(names)==len(set(names)) and set(names)<=allowed
        assert {'progress_extended.json','archive_receipts.json','submission_receipts.json'}<=set(names)
        for name in names:(out/name).write_bytes(z.read(name))
    receipts=load(out/'archive_receipts.json');assert {r['name'] for r in receipts}=={n for n in names if n.endswith('.zip')}
    for r in receipts:
        p=out/r['name'];assert p.parent==out and p.stat().st_size==r['bytes'] and sha256(p)==r['sha256']
    dump(out/'transfer_receipt.json',dict(archive=str(archive),bytes=archive.stat().st_size,sha256=expected,all_member_hashes_pass=True))
    progress=load(out/'progress_extended.json')
    e6=[dict(arm=a,archive=str(out/(a+'_results.zip')),sha256=sha256(out/(a+'_results.zip'))) for a in ARMS]
    dump(out/'e6_receipts.json',e6);score_e6(out/'e6_receipts.json',out/'e6_scored',allow_partial=True)
    for task,name,experiment in [('remaining','remaining_qa_results.zip','remaining_qa_20261111'),('atcase','atcase_qa_results.zip','atcase_qa_20261113')]:
        p=out/name
        if not p.exists():continue
        with ZipFile(p) as z:
            # No runtime means model loading has not yet produced any generation evidence.
            if 'results/runtime.json' not in z.namelist():continue
        score_qa(p,sha256(p),out/(task+'_scored'),allow_partial=not bool(progress['qa'][task]['complete']),experiment=ROOT/'experiments'/experiment)
        controls(out/(task+'_scored/per_request.jsonl'),out/(task+'_scored/control_consistency'))
    pocket=[dict(shard=i,archive=str(out/('pocket_shard_'+str(i)+'_results.zip')),sha256=sha256(out/('pocket_shard_'+str(i)+'_results.zip'))) for i in range(3) if (out/('pocket_shard_'+str(i)+'_results.zip')).exists()]
    if pocket:
        dump(out/'pocket_receipts.json',pocket);score_pocket(out/'pocket_receipts.json',out/'pocket_scored',allow_partial=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.archive,a.sha256,a.output)
