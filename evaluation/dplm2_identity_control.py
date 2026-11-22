"""Run an identity transform through the same DPLM2 path on length-stratified controls."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from conformation_grounding.dplm_backend import load_model
from conformation_grounding.dplm_tokenizer import NativeDPLMTokenizer
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, stamp
from conformation_grounding.probe_controls import predict
from evaluation.heldout_dplm2_motion import BASE, TRACKS, encode_motion
from evaluation.heldout_representations_20261106 import pair_key
from evaluation.offline_representation import freeze_files, require, verify_files


def run(output):
    import torch

    source=BASE/'encoding_dplm2'
    verify_files(source)
    verify_files(BASE,'inputs.lock.json')
    verify_files(BASE/'heads','heads.lock.json')
    pairs=sorted(read_jsonl(BASE/'structure_pairs.jsonl'),key=lambda r:(len(r['sequence']),r['pair_id']))
    supported=[r for r in pairs if load(source/'pairs'/(pair_key(r['pair_id'])+'.json'))['supported_samples']>0]
    chosen=[supported[(2*i+1)*len(supported)//16] for i in range(8)]
    plan=dict(selection='Eight equally spaced midpoint ranks among originally supported pairs sorted by (sequence length, pair ID); independent of transformed outputs.',
        role='Supplemental unchanged-input test of the new motion implementation against archived original features. Main scores and motion cohort unmodified.',
        pair_ids=[r['pair_id'] for r in chosen], original_sha256=sha256(source/'results.lock.json'), seed=20261008,
        motion_code=sha256(ROOT/'evaluation/heldout_dplm2_motion.py'),code=sha256(__file__))
    if (output/'protocol.json').exists():
        require(load(output/'protocol.json')['plan']==plan,'Changed identity-control protocol')
    else:
        dump(output/'protocol.json',dict(frozen_at_utc=stamp(),plan=plan))
    if (output/'results.lock.json').exists():
        verify_files(output)
        return
    torch.set_num_threads(4); torch.manual_seed(20261008)
    tokenizer=NativeDPLMTokenizer(); model, identity=load_model()
    require(load(source/'runtime.json')['identity']==dict(model=identity,tokenizer=tokenizer.metadata),'Model identity differs')
    projections={t:np.random.default_rng(20261008).normal(0,1/8,(dim,64)).astype(np.float32) for t,dim in zip(TRACKS,(39,1920))}
    heads=[(r,dict(np.load(BASE/'heads'/(r['run']+'.npz')))) for r in load(BASE/'heads/training.json')['runs'] if r['track'] in TRACKS]
    routed=defaultdict(list)
    for i,r in enumerate(read_jsonl(BASE/'heldout_inputs.jsonl')):
        routed[r['pair_id']].append((i,r))
    records=[]
    for pair in chosen:
        pid=pair['pair_id']
        indexes,rows=zip(*routed[pid])
        with np.load(source/'pairs'/(pair_key(pid)+'.npz')) as old:
            require(np.array_equal(old['indexes'],indexes),'Original row order differs')
            new,audit=encode_motion(pair,rows,old,np.eye(3),np.zeros(3),tokenizer,model,projections)
            valid=new['support']
            max_abs={t:float(np.abs(old[t][valid]-new[t][valid]).max()) for t in TRACKS}
            differences={}
            for r,h in heads:
                t=r['track']; a,b=(predict((v[t][valid]-h['mean'])/h['scale'],h) for v in (old,new))
                differences[r['run']]=int((a!=b).sum())
            records.append(dict(pair_id=pid,residues=len(pair['sequence']),states=int(valid.sum()),
                 endpoint_entries=int(valid.sum())*2,changed_endpoint_entries=int((old['query_tokens'][valid]!=new['query_tokens'][valid]).sum()),
                 head_comparisons=len(heads)*int(valid.sum()),changed_predictions=sum(differences.values()),
                 flips_by_head=differences,max_abs_feature_delta=max_abs,forwards=audit['forwards']))
        print('Identity controls:',len(records),'of',len(chosen),flush=True)
    dump(output/'pairs.json',records)
    totals={key:sum(r[key] for r in records) for key in ('states','endpoint_entries','changed_endpoint_entries','head_comparisons','changed_predictions','forwards')}
    dump(output/'summary.json',dict(pairs=len(records),**totals,max_abs_feature_delta={t:max(r['max_abs_feature_delta'][t] for r in records) for t in TRACKS},GPU_hours=0,upload_bytes=0,paid_API_calls=0))
    freeze_files(output,['protocol.json','summary.json','pairs.json'],'results.lock.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/local_followup_20261107/dplm2_identity')
    run(parser.parse_args().output)
