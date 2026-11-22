"""Retry only unresolved official mapping transport errors, with identical guards."""
import argparse
from collections import Counter
import json
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl
from evaluation import strict_unselected_final_20261119 as original
from evaluation import strict_resolution_remaining_20261118 as screening
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_unselected_recovery_20261119'
EXP,OUT,RES=[ROOT/d/NAME for d in ['experiments','review','resources']]
PARENTS=['strict_unselected_states_20261119','strict_unselected_final_20261119/ecod_prefilter']


def prepare():
    candidates=[];entries={};inputs={};sources={}
    for name in PARENTS:
        exp,out=[ROOT/d/name for d in ['experiments','review']]
        p=out/'family_audit.jsonl';inputs[p.relative_to(ROOT).as_posix()]=sha256(p)
        keys={r['candidate_id'] for r in read_jsonl(p) if r['status']=='domain_metadata_unresolved'}
        candidates.extend(r for r in load(exp/'candidates.json') if r['physical_sampling_sha256'] in keys)
        entries.update(load(exp/'original_entries.json'))
        for r in load(exp/'source_sample.json'):sources[r['physical_sampling_sha256']]=r
    assert len(candidates)==len({r['physical_sampling_sha256'] for r in candidates})==8
    ids={r[k] for r in candidates for k in ['apo','holo']}
    baseline=ROOT/'experiments/strict_unselected_final_20261119'
    selection=dict(load(baseline/'selection_protocol.json'),recovery_inputs_sha256=inputs,
        recovery_implementation_sha256=sha256(__file__),
        recovery='Only the8previously unresolved per-entry PDBe network-error candidates; no source expansion, geometry outcome selection, threshold change or additional family claim. Retain old error files. Reuse unchanged CATH/Pfam/MMseqs, coverage, long-partner, official ECOD and fixed-instance geometry/chemistry guards.')
    freeze(EXP/'selection_protocol.json',selection)
    freeze(EXP/'source_sample.json',[sources[r['physical_sampling_sha256']] for r in candidates])
    freeze(EXP/'candidates.json',candidates)
    freeze(EXP/'original_entries.json',{p:entries[p] for p in sorted(ids)})
    freeze(EXP/'exclusion_registry.json',load(baseline/'exclusion_registry.json'))
    p=EXP/'excluded_sequences.fasta';body=(baseline/p.name).read_bytes()
    if p.exists():assert p.read_bytes()==body
    else:p.write_bytes(body)
    freeze(EXP/'protocol.json',dict(load(baseline/'protocol.json'),recovery_selection_sha256=sha256(EXP/'selection_protocol.json')))
    result=dict(retried_candidates=len(candidates),PDB_entries=len(ids),new_source_specs=0)
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def screen():
    assert sha256(__file__)==load(EXP/'selection_protocol.json')['recovery_implementation_sha256']
    original.EXP,original.OUT,original.RES=EXP,OUT,RES
    screening.EXP,screening.OUT,screening.RES=EXP,OUT,RES
    screening.measure=original.measure
    screening.screen()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['prepare','screen']);a=p.parse_args()
    {'prepare':prepare,'screen':screen}[a.step]()
