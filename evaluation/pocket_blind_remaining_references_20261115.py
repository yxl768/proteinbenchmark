"""Exhaust the other six quality-qualified reference sites, as a separate batch."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from collections import Counter
import json

from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import pocket_blind_siblings_20261115 as previous
from evaluation.pocket_family_blind_20261115 import freeze

EXP=ROOT/'experiments/pocket_blind_remaining_references_20261115'
OUT=ROOT/'review/pocket_blind_remaining_references_20261115'


def compute(spec):
    previous.OUT=OUT
    return previous.compute(spec)


def main():
    source=ROOT/'review/pocket_blind_siblings_20261115/reference_suitability.jsonl'
    passed={r['reference_key'] for r in read_jsonl(source) if r['passed']}
    old=load(previous.EXP/'references.json');done={r['holo']+'|'+r['holo_chain']+'|'+r['ligand'] for r in old}
    specs=load(ROOT/'experiments/pocket_family_blind_20261115/qualified_candidates.json');refs={}
    for r in specs:
        key=r['holo']+'|'+r['holo_chain']+'|'+r['ligand']
        if key in passed-done:refs.setdefault(key,r)
    selected=[refs[k] for k in sorted(refs)];assert len(selected)==6
    protocol=dict(date='2026-11-15',selection='All six remaining unique complete reference sites from the previously frozen135 family-isolated candidate specifications. Exhaustive over the remaining reference-suitability passes, not a stop-on-positive search.',
        relationship='Separate adaptive source-expansion batch after the first64 geometry exclusions; do not rewrite their snapshot or combine counts as independent families. No model output or threshold tuning.',
        source_suitability_sha256=sha256(source),parent_protocol_sha256=sha256(previous.EXP/'protocol.json'),
        target_sampling='Same first32 exact-sequence RCSB deposits per reference, with fixed existing search snapshots; chemical identity rechecked from mmCIF.',
        strict_geometry_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),
        new_target_domain_audit_required_for_any_positive=True,script_sha256=sha256(__file__))
    freeze(EXP/'protocol.json',protocol);freeze(EXP/'references.json',selected)
    with ThreadPoolExecutor(max_workers=4) as pool:snapshot=list(pool.map(previous.search_one,selected))
    freeze(EXP/'source_snapshot.json',snapshot)
    candidates=[]
    for record in snapshot:
        for pdb in record['selected_pdb_ids']:
            r=record['reference'];candidates.append(dict(r,apo=pdb,apo_chain=None,physical_sampling_sha256=previous.original.digest(pdb+'|'+r['holo']+'|'+r['holo_chain']+'|'+r['ligand']),reference_sampling_id=r['physical_sampling_sha256']))
    freeze(EXP/'candidate_deposits.json',candidates);print('REMAINING_REFERENCES_FROZEN',len(candidates),flush=True)
    rows=[];measures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,result in enumerate(pool.map(compute,candidates),1):
            rows.append(result['row']);measures.extend(dict(m,candidate_id=result['row']['candidate']['physical_sampling_sha256']) for m in result['measurements'])
            if i%20==0 or result['row']['classification']!='evidence_insufficient':print('REMAINING_REF_SCREEN',i,'/',len(candidates),'POSITIVE',sum(r['classification']!='evidence_insufficient' for r in rows),flush=True)
    write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',measures)
    summary=dict(complete=len(rows)==len(candidates),candidate_specs=len(rows),strict_positive_specs=sum(r['classification']!='evidence_insufficient' for r in rows),
        sensitivity_measurements=len(measures),reasons=dict(Counter(r.get('reason','measured') for r in rows)),model_generations=0,thresholds_unchanged=True)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
