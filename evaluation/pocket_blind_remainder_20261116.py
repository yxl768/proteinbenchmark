"""Exhaust the archived exact-sequence search remainder, without relaxing labels."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import pocket_blind_siblings_20261115 as previous
from evaluation.pocket_family_blind_20261115 import freeze

EXP=ROOT/'experiments/pocket_blind_remainder_20261116'
OUT=ROOT/'review/pocket_blind_remainder_20261116'


def key(s):return s['apo'],s['holo'],s['holo_chain'],s['ligand']


def compute(spec):
    previous.OUT=OUT
    return previous.compute(spec)


def main():
    sources=['pocket_blind_siblings_20261115','pocket_blind_remaining_references_20261115']
    snapshots=[x for name in sources for x in load(ROOT/'experiments'/name/'source_snapshot.json')]
    oldpaths=[ROOT/'review/pocket_family_blind_20261115/geometry_cases.jsonl',ROOT/'review/pocket_blind_metadata_retry_20261116/geometry_cases.jsonl']+[ROOT/'review'/name/'cases.jsonl' for name in sources]
    used={key(r['candidate']) for p in oldpaths for r in read_jsonl(p)}
    candidates=[];searches={}
    for x in snapshots:
        r=x['reference'];search=previous.RES/'search'/(previous.original.digest(r['sequence'])+'.json')
        assert sha256(search)==x['search_sha256']
        searches[search.relative_to(ROOT).as_posix()]=sha256(search)
        entries={hit['identifier'].split('_')[0] for hit in load(search).get('result_set',[])}-{r['holo']}
        for pdb in sorted(entries-set(x['selected_pdb_ids']),key=previous.original.digest):
            c=dict(r,apo=pdb,apo_chain=None,physical_sampling_sha256=previous.original.digest(pdb+'|'+r['holo']+'|'+r['holo_chain']+'|'+r['ligand']),reference_sampling_id=r['physical_sampling_sha256'])
            if key(c) not in used:candidates.append(c)
    assert len({key(c) for c in candidates})==len(candidates)
    protocol=dict(date='2026-11-16',selection='Every remaining deposit from the eight archived exact-sequence reference searches, beyond the prior32-deposit samples; previously measured physical source-site specifications excluded.',
        adaptive_expansion=True,outcome_dependent_stopping=False,model_outputs_used=False,search_snapshot_sha256=searches,
        previous_case_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in oldpaths},
        candidate_specs=len(candidates),reference_sites=len(snapshots),sequence_families=2,
        strict_geometry_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),
        preflight_sha256=sha256(ROOT/'evaluation/cryptobench_alternates_20261113.py'),
        unchanged_thresholds=True,full_new_target_partner_family_audit_required_before_blind_QA=True,
        script_sha256=sha256(__file__))
    freeze(EXP/'protocol.json',protocol);freeze(EXP/'candidates.json',candidates)
    print('FROZEN_STRICT_REMAINDER',len(candidates),flush=True)
    rows=[];measures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,result in enumerate(pool.map(compute,candidates),1):
            rows.append(result['row']);measures.extend(dict(m,candidate_id=result['row']['candidate']['physical_sampling_sha256']) for m in result['measurements'])
            if i%20==0 or result['row']['classification']!='evidence_insufficient':
                print('REMAINDER_SCREEN',i,'/',len(candidates),'POSITIVE',sum(r['classification']!='evidence_insufficient' for r in rows),flush=True)
    write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',measures)
    summary=dict(complete=len(rows)==len(candidates),candidate_specs=len(rows),strict_positive_specs=sum(r['classification']!='evidence_insufficient' for r in rows),
        strict_positive_cases=[r['candidate'] for r in rows if r['classification']!='evidence_insufficient'],
        sensitivity_measurements=len(measures),reasons=dict(Counter(r.get('reason','measured') for r in rows)),
        model_generations=0,new_target_family_audit_required=True,thresholds_unchanged=True)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
