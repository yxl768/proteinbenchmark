"""Apply the existing ECOD necessary condition before expensive domain lookups."""
import argparse
from collections import Counter
import json
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding import release_domain_reaudit as ecod
from evaluation import strict_unselected_final_20261119 as original
from evaluation import strict_resolution_remaining_20261118 as screening
from evaluation.pocket_family_blind_20261115 import freeze

EXP=original.EXP/'ecod_prefilter'
OUT=original.OUT/'ecod_prefilter'
RES=original.RES/'ecod_prefilter'


def prepare():
    specs=load(original.EXP/'candidates.json');registry=load(original.EXP/'exclusion_registry.json')
    freeze(EXP/'reordering_protocol.json',dict(
        implementation_sha256=sha256(__file__),original_candidates_sha256=sha256(original.EXP/'candidates.json'),
        original_registry_sha256=sha256(original.EXP/'exclusion_registry.json'),
        purpose='Technical reordering only: apply the exact preexisting official-ECOD necessary guard before slow per-entry PDBe/CATH requests. A missing/discordant or prior-overlap ECOD pair would inevitably fail the unchanged final guard. Every passing pair still requires all original sequence, Pfam/CATH/domain-coverage/partner and geometry checks. No missing annotation is considered a new family.',
        input='All1107frozen metadata-qualified candidates, retaining an ECOD decision for each. No geometry/model outputs or new source selection. Preserve parent records and already cached PDBe responses; the interrupted parent full-domain stage is not reported as completed.',
        exclusion='Same joint-release ECOD_H keys plus every official ECOD key mapped to the complete expanded prior-PDB registry. No exemptions.',
        scientific_thresholds_unchanged=True))
    ids={r[k] for r in specs for k in ['apo','holo']}
    mappings=ecod.official_chain_mapper(ids|set(registry['PDB']))
    excluded={tuple(k) for m in read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl') for k in m['domain_keys'] if k[0]=='ECOD_OFFICIAL_H'}
    for (pdb,ch),value in mappings.items():
        if pdb in registry['PDB']:excluded.update(tuple(k) for k in value['domain_keys'])
    audit=[];kept=[]
    for r in specs:
        sets=[{tuple(k) for k in mappings.get((r[p],r[c]),{}).get('domain_keys',[])} for p,c in [('apo','apo_chain'),('holo','holo_chain')]]
        reason='pass'
        if not all(sets) or sets[0]!=sets[1]:reason='official_ECOD_missing_or_discordant'
        elif set.union(*sets)&excluded:reason='official_ECOD_prior_overlap'
        audit.append(dict(candidate_id=r['physical_sampling_sha256'],reason=reason,ECOD_by_state=[sorted(s) for s in sets]))
        if reason=='pass':kept.append(r)
    write_jsonl(OUT/'pre_ECOD_audit.jsonl',audit)
    freeze(EXP/'candidates.json',kept)
    for name in ['original_entries.json','exclusion_registry.json','selection_protocol.json','source_sample.json']:
        freeze(EXP/name,load(original.EXP/name))
    p=EXP/'excluded_sequences.fasta';body=(original.EXP/p.name).read_bytes()
    if p.exists():assert p.read_bytes()==body
    else:p.write_bytes(body)
    freeze(EXP/'protocol.json',dict(load(original.EXP/'protocol.json'),
        necessary_guard_reordering_sha256=sha256(EXP/'reordering_protocol.json'),prefiltered_candidates_sha256=sha256(EXP/'candidates.json')))
    summary=dict(metadata_candidates=len(specs),ECOD_passed=len(kept),PDBs_requiring_further_domains=len({r[k] for r in kept for k in ['apo','holo']}),
        pre_ECOD_reasons=dict(Counter(r['reason'] for r in audit)),scientific_thresholds_unchanged=True)
    dump(OUT/'pre_ECOD_summary.json',summary);print(json.dumps(summary),flush=True)


def screen():
    assert sha256(__file__)==load(EXP/'reordering_protocol.json')['implementation_sha256']
    original.EXP,original.OUT,original.RES=EXP,OUT,RES
    screening.EXP,screening.OUT,screening.RES=EXP,OUT,RES
    screening.measure=original.measure
    screening.screen()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['prepare','screen']);a=p.parse_args()
    {'prepare':prepare,'screen':screen}[a.step]()
