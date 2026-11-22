"""A separately declared task-transfer cohort in historical contact-held-out families."""
import argparse
from collections import Counter
import json

from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from conformation_grounding import release_domain_reaudit as ecod
from evaluation import strict_resolution_remaining_20261118 as run
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_test_family_extension_20261118'
EXP,OUT,RES=[ROOT/d/NAME for d in ['experiments','review','resources']]


def select():
    members=read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')
    held=[r for r in members if r['recommended_partition']=='heldout_candidate_not_authorized']
    other=[r for r in members if r not in held]
    def keys(rows,kind):return {tuple(k) for r in rows for k in r['domain_keys'] if k[0]==kind}
    hc={k[-1] for k in keys(held,'CATH')};oc={k[-1] for k in keys(other,'CATH')}
    allowed=hc-oc
    permitted_ecod=keys(held,'ECOD_OFFICIAL_H')-keys(other,'ECOD_OFFICIAL_H')
    parent=ROOT/'experiments/strict_resolution_remaining_20261118'
    registry=load(parent/'exclusion_registry.json')
    historical_pdb={p.upper() for r in members for p in r['pdb_ids']}
    extra=set(registry['PDB'])-historical_pdb
    maps=ecod.official_chain_mapper(extra)
    for v in maps.values():permitted_ecod-={tuple(k) for k in v['domain_keys']}
    # Explicit exposed native families never become a new family test here.
    for r in load(ROOT/'review/native_cdk2_exact_partners_20261117/family_independence_audit.json')['checks']:
        allowed-=set(r['CATH'])
    specs=[];source_hashes={};entries,_=source.metadata()
    for name in ['cryptobank_pocket_20261117','cryptobank_remainder_20261117','cryptobank_high_resolution_20261117']:
        audit=ROOT/'review'/name/'family_audit.jsonl'
        cand=ROOT/'experiments'/name/'candidates.json'
        source_hashes[audit.relative_to(ROOT).as_posix()]=sha256(audit)
        source_hashes[cand.relative_to(ROOT).as_posix()]=sha256(cand)
        isolated={r['candidate_id']:r for r in read_jsonl(audit) if r['status']=='prior_benchmark_CATH'
            and set(sum(r['CATH_by_state'],[]))&allowed and not set(sum(r['CATH_by_state'],[]))-allowed}
        for r in load(cand):
            if r['physical_sampling_sha256'] in isolated:
                specs.append(dict(r,family_prescreen='eligible_metadata'))
        path=ROOT/'experiments'/name/'original_entries.json'
        if path.exists():entries.update(load(path))
    used={r['physical_sampling_sha256'] for r in specs}
    assert len(used)==len(specs)
    selected_cath={k for n in ['cryptobank_pocket_20261117','cryptobank_remainder_20261117','cryptobank_high_resolution_20261117']
        for r in read_jsonl(ROOT/'review'/n/'family_audit.jsonl') if r['candidate_id'] in used for k in sum(r['CATH_by_state'],[])}
    registry['CATH']=sorted(set(registry['CATH'])-selected_cath)
    registry['ECOD_permitted_historical_keys']=sorted(permitted_ecod)
    registry['scope']='Separate contact-heldout-family to strict-pocket task-transfer cohort; all training/development, quarantined and unknown families excluded. Historical contact-model exposure is explicitly acknowledged; not a globally untouched family blind test.'
    freeze(EXP/'exclusion_registry.json',registry)
    body=(parent/'excluded_sequences.fasta').read_bytes();path=EXP/'excluded_sequences.fasta'
    if path.exists():assert path.read_bytes()==body
    else:path.write_bytes(body)
    freeze(EXP/'candidates.json',specs);freeze(EXP/'source_sample.json',specs)
    freeze(EXP/'original_entries.json',{p:entries[p] for r in specs for p in [r['apo'],r['holo']]})
    freeze(EXP/'protocol.json',dict(source_sha256=source_hashes,
        joint_members_sha256=sha256(ROOT/'splits/release_joint_v3/members.jsonl'),
        allowed_CATH=sorted(selected_cath),
        selection='All previous metadata candidates excluded only at the prior-CATH step whose entire CATH set occurs exclusively in the historical contact-held-out partition. No geometric or model answer filtering. Full sequence, Pfam and all-partner homology guards retained.',
        interpretation='Strict pocket transfer to families excluded from every historical training/development/unknown/quarantined member. Some historical contact questions may already have model answers. Report as task transfer, never all-project untouched family blindness; prior stronger all-historical exclusion results remain separate.',
        geometry='Original aperture/volume/access/MC/atom/assembly/grid/probe thresholds unchanged. Independent chemical and coordinate audit required after geometric screening.',
        resource_limits=load(parent/'protocol.json')['resource_limits'],
        strict_screen_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),
        model_generations=0,training=False))
    result=dict(selected_specs=len(specs),accessions=len({r['uniprot_id'] for r in specs}),
        CATH_annotation_sets=sorted(selected_cath),all_project_untouched_blind=False,
        original_partitions_changed=False)
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def screen():
    run.EXP,run.OUT,run.RES=EXP,OUT,RES
    run.screen()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','screen']);args=p.parse_args()
    {'select':select,'screen':screen}[args.step]()
