"""Test new published pocket sites within the previously registered contact-only holdout families."""
from collections import Counter
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_apobind_remainder_20261121 as index
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_contact_holdout_cryptobench_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
OLD=ROOT/'experiments/strict_test_family_extension_20261118'
NEW=('strict_animal_proteomes_20261121','strict_apobind_remainder_20261121',
     'strict_apobind_siblings_20261121','strict_alternate_references_20261121')


def run():
    parent=index.parent;baseline=index.animal.EXP
    source=parent.SOURCE
    assert sha256(source)==load(source.with_suffix('.json.source.json'))['sha256']
    data=load(source);old=load(OLD/'protocol.json');plan=load(baseline/'selection_protocol.json')
    reg=load(baseline/'exclusion_registry.json');members_file=ROOT/'splits/release_joint_v3/members.jsonl'
    members=read_jsonl(members_file);assert sha256(members_file)==old['joint_members_sha256']
    old_sources=load(OLD/'source_sample.json');declared=set(old['allowed_CATH'])
    other={p.upper() for m in members if m['recommended_partition']!='heldout_candidate_not_authorized' for p in m['pdb_ids']}
    all_members={p.upper() for m in members for p in m['pdb_ids']}
    protected=other|(set(reg['PDB'])-all_members)|set(reg['additional_structure_sources'])
    allowed=set(map(tuple,load(OLD/'exclusion_registry.json')['ECOD_permitted_historical_keys']))
    pids={a.upper() for a in data}|{r['holo_pdb_id'].upper() for rs in data.values() for r in rs}
    pids.update(r[k] for r in old_sources for k in ('apo','holo'))
    mapping=official_chain_mapper(pids|protected)
    for (p,ch),m in mapping.items():
        if p in protected:allowed.difference_update(map(tuple,m['domain_keys']))
    for m in members:
        if m['recommended_partition']!='heldout_candidate_not_authorized':
            declared.difference_update(k[-1] for k in m['domain_keys'] if k[0]=='CATH')
    # Every protein chain of every E6 development structure, plus the new four-chain control.
    actual=set(reg['additional_structure_sources']);annotated=set()
    for p in index.animal.exposure.RES.glob('*.source.json'):
        raw=p.with_name(p.name.removesuffix('.source.json')+'.json')
        assert sha256(raw)==load(p)['sha256']
        for e in load(raw)['data']['entries']:
            if not e or e['rcsb_id'] not in actual:continue
            annotated.add(e['rcsb_id'])
            for ent in e['polymer_entities']:
                for ins in ent['polymer_entity_instances']:
                    declared.difference_update(n['id'] for a in ins['rcsb_polymer_instance_annotation'] or [] if a['type']=='CATH' for n in a['annotation_lineage'] or [] if n['depth']==4)
    assert annotated==actual
    old_domains=set()
    for r in old_sources:
        a,b=[frozenset(parent.base.ecod_keys(mapping,r[p],r[p+'_chain'])) for p in ('apo','holo')]
        if a and a==b and a<=allowed:old_domains.add(a)
    seen,receipts=index.animal.previous_pairs(plan)
    for study in NEW:
        p=ROOT/'experiments'/study/'source_sample.json';receipts[p.relative_to(ROOT).as_posix()]=sha256(p)
        seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
    seen.update(tuple(sorted((r['apo'],r['holo']))) for r in old_sources)
    permitted=set().union(*old_domains)
    freeze(EXP/'selection_protocol.json',dict(
        scope='Prospective new PDB-pair and new strict-pocket task transfer in previously designated contact-heldout CATH families. Keep separate from all-project-novel family blindness.',
        selection='Search all original CryptoBench rows for an exact previously designated contact-only heldout ECOD family combination from the registered 16-spec transfer panel. Exclude ECOD overlaps with every deposited chain of all non-heldout entries, every other registered non-joint exposure, and the full E6 development pool. Exclude all historical PDBs and prior selected or measured pairs. Permit only the previously declared heldout CATH families, after removing every historical non-heldout member CATH and every actual E6/yeast chain CATH. Full original sequence, Pfam, partner and geometry rules and published ligand-instance identifiers retained. All prospective source hits are examined.',
        original_plan_sha256=plan['original_plan_sha256'],source_sha256=sha256(source),member_manifest_sha256=sha256(members_file),
        previous_stratum_sha256=sha256(OLD/'protocol.json'),old_panel_sha256=sha256(OLD/'source_sample.json'),
        actual_development_sha256=reg['expanded_training_binding_sha256'],protected_structure_count=len(protected),
        permitted_CATH=sorted(declared),permitted_ECOD_sets=[list(map(list,k)) for k in sorted(tuple(sorted(g)) for g in old_domains)],
        all_previous_selections_sha256=receipts,original_exclusion_sha256=sha256(baseline/'exclusion_registry.json'),
        implementation_sha256=plan['implementation_sha256'],explicit_site_kernel_sha256=plan['explicit_site_kernel_sha256'],
        classifier_sha256=plan['classifier_sha256'],discovery_code_sha256=sha256(__file__)))
    freeze(EXP/'exclusion_registry.json',dict(reg,CATH=sorted(set(reg['CATH'])-declared),scope='Separate previously designated historical contact-only holdout task transfer, with the actual E6 training and validation pools protected.'))
    freeze(EXP/'excluded_ECOD_H.json',sorted(map(list,set(map(tuple,load(baseline/'excluded_ECOD_H.json')))-permitted)))
    f=EXP/'excluded_sequences.fasta'
    if not f.exists():f.write_bytes((baseline/f.name).read_bytes())
    assert sha256(f)==sha256(baseline/f.name)
    occupied=set(reg['PDB']);solvents=index.source.BUFFERS|parent.motion.continuous.SOLVENT_CODES
    specs={};reasons=Counter()
    for apo,rr in data.items():
        for ix,r in enumerate(rr):
            a=apo.upper();h=r['holo_pdb_id'].upper();ac,hc,lig=r['apo_chain'],r['holo_chain'],r['ligand']
            if a==h or {a,h}&occupied or tuple(sorted((a,h))) in seen:
                reasons['historical_or_same_pair']+=1;continue
            ka,kb=[frozenset(parent.base.ecod_keys(mapping,p,c)) for p,c in ((a,ac),(h,hc))]
            if ka!=kb or ka not in old_domains:
                reasons['outside_named_contact_only_ECOD_sets']+=1;continue
            if not re.fullmatch('[A-Z0-9]{1,3}',lig) or lig in solvents or not r['ligand_chain'] or not re.fullmatch(r'-?\d+[A-Za-z]?',str(r['ligand_index'])):
                reasons['no_resolved_primary_published_ligand']+=1;continue
            key=index.source.digest('|'.join((a,h,ac,hc,lig)))
            s=specs.setdefault(key,dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,uniprot_id=r['uniprot_id'],ligand=lig,
                physical_sampling_sha256=key,cohort=NAME,source_rows=[],published_instances=[]))
            instance=[r['ligand_chain'],str(r['ligand_index'])]
            if instance not in s['published_instances']:s['published_instances'].append(instance)
            s['source_rows'].append([apo,ix]);reasons['retained']+=1
    freeze(EXP/'source_sample.json',[specs[k] for k in sorted(specs)])
    result=dict(source_rows=sum(reasons.values()),previously_declared_CATH=len(old['allowed_CATH']),eligible_CATH=sorted(declared),
                eligible_ECOD_sets=len(old_domains),source_decisions=dict(reasons),selected_specs=len(specs),
                candidate_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in specs.values()}))
    dump(OUT/'selection.json',result);print('TRANSFER_SOURCE',result,flush=True)
    # The existing precise-ligand driver first audits the family's primary target and all partners.
    # Further require every admitted target CATH to belong to this specific contact-only stratum.
    original=parent.base.bank.partner_check
    def exact_family(candidates,entries):
        qualified=original(candidates,entries)
        return [r for r in qualified if set(r['conservative_family'].removeprefix('CATH:').split(','))<=declared]
    with patch.multiple(parent,EXP=EXP,OUT=OUT,RES=RES),patch.multiple(
        parent.base,EXP=EXP,OUT=OUT,RES=RES,fetch_entries=lambda b:index.api.entries(RES/'metadata',b)),patch.object(parent.base.bank,'partner_check',exact_family):
        parent.metadata();parent.measure()
    print('TRANSFER_RESULT',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
