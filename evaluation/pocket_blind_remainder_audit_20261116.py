"""Apply the pre-existing long-partner domain gate to new geometry positives."""
from collections import Counter
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import pocket_family_blind_20261115 as family
from evaluation import md_reaudit_pockets_20261114 as original

OUT=ROOT/'review/pocket_blind_remainder_20261116'
RES=ROOT/'resources/pocket_blind_remainder_20261116'


def main():
    cases=[r for r in read_jsonl(OUT/'cases.jsonl') if r['classification']!='evidence_insufficient']
    registry=load(ROOT/'experiments/pocket_family_blind_20261115/exclusion_registry.json')
    family.RES=original.RES=RES
    ids=sorted({r['candidate']['apo'] for r in cases})
    metadata={e['rcsb_id']:e for e in original.metadata_batch(ids)}
    checks=[]
    for pdb in ids:
        maps=family.mappings(pdb)
        for entity in metadata[pdb]['polymer_entities']:
            poly=entity['entity_poly'];seq=''.join(poly['pdbx_seq_one_letter_code_can'].split())
            if poly['rcsb_entity_polymer_type']!='Protein' or len(seq)<80:continue
            chain=sorted(entity['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])[0]
            cath=set();pfam=set();positions=set()
            for key,v in maps.get('CATH',{}).items():
                for m in v['mappings']:
                    if m.get('chain_id')==chain:
                        cath.add(key)
                        if key.split('.')[0] in ('1','2','3','4'):positions.update(range(max(1,m['start']['residue_number']),min(len(seq),m['end']['residue_number'])+1))
            for key,v in maps.get('Pfam',{}).items():
                if any(m.get('chain_id')==chain for m in v['mappings']):pfam.add(key)
            coverage=len(positions)/len(seq);overlap_c=cath&set(registry['CATH']);overlap_p=pfam&set(registry['Pfam'])
            reasons=[]
            if coverage<.8:reasons.append('incomplete_or_unclassified_domain_coverage')
            if overlap_c:reasons.append('partner_or_target_CATH_overlap')
            if overlap_p:reasons.append('partner_or_target_Pfam_overlap')
            checks.append(dict(pdb=pdb,chain=chain,entity=entity['rcsb_polymer_entity_container_identifiers']['entity_id'],description=entity['rcsb_polymer_entity']['pdbx_description'],
                length=len(seq),CATH=sorted(cath),Pfam=sorted(pfam),coverage=coverage,overlap_CATH=sorted(overlap_c),overlap_Pfam=sorted(overlap_p),passed=not reasons,reasons=reasons))
    audits=[]
    for r in cases:
        c=r['candidate'];rows=[x for x in checks if x['pdb']==c['apo']]
        audits.append(dict(candidate_id=c['physical_sampling_sha256'],apo=c['apo'],holo=c['holo'],geometry_passed=True,
            target_and_long_partner_domain_passed=bool(rows) and all(x['passed'] for x in rows),checks=rows,
            reference='Reference already passed frozen parent domain gate; new target and all long partners must independently pass.'))
    write_jsonl(OUT/'positive_domain_audit.jsonl',audits)
    result=dict(geometry_positive_specs=len(cases),target_entries=len(ids),target_long_entities=len(checks),
        geometry_positive_sequence_families=len({r['candidate']['conservative_family'] for r in cases}),
        family_blind_admissible_specs=sum(r['target_and_long_partner_domain_passed'] for r in audits),
        model_requests=0,model_generations=0,blind_QA_complete=False,
        rules_changed=False,domain_minimum_coverage=.8,
        reasons=dict(Counter(reason for c in checks for reason in c['reasons'])),checks=checks,
        geometry_cases_sha256=sha256(OUT/'cases.jsonl'),exclusion_registry_sha256=sha256(ROOT/'experiments/pocket_family_blind_20261115/exclusion_registry.json'),
        annotation_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in RES.rglob('*.json')},script_sha256=sha256(__file__))
    dump(OUT/'positive_domain_summary.json',result)
    print({k:v for k,v in result.items() if k not in ['annotation_sha256','checks']})
    print(checks)


if __name__=='__main__':main()
