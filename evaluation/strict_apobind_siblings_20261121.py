"""Find independent deposited comparison states for the newly verified reference sites."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl
from evaluation import strict_apobind_remainder_20261121 as index
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_apobind_siblings_20261121'
EXP,OUT,RES=(ROOT/part/NAME for part in ('experiments','review','resources'))
PARENTS=(index.animal.EXP,index.EXP)


def references():
    refs={}
    for folder in PARENTS:
        entries=load(folder/'original_entries.json')
        for r in load(folder/'ecod_qualified_candidates.json'):
            h,hc,lig,uid=(r[k] for k in ('holo','holo_chain','ligand','uniprot_id'))
            target,=[p for p in entries[h]['polymer_entities'] if hc in p['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            refs[(uid,h,hc,lig)]=(index.parent.base.bank.sequence(target),''.join(target['entity_poly']['pdbx_seq_one_letter_code'].split()))
    return refs


def run():
    prior=load(index.animal.EXP/'selection_protocol.json')
    refs=references()
    seen,receipts=index.animal.previous_pairs(prior)
    for folder in PARENTS:
        src=folder/'source_sample.json';receipts[src.relative_to(ROOT).as_posix()]=sha256(src)
        seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(src))
    registry=load(index.EXP/'exclusion_registry.json'); occupied=set(registry['PDB'])
    freeze(EXP/'selection_protocol.json',dict(
        original_plan_sha256=prior['original_plan_sha256'],source='RCSB search and original experimental coordinates',
        selection='For every reference chain and CCD that passed the family and construct screen in the seven-animal and APObind batches, enumerate all RCSB deposits for the same accession before evaluating any new coordinates. Keep all same-construct author-chain copies in other entries at resolution up to 2.5 A, where the specified holo CCD is absent from the comparison entry. All protein entities must meet the original organism scope. Exclude all previously selected physical pairs and all exposed PDBs. Take every remaining registered specification. Original per-site chemistry, atomic completeness, grid thresholds, and family criteria apply without changes.',
        parent_family_sources={str((f/'ecod_qualified_candidates.json').relative_to(ROOT)):sha256(f/'ecod_qualified_candidates.json') for f in PARENTS},
        prior_selections=receipts,prior_geometry=prior['geometry_exclusions'],
        exclusion_files_sha256={n:sha256(index.EXP/n) for n in index.REGISTRY_FILES},
        implementation_sha256=prior['implementation_sha256'],explicit_site_kernel_sha256=prior['explicit_site_kernel_sha256'],
        classifier_sha256=prior['classifier_sha256'],discovery_code_sha256=sha256(__file__)))
    for name in index.REGISTRY_FILES:
        dst=EXP/name
        if not dst.exists():dst.write_bytes((index.EXP/name).read_bytes())
        assert sha256(dst)==sha256(index.EXP/name)
    by_uid={uid:sorted(index.api.search_accession(RES/'accessions',uid)) for uid in sorted({k[0] for k in refs})}
    ids=sorted(set().union(*map(set,by_uid.values())))
    entries={}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for batch in workers.map(lambda b:index.api.entries(RES/'metadata',b),[ids[i:i+18] for i in range(0,len(ids),18)]):
            entries.update((e['rcsb_id'],e) for e in batch)
    assert set(entries)==set(ids)
    selected={};reasons=Counter();ref_counts=defaultdict(int)
    for (uid,h,hc,lig),(seq,chem) in sorted(refs.items()):
        for a in by_uid[uid]:
            if a==h or a in occupied or tuple(sorted((a,h))) in seen:
                reasons['previous_or_same_pair']+=1;continue
            entry=entries[a];res=entry['rcsb_entry_info']['resolution_combined'] or []
            if not res or not 0<min(res)<=2.5:
                reasons['comparison_resolution']+=1;continue
            proteins=[p for p in entry['polymer_entities'] or [] if p['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if not proteins or not all(index.parent.motion.in_scope(p) for p in proteins):
                reasons['organism_scope']+=1;continue
            if lig in {c['pdbx_entity_nonpoly']['comp_id'] for c in entry['nonpolymer_entities'] or []}:
                reasons['reference_CCD_present_in_comparison_entry']+=1;continue
            chains=set()
            for p in proteins:
                ident=p['rcsb_polymer_entity_container_identifiers']
                if uid in (ident['uniprot_ids'] or []) and index.parent.base.bank.sequence(p)==seq and ''.join(p['entity_poly']['pdbx_seq_one_letter_code'].split())==chem:
                    chains.update(ident['auth_asym_ids'])
            if not chains:
                reasons['different_deposited_construct']+=1;continue
            reasons['retained_reference_and_comparison_entry']+=1
            for ac in sorted(chains):
                key=index.source.digest('|'.join((a,h,ac,hc,lig)))
                assert key not in selected
                selected[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,cohort=NAME,physical_sampling_sha256=key)
                ref_counts[(uid,h,hc,lig)]+=1
    freeze(EXP/'source_sample.json',[selected[k] for k in sorted(selected)])
    write_jsonl(OUT/'reference_audit.jsonl',[dict(accession=k[0],pdb=k[1],author_chain=k[2],CCD=k[3],selected=ref_counts[k]) for k in sorted(refs)])
    result=dict(reference_sites=len(refs),accessions=sorted(by_uid),source_entries=len(entries),
                selected_specs=len(selected),distinct_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in selected.values()}),
                reference_entry_decisions=dict(reasons),unexamined_registered_specifications=0)
    dump(OUT/'selection.json',result);print('SIBLINGS',result,flush=True)
    def save(path,value):
        if path==EXP/'candidates.json':value=[dict(r,source='Other RCSB deposits of previously family-qualified reference chains') for r in value]
        freeze(path,value)
    with patch.multiple(index.parent,EXP=EXP,OUT=OUT,RES=RES,freeze=save), patch.multiple(
        index.parent.base,EXP=EXP,OUT=OUT,RES=RES,fetch_entries=lambda b:index.api.entries(RES/'metadata',b)):
        index.parent.metadata()
        index.parent.base.qualify_and_measure()
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
