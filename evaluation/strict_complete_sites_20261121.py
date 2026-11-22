"""Test new comparison deposits at independently qualified, atom-complete reference sites."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_fixed_site_20261119 as fixed
from evaluation import strict_observed_constructs_20261121 as observed
from evaluation.pocket_family_blind_20261115 import freeze

census=observed.census
idx=census.idx
NAME='strict_complete_sites_20261121'
EXP,OUT,RES=(ROOT/p/NAME for p in ('experiments','review','resources'))
PARENTS=(census.NAME,'strict_rcsb_census_remainder_20261121',observed.plinder.NAME,'strict_plinder_remainder_20261121',observed.NAME)


def instance(site):
    return tuple(site[k] for k in ('label_asym_id','auth_chain','auth_seq_id','insertion_code','CCD'))


def run():
    origin='Alternative deposited comparisons for atom-complete new RCSB/PLINDER ligand instances'
    files=[ROOT/'experiments'/n/f for n in PARENTS for f in ('fixed_site_candidates.json','source_sample.json','original_entries.json','protocol.json')]
    seen=census.register(EXP,origin,dict(parent_files={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        source_code_sha256=sha256(__file__),selection='Take every reference instance from the five new batches passing the frozen reference-with-itself quality assessment and assembly budget. Query all RCSB deposits for each passing reference accession. Take every different deposit <=2.5 A with the exact reference construct that lacks the reference CCD, all corresponding author chains. Exclude all historical/previously selected unordered PDB pairs. Never choose on model answers or comparison-state geometry. Preserve the original site and benchmark thresholds; report these self checks outside the count of measured physical pairs.'))
    self_check,_,_=fixed.variants()
    unique={};proteins={}
    for n in PARENTS:
        parent=ROOT/'experiments'/n
        limits=load(parent/'protocol.json')['resource_limits']
        seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(parent/'source_sample.json'))
        proteins.update(load(parent/'original_entries.json'))
        for row in load(parent/'fixed_site_candidates.json'):
            key=(row['holo'],row['holo_chain'],instance(row['ligand_instance']))
            if key not in unique:unique[key]=row
    checks=[];refs=[]
    for key,r in sorted(unique.items()):
        attempt=fixed.attempt(self_check,dict(r,apo=r['holo'],apo_chain=r['holo_chain']),limits)
        reason=attempt.get('result',{}).get('reason',attempt.get('reason'))
        sizes={}
        if reason=='aperture_below_frozen_margin':
            state=fixed.original.state(r['holo'],r['holo_chain'])
            sizes={n:len(x) for n,(x,_) in fixed.original.core.obstructions(state).items()}
            if sizes and all(v<=limits['max_assembly_heavy_atoms'] for v in sizes.values()):refs.append(r);reason='complete_reference'
            else:reason='assembly_resource_limit'
        checks.append(dict(reference=key,reason=reason,sizes=sizes))
    write_jsonl(OUT/'self_reference_quality.jsonl',checks)
    freeze(EXP/'complete_references.json',refs)
    uids=sorted({r['uniprot_id'] for r in refs})
    with ThreadPoolExecutor(max_workers=3) as workers:
        ids=dict(zip(uids,workers.map(lambda uid:sorted(idx.api.search_accession(RES/'accessions',uid)),uids)))
    all_ids={p for entries in ids.values() for p in entries}
    proteins.update(census.entry_metadata(RES/'metadata',all_ids))
    occupied=set(load(EXP/'exclusion_registry.json')['PDB']);rows={};sites=defaultdict(set)
    for r in refs:
        h,hc,uid,lig=(r[k] for k in ('holo','holo_chain','uniprot_id','ligand'))
        ent,=[p for p in proteins[h]['polymer_entities'] if hc in p['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
        seq=idx.parent.base.bank.sequence(ent);chem=''.join(ent['entity_poly']['pdbx_seq_one_letter_code'].split())
        for a in ids[uid]:
            if a==h or a in occupied or tuple(sorted((a,h))) in seen:continue
            e=proteins[a];resolution=e['rcsb_entry_info']['resolution_combined'] or []
            if not resolution or not 0<min(resolution)<=2.5:continue
            entities=[p for p in e['polymer_entities'] or [] if p['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if not entities or not all(idx.parent.motion.in_scope(p) for p in entities):continue
            if lig in {p['pdbx_entity_nonpoly']['comp_id'] for p in e['nonpolymer_entities'] or []}:continue
            for p in entities:
                ident=p['rcsb_polymer_entity_container_identifiers']
                if uid not in (ident['uniprot_ids'] or []) or idx.parent.base.bank.sequence(p)!=seq or ''.join(p['entity_poly']['pdbx_seq_one_letter_code'].split())!=chem:continue
                for ac in ident['auth_asym_ids']:
                    k=idx.source.digest('|'.join((a,h,ac,hc,lig)))
                    rows[k]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,cohort=NAME,physical_sampling_sha256=k)
                    sites[k].add(instance(r['ligand_instance']))
    selected=[dict(rows[k],source_instances=sorted(sites[k])) for k in sorted(rows)]
    freeze(EXP/'source_sample.json',selected)
    summary=dict(reference_instances=len(unique),passed_self_quality=len(refs),passing_accessions=len(uids),source_deposits=len(all_ids),
        selected_specs=len(selected),unordered_PDB_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in selected}),
        reference_reasons=dict(Counter(r['reason'] for r in checks)))
    dump(OUT/'selection.json',summary);print('REGISTERED',summary,flush=True)
    census.family_and_geometry(EXP,OUT,RES,proteins,origin,lambda row,site:instance(site) in set(map(tuple,row['source_instances'])))
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
