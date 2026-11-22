"""Exhaust exact RCSB sibling structures for newly available high-quality ligand reference sites."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_all_reference_states_20261121 as earlier
from evaluation import strict_model_enzyme_census_20261121 as enzyme
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_new_reference_siblings_20261121'
EXP, OUT, RES = (ROOT / folder / NAME for folder in ('experiments', 'review', 'resources'))
PARENTS = ('strict_source_recovery_20261121', 'strict_catalog_families_20261121',
           enzyme.copies.NAME, enzyme.named.NAME, enzyme.NAME)


def run():
    source = earlier.source
    idx, census, fixed = source.idx, source.census, source.fixed
    roots = (*earlier.PARENTS, earlier.NAME, *PARENTS)
    inputs = [ROOT/'experiments'/n/'source_sample.json' for n in roots]
    for n in PARENTS:
        inputs.extend(ROOT/'experiments'/n/f for f in ('fixed_site_candidates.json', 'original_entries.json', 'protocol.json'))
    historical = ROOT/'review/remaining_units_20261120/latest_verified.json'
    old_refs = earlier.OUT/'self_reference_quality.jsonl'
    taxa_file = enzyme.EXP/'source_species.json'
    catalog_taxa = enzyme.copies.catalog.EXP/'source_taxa.json'
    origin = 'Every exact deposited sibling of recently screened atom-complete reference ligand sites'
    census.register(EXP, origin, dict(code_sha256=sha256(__file__), inputs={p.relative_to(ROOT).as_posix():sha256(p) for p in [*inputs, historical, old_refs, taxa_file, catalog_taxa]},
        selection='Test the reference ligand with itself at every site not present in the earlier all-reference registry. For passing reference atoms and environment, find every RCSB entry of that accession, identical full protein chemistry and canonical sequence, all author chains at <=2.5 A, including entries containing the same CCD. Retain reference site, both states, original occupancy/chemical/partner checks, margins and grid sweep. Exclude all previously nominated directed chain/CCD specifications. No model output or comparison-state geometry used for nomination.'))
    seen = set()
    for n in roots:
        seen.update(earlier.unit(r) for r in load(ROOT/'experiments'/n/'source_sample.json'))
    for filename, checksum in load(historical)['strict_pockets']['inputs_sha256'].items():
        if not filename.endswith('.jsonl') or filename.endswith('/measurements.jsonl'):continue
        p=ROOT/filename
        assert sha256(p)==checksum
        seen.update(earlier.unit(r['candidate']) for r in read_jsonl(p) if 'candidate' in r)
    previous_refs={(r['pdb'],r['chain'],tuple(r['instance'])) for r in read_jsonl(old_refs)}
    entries={}; refs={};limits=None
    for n in PARENTS:
        folder=ROOT/'experiments'/n
        entries.update(load(folder/'original_entries.json'))
        lim=load(folder/'protocol.json')['resource_limits'];assert limits is None or limits==lim;limits=lim
        for r in load(folder/'fixed_site_candidates.json'):
            key=(r['holo'],r['holo_chain'],source.instance(r['ligand_instance']))
            if key not in previous_refs:refs.setdefault(key,r)
    verify,_,_=fixed.variants(); clean=[]; checked=[]
    for (pdb,chain,site),r in sorted(refs.items()):
        trial=fixed.attempt(verify,dict(r,apo=pdb,apo_chain=chain),limits)
        reason=trial.get('result',{}).get('reason',trial.get('reason'))
        if reason=='aperture_below_frozen_margin':
            try:env=fixed.original.core.obstructions(fixed.original.state(pdb,chain))
            except KeyError as error:
                if error.args[0] in fixed.original.core.RADII or not str(error.args[0]).isupper():raise
                reason='unsupported_obstruction_element_'+str(error.args[0])
            else:
                if env and all(len(x)<=limits['max_assembly_heavy_atoms'] for x,_ in env.values()):
                    clean.append(r);reason='complete_reference'
                else:reason='assembly_resource_limit'
        checked.append(dict(pdb=pdb,chain=chain,instance=site,reason=reason))
    write_jsonl(OUT/'self_reference_quality.jsonl',checked)
    freeze(EXP/'complete_references.json',clean)
    uids=sorted({r['uniprot_id'] for r in clean})
    with ThreadPoolExecutor(max_workers=3) as pool:
        deposits=dict(zip(uids,pool.map(lambda uid:sorted(idx.api.search_accession(RES/'accessions',uid)),uids)))
    pdbs={p for dep in deposits.values() for p in dep}
    entries.update(census.entry_metadata(RES/'metadata',pdbs))
    assert pdbs<=entries.keys()
    occupied=set(load(EXP/'exclusion_registry.json')['PDB'])
    known_taxa=set(load(catalog_taxa))|set(earlier.CROPS)|idx.parent.motion.TAXA
    extended={int(k):v for k,v in load(taxa_file).items()}
    normal_scope=idx.parent.motion.in_scope
    def allowed(entity):
        taxa={r['ncbi_taxonomy_id'] for r in entity['rcsb_entity_source_organism'] or []}
        title=entity['rcsb_polymer_entity']['pdbx_description'] or ''
        if taxa and taxa<=known_taxa:return normal_scope(entity)
        if not taxa or not taxa<=extended.keys() or re.search(enzyme.EXCLUDE+'|acetylcholinesterase',title,re.I):return False
        return all(extended[t] in enzyme.EUK for t in taxa) or bool(all(extended[t] in enzyme.METABOLIC for t in taxa) and re.search(enzyme.NAMES,title,re.I))
    all_taxa=known_taxa|extended.keys();rows={};sites=defaultdict(set)
    with patch.object(idx.parent.motion.original,'TAXA',all_taxa),patch.multiple(idx.parent.motion,TAXA=all_taxa,in_scope=allowed):
        for r in clean:
            _,h,_,hc,ccd=earlier.unit(r);uid=r['uniprot_id']
            target,=[e for e in entries[h]['polymer_entities'] if hc in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            seq=idx.parent.base.bank.sequence(target);chem=''.join(target['entity_poly']['pdbx_seq_one_letter_code'].split())
            for a in deposits[uid]:
                if a==h or a in occupied:continue
                e=entries[a];res=e['rcsb_entry_info']['resolution_combined'] or []
                if not res or not 0<min(res)<=2.5:continue
                partners=[p for p in e['polymer_entities'] or [] if p['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                if not partners or not all(allowed(p) for p in partners):continue
                for p in partners:
                    ident=p['rcsb_polymer_entity_container_identifiers']
                    if uid not in (ident['uniprot_ids'] or []) or idx.parent.base.bank.sequence(p)!=seq or ''.join(p['entity_poly']['pdbx_seq_one_letter_code'].split())!=chem:continue
                    for ac in ident['auth_asym_ids']:
                        spec=(a,h,ac,hc,ccd)
                        if spec in seen:continue
                        k=idx.source.digest('|'.join(spec));sites[k].add(source.instance(r['ligand_instance']))
                        rows[k]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=ccd,uniprot_id=uid,cohort=NAME,physical_sampling_sha256=k)
        sample=[dict(rows[k],source_instances=[list(v) for v in sorted(sites[k])]) for k in sorted(rows)]
        freeze(EXP/'source_sample.json',sample)
        stats=dict(reference_instances=len(refs),clean_references=len(clean),accessions=len(uids),source_deposits=len(pdbs),selected_specs=len(sample),
            distinct_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in sample}),reference_reasons=dict(Counter(r['reason'] for r in checked)))
        dump(OUT/'selection.json',stats);print('NEW_SIBLINGS',stats,flush=True)
        census.family_and_geometry(EXP,OUT,RES,entries,origin,lambda r,site:source.instance(site) in set(map(tuple,r['source_instances'])))
    print(NAME,load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
