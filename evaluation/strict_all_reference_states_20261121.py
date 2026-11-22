"""Use every exact deposited comparison at newly identified atom-complete reference sites."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_complete_sites_20261121 as source
from evaluation.strict_crop_constructs_20261121 import CROPS
from evaluation.pocket_family_blind_20261115 import freeze


NAME = 'strict_all_reference_states_20261121'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments','review','resources'))
PARENTS = (*source.PARENTS, source.NAME, 'strict_near_complete_20261121', 'strict_near_remainder_20261121', 'strict_crop_constructs_20261121')


def unit(r):
    return tuple(r[k] for k in ('apo','holo','apo_chain','holo_chain','ligand'))


def run():
    census, idx, fixed = source.census, source.idx, source.fixed
    files = [ROOT/'experiments'/n/f for n in PARENTS for f in ('fixed_site_candidates.json','source_sample.json','original_entries.json','protocol.json')]
    previous_file = ROOT/'review/remaining_units_20261120/latest_verified.json'
    origin = 'Every matching RCSB conformation at independently clean ligand reference sites, including deposits sharing a ligand'
    initial_source = EXP/'source_initial.py'
    census.register(EXP,origin,dict(inputs_sha256={str(p.relative_to(ROOT).as_posix()):sha256(p) for p in files+[previous_file]},
        additional_crop_species=sorted(CROPS), code_sha256=sha256(initial_source),
        selection='Take all reference instances from the named completed discovery cohorts. Apply the existing self quality check before considering comparisons. Query all RCSB deposits for the same accession, exact full chemical and canonical construct, original resolution ceiling and taxon scope. Collect every unexamined chain/CCD specification, including a reference CCD present in both entries. Keep the fixed ligand instance and ROI, identical treatment of both states, and all original geometry, family and partner rules. The reference-with-itself check does not contribute a physical pair or stable control.'))
    freeze(EXP/'preflight_amendment.json',dict(registered_sha256=sha256(EXP/'selection_protocol.json'),
        original_implementation_sha256=sha256(initial_source),active_implementation_sha256=sha256(__file__),
        reason='A deposited element is absent from the frozen obstruction-radius table. Record and exclude any reference which the existing environment code cannot represent; no new radius or change to geometry or sampling is introduced.'))
    used=set(); unique={}; entries={}; limits=None
    for name,checksum in load(previous_file)['strict_pockets']['inputs_sha256'].items():
        if not name.endswith('.jsonl') or name.endswith('/measurements.jsonl'):continue
        p=ROOT/name;assert sha256(p)==checksum
        for r in read_jsonl(p):
            cand=r.get('candidate',{})
            if all(k in cand for k in ('apo','holo','apo_chain','holo_chain','ligand')):used.add(unit(cand))
    for n in PARENTS:
        folder=ROOT/'experiments'/n; entries.update(load(folder/'original_entries.json'))
        used.update(unit(r) for r in load(folder/'source_sample.json'))
        resource=load(folder/'protocol.json')['resource_limits'];assert limits is None or resource==limits;limits=resource
        for r in load(folder/'fixed_site_candidates.json'):
            k=(r['holo'],r['holo_chain'],source.instance(r['ligand_instance']))
            unique.setdefault(k,r)
    refs=[]; checks=[]; self_check,_,_=fixed.variants()
    for (pdb,chain,identity),r in sorted(unique.items()):
        attempt=fixed.attempt(self_check,dict(r,apo=pdb,apo_chain=chain),limits)
        reason=attempt.get('result',{}).get('reason',attempt.get('reason'))
        if reason=='aperture_below_frozen_margin':
            try:
                env=fixed.original.core.obstructions(fixed.original.state(pdb,chain))
            except KeyError as exc:
                if exc.args[0] in fixed.original.core.RADII or not str(exc.args[0]).isupper():raise
                reason='unsupported_obstruction_element_'+str(exc.args[0])
            else:
                if env and all(len(x)<=limits['max_assembly_heavy_atoms'] for x,_ in env.values()):
                    refs.append(r);reason='complete_reference'
                else:reason='assembly_resource_limit'
        checks.append(dict(pdb=pdb,chain=chain,instance=identity,reason=reason))
    write_jsonl(OUT/'self_reference_quality.jsonl',checks); freeze(EXP/'complete_references.json',refs)
    uids=sorted({r['uniprot_id'] for r in refs})
    with ThreadPoolExecutor(max_workers=3) as work:
        deposits=dict(zip(uids,work.map(lambda uid:sorted(idx.api.search_accession(RES/'accessions',uid)),uids)))
    ids={p for members in deposits.values() for p in members};entries.update(census.entry_metadata(RES/'metadata',ids))
    occupied=set(load(EXP/'exclusion_registry.json')['PDB']); rows={}; sites=defaultdict(set)
    with patch.object(idx.parent.motion,'TAXA',idx.parent.motion.TAXA|set(CROPS)):
        for r in refs:
            _,h,_,hc,ccd=unit(r); uid=r['uniprot_id']
            ent,=[p for p in entries[h]['polymer_entities'] if hc in p['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            seq=idx.parent.base.bank.sequence(ent); chem=''.join(ent['entity_poly']['pdbx_seq_one_letter_code'].split())
            for a in deposits[uid]:
                if a==h or a in occupied or a not in entries:continue
                e=entries[a]; resolution=e['rcsb_entry_info']['resolution_combined'] or []
                if not resolution or not 0<min(resolution)<=2.5:continue
                entities=[p for p in e['polymer_entities'] or [] if p['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                if not entities or not all(idx.parent.motion.in_scope(p) for p in entities):continue
                present=ccd in {p['pdbx_entity_nonpoly']['comp_id'] for p in e['nonpolymer_entities'] or []}
                for p in entities:
                    ident=p['rcsb_polymer_entity_container_identifiers']
                    if uid not in (ident['uniprot_ids'] or []) or idx.parent.base.bank.sequence(p)!=seq or ''.join(p['entity_poly']['pdbx_seq_one_letter_code'].split())!=chem:continue
                    for ac in ident['auth_asym_ids']:
                        spec=(a,h,ac,hc,ccd)
                        if spec in used:continue
                        k=idx.source.digest('|'.join(spec));sites[k].add(source.instance(r['ligand_instance']))
                        rows[k]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=ccd,uniprot_id=uid,cohort=NAME,
                            physical_sampling_sha256=k,present_in_comparison_entry=present)
        sample=[dict(rows[k],source_instances=[list(i) for i in sorted(sites[k])]) for k in sorted(rows)]
        freeze(EXP/'source_sample.json',sample)
        summary=dict(reference_instances=len(unique),clean_references=len(refs),passing_accessions=len(uids),source_deposits=len(ids),selected_specs=len(sample),
            unordered_PDB_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in sample}),shared_CCD_specs=sum(r['present_in_comparison_entry'] for r in sample),
            self_check_reasons=dict(Counter(r['reason'] for r in checks)))
        dump(OUT/'selection.json',summary);print('ALL_REFERENCE_STATES',summary,flush=True)
        census.family_and_geometry(EXP,OUT,RES,entries,origin,lambda r,site:source.instance(site) in set(map(tuple,r['source_instances'])))
    print(NAME,load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
