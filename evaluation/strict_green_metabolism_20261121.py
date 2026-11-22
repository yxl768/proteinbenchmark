"""Test unexamined green-plant and algal metabolic proteins against frozen pocket criteria."""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import json
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import strict_crop_constructs_20261121 as crop
from evaluation import strict_reaudit_evidence_20261121 as evidence
from evaluation import strict_released_siblings_20261121 as siblings
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.strict_lab_metabolism_20261120 import NAMES

NAME = 'strict_green_metabolism_20261121'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
ORIGIN = 'RCSB green-plant lineage and PLINDER exact deposited constructs of ordinary plant and algal metabolism'
METABOLISM = NAMES + r'|amylase|synthase|isomerase|dehydrogenase|carbohydrate|lipid.transfer|fatty acid|chlorophyll|photosyst|light.harvesting|plastocyanin|ferredoxin|riboflavin|carotenoid|phosphoglycerate|rubisco|cytochrome b6|phytochrome|starch|tocopherol|cellulose|xylan'
EXCLUDE = r'toxin|virulen|viral|virus|resistance|secretion system|pathogen|ribosome.inactivat|ricin|abrin|agglutinin|defensin|lectin|venom|poison|allergen|insecticid|antimicrob|fungicid|pesticid|acetylcholinesterase|type [i12]+ rip'


def run():
    pl = crop.pl
    census = pl.census
    family = census.idx.parent.base.family
    tables = {t: sha256(pl.src.get_table(t)) for t in (pl.METADATA, pl.CHAINS)}
    query = dict(query=dict(type='group', logical_operator='and', nodes=[
        dict(type='terminal', service='text', parameters=dict(attribute=field, operator=op, value=value))
        for field, op, value in [('rcsb_entity_source_organism.taxonomy_lineage.id','in',['33090']),
                                 ('exptl.method','exact_match','X-RAY DIFFRACTION'),
                                 ('rcsb_entry_info.resolution_combined','less_or_equal',2.5)]]),
        return_type='polymer_entity', request_options=dict(return_all_hits=True))
    freeze(EXP/'source_query.json',query)
    # This is an immutable list of contemporary predecessor cohorts, never self-referential on replay.
    predecessors = (*evidence.COHORTS, 'strict_cath_released_20261121',
                    'strict_released_siblings_20261121','strict_cryptosite_curated_20261121')
    previous = [ROOT/'experiments'/n/'source_sample.json' for n in predecessors]
    excluded_species = set(crop.CROPS) | {3702, 4530}
    protocol = dict(RCSB_query_sha256=sha256(EXP/'source_query.json'), PLINDER_tables=tables,
        prior_registrations={p.relative_to(ROOT).as_posix():sha256(p) for p in previous},
        excluded_already_censused_plant_species=sorted(excluded_species), eligible_annotation=METABOLISM,
        exclusion_annotation=EXCLUDE, classifier_source=sha256(crop.__file__), implementation=sha256(__file__),
        CATH_release=siblings.recovered.release.OUT.relative_to(ROOT).as_posix()+'/summary.json',
        method='Search RCSB for every <=2.5 A X-ray polymer in Viridiplantae. Intersect with archived single-source PLINDER structures and require every deposited protein entity ID in the RCSB lineage result. Consider only new species and ordinary metabolic or photosynthetic proteins. For every previously unregistered physical pair enumerate both directions and every nonbuffer CCD, including common CCDs. Use exact canonical and chemical sequences, matching accessions and the original family, partner, atom, assembly, occupancy, local aperture, volume and direction tests. Use released CATH in addition to PDBe and exclude conflicting or historically seen experimental domain assignments. Public nomination precedes all geometry and model output.')
    freeze(EXP/'discovery_protocol.json',protocol)
    raw = RES/'RCSB_polymer_entities.json'
    if not raw.exists():
        address='https://search.rcsb.org/rcsbsearch/v2/query'
        result=census.idx.api.fetch_json(address,{'json':json.dumps(query,separators=(',',':'))})
        freeze(raw,result)
        freeze(raw.with_suffix('.source.json'),dict(url=address,query=query,sha256=sha256(raw)))
    receipt=load(raw.with_suffix('.source.json'))
    assert receipt['query']==query and receipt['sha256']==sha256(raw)
    data=load(raw)
    entities={r['identifier'].upper() for r in data['result_set']}
    assert len(entities)==data['total_count']
    plant_entries={eid.split('_')[0] for eid in entities}
    by_entry=defaultdict(set)
    for r in pl.batches(pl.CHAINS,['entry_pdb_id','chain_receptor_type','chain_entity_id']):
        pdb=r['entry_pdb_id'].upper()
        if pdb in plant_entries and r['chain_receptor_type']=='protein':
            by_entry[pdb].add(pdb+'_'+str(r['chain_entity_id']))
    deposits=set();taxa={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_source_organism_names']):
        pdb=r['entry_pdb_id'].upper()
        ids=r['entry_source_taxonomy_ids'] or []
        names=r['entry_source_organism_names'] or []
        if len(ids)!=1 or len(names)!=1 or ids[0] in excluded_species:continue
        if pdb in by_entry and by_entry[pdb]<=entities:
            deposits.add(pdb);taxa[ids[0]]=names[0]
    freeze(EXP/'source_taxa_and_entries.json',dict(taxa={str(k):v for k,v in sorted(taxa.items())},pdb=sorted(deposits)))
    normal_batches,register,measure,load_entries=pl.batches,census.register,census.family_and_geometry,census.entry_metadata
    old_mappings=family.mappings
    clean_entries={}; releases={}; exclusion_rows={}; seen_domains=set()
    def batches(table,cols):
        return (r for r in normal_batches(table,cols) if r['entry_pdb_id'].upper() in deposits)
    def register_more(folder,_origin,selection):
        seen=register(folder,ORIGIN,dict(discovery_protocol=sha256(EXP/'discovery_protocol.json'),
            frozen_taxa=sha256(EXP/'source_taxa_and_entries.json'), inherited_sampling_code=sha256(crop.__file__),
            release_receipts=load(siblings.recovered.release.OUT/'summary.json')['direct_release_sources']))
        for path in previous:seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(path))
        return seen
    def eligible_protein(entity):
        names=entity['rcsb_polymer_entity']['pdbx_description'] or ''
        ids={v['ncbi_taxonomy_id'] for v in entity.get('rcsb_entity_source_organism') or []}
        return bool(ids and ids<=taxa.keys() and re.search(METABOLISM,names,re.I) and not re.search(EXCLUDE,names,re.I))
    @lru_cache(None)
    def annotation(pdb):
        doc=deepcopy(old_mappings(pdb));cath=doc.setdefault('CATH',{})
        original=family.RES/'mappings'/(pdb+'.json')
        assert sha256(original)==load(original.with_suffix('.source.json'))['sha256']
        bad=[]
        for ent in clean_entries[pdb]['polymer_entities'] or []:
            if ent['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
            length=len(census.idx.parent.base.bank.sequence(ent))
            for chain in ent['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                orig={k for k,v in cath.items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==chain for m in v['mappings'])}
                assigned=releases[pdb].get(chain,[])
                new={sf for _,sf,_ in assigned}
                if (orig and new and orig!=new) or (orig|new)&seen_domains or any(b>length for _,_,segs in assigned for a,b in segs):
                    bad.append(chain);continue
                for dom,sf,segs in assigned:
                    for a,b in segs:
                        cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=chain,
                            start={'residue_number':a},end={'residue_number':b},domain=dom,source='CATH v4.4.0 SEQRES'))
        exclusion_rows[pdb]=dict(PDBe_sha256=sha256(original),CATH_release=releases[pdb],excluded_chains=sorted(bad))
        return doc,bad
    def entry_metadata(folder,ids):
        source=load_entries(folder,ids);assert set(source)==ids
        reg=load(EXP/'exclusion_registry.json')
        domains,seen=siblings.domain_ranges(ids,set(reg['PDB']))
        seen_domains.update(seen|set(reg['CATH']));releases.update({p:domains[p] for p in ids})
        for p,e in source.items():
            proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if proteins and all(p+'_'+t['rcsb_polymer_entity_container_identifiers']['entity_id'] in entities and eligible_protein(t) for t in proteins):
                clean_entries[p]=e
        kept={p:e for p,e in clean_entries.items() if not annotation(p)[1]}
        freeze(EXP/'release_decisions.json',json.loads(json.dumps(exclusion_rows)))
        freeze(EXP/'scope_audit.json',dict(rcsb_polymer_entities=len(entities),scope_PDB=len(deposits),archive_source_taxa=len(taxa),
            matched_ECOD_entry_request=len(ids),entries_in_eligible_metabolism=len(clean_entries),entries_after_release=len(kept)))
        return kept
    def qualify(exp,out,res,entries,_origin):
        with patch.object(family,'mappings',lambda p:annotation(p)[0]):
            measure(exp,out,res,entries,ORIGIN)
    with patch.multiple(crop,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,CROPS=taxa),patch.object(pl,'batches',batches), \
            patch.multiple(census,register=register_more,entry_metadata=entry_metadata,family_and_geometry=qualify), \
            patch.object(census.idx.parent.motion,'in_scope',eligible_protein):
        crop.run()
    result=load(OUT/'selection.json')
    dump(OUT/'source_summary.json',dict(scope=load(EXP/'scope_audit.json'),selected=result['selected_specs'],
        exact_distinct_pairs=result['physical_pairs'],selection_sha256=sha256(OUT/'selection.json')))
    print('GREEN_METABOLISM',load(OUT/'source_summary.json'),flush=True)


if __name__=='__main__':
    run()
