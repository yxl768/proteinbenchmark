"""Enumerate exact experimental enzyme pairs beyond the author-nominated AHoJ sites."""
from copy import deepcopy
from functools import lru_cache
import json
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import strict_ahoj_enzyme_species_20261121 as species
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_enzyme_constructs_20261121'
EXP, OUT, RES = (ROOT/d/NAME for d in ('experiments','review','resources'))
ORIGIN = 'All previously unregistered exact diffraction constructs in the newly registered enzyme source species'


def run():
    green = species.ahoj.plants
    crop = green.crop
    census = crop.pl.census
    family = census.idx.parent.base.family
    previous = (*green.evidence.COHORTS, 'strict_cath_released_20261121','strict_released_siblings_20261121',
                'strict_cryptosite_curated_20261121',green.NAME,'strict_ahoj_curated_20261121','strict_ahoj_remainder_20261121',species.NAME)
    prior_files=[ROOT/'experiments'/n/'source_sample.json' for n in previous]
    source=species.EXP/'source_taxa.json'
    tax={int(n):' / '.join(v) for n,v in load(source)['taxa'].items()}
    freeze(EXP/'discovery_protocol.json',dict(source_sha256=sha256(source),registered_code=sha256(__file__),
        related_source_sha256=sha256(species.EXP/'discovery_protocol.json'), inherited_enumeration=sha256(crop.__file__),
        prior_source_files={p.relative_to(ROOT).as_posix():sha256(p) for p in prior_files},
        accepted_annotation=species.ANNOTATION, exclusion_annotation=green.EXCLUDE,
        selection='Enumerate every previously unregistered physical pair of <=2.5 Angstrom X-ray deposited constructs in the new organism list. Include both reference directions and all eligible ligand CCDs, without requiring a database apo/holo annotation. Retain identical canonical and chemical sequences, exact accession, compatible current and released CATH, Pfam, ECOD and sequence isolation of target and folded partners. Use the existing atom, assembly, aperture, access and volume tests with no model-dependent selection.'))
    raw_register,raw_entries,raw_measure=census.register,census.entry_metadata,census.family_and_geometry
    raw_map=family.mappings;clean={};release={};historic=set();decisions={}
    def register(folder,origin,selection):
        seen=raw_register(folder,ORIGIN,dict(discovery_protocol=sha256(EXP/'discovery_protocol.json'),taxonomy=tax and {str(k):v for k,v in tax.items()}))
        for f in prior_files:seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(f))
        return seen
    def metabolic(entity):
        desc=entity['rcsb_polymer_entity']['pdbx_description'] or ''
        ids={v['ncbi_taxonomy_id'] for v in entity['rcsb_entity_source_organism'] or []}
        return bool(ids and ids<=tax.keys() and re.search(species.ANNOTATION,desc,re.I) and not re.search(green.EXCLUDE,desc,re.I))
    @lru_cache(None)
    def annotated(p):
        doc=deepcopy(raw_map(p));cath=doc.setdefault('CATH',{});bad=[]
        path=family.RES/'mappings'/(p+'.json')
        assert sha256(path)==load(path.with_suffix('.source.json'))['sha256']
        for e in clean[p]['polymer_entities']:
            if e['entity_poly']['rcsb_entity_polymer_type']!='Protein':continue
            length=len(census.idx.parent.base.bank.sequence(e))
            for c in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                old={k for k,v in cath.items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==c for m in v['mappings'])}
                regs=release[p].get(c,[]);new={sf for _,sf,_ in regs}
                if (old and new and old!=new) or (old|new)&historic or any(y>length for _,_,interval in regs for _,y in interval):
                    bad.append(c);continue
                for domain,sf,interval in regs:
                    for x,y in interval:
                        cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=c,start={'residue_number':x},
                            end={'residue_number':y},domain=domain,source='CATH v4.4.0 SEQRES'))
        decisions[p]=dict(PDBe_sha256=sha256(path),release=release[p],excluded=bad)
        return doc,bad
    def entries(folder,ids):
        direct=raw_entries(folder,ids);assert set(direct)==ids
        registry=load(EXP/'exclusion_registry.json')
        domains,seen=green.siblings.domain_ranges(ids,set(registry['PDB']))
        release.update({p:domains[p] for p in ids});historic.update(seen|set(registry['CATH']))
        for p,e in direct.items():
            proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if proteins and all(map(metabolic,proteins)):clean[p]=e
        usable={p:e for p,e in clean.items() if not annotated(p)[1]}
        freeze(EXP/'released_mapping_audit.json',json.loads(json.dumps(decisions)))
        dump(OUT/'source_scope.json',dict(taxa=len(tax),domain_matched_entries=len(ids),metabolic_entries=len(clean),eligible_entries=len(usable)))
        return usable
    def measure(experiment,out,res,metadata,_origin):
        with patch.object(family,'mappings',lambda p:annotated(p)[0]):
            raw_measure(experiment,out,res,metadata,ORIGIN)
    with patch.multiple(crop,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,CROPS=tax), \
            patch.multiple(census,register=register,entry_metadata=entries,family_and_geometry=measure), \
            patch.object(census.idx.parent.motion,'in_scope',metabolic):
        crop.run()


if __name__=='__main__':
    run()
