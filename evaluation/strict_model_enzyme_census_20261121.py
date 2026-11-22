"""Apply the existing deposit census to additional model eukaryotes and metabolic enzymes."""
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import strict_associated_chemistry_20261121 as copies
from evaluation import strict_near_complete_20261121 as census
from evaluation import strict_named_conformations_20261121 as named
from evaluation.strict_lab_metabolism_20261120 import NAMES, EXCLUDE
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_model_enzyme_census_20261121'
EXP,OUT,RES=(ROOT/p/NAME for p in ('experiments','review','resources'))
EUK={'S. pombe','D. melanogaster','C. elegans','D. rerio','G. gallus'}
METABOLIC={'T. thermophilus','T. maritima','P. horikoshii','P. furiosus','A. fulgidus','M. jannaschii','A. aeolicus','B. subtilis'}


def run():
    roster_path=ROOT/'experiments/atlas_family_panel_20261121/eligible.json'
    known=load(roster_path);available={}
    cache=ROOT/'resources/strict_catalog_families_20261121/metadata'
    for path in cache.glob('*.json'):
        if path.name.endswith('.source.json'):continue
        assert sha256(path)==load(path.with_suffix('.source.json'))['sha256']
        available.update((e['rcsb_id'],e) for e in load(path)['data']['entries'] if e)
    scopes={};euk=set();lab=set()
    for r in known:
        code=r['organism']
        if code not in EUK|METABOLIC:continue
        pdb,chain=r['id'].split('_');entry=available[pdb.upper()]
        entity,=[e for e in entry['polymer_entities'] if chain in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
        assert census.idx.parent.base.bank.sequence(entity)==r['sequence']
        for source in entity['rcsb_entity_source_organism']:
            tax=source['ncbi_taxonomy_id'];scopes[str(tax)]=code
            (euk if code in EUK else lab).add(tax)
    assert not (euk&lab) and euk and lab
    freeze(EXP/'source_species.json',scopes)
    extra=[ROOT/'experiments'/n/'source_sample.json' for n in (*copies.PARENTS,copies.NAME,named.NAME)]
    new_origin='Exact deposited constructs from additional model eukaryotes and named laboratory metabolic enzymes'
    register,measure=census.census.register,census.census.family_and_geometry
    def register_extra(folder,_origin,selection):
        method=dict(selection)
        method['design']='Same least-95%-observed target, <=2.5 A resolution, complete chemistry, ligand-inventory, ECOD, partner and frozen geometry gates as the parent census. New scope is the RCSB-verified model species below. In laboratory bacterial and archaeal proteins require each protein entity to have an ordinary sugar, amino-acid or intermediary metabolic annotation. Nominate new physical PDB pairs only, round robin by accession and CCD within a shared ECOD signature, up to 64 per signature; save all eligible pairs.'
        method.update(source_species_sha256=sha256(EXP/'source_species.json'),taxon_roster_sha256=sha256(roster_path),
            added_source_code_sha256=sha256(__file__),metabolic_annotation_filter=NAMES,description_exclusions=EXCLUDE,
            new_exclusion_sources={p.relative_to(ROOT).as_posix():sha256(p) for p in extra})
        seen=register(folder,new_origin,method)
        for path in extra:seen.update(tuple(sorted((s['apo'],s['holo']))) for s in load(path))
        return seen
    def allowed(entity):
        taxa={t['ncbi_taxonomy_id'] for t in entity['rcsb_entity_source_organism'] or []}
        title=entity['rcsb_polymer_entity']['pdbx_description'] or ''
        if not taxa or not taxa<=euk|lab or re.search(EXCLUDE+'|acetylcholinesterase',title,re.I):return False
        return bool(taxa<=euk or taxa<=lab and re.search(NAMES,title,re.I))
    def measure_extra(exp,out,res,entries,origin):return measure(exp,out,res,entries,new_origin)
    with patch.multiple(census,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,CAP=64),patch.multiple(census.census,register=register_extra,family_and_geometry=measure_extra),\
         patch.object(census.idx.parent.motion.original,'TAXA',euk|lab),patch.multiple(census.idx.parent.motion,TAXA=euk|lab,in_scope=allowed):
        census.run()


if __name__=='__main__':run()
