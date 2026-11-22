"""All current experimental siblings of clean ligand sites in the two new homolog screens."""
import inspect
from unittest.mock import patch
from conformation_grounding.io import ROOT,load,sha256
from evaluation import strict_new_reference_siblings_20261121 as inherited
from evaluation import strict_public_pairs_20261122 as public
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_homolog_reference_states_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PARENTS=('strict_homolog_apertures_20261122','strict_metabolic_aperture_homologs_20261122')


def run():
    previous=(*public.evidence.COHORTS,*public.evidence.FORMAL_RECOVERIES,'strict_food_lipases_20261122','strict_gate_carriers_20261122',
        'strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122','strict_sugar_siblings_20261122','strict_unexposed_complex_sites_20261122',
        'strict_compatible_solutes_20261122',*PARENTS)
    original=inherited.earlier
    inputs={n:load(ROOT/'experiments'/n/'homolog_rule.json') for n in PARENTS}
    targets=set()
    for n in PARENTS:targets.update(load(ROOT/'review'/n/'homolog_census.json')['new_accessions'])
    all_taxa=set.intersection(*(set(v['taxa']) for v in inputs.values()))
    def allowed(t):
        tax={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}
        u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        return bool(tax and tax<=all_taxa and len(u)==1 and u[0] in targets)
    freeze(EXP/'selection_basis.json',dict(execution=sha256(__file__),upstream=sha256(inherited.__file__),parents={n:sha256(ROOT/'experiments'/n/'fixed_site_candidates.json') for n in PARENTS},
        preceding=[*previous],scope='Take all chemically comparable reference ligand instances in both newly screened homolog cohorts, keeping all earlier directed chain and ligand exclusions. Recheck reference-site atoms using its own coordinates and the historical environment check, then retrieve every deposited same-accession sibling, including states with the same bound CCD. Require a single protein entity, same complete chemical construct and source, high-quality X-ray, no historical family exposure and identical local geometric thresholds.'))
    body=inspect.getsource(inherited.run)
    pos=body.index('    roots =');end=body.index('    inputs =',pos)
    body=body[:pos]+'    roots=predecessors\n'+body[end:]
    pos=body.index('    known_taxa=');end=body.index('    with patch.object',pos)
    body=body[:pos]+'    allowed=validated_scope;all_taxa=selected_taxa;rows={};sites=defaultdict(set)\n'+body[end:]
    old='if not partners or not all(allowed(p) for p in partners):continue'
    new="if len(partners)!=1 or not all(allowed(p) for p in partners) or not any(v['method']=='X-RAY DIFFRACTION' for v in e['exptl']):continue"
    assert body.count(old)==1;body=body.replace(old,new)
    old="    previous_refs={(r['pdb'],r['chain'],tuple(r['instance'])) for r in read_jsonl(old_refs)}"
    new=old+"\n    for old in previous_checks:\n        previous_refs.update((r['pdb'],r['chain'],tuple(r['instance'])) for r in read_jsonl(old))"
    assert body.count(old)==1;body=body.replace(old,new)
    oldchecks=[ROOT/'review/strict_new_reference_siblings_20261121/self_reference_quality.jsonl']
    env=dict(inherited.__dict__,__file__=__file__,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,PARENTS=PARENTS,
        selected_taxa=all_taxa,validated_scope=allowed,predecessors=previous,previous_checks=oldchecks)
    exec(compile(body,'<clean new-homolog ligand reference with every experimental sibling>','exec'),env);env['run']()


if __name__=='__main__':run()
