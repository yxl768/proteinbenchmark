"""Exhaust current exact constructs of both newly validated shared-ligand reference instances."""
import inspect
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import strict_homolog_reference_states_20261122 as prior
from evaluation import strict_new_reference_siblings_20261121 as original
from evaluation import strict_public_pairs_20261122 as public
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_homolog_clean_siblings_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PARENT='strict_shared_ligand_homologs_20261122'


def run():
    parent=ROOT/'experiments'/PARENT;quality=ROOT/'review'/PARENT/'reference_quality.jsonl'
    clean={(r['pdb'],r['chain'],tuple(r['instance'])) for r in read_jsonl(quality) if r['reason']=='complete_reference'}
    assert len(clean)==2
    roots=[*public.evidence.COHORTS,*public.evidence.FORMAL_RECOVERIES,'strict_food_lipases_20261122','strict_gate_carriers_20261122',
        'strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122','strict_sugar_siblings_20261122','strict_unexposed_complex_sites_20261122',
        'strict_compatible_solutes_20261122',*prior.PARENTS,prior.NAME,PARENT]
    candidates=load(parent/'fixed_site_candidates.json')
    ref={r['uniprot_id'] for r in candidates if (r['holo'],r['holo_chain'],original.earlier.source.instance(r['ligand_instance'])) in clean}
    assert ref=={'P38636','P35670'}
    taxa=set.intersection(*(set(load(ROOT/'experiments'/n/'homolog_rule.json')['taxa']) for n in prior.PARENTS))
    def allowed(t):
        source={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}
        u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        return bool(source and source<=taxa and len(u)==1 and u[0] in ref)
    freeze(EXP/'inputs.json',dict(implementation=sha256(__file__),upstream=sha256(original.__file__),parent=sha256(parent/'fixed_site_candidates.json'),quality=sha256(quality),
        design='Use every current sibling of each of the two atom-complete shared-CCD references irrespective of which ligands it contains. Require the same source protein, full chemical construct and family criteria. Remove every previously registered directed chain/CCD.'))
    fn=inspect.getsource(original.run)
    l=fn.index('    roots =');r=fn.index('    inputs =',l);fn=fn[:l]+'    roots=predecessors\n'+fn[r:]
    l=fn.index('    previous_refs=');r=fn.index('    entries={}',l);fn=fn[:l]+fn[r:]
    src='if key not in previous_refs:refs.setdefault(key,r)';assert fn.count(src)==1
    fn=fn.replace(src,'if key in selected_quality_refs:refs.setdefault(key,r)')
    l=fn.index('    known_taxa=');r=fn.index('    with patch.object',l);fn=fn[:l]+'    allowed=verified_scope;all_taxa=cohort_taxa;rows={};sites=defaultdict(set)\n'+fn[r:]
    src='if not partners or not all(allowed(p) for p in partners):continue'
    assert fn.count(src)==1;fn=fn.replace(src,"if len(partners)!=1 or not all(allowed(p) for p in partners) or not any(x['method']=='X-RAY DIFFRACTION' for x in e['exptl']):continue")
    env=dict(original.__dict__,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,__file__=__file__,PARENTS=(PARENT,),predecessors=roots,selected_quality_refs=clean,verified_scope=allowed,cohort_taxa=taxa)
    exec(compile(fn,'<two validated sites across all other depositions>','exec'),env);env['run']()


if __name__=='__main__':run()
