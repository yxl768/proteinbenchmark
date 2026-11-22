"""Check ligand pockets in metabolic complexes withheld from all new interface questions."""
from collections import Counter
import inspect
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation import strict_public_pairs_20261122 as source
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_unexposed_complex_sites_20261122'
EXP,OUT=(ROOT/d/NAME for d in ('experiments','review'))
MET=ROOT/'review/native_metabolic_common_20261122'


def run():
    physical=MET/'pair_geometry.jsonl';tasks=MET/'observed_contact_questions.jsonl'
    pairs=read_jsonl(physical);questions=read_jsonl(tasks)
    exposed={q['group'] for q in questions}
    eligible=[r for r in pairs if r['system'] not in exposed]
    accessions={v for r in eligible for v in r['system'].removeprefix('native_').split('_')}
    frozen={}
    for r in eligible:
        for a,b in [(r['A'],r['B']),(r['B'],r['A'])]:
            frozen[a,None,b,None]=[r['system']]
    pre=dict(physical=sha256(physical),tasks=sha256(tasks),initial_pairs=len(pairs),excluded_question_systems=sorted(exposed),
        retained_physical=len(eligible),retained_directed=len(frozen),registered_accessions=sorted(accessions),
        implementation=sha256(__file__),selection='Withhold the entirety of every system used to write new four-chain interface questions, including shared structures. Take all other pre-registered natural metabolic complexes and both reference directions. Test each nonbuffer single-CCD ligand specific to one state at every available chain, applying the same deposited protein constructs, partner and target family gates and complete fixed-site geometric criteria as the published-pair screen. Prior full-backbone exclusions do not determine local all-heavy-atom completeness.')
    freeze(EXP/'cohort.json',pre)
    def allowed(t):
        ids=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        return len(ids)==1 and ids[0] in accessions and bool(t['rcsb_entity_source_organism'])
    def make_pairs(study,res):return frozen,{'cohort.json':sha256(EXP/'cohort.json')}
    body=inspect.getsource(source.run)
    left=body.index('    def allowed(t):');right=body.index('    def chem(t):',left)
    body=body[:left]+'    allowed=selected_protein\n'+body[right:]
    earlier=['strict_cazyme_pairs_20261122','strict_d3pm_archive_20261122','strict_sugar_siblings_20261122']
    original='old_files=[ROOT'
    assert body.count(original)==1
    body=body.replace(original,'cohort_names=tuple(cohort_names)+tuple(extra_history)\n    '+original)
    desc='All author-listed pairs irrespective of motion magnitude or model output.'
    assert body.count(desc)==1
    body=body.replace(desc,'Both directions of every new registered metabolic complex with its entire system withheld from interface questions.')
    desc='Limit atom processing to the registered ordinary metabolic, nutrient-binding and carbohydrate-processing proteins.'
    body=body.replace(desc,'Source identity is checked against the registered metabolic accessions of both partners.')
    ns=dict(source.__dict__,source_pairs=make_pairs,selected_protein=allowed,extra_history=earlier,
        STUDIES={'metabolic':(NAME,'Unexposed natural metabolic partner structures','https://www.rcsb.org/')})
    exec(compile(body,'<unchanged pocket assay on unexposed registered complexes>','exec'),ns);ns['run']('metabolic')
    print('UNEXPOSED_COMPLEX',pre['retained_physical'],len(frozen),load(OUT/'selection.json'),load(OUT/'summary.json')['admitted_strict_sites'])


if __name__=='__main__':run()
