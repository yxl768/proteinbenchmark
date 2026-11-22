"""Enumerate every remaining experimental construct and ligand of the two family-isolated MOAD enzymes."""
from unittest.mock import patch

from conformation_grounding.io import ROOT,load,sha256
from evaluation import strict_food_lipases_20261122 as screen
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_moad_site_siblings_20261122'
PARENT='strict_moad_ligand_sites_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    parent=ROOT/'experiments'/PARENT/'ecod_qualified_candidates.json'
    entries=load(parent)
    seeds={k:min(v['holo'] for v in entries if v['uniprot_id']==k) for k in {v['uniprot_id'] for v in entries}}
    assert len(seeds)==2
    register=screen.census.register
    extra=[]
    for cohort in load(ROOT/'experiments'/PARENT/'selection_protocol.json')['selection']['previous']:
        parts=cohort.split('/')
        if len(parts)==3 and parts[0]=='experiments' and parts[2]=='source_sample.json':
            if parts[1] not in (*screen.evidence.COHORTS,*screen.evidence.FORMAL_RECOVERIES):extra.append(parts[1])
    extra.append(PARENT)
    freeze(EXP/'family_basis.json',dict(qualified_sha256=sha256(parent),accessions=sorted(seeds),
        scope='All accessions admitted by the exact-construct and historical-family checks on the author family lists, prior to evaluating paired geometric outcomes.'))
    def record(exp,origin,settings):
        return register(exp,origin,dict(settings,cohort_implementation=sha256(__file__),qualified_source=sha256(parent),
            selection='All deposited siblings of both family-isolated enzyme accessions in the Clark, Orban and Carlson sample. All directions, chain copies and nonbuffer ligands, including common ligands. Exclude every previous direction/chain/CCD, require identical full chemistry, family isolation, and apply all existing atom completeness, aperture, assembly volume and accessibility sensitivity tests.'))
    with patch.multiple(screen,NAME=NAME,EXP=EXP,OUT=OUT,RES=RES,SEEDS={p:k for k,p in seeds.items()},
            SOURCE='Complete current deposited siblings of the two independently classified small-molecule metabolic enzymes in the Clark et al. study'), \
            patch.object(screen.evidence,'FORMAL_RECOVERIES',(*screen.evidence.FORMAL_RECOVERIES,*extra)), \
            patch.object(screen.census,'register',record):
        screen.run()


if __name__=='__main__':run()
