"""Screen the author-defined unbound and bound sets within each deposited MOAD study family."""
import csv
from collections import defaultdict
from itertools import product
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, load, sha256
from evaluation import strict_public_pairs_20261122 as public
from evaluation.md_reaudit_pockets_20261114 import fetch
from evaluation.native_family_packet_20261115 import freeze


NAME='strict_moad_ligand_sites_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ORIGIN='Clark, Orban and Carlson, matched unbound and bound structures within the published LBSp families'
PMC='https://pmc-oa-opendata.s3.amazonaws.com/PMC7522209.1/'


def author_pairs(study,res):
    files=[res/('41598_2020_72906_MOESM'+str(i)+'_ESM.txt') for i in (2,3)]
    for p in files:
        fetch(PMC+p.name,p)
        assert sha256(p)==load(p.with_suffix('.txt.source.json'))['sha256']
    families=defaultdict(lambda:[set(),set()])
    with files[0].open(encoding='utf-8-sig',newline='') as f:
        records=csv.DictReader(f,delimiter='\t')
        for row in records:
            group=int(row['Family'])
            pdb=row['Pdb'].strip().upper()
            state=int(row['Type (0=Apo, 1=Holo)'])
            assert re.fullmatch(r'[0-9][A-Z0-9]{3}',pdb) and state in (0,1)
            assert pdb not in families[group][state]
            families[group][state].add(pdb)
    with files[1].open(encoding='utf-8-sig',newline='') as f:
        domain_rows={int(r['Family']) for r in csv.DictReader(f,delimiter='\t')}
    assert set(families)==domain_rows and len(families)==304
    pairs=defaultdict(list)
    for group,(apo,holo) in sorted(families.items()):
        assert apo.isdisjoint(holo) and 2<=len(apo)<=10 and 2<=len(holo)<=10
        for a,b in product(sorted(apo),sorted(holo)):
            pairs[a,None,b,None].append(group)
    associations=[sum(len(v[i]) for v in families.values()) for i in (0,1)]
    assert associations==[1082,1446]
    freeze(EXP/'supplement_import.json',dict(source_families=len(families),apo_memberships=associations[0],
        holo_memberships=associations[1],cross_products=sum(map(len,pairs.values())),distinct_directions=len(pairs)))
    return pairs,{p.name:sha256(p) for p in [*files,EXP/'supplement_import.json']}


def run():
    register=public.census.register
    prior=load(ROOT/'review/guide_reaudit_20261121/strict_screen_summary.json')['cohorts']
    extra=[n for n in prior if n not in {*public.evidence.COHORTS,*public.evidence.FORMAL_RECOVERIES,
        'strict_food_lipases_20261122','strict_gate_carriers_20261122',NAME}]
    if 'strict_elife_matched_pairs_20261122' not in extra:extra.append('strict_elife_matched_pairs_20261122')
    def record(exp,origin,settings):
        return register(exp,origin,dict(settings,cohort_implementation=sha256(__file__),design=(
            'Read state and family membership from supplementary table S1 and independently check family IDs against S2. '
            'Enumerate the Cartesian product of the two experimental state lists within each published family. Do not use any binding-site predictor scores, author membership or ligand occupancy as opening labels. '
            'Retain qualified basic metabolism, nutritional and carbohydrate proteins with identical deposited constructs, historical family isolation and the frozen geometry, access and completeness criteria in the shared assay.')))
    with patch.dict(public.STUDIES,{'moad':(NAME,ORIGIN,'https://doi.org/10.1038/s41598-020-72906-7')}), \
            patch.object(public,'source_pairs',author_pairs),patch.object(public.census,'register',record), \
            patch.object(public.evidence,'FORMAL_RECOVERIES',(*public.evidence.FORMAL_RECOVERIES,*extra)):
        public.run('moad')


if __name__=='__main__':run()
