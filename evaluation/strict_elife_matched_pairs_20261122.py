"""Rescreen the deposited apo/holo pairs in Wankowicz et al. supplementary file 2."""
import csv
from collections import defaultdict
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, load, sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation import strict_public_pairs_20261122 as public
from evaluation.md_reaudit_pockets_20261114 import fetch


NAME='strict_elife_matched_pairs_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ARTICLE='https://api.elifesciences.org/articles/74114'
ORIGIN='Wankowicz et al., deposited high-resolution matched apo/holo pairs, supplementary file 2'


def author_pairs(study, res):
    api=res/'elife-74114.json'
    fetch(ARTICLE,api)
    table,=[v for v in load(api)['additionalFiles'] if v['id']=='supp2']
    url=table['uri']
    assert url=='https://cdn.elifesciences.org/articles/74114/elife-74114-supp2-v2.csv'
    path=res/'elife-74114-supp2-v2.csv'
    fetch(url,path)
    groups=defaultdict(list)
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.reader(stream))
    assert rows[-1][0:7:3]==['Apo','Holo','Ligand'] and len(rows[-1])==14
    data=rows[:-1]
    literal={(r[0],r[3].removeprefix('_'),r[6]) for r in data}
    normalized=[]
    for line,row in enumerate(data,1):
        assert len(row)==14
        a,b,ligand=row[0],row[3],row[6]
        raw=b
        b=b.removeprefix('_')
        numeric=re.fullmatch(r'([1-9])\.00E\+([0-9]{2})',b)
        if numeric:
            b='e'.join(numeric.groups())
            assert (a,b,ligand) in literal
        assert all(re.fullmatch(r'[0-9][a-zA-Z0-9]{3}',p) for p in (a,b)),(line,a,b)
        if raw!=b:
            normalized.append(dict(source_line=line,holo_as_published=raw,holo=b,apo=a,ligand=ligand))
        groups[a.upper(),None,b.upper(),None].append(dict(source_line=line,author_ligand=ligand))
    freeze(EXP/'supplement_import.json',dict(source_rows=len(data),unique_directed_pairs=len(groups),adjusted_ids=normalized,
        resolution_source='Use the current deposited RCSB resolution for every pair.'))
    assert sum(map(len,groups.values()))==len(data)
    return groups,{p.name:sha256(p) for p in (path,api,EXP/'supplement_import.json')}


def run():
    register=public.census.register
    def record(exp,origin,settings):
        return register(exp,origin,dict(settings,cohort_implementation=sha256(__file__),design=(
            'All physical pairs in supplementary file 2, in original free/bound order. Source columns 1 and 4 identify the deposited entries. '
            'Use the original-coordinate RCSB entries and the pre-existing ordinary nutrient, carbohydrate and metabolic selection in both states. '
            'Enumerate all new bound-specific nonbuffer ligand identities and chain copies. The author ligand and paired X-ray quality are source metadata only. '
            'The original chemical-identity, historical exclusion, sequence, domain, assembly, atom completeness, aperture, volume and sensitivity rules remain locked.')))
    with patch.dict(public.STUDIES,{'matched':(NAME,ORIGIN,'https://doi.org/10.7554/eLife.74114')}), \
            patch.object(public,'source_pairs',author_pairs),patch.object(public.census,'register',record):
        public.run('matched')


if __name__=='__main__':run()
