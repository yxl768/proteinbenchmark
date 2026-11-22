"""Resolve unavailable PDBe records before counting failures from the new discovery cohorts."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation.strict_crop_constructs_20261121 import CROPS
from evaluation.strict_complete_sites_20261121 import census, idx
from evaluation.pocket_family_blind_20261115 import freeze


NAME='strict_source_recovery_20261121'
EXP,OUT,RES=(ROOT/k/NAME for k in ('experiments','review','resources'))
PARENTS=('strict_near_complete_20261121','strict_crop_constructs_20261121')


def mappings(pdb):
    path=RES/'mappings'/(pdb+'.json'); receipt=path.with_suffix('.source.json')
    if not path.exists():
        url='https://www.ebi.ac.uk/pdbe/api/mappings/'+pdb.lower()
        data=idx.api.fetch_json(url,{})
        assert pdb.lower() in data
        freeze(path,data);freeze(receipt,dict(url=url,sha256=sha256(path)))
    assert sha256(path)==load(receipt)['sha256']
    return load(path)[pdb.lower()]


def run():
    paths=[];entries={}; spec={}
    for name in PARENTS:
        parent=ROOT/'experiments'/name; audit=ROOT/'review'/name/'family_audit.jsonl'
        failed={r['candidate_id'] for r in read_jsonl(audit) if r['status']=='domain_metadata_unresolved'}
        paths.extend([audit,parent/'source_sample.json',parent/'original_entries.json'])
        entries.update(load(parent/'original_entries.json'))
        spec.update((r['physical_sampling_sha256'],dict(r,source_cohort=name)) for r in load(parent/'source_sample.json') if r['physical_sampling_sha256'] in failed)
    title='Original specimens with transient domain-service failures; identical inputs and scientific rules'
    census.register(EXP,title,dict(science_source_hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},
        implementation_sha256=sha256(__file__),selection='Every row marked domain_metadata_unresolved in the listed completed cohorts. Recover all PDBe mappings with checksum and retry transport, then apply the unchanged family, partner and fixed-site protocol.'))
    sample=[spec[k] for k in sorted(spec)];freeze(EXP/'source_sample.json',sample)
    ids=sorted({r[k] for r in sample for k in ('apo','holo')})
    with ThreadPoolExecutor(max_workers=3) as work:list(work.map(mappings,ids))
    entries={p:entries[p] for p in ids}; dump(OUT/'selection.json',dict(selected_specs=len(sample),retry_of_prior_selected_specs=len(sample),new_selections=0,
        resolved_entries=len(ids),mapping_sha256={p:sha256(RES/'mappings'/(p+'.json')) for p in ids}))
    with patch.object(idx.parent.base.family,'mappings',mappings),patch.object(idx.parent.motion,'TAXA',idx.parent.motion.TAXA|set(CROPS)):
        census.family_and_geometry(EXP,OUT,RES,entries,title)
    assert load(OUT/'family_summary.json')['metadata_errors']=={}
    print('RECOVERED',len(ids),len(sample),load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
