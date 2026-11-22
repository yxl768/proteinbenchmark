"""Finish every unmeasured family/pair in the two preregistered source pools."""
import sys

from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import strict_plinder_20261121 as plinder
from evaluation import strict_rcsb_census_20261121 as census
from evaluation.pocket_family_blind_20261115 import freeze


def run(source):
    base = {'rcsb': census, 'plinder': plinder}[source]
    name = base.NAME.replace('_20261121', '_remainder_20261121')
    exp, out, res = (ROOT / p / name for p in ('experiments', 'review', 'resources'))
    files = {n: sha256(base.EXP / n) for n in ('eligible_pool.json', 'source_sample.json', 'selection_protocol.json')}
    origin = load(base.EXP / 'selection_protocol.json')['source']
    census.register(exp, origin, dict(parent_files_sha256=files, selection='All remaining preregistered family/pair specifications with original ligand and chain nomination.', implementation_sha256=sha256(__file__)))
    pool, prior = (load(base.EXP / n) for n in ('eligible_pool.json','source_sample.json'))
    key = 'physical_sampling_sha256'
    used = {r[key] for r in prior}
    rows = [r for r in pool if r[key] not in used]
    assert len(rows) + len(prior) == len(pool) == len({r[key] for r in pool})
    freeze(exp / 'source_sample.json', rows)
    dump(out / 'selection.json', dict(eligible_pool=len(pool), previously_selected=len(prior), selected_specs=len(rows), remaining=0))
    entries = census.entry_metadata(res / 'metadata', {r[k] for r in rows for k in ('apo', 'holo')})
    published = (lambda r, s: s['label_asym_id'] in r['source_ligand_labels']) if source == 'plinder' else None
    census.family_and_geometry(exp, out, res, entries, origin, published)
    print(name,load(out/'summary.json'),flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
