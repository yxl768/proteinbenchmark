"""Measure the previously frozen remainder of the near-complete construct census."""
from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import strict_near_complete_20261121 as parent
from evaluation import strict_rcsb_census_20261121 as census
from evaluation.pocket_family_blind_20261115 import freeze


NAME = 'strict_near_remainder_20261121'


def run():
    exp, out, res = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
    names = ('eligible_pool.json', 'source_sample.json', 'selection_protocol.json')
    receipt = {n: sha256(parent.EXP / n) for n in names}
    origin = load(parent.EXP / 'selection_protocol.json')['source']
    census.register(exp, origin, dict(parent_files_sha256=receipt, implementation_sha256=sha256(__file__),
        selection='All remaining originally nominated sites. Use the same chains and ligand and all previous local quality, family and geometry rules.'))
    pool, previous = (load(parent.EXP / n) for n in names[:2])
    done = {r['physical_sampling_sha256'] for r in previous}
    todo = [r for r in pool if r['physical_sampling_sha256'] not in done]
    assert len({r['physical_sampling_sha256'] for r in pool}) == len(pool) == len(previous) + len(todo)
    assert len(todo) == load(parent.OUT / 'selection.json')['remaining']
    freeze(exp / 'source_sample.json', todo)
    dump(out / 'selection.json', dict(eligible_pool=len(pool), previously_selected=len(previous), selected_specs=len(todo), remaining=0))
    ids = {r[state] for r in todo for state in ('apo', 'holo')}
    entries = census.entry_metadata(parent.RES / 'metadata', ids)
    census.family_and_geometry(exp, out, res, entries, origin)
    print(NAME, load(out / 'summary.json'), flush=True)


if __name__ == '__main__':
    run()
