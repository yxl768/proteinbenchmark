"""Resume the registered ligand-copy screen with the pinned geometry driver."""
from conformation_grounding.io import load, sha256
from evaluation import strict_remaining_ligand_copies_20261121 as cohort
from evaluation.pocket_family_blind_20261115 import freeze


def run():
    source = cohort.EXP
    run_dir = source / 'geometry_run'
    plan = load(source / 'selection_protocol.json')
    parent_file = cohort.first.EXP / 'selection_protocol.json'
    assert sha256(parent_file) == plan['previous_registration_sha256']
    assert sha256(cohort.__file__) == plan['implementation_sha256']
    parent = load(parent_file)
    engine = cohort.first.base.measure
    assert sha256(engine.__file__) == parent['implementation_sha256']
    assert plan['explicit_site_kernel_sha256'] == parent['explicit_site_kernel_sha256'] == sha256(engine.fixed.__file__)
    assert plan['classifier_sha256'] == parent['classifier_sha256'] == sha256(engine.fixed.original.__file__)
    amendment = dict(original_registration_sha256=sha256(source / 'selection_protocol.json'),
                     parent_registration_sha256=sha256(parent_file),
                     discovery_driver_sha256=sha256(cohort.__file__), geometry_driver_sha256=sha256(engine.__file__),
                     reason='The original registration stored the discovery script digest under the geometry driver key. The guard stopped before site nomination. Use the geometry driver already pinned by the parent registration; retain the discovery digest separately.',
                     qualified_candidates_sha256=sha256(source / 'ecod_qualified_candidates.json'),
                     source_sample_sha256=sha256(source / 'source_sample.json'),
                     protocol_sha256=sha256(source / 'protocol.json'))
    freeze(source / 'geometry_amendment.json', amendment)
    corrected = dict(plan, discovery_driver_sha256=plan['implementation_sha256'],
                     implementation_sha256=parent['implementation_sha256'],
                     amendment_sha256=sha256(source / 'geometry_amendment.json'))
    freeze(run_dir / 'selection_protocol.json', corrected)
    for name in ('protocol.json', 'ecod_qualified_candidates.json', 'source_sample.json'):
        freeze(run_dir / name, load(source / name))
        assert sha256(source / name) == sha256(run_dir / name)
    engine.EXP, engine.OUT = run_dir, cohort.OUT
    engine.measure()
    for name in ('admitted_cases.json', 'fixed_site_candidates.json', 'raw_inputs.lock.json'):
        freeze(source / name, load(run_dir / name))
    result = load(cohort.OUT / 'summary.json')
    assert result['complete'] and result['qualified_parents'] == len(load(source / 'ecod_qualified_candidates.json'))


if __name__ == '__main__':
    run()
