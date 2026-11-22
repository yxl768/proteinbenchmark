"""Prepare fresh panels for every remaining domain-isolated contact candidate.

Produces evidence only. Human or AI review decisions are never auto-populated.
"""
from pathlib import Path

import numpy as np

from .io import ROOT, dump, load, read_jsonl, sha256, stamp
from .review import align_ca, render_panel


def main():
    out = ROOT / 'review/publication_candidate_20261025/visual'
    if out.exists():
        raise ValueError('Review preparation already exists; do not overwrite')
    audit = ROOT / 'review/domain_release_audit_v1/pair_audit.jsonl'
    selected = [r for r in read_jsonl(audit) if r['split'] == 'test_candidate'
                and not r['quarantine_cross_split_domain_component'] and r['both_states_annotated']]
    out.mkdir(parents=True)
    dump(out / 'selection.json', {'created_at_utc': stamp(), 'selection_source_sha256': sha256(audit),
         'rule': 'All remaining old test candidates with both-state domain annotation and no detected transitive exposure connection; no model score or label-based selection.',
         'members': [{k: r[k] for k in ('dataset_root', 'pair_id', 'domain_component_id')} for r in selected],
         'role': 'Evaluator-side visual diagnostics, not model evaluation or formal release authorization'})
    records = []
    for item in selected:
        root = ROOT / item['dataset_root']
        entry = next(r for r in read_jsonl(root / 'data_manifest/pilot_manifest.jsonl') if r['pair_id'] == item['pair_id'])
        normfile = root / 'structures/normalized' / (item['pair_id'] + '.json')
        if sha256(normfile) != entry['normalized_sha256']:
            raise ValueError('Normalized evidence changed')
        normalized = load(normfile)
        positions = normalized['positions']
        a = np.array([normalized['coordinates_A'][str(p)] for p in positions])
        b = np.array([normalized['coordinates_B'][str(p)] for p in positions])
        fitted, rmsd = align_ca(a, b)
        questions = [r for r in read_jsonl(root / 'labels_private/pilot_labels.jsonl') if r['pair_id'] == item['pair_id']]
        path = out / (item['pair_id'] + '.png')
        render_panel(entry, normalized, questions, path, rmsd, fitted)
        oldreview = load(root / 'review/pairs' / (item['pair_id'] + '.json'))
        records.append({'source_key': item['dataset_root'] + '::' + item['pair_id'],
                        'panel': path.relative_to(ROOT).as_posix(), 'panel_sha256': sha256(path),
                        'common_CA': len(positions), 'sequence_length': entry['sequence_length'],
                        'display_fitted_RMSD_angstrom': rmsd, 'warnings': oldreview['warnings'],
                        'normalized_sha256': sha256(normfile),
                        'source_pdb': [Path(entry['raw_' + s]).stem for s in ('A', 'B')],
                        'review_decision': None})
    dump(out / 'panel_inventory.json', records)
    dump(out / 'preparation.lock.json', {'script_sha256': sha256(__file__),
         'files': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})
    print({'panels': len(records), 'out': str(out)})


if __name__ == '__main__':
    main()
