"""Paired uncertainty across the fifty registered simulation proteins and their matched model answers."""
from collections import Counter

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256


def run():
    folder = ROOT / 'review/atlas_contact_qa_20261121'
    result = load(folder / 'latest_verified.json')
    group_file = ROOT / 'review/atlas_family_panel_20261121/group_audit.json'
    groups = load(group_file)['groups']
    assert result['complete'] and result['responses'] == 150 and len(groups) == 50
    rows_file = ROOT / result['rows']
    assert sha256(rows_file) == result['rows_sha256']
    rows = read_jsonl(rows_file)
    proteins = sorted(g[0] for g in groups.values() if len(g) == 1)
    conditions = ('coordinates', 'distances', 'sequence')
    by = {(r['protein'], r['condition']): r for r in rows}
    assert len(by) == 150 and len(proteins) == 50
    for protein in proteins:
        triplet = [by[protein, c] for c in conditions]
        assert len({r['question_id'] for r in triplet}) == 1
        assert all(r['options'] == triplet[0]['options'] for r in triplet)
        assert triplet[0]['correct_letter'] == triplet[1]['correct_letter']
        assert triplet[2]['truth'] == 'insufficient_evidence'
    indices = np.random.default_rng(20261121).integers(0, len(proteins), (5000, len(proteins)))

    def estimate(values):
        lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
        return dict(mean=float(values.mean()), CI95=[float(lo), float(hi)])

    scores = {c: np.array([by[p, c]['free_correct'] for p in proteins], dtype=int) for c in conditions}
    paired = Counter((int(a), int(b)) for a, b in zip(scores['coordinates'], scores['distances']))
    result = dict(job=result['job'], response_scores_sha256=sha256(rows_file), group_audit_sha256=sha256(group_file),
                  independent_groups=50, bootstrap_replicates=5000, bootstrap_seed=20261121,
                  condition_rates={c: estimate(s) for c, s in scores.items()},
                  distances_minus_coordinates=estimate(scores['distances'] - scores['coordinates']),
                  both_correct=paired[1, 1], coordinates_only=paired[1, 0], distances_only=paired[0, 1], neither=paired[0, 0],
                  seq_scoring='Correct abstention on the matched sequence, not a contact-class score.')
    dump(folder / 'paired_group_results.json', result)
    print(result['condition_rates'], result['distances_minus_coordinates'])


if __name__ == '__main__':
    run()
