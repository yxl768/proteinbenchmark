"""Reproduce reference-only input QC for the three metadata-repaired candidates."""
from collections import Counter

from conformation_grounding.io import ROOT, load, dump, sha256, write_jsonl
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation.pocket_family_blind_20261115 import freeze


def main():
    exp = ROOT / 'experiments/pocket_blind_metadata_retry_20261116'
    out = ROOT / 'review/pocket_blind_metadata_retry_20261116'
    candidates = load(exp / 'qualified_candidates.json')
    freeze(exp / 'reference_qc_protocol.json', dict(date='2026-11-16',
        source_candidates_sha256=sha256(exp / 'qualified_candidates.json'),
        selection='All three newly metadata-qualified reference sites; preflight of each reference with itself checks input suitability only. Never a natural pair or QA example.',
        pass_condition='All original preflight checks before aperture pass; self aperture fails the unchanged minimum difference.',
        strict_scorer_sha256=sha256(ROOT / 'evaluation/crossfamily_pockets_20261110.py')))
    rows = []
    for r in candidates:
        spec = dict(r, apo=r['holo'], apo_chain=r['holo_chain'])
        key = r['holo'] + '|' + r['holo_chain'] + '|' + r['ligand']
        try:
            check = original.preflight(spec, load(exp / 'protocol.json')['resource_limits'])
            row = dict(reference_key=key, passed=check.get('reason') == 'aperture_below_frozen_margin', reason=check.get('reason'))
        except Exception as exc:
            row = dict(reference_key=key, passed=False, reason=type(exc).__name__ + ':' + str(exc))
        rows.append(row)
    write_jsonl(out / 'reference_suitability.jsonl', rows)
    summary = dict(reference_specs=len(rows), qualified_reference_specs=sum(r['passed'] for r in rows),
                   reasons=dict(Counter(r['reason'] for r in rows)), self_pairs_are_quality_checks_only=True)
    dump(out / 'reference_summary.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
