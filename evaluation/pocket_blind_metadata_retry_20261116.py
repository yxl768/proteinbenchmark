"""Resolve only prior network failures; preserve the 20261115 frozen results."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry

OLD_EXP = ROOT / 'experiments/pocket_family_blind_20261115'
OLD_OUT = ROOT / 'review/pocket_family_blind_20261115'
OLD_RES = ROOT / 'resources/pocket_family_blind_20261115'
EXP = ROOT / 'experiments/pocket_blind_metadata_retry_20261116'
OUT = ROOT / 'review/pocket_blind_metadata_retry_20261116'
RES = ROOT / 'resources/pocket_blind_metadata_retry_20261116'


def main():
    original = load(OLD_EXP / 'protocol.json')
    unresolved = {r['candidate_id'] for r in read_jsonl(OLD_OUT / 'family_audit.jsonl')
                  if r['status'] == 'domain_metadata_unresolved'}
    specs = [r for r in load(OLD_EXP / 'candidates.json') if r['physical_sampling_sha256'] in unresolved]
    assert len(specs) == 5 and all(r['family_prescreen'] == 'eligible_metadata' for r in specs)
    family.freeze(EXP / 'candidates.json', specs)
    registry = load(OLD_EXP / 'exclusion_registry.json')
    family.freeze(EXP / 'exclusion_registry.json', registry)
    protocol = dict(date='2026-11-16', source='Only five domain_metadata_unresolved rows in the frozen 20261115 family audit.',
        parent_protocol_sha256=sha256(OLD_EXP / 'protocol.json'),
        parent_audit_sha256=sha256(OLD_OUT / 'family_audit.jsonl'),
        sequence_exclusion='These five already passed the parent exact-sequence and MMseqs exclusion checks; no thresholds or sequence set changed.',
        change='Retry four failed PDBe downloads with normal TLS verification; no family-label, geometry, or model-based selection changes.',
        strict_screen_sha256=original['strict_screen_sha256'], resource_limits=original['resource_limits'],
        outputs_seen='Native diagnostic outputs available; no pocket model outputs exist for this pool. This is a metadata-repair addendum, not a new independent pool.',
        script_sha256=sha256(__file__))
    family.freeze(EXP / 'protocol.json', protocol)
    family.RES = RES
    ids = sorted({r[k] for r in specs for k in ('apo', 'holo')})
    for pdb in ids:
        for name in (pdb + '.json', pdb + '.source.json'):
            src, dst = OLD_RES / 'mappings' / name, RES / 'mappings' / name
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    assert dst.read_bytes() == src.read_bytes()
                else:
                    shutil.copyfile(src, dst)

    def get(pdb):
        try:
            return pdb, family.mappings(pdb), None
        except Exception as exc:
            return pdb, None, repr(exc)

    metadata, errors = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pdb, value, error in pool.map(get, ids):
            if error:
                errors[pdb] = error
            else:
                metadata[pdb] = value
            print('RETRY_METADATA', pdb, 'OK' if error is None else error, flush=True)
    audit, eligible = [], []
    for spec in specs:
        row = dict(candidate_id=spec['physical_sampling_sha256'], apo=spec['apo'], holo=spec['holo'])
        if any(p not in metadata for p in (spec['apo'], spec['holo'])):
            row['status'] = 'domain_metadata_unresolved'
        else:
            sets, pfams = [], []
            for pdb, chain in [(spec['apo'], spec['apo_chain']), (spec['holo'], spec['holo_chain'])]:
                d = metadata[pdb]
                sets.append({key for key, value in d.get('CATH', {}).items()
                             if any(m.get('chain_id') == chain for m in value['mappings'])})
                pfams.append({key for key, value in d.get('Pfam', {}).items()
                              if any(m.get('chain_id') == chain for m in value['mappings'])})
            row.update(CATH_by_state=[sorted(x) for x in sets], Pfam_by_state=[sorted(x) for x in pfams])
            if not all(sets) or sets[0] != sets[1]:
                row['status'] = 'CATH_missing_or_discordant'
            elif set.union(*sets) & set(registry['CATH']):
                row['status'] = 'prior_benchmark_CATH'
            elif set.union(*pfams) & set(registry['Pfam']):
                row['status'] = 'prior_benchmark_Pfam_from_PDBe'
            else:
                row['status'] = 'family_isolated_candidate'
                eligible.append(dict(spec, conservative_family='CATH:' + ','.join(sorted(sets[0]))))
        audit.append(row)
    write_jsonl(OUT / 'family_audit.jsonl', audit)
    family.freeze(EXP / 'family_isolated_candidates.json', eligible)
    dump(OUT / 'family_summary.json', dict(candidates=len(specs), status_counts=dict(Counter(r['status'] for r in audit)), metadata_errors=errors))
    family.EXP = geometry.EXP = EXP
    family.OUT = geometry.OUT = OUT
    geometry.qualify()
    results = [geometry.compute(spec) for spec in load(EXP / 'qualified_candidates.json')]
    rows = [r['row'] for r in results]
    measurements = [dict(m, candidate_id=r['row']['candidate']['physical_sampling_sha256'])
                    for r in results for m in r['measurements']]
    write_jsonl(OUT / 'geometry_cases.jsonl', rows)
    write_jsonl(OUT / 'geometry_sensitivity.jsonl', measurements)
    summary = dict(metadata_candidates=5, metadata_status_counts=dict(Counter(r['status'] for r in audit)),
                   unresolved_entries=errors, qualified_geometry_specs=len(rows),
                   strict_positive_specs=sum(r['classification'] != 'evidence_insufficient' for r in rows),
                   sensitivity_measurements=len(measurements), model_generations=0,
                   reasons=dict(Counter(r.get('reason', 'measured') for r in rows)),
                   prior_frozen_files_modified=False, strict_thresholds_unchanged=True)
    dump(OUT / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
