"""Week-2 acceptance, protected-input checks, and a portable evidence bundle."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import platform
import re
import time
import unittest
import zipfile
from pathlib import Path

from .io import ROOT, dump, load, read_jsonl, sha256, stamp

OUT = ROOT / 'review/week2_20261025'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_manifest(manifest, base=ROOT):
    for name, digest in manifest.items():
        path = (base / name).resolve()
        require(path.is_relative_to(ROOT), 'Path outside workspace: ' + name)
        require(path.is_file() and sha256(path) == digest, 'Changed/missing evidence: ' + str(path))
    return len(manifest)


def snapshot():
    target = OUT / 'protected_before.sha256.json'
    require(not target.exists(), 'Week-2 protection snapshot already exists')
    protected = load(ROOT / 'review/week1_20261023/protected_inputs.sha256.json')
    protected.update(load(ROOT / 'review/week1_followup_closeout_20261023/verified_artifacts.sha256.json'))
    verify_manifest(protected)
    for directory in ('splits', 'configs', 'conformation_grounding', 'tests'):
        for path in (ROOT / directory).rglob('*'):
            if (path.is_file() and '__pycache__' not in path.parts
                    and 'week2' not in path.name and path.suffix != '.pyc'):
                protected[path.relative_to(ROOT).as_posix()] = sha256(path)
    dump(target, protected)
    dump(OUT / 'protocol.json', {
        'created_at_utc': stamp(), 'local_work_date': '2026-10-25',
        'request': 'Complete Week 2 contact, gate-distance and basic-interface labels, independent verification, and explicit pocket ambiguity quarantine.',
        'scope': 'Existing development/Week-1 feasibility material; no model calls or new formal-test scoring.',
        'required': ['contact raw-CIF independent recomputation',
                     'strict literature gate independent recomputation',
                     'biological-assembly local interface labels and independent recomputation',
                     'executable pocket ambiguity reasons with retained evidence',
                     'boundary/missing-input and transformation tests',
                     'immutable historical inputs, documented reproduction and evidence hashes'],
        'not_implied': ['complete BSA benchmark', 'validated biological pocket opening',
                        'human expert signature', 'cross-family generalization', 'formal-test release'],
        'protection_snapshot_sha256': sha256(target),
        'environment': {'python': platform.python_version(),
                        **{p: importlib.metadata.version(p) for p in ('numpy', 'biopython', 'gemmi')}},
    })
    print({'protected_files': len(protected), 'snapshot': str(target)})


def run_tests():
    require(not (OUT / 'acceptance.lock.json').exists(), 'Acceptance already frozen; choose a new --out for testing')
    # Preload extension modules before unittest discovery, matching the established local runtime.
    import gemmi  # noqa: F401
    import Bio.PDB  # noqa: F401
    import tempfile
    temp = OUT / 'test_temporary'
    temp.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(temp)
    stream = io.StringIO()
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (OUT / 'tests.log').write_text(stream.getvalue(), encoding='utf-8')
    record = {'created_at_utc': stamp(), 'success': result.wasSuccessful(),
              'tests_run': result.testsRun, 'failures': len(result.failures),
              'errors': len(result.errors), 'skipped': len(result.skipped),
              'elapsed_seconds': time.perf_counter() - started,
              'tested_sources_sha256': {p.relative_to(ROOT).as_posix(): sha256(p)
                                       for d in ('tests', 'conformation_grounding')
                                       for p in (ROOT / d).glob('*.py')},
              'scope': 'Full local unittest suite; CPU, no model inference or training'}
    dump(OUT / 'tests.json', record)
    if not any(temp.iterdir()):
        temp.rmdir()
    print({k: v for k, v in record.items() if k != 'tested_sources_sha256'})
    require(record['success'] and not record['skipped'], 'Tests failed or skipped; inspect tests.log')


def acceptance_checks(components):
    """Derive decisions from per-item evidence; summary claims alone cannot pass."""
    checks = []
    def add(identifier, condition, evidence):
        checks.append({'criterion': identifier, 'passed': bool(condition), 'evidence': evidence})
    base = OUT / 'contact_gate'
    labels = read_jsonl(base / 'labels_and_independent_evidence.jsonl')
    contacts = [r for r in labels if r['task'] == 'contact']
    gates = [r for r in labels if r['task'] == 'gate']
    controls = read_jsonl(base / 'deterministic_controls.jsonl')
    edges = read_jsonl(base / 'edge_case_evidence.jsonl')
    frozen_ids = {r['question_id'] for r in read_jsonl(ROOT / 'labels_private/pilot_labels.jsonl')}
    add('contact_327_independent_raw_coordinate_labels', len(contacts) == 327 and
        {r['question_id'] for r in contacts} == frozen_ids and
        len({r['pair_id'] for r in contacts}) == 30 and all(r['status'] == 'pass'
        and r['max_independent_error_angstrom'] < 1e-6 and r['max_frozen_error_angstrom'] < 1e-6
        and r['primary_labels']['change'] == r['independent_labels']['change'] for r in contacts),
        'contact_gate/labels_and_independent_evidence.jsonl')
    recommended = load(base / 'recommended_contact_index.json')
    retained = {r['question_id'] for r in contacts if r['quality_recommended']}
    add('contact_quality_restrictions_preserved', len(retained) == 325 and
        retained == set(recommended['question_ids']) and recommended['restrictions_must_be_retained']
        and all(r['quality_restrictions'] is not None for r in contacts),
        'contact_gate/recommended_contact_index.json')
    add('strict_gate_7_independent_labels', len(gates) == 7 and all(r['status'] == 'pass'
        and r['max_independent_error_angstrom'] < 1e-6 and r['max_frozen_error_angstrom'] < 1e-6
        and r['primary_labels']['direction'] == r['independent_labels']['direction'] for r in gates),
        'contact_gate/labels_and_independent_evidence.jsonl')
    admissions = read_jsonl(base / 'gate_admission_registry.jsonl')
    add('gate_chemistry_exclusions_and_legacy_routing', len(admissions) == 44 and
        sum(r['admitted_week2_strict_gate'] for r in admissions) == 7 and
        all(r['reason'] for r in admissions if not r['admitted_week2_strict_gate']),
        'contact_gate/gate_admission_registry.jsonl')
    add('contact_gate_transform_missing_and_boundary_controls', len(controls) > 0 and
        all(r['passed'] for r in controls) and len(edges) > 0 and all(r['passed'] for r in edges),
        'contact_gate/deterministic_controls.jsonl; edge_case_evidence.jsonl; tests.log')
    base = OUT / 'interface'
    interface_rows = {}
    for metric in ('ca', 'heavy'):
        rows = read_jsonl(base / (metric + '_all_pairs.jsonl'))
        computable = [r for r in rows if r['label'] is not None]
        interface_rows[metric] = rows
        add('interface_' + metric + '_all_positions_recomputed_or_quarantined', len(rows) == 4950
            and len({tuple(r['positions']) for r in rows}) == 4950
            and len(computable) > 0 and all(r['independent_label'] == r['label']
            and r['independent_status'] == r['status'] and r['independent_error_angstrom'] < 1e-4
            and r['controls_passed'] for r in computable)
            and all(r['status'].startswith('quarantined_') and r['reasons'] for r in rows if r['label'] is None),
            'interface/' + metric + '_all_pairs.jsonl')
    old = read_jsonl(base / 'week1_question_recheck.jsonl')
    add('interface_original_9_and_assembly_mapping', len(old) == 9 and all(r['passed'] for r in old)
        and len(components['interface']['assembly_checks']) == 2
        and all(r['atom_coordinate_checks'] > 0 and r['max_coordinate_error_angstrom'] < 1e-4
                for r in components['interface']['assembly_checks']),
        'interface/week1_question_recheck.jsonl; assembly_atom_mapping.json; summary.json')
    base = OUT / 'pocket'
    decisions = read_jsonl(base / 'candidate_decisions.jsonl')
    measurements = read_jsonl(base / 'measurements.jsonl')
    computed = [r for r in measurements if 'paired_MC' in r]
    add('pocket_all_10_candidates_explicitly_routed', len(decisions) == 10 and
        all(r['pocket_interpretation']['status'] == 'quarantine'
            and r['pocket_interpretation']['label'] is None
            and r['pocket_interpretation']['reason_codes'] for r in decisions)
        and all(r['status'] in ('accept', 'quarantine') and
            (r['status'] == 'accept' or r['reason_codes']) for r in measurements),
        'pocket/candidate_decisions.jsonl; measurements.jsonl')
    add('pocket_independent_numeric_masks_and_joint_transform', len(computed) > 0 and
        all(r['numeric_status'] == 'verified'
            and all(v['full_mask_mismatches'] == v['scalar_mismatches'] == 0 for v in r['validations'])
            and not any(r['joint_SE3_mask_mismatches'].values())
            and len(r['joint_SE3_grid_mask_mismatches']) == 6
            and all(v['mismatches'] == 0 for v in r['joint_SE3_grid_mask_mismatches']) for r in computed),
        'pocket/measurements.jsonl')
    conflicts = read_jsonl(base / 'historical_method_disagreements.jsonl')
    add('pocket_historical_disagreement_retained', len(conflicts) == 2 and
        all(r['two_method_direction_agreement'] is False for r in conflicts),
        'pocket/historical_method_disagreements.jsonl')
    catalog = {'scope': 'Evaluator-only geometry labels on development material; task tracks remain separate.',
        'contact': {'questions': len(retained), 'structure_pairs': 30,
                    'index': 'contact_gate/recommended_contact_index.json',
                    'labels': 'contact_gate/labels_and_independent_evidence.jsonl',
                    'restrictions': 'Preserve every AI pair restriction, omit the two endpoint occupancy exclusions.'},
        'gate': {'questions': len(gates), 'family_components': components['contact_gate']['strict_gate_family_components'],
                 'labels': 'contact_gate/labels_and_independent_evidence.jsonl',
                 'filter': 'task == gate', 'restrictions': 'Shared structures and one PotF family; distance-only interpretation.'},
        'interface': {metric: {'eligible_position_pairs': sum(r['status'] == 'eligible' for r in rows),
                               'labels': 'interface/' + metric + '_eligible_labels.jsonl'}
                      for metric, rows in interface_rows.items()},
        'interface_restrictions': 'One 1HHP/1HSG pair, one sequence group; unordered symmetric metric; no BSA or population-generalization claim.',
        'pocket': {'biological_opening_labels': 0, 'candidate_decisions': 'pocket/candidate_decisions.jsonl',
                   'diagnostic_measurements': 'pocket/measurements.jsonl',
                   'restrictions': 'Deposited-atom spherical ROI proxy only; quarantine reasons cannot be dropped.'},
        'formal_test_authorized': False, 'human_approvals_added': 0}
    dump(OUT / 'label_catalog.json', catalog)
    dump(OUT / 'acceptance_checks.json', checks)
    return checks


def finalize():
    require(not (OUT / 'acceptance.lock.json').exists(), 'Week-2 acceptance already frozen')
    protected = load(OUT / 'protected_before.sha256.json')
    verify_manifest(protected)
    tests = load(OUT / 'tests.json')
    require(tests['success'] and tests['failures'] == tests['errors'] == tests['skipped'] == 0, 'Tests incomplete')
    verify_manifest(tests['tested_sources_sha256'])
    components = {name: load(OUT / name / 'summary.json') for name in ('contact_gate', 'interface', 'pocket')}
    checks = acceptance_checks(components)
    require(checks and all(x['passed'] is True for x in checks), 'Acceptance criteria not met')
    locked = {}
    for name in components:
        base = OUT / name
        locks = list(base.glob('*lock.json'))
        require(locks, 'Missing component lock: ' + name)
        for lock in locks:
            record = load(lock)
            for key in ('inputs', 'input_hashes', 'dependencies'):
                if key in record:
                    verify_manifest(record[key])
            if record.get('script_sha256'):
                script = ROOT / 'conformation_grounding' / ('week2_' + ('contact_gate' if name == 'contact_gate' else name) + '.py')
                require(sha256(script) == record['script_sha256'], 'Component source changed: ' + name)
            for rel, digest in record.get('files', {}).items():
                path = (lock.parent / rel).resolve()
                require(path.is_relative_to(ROOT) and sha256(path) == digest, 'Component changed: ' + str(path))
                locked[path.relative_to(ROOT).as_posix()] = digest
        for manifest_name in ('source_inputs.sha256.json', 'input_hashes.json'):
            if (base / manifest_name).exists():
                verify_manifest(load(base / manifest_name))
    report = ROOT / 'docs/week2/acceptance_report.md'
    require(report.exists(), 'Acceptance report missing')
    for path in [report, ROOT / 'docs/week2/reproduction.md']:
        for link in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if '://' not in link and not link.startswith('#'):
                require((path.parent / link.split('#')[0]).exists(), 'Broken report link: ' + link)
    status = {'created_at_utc': stamp(), 'stage': 'week2', 'technical_acceptance': 'passed',
              'components': components, 'acceptance_checks': checks,
              'tests': {k: v for k, v in tests.items() if k != 'tested_sources_sha256'},
              'protected_files_unchanged': len(protected), 'component_artifacts_verified': len(locked),
              'human_signatures_created': 0, 'formal_test_authorization_changed': False,
              'new_model_runs': 0, 'new_training_runs': 0,
              'scope': 'Basic deterministic geometry and explicit ambiguity handling on existing development data.'}
    dump(OUT / 'status.json', status)
    files = sorted({p for d in (OUT, ROOT / 'docs/week2') for p in d.rglob('*')
                    if p.is_file() and '__pycache__' not in p.parts and 'pocket_initial' not in p.parts}
                   | set((ROOT / 'conformation_grounding').glob('week2_*.py'))
                   | set((ROOT / 'tests').glob('test_week2_*.py')))
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
    dump(OUT / 'acceptance.lock.json', {'created_at_utc': stamp(), 'root': 'workspace', 'files': hashes})
    files.append(OUT / 'acceptance.lock.json')
    target = ROOT / 'deliverables/week2_labels_validation_20261025.zip'
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(target) as archive:
        require(archive.testzip() is None, 'ZIP CRC failure')
        for name, digest in hashes.items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, 'ZIP hash mismatch: ' + name)
    dump(target.with_suffix('.manifest.json'), {'created_at_utc': stamp(), 'sha256': sha256(target),
         'bytes': target.stat().st_size, 'files': len(files),
         'scope': 'Week-2 code, tests, labels, evidence, and acceptance. Raw CIF and historical dependency files remain in the workspace; see component input manifests.'})
    print({'technical_acceptance': 'passed', 'protected_files_unchanged': len(protected), 'package': str(target)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('snapshot', 'test', 'finalize'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    require(OUT.is_relative_to(ROOT), 'Output must be inside the project workspace')
    {'snapshot': snapshot, 'test': run_tests, 'finalize': finalize}[args.action]()
