"""Build an internal, self-contained reproduction candidate, not a public upload.

Only explicit research inputs and hash-identified dependencies are copied.
Model weights, credentials and unrelated resources are excluded. The exact CC-BY
ModA methods evidence needed for a chemistry exclusion is retained internally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .io import ROOT, dump, load, read_jsonl, sha256, stamp

AUDIT = ROOT / 'review/publication_candidate_20261025'
STAGE = ROOT / 'deliverables/publication_candidate_20261025_internal'

ISOLATION_WRAPPER = '''
import os, sys, runpy, importlib, shutil
from pathlib import Path
origin = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]).resolve()
module = sys.argv[3]
arguments = sys.argv[4:]
def guard(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise PermissionError('Offline reproduction: network disabled')
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0])).resolve()
        if p.is_relative_to(origin) and not p.is_relative_to(stage) and not p.is_relative_to(origin / '.venv'):
            raise PermissionError('Original workspace read blocked: ' + str(p))
sys.addaudithook(guard)
if module == 'conformation_grounding.publication_splits':
    audit = importlib.import_module(module)
    source = audit.OUT
    audit.OUT = Path(arguments[0])
    audit.OUT.mkdir(parents=True)
    for name in ('supplement_instance_annotations.jsonl',):
        shutil.copy2(source / name, audit.OUT / name)
    audit.align_supplement()
    sys.argv = [module]
    audit.main()
else:
    sys.argv = [module] + arguments
    runpy.run_module(module, run_name='__main__')
'''


def require(value, message):
    if not value:
        raise ValueError(message)


def permitted(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        return False
    parts = path.relative_to(ROOT).parts
    if any(p in ('.git', '.codex', '.aws', '__pycache__', '.venv', '.encoder_venv') for p in parts):
        return False
    if parts[0] == 'resources':
        return (len(parts) > 1 and parts[1] in ('rcsb_instance_annotations', 'mmseqs2')) or path.relative_to(ROOT).as_posix() in (
            'resources/week1_literature_fulltext_20261023/moda.xml',
            'resources/week1_literature_fulltext_20261023/moda.xml.source.json')
    if parts[0] == 'deliverables':
        return path.relative_to(ROOT).as_posix() == 'deliverables/expert_review_v2.zip'
    return parts[0] in ('conformation_grounding', 'tests', 'configs', 'review', 'splits',
                        'data_manifest', 'labels_private', 'mapping', 'questions',
                        'structures', 'datasets', 'experiments', 'runs', 'docs') or path.name in ('requirements.txt', 'requirements.lock.txt',
                        '同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md')


def collect():
    selected = set()
    pending = []
    def add(path):
        path = path.resolve()
        require(path.is_file() and permitted(path), 'Dependency not permitted or missing: ' + str(path))
        if path not in selected:
            selected.add(path)
            if path.suffix == '.json':
                pending.append(path)
    seed_dirs = [AUDIT / n for n in ('contact_v2', 'splits', 'release_audit', 'visual', 'admission')]
    seed_dirs += [ROOT / 'review/week2_20261025' / n for n in ('contact_gate', 'interface', 'pocket')]
    seed_dirs += [ROOT / n for n in ('configs', 'splits/family_holdout_v2', 'splits/family_domain_quarantine_v1',
                  'review/domain_release_audit_v1', 'docs/publication_candidate', 'docs/week2',
                  'resources/rcsb_instance_annotations', 'resources/mmseqs2/18-8cc5c/mmseqs/bin')]
    # Historical regression fixtures are included so the complete supplied test
    # suite can run offline. These are frozen results/requests, not model weights.
    seed_dirs += [ROOT / n for n in ('experiments/dplm2_native_probes_dev_v1',
        'experiments/esm3_reconstruction_dev_v1','experiments/training_ablation_dev_v1',
        'experiments/gating_native_dev_v1','runs/gating_v1/geometry_control_v1')]
    for directory in seed_dirs:
        require(directory.is_dir(), 'Component missing: ' + str(directory))
        for path in directory.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                add(path)
    for directory in ('conformation_grounding', 'tests'):
        for path in (ROOT / directory).glob('*.py'):
            add(path)
    for name in ('requirements.txt', 'requirements.lock.txt'):
        add(ROOT / name)
    add(ROOT / 'resources/mmseqs2/18-8cc5c/mmseqs/LICENSE.md')
    for name in ('deliverables/expert_review_v2.zip','review/expert_packet_v2/packet_manifest.json',
        'review/expert_packet_v2/review_protocol.json','review/expert_packet_v2/phase1_pilot_queries.jsonl',
        'experiments/holdout_candidate_v2/request_set.lock.json',
        'experiments/interface_source_inventory_v1/selection.json','experiments/dplm2_matched_comparison_dev_v1.json'):
        add(ROOT / name)
    # Raw domain evidence is linked from JSONL, not only JSON lock dictionaries.
    for row in read_jsonl(ROOT / 'review/domain_release_audit_v1/instance_annotations.jsonl'):
        if row.get('source_path'):
            add(ROOT / row['source_path'])
    # The generators need immutable source manifests and truth/quality metadata,
    # not only the already-computed numerical summaries.
    for owner in (ROOT, ROOT / 'datasets/expanded_v2'):
        for relative in ('data_manifest/pilot_manifest.jsonl', 'labels_private/pilot_labels.jsonl',
                         'review/automated_review.jsonl', 'review/agent_visual_decisions.json'):
            if (owner / relative).is_file():
                add(owner / relative)
        for row in read_jsonl(owner / 'data_manifest/pilot_manifest.jsonl'):
            for state in ('A', 'B'):
                raw = owner / row['raw_' + state]
                require(sha256(raw) == row['raw_sha256_' + state], 'Raw CIF changed')
                add(raw)
                if raw.with_suffix(raw.suffix + '.source.json').exists():
                    add(raw.with_suffix(raw.suffix + '.source.json'))
            for directory in ('mapping', 'structures/normalized', 'review/pairs'):
                add(owner / directory / (row['pair_id'] + '.json'))
    # Follow explicit SHA-256 maps using the same relative bases as the original
    # artifacts. This captures all lock dependencies without broad resource copies.
    while pending:
        source = pending.pop()
        record = load(source)
        maps = []
        if isinstance(record, dict):
            maps.append(record)
            maps.extend(record.get(key, {}) for key in ('files', 'inputs', 'input_hashes', 'input_files', 'dependencies', 'tested_sources_sha256'))
        for mapping in maps:
            if not isinstance(mapping, dict):
                continue
            for name, digest in mapping.items():
                if not isinstance(name, str) or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
                    continue
                if '_sha256' in name or name == 'sha256' or not ('/' in name or '\\' in name or '.' in name):
                    continue
                bases = [source.parent, *source.parents, ROOT]
                candidates = {base / name for base in bases if base.is_relative_to(ROOT)}
                matches = [p.resolve() for p in candidates if p.is_file() and sha256(p) == digest]
                require(matches, 'Unresolved hash dependency ' + name + ' from ' + str(source))
                for path in matches:
                    add(path)
    return sorted(selected)


def build():
    require(not STAGE.exists(), 'Staged bundle already exists')
    files = collect()
    for path in files:
        target = STAGE / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (STAGE / 'README.md').write_text(
        '# Internal publication reproduction candidate\n\n'
        'This is an internal author-review copy, not a licensed public release or a published benchmark. '
        'All 246 existing contact pairs, strict gate and local interface evidence, and pocket quarantine records are retained. '
        'See docs/publication_candidate for scope, split and source-rights limitations.\n\n'
        'Install the pinned requirements in your own environment. The relative workspace layout is intentional. '
        'The included scripts can rerun the audits to a fresh output directory, with no model calls or model weights. '
        'Evaluator-only labels must not be supplied to models. No formal test is authorized by this archive.\n', encoding='utf-8')
    dump(STAGE / 'bundle_files.sha256.json', {p.relative_to(STAGE).as_posix(): sha256(p)
         for p in STAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    dump(AUDIT / 'bundle_build.json', {'created_at_utc': stamp(), 'staging': STAGE.relative_to(ROOT).as_posix(),
         'files': len(files)+1, 'bytes': sum(p.stat().st_size for p in files),
         'type': 'internal_author_review_not_publicly_licensed', 'network_uploads': 0})
    print(load(AUDIT / 'bundle_build.json'))


def reproduce():
    require(STAGE.exists(), 'Build the candidate first')
    attempts = list((STAGE / 'review').glob('isolated_reproduction_*'))
    destination = STAGE / 'review' / ('isolated_reproduction_' + str(len(attempts)+1))
    require(not destination.exists(), 'Reproduction directory collision')
    destination.mkdir()
    # Audit hook disallows accidental reads back into the original project. Python
    # packages/runtimes are external declared dependencies, not hidden input data.
    wrapper = ISOLATION_WRAPPER
    jobs = [
        ('contact', 'conformation_grounding.publication_contact', ['--output', str(destination / 'contact')]),
        ('gates', 'conformation_grounding.week2_contact_gate', ['--out', str(destination / 'contact_gate')]),
        ('interface_prepare', 'conformation_grounding.week2_interface', ['prepare', '--out', str(destination / 'interface')]),
        ('interface', 'conformation_grounding.week2_interface', ['run', '--out', str(destination / 'interface')]),
        ('pocket', 'conformation_grounding.week2_pocket', ['--out', str(destination / 'pocket')]),
        ('splits', 'conformation_grounding.publication_splits', [str(destination / 'splits')]),
        ('admission', 'conformation_grounding.publication_admission', ['--out', str(destination / 'admission')]),
    ]
    results = []
    for name, module, args in jobs:
        started = time.perf_counter()
        process = subprocess.run([sys.executable, '-c', wrapper, str(ROOT), str(STAGE), module, *args],
                                 cwd=STAGE, capture_output=True, text=True, encoding='utf-8', errors='replace')
        (destination / (name + '.log')).write_text(process.stdout + process.stderr, encoding='utf-8')
        results.append({'job': name, 'returncode': process.returncode, 'elapsed_seconds': time.perf_counter()-started,
                        'original_workspace_reads_blocked': True, 'log': (destination / (name+'.log')).relative_to(ROOT).as_posix()})
        dump(AUDIT / 'isolated_reproduction.json', {'created_at_utc': stamp(), 'destination': destination.relative_to(STAGE).as_posix(), 'runs': results,
             'all_passed': all(r['returncode'] == 0 for r in results), 'complete': len(results) == len(jobs)})
        print(name, process.returncode, flush=True)
        require(process.returncode == 0, 'Isolated reproduction failed: ' + name + '; inspect ' + str(destination/(name+'.log')))


def package():
    reproduction = load(AUDIT / 'isolated_reproduction.json')
    require(reproduction['complete'] and reproduction['all_passed'], 'Independent staging reproduction incomplete')
    require(load(AUDIT / 'reproduction_comparison.json')['all_equal'], 'Reproduction differs from accepted evidence')
    require(load(AUDIT / 'validation/tests.json')['success'], 'Regression suite failed')
    require(load(AUDIT / 'closeout.json')['technical_acceptance'], 'Closeout checks incomplete')
    original_manifest = load(STAGE / 'bundle_files.sha256.json')
    for name, digest in original_manifest.items():
        require(sha256(STAGE / name) == digest, 'Staged input modified: ' + name)
    for name in ('isolated_reproduction.json', 'reproduction_comparison.json', 'closeout.json',
                 'validation/tests.json', 'validation/tests.log', 'staged_tests.json', 'staged_tests_runner.log',
                 'staged_tested_sources.json', 'isolated_reproduction_initial_sandbox_failure.json'):
        target = STAGE / 'release_verification' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(AUDIT / name, target)
        original_manifest[target.relative_to(STAGE).as_posix()] = sha256(target)
    failed_log = STAGE / reproduction['destination'] / 'splits_failed_sandbox.log'
    if failed_log.is_file():
        target = STAGE/'release_verification/logs/splits_failed_sandbox.log'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(failed_log,target)
        original_manifest[target.relative_to(STAGE).as_posix()] = sha256(target)
    for row in reproduction['runs']:
        log = ROOT / row['log']
        target = STAGE / 'release_verification/logs' / log.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, target)
        original_manifest[target.relative_to(STAGE).as_posix()] = sha256(target)
    dump(STAGE / 'bundle_files.sha256.json', original_manifest)
    archive = ROOT / 'deliverables/publication_candidate_20261025_internal.zip'
    require(not archive.exists(), 'Internal package already frozen')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(original_manifest):
            z.write(STAGE / name, name)
        z.write(STAGE / 'bundle_files.sha256.json', 'bundle_files.sha256.json')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'ZIP CRC failure')
        for name, digest in original_manifest.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, 'ZIP mismatch: ' + name)
    dump(archive.with_suffix('.manifest.json'), {'created_at_utc': stamp(), 'sha256': sha256(archive),
         'files': len(original_manifest)+1, 'bytes': archive.stat().st_size,
         'publication_status': 'INTERNAL_REPRODUCTION_CANDIDATE_NOT_PUBLIC_RELEASE',
         'isolated_reproduction': reproduction, 'external_uploads': 0})
    print({'archive': str(archive), 'bytes': archive.stat().st_size})


def compare():
    record = load(AUDIT / 'isolated_reproduction.json')
    require(record['complete'] and record['all_passed'], 'Reproduction incomplete')
    fresh = STAGE / record['destination']
    groups = [
        (AUDIT/'contact_v2', fresh/'contact', ('pair_inventory.jsonl','questions_evaluator_only.jsonl',
          'qualified_questions_evaluator_only.jsonl','quarantined_questions.jsonl','deterministic_controls.jsonl','independent_parser_evidence.jsonl')),
        (ROOT/'review/week2_20261025/contact_gate', fresh/'contact_gate', ('labels_and_independent_evidence.jsonl','deterministic_controls.jsonl','gate_admission_registry.jsonl')),
        (ROOT/'review/week2_20261025/interface', fresh/'interface', ('ca_all_pairs.jsonl','heavy_all_pairs.jsonl','ca_eligible_labels.jsonl','heavy_eligible_labels.jsonl','residue_observability.jsonl')),
        (ROOT/'review/week2_20261025/pocket', fresh/'pocket', ('measurements.jsonl','candidate_decisions.jsonl','historical_method_disagreements.jsonl')),
        (AUDIT/'splits', fresh/'splits', ('members.jsonl','edges.jsonl','groups.jsonl','duplicates.jsonl','version_unresolved.jsonl','question_dependencies.jsonl','supplement_sequence_edges.jsonl','new_sequences_vs_all.tsv')),
    ]
    # Admission fields are deterministic; include every row-level output.
    groups.append((AUDIT/'admission', fresh/'admission', tuple(p.name for p in (AUDIT/'admission').glob('*.jsonl'))))
    results = []
    for accepted, computed, names in groups:
        for name in names:
            a, b = accepted/name, computed/name
            results.append({'accepted':a.relative_to(ROOT).as_posix(), 'reproduced':b.relative_to(STAGE).as_posix(),
                'accepted_sha256':sha256(a), 'reproduced_sha256':sha256(b), 'equal':sha256(a)==sha256(b)})
    dump(AUDIT/'reproduction_comparison.json', {'created_at_utc':stamp(), 'checks':results,
        'all_equal':all(r['equal'] for r in results), 'criterion':'Exact byte identity of per-item labels, masks/diagnostics, exclusions, graph membership and admission; timestamps and log durations not compared'})
    require(all(r['equal'] for r in results), 'Reproduced artifact mismatch; inspect comparison')
    print({'files_exactly_equal':len(results)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('build', 'reproduce', 'compare', 'package'))
    {'build': build, 'reproduce': reproduce, 'compare':compare, 'package': package}[parser.parse_args().action]()
