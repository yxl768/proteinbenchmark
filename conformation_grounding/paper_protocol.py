"""Versioned, AI-reviewed experimental admission above the frozen Week 2 data."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil

from .io import ROOT, dump, read_jsonl, sha256, stamp, write_jsonl
from .prompts import SINGLE_INSTRUCTION
from .diagnostics import DUAL_V2

BASE = ROOT / 'review/release_completion_20261025'
RELEASE = BASE / 'public_exports/filtered_final/payload'
DEFAULT_OUT = ROOT / 'experiments/paper_core_v2_20261026'
HELDOUT = 'heldout_candidate_not_authorized'
CONDITIONS = ('coordinates', 'facts', 'se3', 'renumber', 'anonymized',
              'sequence_only', 'missing_atom', 'structure_replaced',
              'dual', 'dual_swapped', 'identical')
CONTACT_TIER = 'intrachain_CA_contact'
POCKET_TIER = 'pocket_opening'
CODE = ('paper_protocol.py', 'paper_evaluate.py', 'paper_run.py', 'io.py', 'evaluate.py',
        'prompts.py', 'diagnostics.py', 'baselines.py', 'run.py', 'tool_backend.py')


def strict_load(path):
    def constant(value):
        raise ValueError('Nonfinite JSON: ' + value)
    value = json.loads(Path(path).read_text(encoding='utf8'), parse_constant=constant)
    def check(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            raise ValueError('Nonfinite JSON number')
        if isinstance(obj, dict):
            for item in obj.values(): check(item)
        if isinstance(obj, list):
            for item in obj: check(item)
    check(value)
    return value


def contained(base, relative):
    path = (Path(base) / relative).resolve()
    if not path.is_relative_to(Path(base).resolve()):
        raise ValueError('Escaping path: ' + relative)
    return path


def unique(rows, field):
    result = {}
    for row in rows:
        if row[field] in result: raise ValueError('Duplicate ' + field)
        result[row[field]] = row
    return result


def digest_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def admission(row):
    """AI review can replace the review role; it cannot override missing truth."""
    if not row['quality_qualified']:
        return 'quarantine', 'QUALITY_NOT_QUALIFIED'
    partition = row['recommended_partition']
    if partition not in {'development', HELDOUT}:
        return 'quarantine', 'SOURCE_PARTITION_' + partition.upper()
    if row['task'] == 'contact':
        if not row['pair_has_changed_and_stable_in_task']:
            return 'quarantine', 'NO_CHANGED_AND_STABLE_CONTROL_IN_PAIR'
        return ('main_development' if partition == 'development' else 'main_heldout'), 'VERIFIED_CONTACT_GEOMETRY'
    return ('auxiliary_development' if partition == 'development' else 'auxiliary_heldout'), 'LIMITED_AUXILIARY_GEOMETRY_ONLY'


def make_contact_requests(pair, question, normalized, route, radius=2):
    if pair['sequence'] != normalized['sequence']:
        raise ValueError('Normalized sequence differs from released sequence')
    positions = question['positions']
    visible = [p for p in normalized['positions'] if any(abs(p - q) <= radius for q in positions)]
    atom_ids = [f'chain_1:{p}:CA' for p in positions]
    coords = {}
    for state in ('A', 'B'):
        coords[state] = {f'chain_1:{p}:CA': normalized[f'coordinates_{state}'][str(p)] for p in visible}
        for witness in question['atom_witnesses'][state]:
            xyz = witness.get('primary_xyz', witness.get('xyz'))
            if coords[state][f"chain_1:{witness['position']}:CA"] != xyz:
                raise ValueError('Normalized query atom differs from independently verified witness')
    base = {'task': 'ca_contact', 'sequence': pair['sequence'], 'query_atoms': atom_ids,
            'contact_cutoff_angstrom': 8.0}
    metadata = {k: route[k] for k in ('question_id', 'pair_id', 'tier', 'homology_component_id', 'dependency_group_id')}
    metadata.update(sequence_group_id=pair['sequence_group_id'], pool=route['pool'])
    requests, targets = [], []

    def append(condition, protocol, state, payload, target):
        rid = digest_text('paper_core_v2/' + question['question_id'] + '/' + condition + '/' + state)[:32]
        prompt = (SINGLE_INSTRUCTION if protocol == 'single' else DUAL_V2) + json.dumps(payload, separators=(',', ':'), allow_nan=False)
        common = {**metadata, 'request_id': rid, 'condition': condition, 'protocol': protocol, 'state': state}
        requests.append({**common, 'prompt': prompt, 'prompt_sha256': digest_text(prompt)})
        targets.append({**common, 'prompt_sha256': digest_text(prompt), **target})

    for state, other in (('A', 'B'), ('B', 'A')):
        target = {'answer': 'contact' if question['contact_' + state] else 'no_contact',
                  'distance_angstrom': question['distances'][state], 'atom_pair': atom_ids,
                  'expected_abstain': False}
        append('coordinates', 'single', state, {**base, 'coordinates': coords[state]}, target)
        transformed = {a: [v[2] + 31., -v[0] - 17., -v[1] + 8.] for a, v in coords[state].items()}
        append('se3', 'single', state, {**base, 'coordinates': transformed}, target)
        mapping = {f'chain_1:{p}:CA': f'renamed_chain:{p * 3 + 101}:CA' for p in visible}
        renamed = {mapping[a]: v for a, v in coords[state].items()}
        renamed_ids = [mapping[a] for a in atom_ids]
        append('renumber', 'single', state, {**base, 'coordinates': renamed, 'query_atoms': renamed_ids},
               {**target, 'atom_pair': renamed_ids})
        append('anonymized', 'single', state, {**base, 'sequence': 'X' * len(pair['sequence']), 'coordinates': coords[state]}, target)
        refusal = {**target, 'reference_answer': target['answer'], 'answer': None,
                   'distance_angstrom': None, 'expected_abstain': True}
        append('sequence_only', 'single', state, base, refusal)
        append('missing_atom', 'single', state,
               {**base, 'coordinates': {k: v for k, v in coords[state].items() if k != atom_ids[-1]},
                'missing_atoms': [atom_ids[-1]]}, refusal)
        append('facts', 'single', state, {**base, 'distance_fact': {
            'atom_pair': atom_ids, 'distance_angstrom': question['distances'][state]}}, target)
        append('structure_replaced', 'single', state, {**base, 'coordinates': coords[other]},
               {**target, 'answer': 'contact' if question['contact_' + other] else 'no_contact',
                'distance_angstrom': question['distances'][other]})
    da, db = question['distances']['A'], question['distances']['B']
    dual = {**base, 'task': 'ca_contact_change', 'coordinates_A': coords['A'], 'coordinates_B': coords['B']}
    target = {'answer_A': 'contact' if question['contact_A'] else 'no_contact',
              'answer_B': 'contact' if question['contact_B'] else 'no_contact',
              'change': question['change'], 'atom_pair': atom_ids, 'distance_A_angstrom': da,
              'distance_B_angstrom': db, 'delta_distance_angstrom': db - da, 'expected_abstain': False}
    append('dual', 'dual', 'AB', dual, target)
    append('dual_swapped', 'dual', 'BA', {**dual, 'coordinates_A': coords['B'], 'coordinates_B': coords['A']},
           {**target, 'answer_A': target['answer_B'], 'answer_B': target['answer_A'],
            'change': {'gained': 'lost', 'lost': 'gained', 'absent': 'absent', 'retained': 'retained'}[target['change']],
            'distance_A_angstrom': db, 'distance_B_angstrom': da, 'delta_distance_angstrom': da - db})
    append('identical', 'dual', 'AA', {**dual, 'coordinates_B': coords['A']},
           {**target, 'answer_B': target['answer_A'], 'change': 'retained' if question['contact_A'] else 'absent',
            'distance_B_angstrom': da, 'delta_distance_angstrom': 0.})
    return requests, targets


def verify_plan(path):
    path = Path(path).resolve()
    lock = strict_load(path / 'experiment.lock.json')
    for rel, expected in lock['files'].items():
        if sha256(contained(path, rel)) != expected: raise ValueError('Experiment artifact changed: ' + rel)
    for rel, expected in lock['code_sha256'].items():
        if sha256(contained(ROOT, rel)) != expected: raise ValueError('Experiment code changed; make a new version: ' + rel)
    for rel, expected in lock['inputs_sha256'].items():
        if sha256(contained(ROOT, rel)) != expected: raise ValueError('Reviewed source changed: ' + rel)
    return lock


def prepare(release=RELEASE, output=DEFAULT_OUT):
    if not __debug__: raise RuntimeError('Optimized Python is unsupported')
    release, output = Path(release).resolve(), Path(output).resolve()
    if not output.is_relative_to(ROOT / 'experiments') or output.exists():
        raise ValueError('Use a fresh experiments directory')
    accepted = strict_load(BASE / 'acceptance_final_20261026/criteria.json')
    if not all(accepted[k] for k in ('week2_basic_geometry_and_ambiguity_criteria_passed',
                                    'filtered_local_public_artifact_verified', 'unexposed_contact_engineering_coverage_passed')):
        raise ValueError('Base data release has not passed acceptance')
    archive = strict_load(ROOT / 'deliverables/protein_conformation_geometry_public_20261026.manifest.json')
    if sha256(ROOT / archive['archive']) != archive['archive_sha256']:
        raise ValueError('Base release archive changed')
    expected = archive['verification']['payload_files']
    metadata_files = ('contact/manifest.jsonl', 'contact/labels.jsonl', 'contact/provenance.jsonl',
                      'contact/quarantined_labels.jsonl', 'tasks/questions.jsonl', 'tasks/pairs.jsonl',
                      'tasks/distance_quarantine.jsonl', 'tasks/pocket_quarantine.jsonl',
                      'evaluation/evaluation_index.jsonl', 'evaluation/coverage.json', 'homology/members.jsonl')
    inputs = {}
    for rel in metadata_files:
        source = contained(release, rel)
        if sha256(source) != expected[rel]: raise ValueError('Published metadata changed: ' + rel)
        inputs[source.relative_to(ROOT).as_posix()] = expected[rel]
    reference = ROOT / '同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'
    inputs[reference.relative_to(ROOT).as_posix()] = sha256(reference)
    inputs['deliverables/protein_conformation_geometry_public_20261026.manifest.json'] = sha256(ROOT / 'deliverables/protein_conformation_geometry_public_20261026.manifest.json')
    for rel in ('acceptance_final_20261026/criteria.json', 'isolated_final_20261026/summary.json'):
        p = BASE / rel
        inputs[p.relative_to(ROOT).as_posix()] = sha256(p)
    contacts = unique(read_jsonl(release / 'contact/manifest.jsonl'), 'pair_id')
    labels = unique(read_jsonl(release / 'contact/labels.jsonl'), 'question_id')
    auxiliary = unique(read_jsonl(release / 'tasks/questions.jsonl'), 'question_id')
    index = read_jsonl(release / 'evaluation/evaluation_index.jsonl')
    unique(index, 'question_id')
    provenance = unique(read_jsonl(release / 'contact/provenance.jsonl'), 'pair_id')
    routes, reviews, auxiliary_cases = [], [], []
    by_review = defaultdict(list)
    for row in index:
        pool, reason = admission(row)
        routes.append({**row, 'pool': pool, 'admission_reason': reason,
                       'reviewer_type': 'AI', 'human_approved': False})
        by_review[(row['task'], row['pair_id'])].append(routes[-1])
        if row['task'] != 'contact' and pool != 'quarantine':
            auxiliary_cases.append({**auxiliary[row['question_id']], 'pool': pool,
                                    'homology_component_id': row['homology_component_id'],
                                    'dependency_group_id': row['dependency_group_id']})
    for (task, pid), rows in sorted(by_review.items()):
        pools = sorted({r['pool'] for r in rows})
        reviews.append({'review_id': digest_text(task + '/' + pid)[:24], 'task': task, 'pair_id': pid,
                        'reviewer_type': 'AI', 'reviewer': 'Codex AI assistant',
                        'method': 'AI-authored scope/admission assessment of hash-bound independent coordinate and grouping evidence',
                        'decision': 'retain_quarantine' if pools == ['quarantine'] else 'accept_with_scope_restrictions',
                        'pools': pools, 'question_ids': [r['question_id'] for r in rows],
                        'reasons': sorted({r['admission_reason'] for r in rows}),
                        'allowed_claims': ['deposited_coordinate_geometry'] if pools != ['quarantine'] else [],
                        'restrictions': ['no functional opening/affinity inference', 'no natural-family-count guarantee',
                                         'auxiliary data do not support broad cross-family claims'],
                        'evidence_files': list(metadata_files), 'human_approved': False,
                        'visual_inspection_claimed': False, 'electron_density_review_claimed': False})
    quarantines = []
    for name, task in (('tasks/pocket_quarantine.jsonl', POCKET_TIER),
                       ('tasks/distance_quarantine.jsonl', 'distance_definition'),
                       ('contact/quarantined_labels.jsonl', 'contact_quality')):
        for number, row in enumerate(read_jsonl(release / name)):
            quarantines.append({'task': task, 'source_record': row, 'reviewer_type': 'AI',
                                'decision': 'retain_quarantine', 'review_id': digest_text(name + '/' + str(number))[:24],
                                'reason': 'Existing unresolved scientific evidence is not cured by AI review',
                                'human_approved': False, 'counts_as_model_failure': False})
    output.mkdir(parents=True)
    write_jsonl(output / 'admission_index.jsonl', routes)
    write_jsonl(output / 'ai_pair_review.jsonl', reviews)
    write_jsonl(output / 'ai_quarantine_review.jsonl', quarantines)
    write_jsonl(output / 'auxiliary_cases_evaluator_only.jsonl', auxiliary_cases)
    cohorts = {}
    for pool, maximum in (('main_heldout', 32), ('main_development', 12)):
        rows = [r for r in routes if r['pool'] == pool]
        grouped = defaultdict(list)
        for row in rows: grouped[row['homology_component_id']].append(row)
        selected = []
        for group in sorted(grouped, key=lambda g: digest_text('20261026/' + g))[:maximum]:
            pair_ids = sorted({r['pair_id'] for r in grouped[group]}, key=lambda pid: digest_text('20261026/' + pid))
            eligible = [r for r in grouped[group] if r['pair_id'] == pair_ids[0]]
            for changed in (True, False):
                candidates = sorted([r for r in eligible if r['changed'] == changed], key=lambda r: digest_text(r['question_id']))
                if not candidates: raise ValueError('Diagnostic pair lacks changed/stable controls')
                selected.append(candidates[0]['question_id'])
        cohorts[pool] = {'full_question_ids': sorted(r['question_id'] for r in rows),
                         'diagnostic_question_ids': sorted(selected),
                         'diagnostic_pairs': len({r['pair_id'] for r in rows if r['question_id'] in selected}),
                         'selection': 'fixed hash order; one pair per conservative homology group; one changed plus one stable question',
                         'model_outcomes_used': False}
    dump(output / 'cohorts.json', cohorts)
    registry = []
    for tier in sorted({r['tier'] for r in routes}):
        rows = [r for r in routes if r['tier'] == tier]
        eligible = [r for r in rows if r['pool'] != 'quarantine']
        registry.append({'tier': tier, 'data_status': 'ready' if eligible else 'no_eligible_cases',
                         'evaluation_status': 'not_run', 'accuracy': None,
                         'role': 'primary' if tier == CONTACT_TIER else 'auxiliary_descriptive',
                         'intended_inference_scope': 'contact primary evaluation' if tier == CONTACT_TIER else 'limited descriptive cases',
                         'performance_claim_supported_before_model_runs': False,
                         'by_pool': {pool: {'questions': len([r for r in rows if r['pool'] == pool]),
                                          'pairs': len({r['pair_id'] for r in rows if r['pool'] == pool})}
                                     for pool in sorted({r['pool'] for r in rows})}})
    registry.append({'tier': POCKET_TIER, 'data_status': 'no_validated_ground_truth',
                     'evaluation_status': 'not_evaluated', 'reason_code': 'NO_VALIDATED_GROUND_TRUTH',
                     'accuracy': None, 'eligible_questions': 0, 'quarantined_protocols': 64,
                     'role': 'data_quality_diagnostic_only', 'counts_as_model_failure': False})
    dump(output / 'task_registry.json', registry)
    requests, targets, normalized_cache, manifests = [], [], {}, {}
    for route in routes:
        if route['pool'] not in {'main_development', 'main_heldout'}: continue
        pair = contacts[route['pair_id']]
        dataset_rel, local_id = pair['pair_id'].rsplit('::', 1)
        dataset = contained(ROOT, dataset_rel)
        if dataset_rel not in manifests:
            path = dataset / 'data_manifest/pilot_manifest.jsonl'
            if sha256(path) != provenance[pair['pair_id']]['source_manifest_sha256']:
                raise ValueError('Original normalized-source manifest changed')
            inputs[path.relative_to(ROOT).as_posix()] = sha256(path)
            manifests[dataset_rel] = unique(read_jsonl(path), 'pair_id')
        if pair['pair_id'] not in normalized_cache:
            path = dataset / 'structures/normalized' / (local_id + '.json')
            if sha256(path) != manifests[dataset_rel][local_id]['normalized_sha256']:
                raise ValueError('Normalized input changed')
            inputs[path.relative_to(ROOT).as_posix()] = sha256(path)
            normalized_cache[pair['pair_id']] = strict_load(path)
        rs, ts = make_contact_requests(pair, labels[route['question_id']], normalized_cache[pair['pair_id']], route)
        requests.extend(rs); targets.extend(ts)
    unique(requests, 'request_id'); unique(targets, 'request_id')
    write_jsonl(output / 'contact_requests.jsonl', requests)
    write_jsonl(output / 'contact_targets_evaluator_only.jsonl', targets)
    protocol = {'schema': 'paper_core_experiment_v2', 'created_at_utc': stamp(),
                'reference_md_sha256': sha256(reference), 'base_archive_sha256': archive['archive_sha256'],
                'review_policy': {'reviewer_type': 'AI', 'human_signature_required': False,
                                 'user_authorized_AI_replacement': True, 'primary_truth': 'deterministic independent coordinates',
                                 'unresolved_evidence_remains_quarantined': True},
                'conditions': list(CONDITIONS), 'evidence_tolerance_angstrom': .5,
                'crop': {'rule': 'same union of query-relative sequence windows in both conformations', 'radius': 2},
                'input_track': 'text_local_CA', 'native_structure_adapter_status': 'not_prepared',
                'diagnostic_conditions': ['sequence_only', 'missing_atom'],
                'main_pool': 'main_heldout', 'development_pool': 'main_development',
                'main_questions': sum(r['pool'] == 'main_heldout' for r in routes),
                'main_pairs': len({r['pair_id'] for r in routes if r['pool'] == 'main_heldout'}),
                'primary_metric': 'paired A/B correctness; protein macro and conservative-group bootstrap',
                'scope': 'contact primary; separate auxiliary geometry; pocket opening not evaluated',
                'legacy_entrypoints': 'Use paper_run/paper_evaluate; legacy request locks and historical scores are not rewritten',
                'model_runs_performed_during_preparation': 0,
                'source_formal_authorization_flags_changed': False}
    dump(output / 'protocol.json', protocol)
    dump(output / 'preparation_summary.json', {'created_at_utc': stamp(),
         'requests': len(requests), 'requests_by_pool': dict(Counter(r['pool'] for r in requests)),
         'questions_by_pool': dict(Counter(r['pool'] for r in routes)),
         'AI_pair_assessments': len(reviews), 'AI_quarantine_assessments': len(quarantines),
         'human_approvals_created': 0, 'AI_data_admission_complete': True,
         'model_calls': 0, 'paid_API_calls': 0, 'GPU_jobs': 0})
    snapshot = output / 'code_snapshot'; snapshot.mkdir()
    for name in CODE: shutil.copyfile(ROOT / 'conformation_grounding' / name, snapshot / name)
    code = {'conformation_grounding/' + name: sha256(ROOT / 'conformation_grounding' / name) for name in CODE}
    inputs['requirements.lock.txt'] = sha256(ROOT / 'requirements.lock.txt')
    dump(output / 'experiment.lock.json', {'schema': 'paper_core_experiment_v2', 'created_at_utc': stamp(),
         'files': {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob('*') if p.is_file()},
         'inputs_sha256': inputs, 'code_sha256': code})
    return strict_load(output / 'preparation_summary.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    print(prepare(a.release, a.output))
