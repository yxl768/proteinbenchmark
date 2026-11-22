"""Recheck the released splits, model-visible controls and evaluator pairing, without model responses."""
from collections import Counter, defaultdict
from itertools import groupby
import json
import math

from .baselines import solve
from .io import load, read_jsonl, sha256
from .paper_protocol import CONDITIONS, DEFAULT_OUT, RELEASE, digest_text, unique, verify_plan
from .prompts import parse_payload


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_placement(admissions):
    members = unique(read_jsonl(RELEASE / 'homology/members.jsonl'), 'member_id')
    groups = defaultdict(lambda: defaultdict(set))
    for question in admissions.values():
        pool = question['pool']
        member = members[question['member_id']]
        for field in ('homology_component_id', 'dependency_group_id', 'recommended_partition', 'sequence_group_ids'):
            require(member[field] == question[field], f'Placement differs for {question["question_id"]}: {field}')
        if pool.endswith('_heldout'):
            require(not member['component_contains_exposed'] and not member['component_official_mapping_unresolved']
                    and not member['component_version_equivalence_unresolved'] and member['both_states_annotated'],
                    'Heldout includes exposed or unresolved component')
        bucket = groups[pool]
        bucket['questions'].add(question['question_id'])
        bucket['pairs'].add(question['pair_id'])
        for name in ('member_id', 'dependency_group_id', 'homology_component_id'):
            bucket[name].add(member[name])
        for name in ('pdb_ids', 'sequence_group_ids', 'source_groups'):
            bucket[name].update(member[name])
        bucket['domain_keys'].update(map(tuple, member['domain_keys']))
    overlaps = {}
    for field in groups['main_heldout']:
        development = groups['main_development'][field] | groups['auxiliary_development'][field]
        heldout = groups['main_heldout'][field] | groups['auxiliary_heldout'][field]
        overlaps[field] = len(development & heldout)
        require(not overlaps[field], 'Development/heldout overlap: ' + field)
    return {pool: {k: len(v) for k, v in stats.items()} for pool, stats in groups.items()}, overlaps


DUAL = {'dual': 'AB', 'dual_swapped': 'BA', 'identical': 'AA'}
EXPECTED = {(c, s) for c in CONDITIONS for s in ((DUAL[c],) if c in DUAL else ('A', 'B'))}
BASE_KEYS = {'task', 'sequence', 'query_atoms', 'contact_cutoff_angstrom'}


def audit_single_controls(original, opposite, variants, state):
    coordinates = original['coordinates']
    context = {key: original[key] for key in BASE_KEYS}
    query = context['query_atoms']
    def visible(condition):
        return variants[condition, state][0]

    # This fixed proper rotation and translation apply to the entire visible neighborhood.
    rotated = {atom: [z + 31, -x - 17, -y + 8] for atom, (x, y, z) in coordinates.items()}
    require(visible('se3') == {**original, 'coordinates': rotated}, 'SE(3) control mismatch')
    renamed = {atom: f"renamed_chain:{3 * int(atom.split(':')[1]) + 101}:CA" for atom in coordinates}
    require(len(set(renamed.values())) == len(coordinates), 'Renumbering is not one to one')
    require(visible('renumber') == {**original, 'query_atoms': [renamed[a] for a in query],
            'coordinates': {renamed[a]: xyz for a, xyz in coordinates.items()}}, 'Renumber control mismatch')
    require(visible('structure_replaced') == opposite, 'Structure replacement mismatch')
    require(visible('anonymized') == {**original, 'sequence': 'X' * len(original['sequence'])}, 'Identity masking mismatch')
    require(visible('sequence_only') == context, 'Sequence-only control mismatch')
    missing = query[-1]
    require(visible('missing_atom') == {**context, 'missing_atoms': [missing],
            'coordinates': {a: xyz for a, xyz in coordinates.items() if a != missing}}, 'Missing-atom control mismatch')
    facts = visible('facts')
    require({k: facts[k] for k in BASE_KEYS} == context and facts['distance_fact']['atom_pair'] == query
            and math.isclose(facts['distance_fact']['distance_angstrom'], math.dist(*(coordinates[a] for a in query)),
                             rel_tol=0, abs_tol=1e-6), 'Distance fact differs from supplied coordinates')


def audit_question(question, rows, targets):
    variants = {}
    for row in rows:
        rid = row['request_id']
        condition, state = row['condition'], row['state']
        key = (condition, state)
        target = targets.pop(rid)
        require(key not in variants and key in EXPECTED, f'Invalid or duplicate condition/state for {rid}')
        require(row['protocol'] == ('dual' if condition in DUAL else 'single'), 'Protocol mismatch: ' + rid)
        require(digest_text(row['prompt']) == row['prompt_sha256'], 'Prompt hash mismatch: ' + rid)
        for field in ('question_id', 'pair_id', 'pool', 'homology_component_id', 'dependency_group_id', 'tier'):
            require(question[field] == row[field], 'Admission mismatch: ' + rid)
        for field in ('question_id', 'pair_id', 'pool', 'sequence_group_id', 'homology_component_id', 'dependency_group_id',
                      'condition', 'state', 'protocol', 'prompt_sha256', 'tier'):
            require(row[field] == target[field], 'Evaluator join mismatch: ' + rid)
        payload = parse_payload(row['prompt'])
        expected_keys = {'coordinates'}
        if condition in DUAL:
            expected_keys = {'coordinates_A', 'coordinates_B'}
        elif condition == 'sequence_only':
            expected_keys = set()
        elif condition == 'missing_atom':
            expected_keys = {'missing_atoms', 'coordinates'}
        elif condition == 'facts':
            expected_keys = {'distance_fact'}
        require(set(payload) == BASE_KEYS | expected_keys, 'Unexpected model-visible fields: ' + rid)
        prediction = solve(row['prompt'])
        require(prediction['abstain'] == target['expected_abstain'], 'Abstain mismatch: ' + rid)
        for field in (('answer_A', 'answer_B', 'change') if condition in DUAL else ('answer',)):
            require(prediction[field] == target[field], 'Reference label mismatch: ' + rid)
        for field, value in prediction['evidence'].items():
            if isinstance(value, (int, float)):
                require(math.isclose(value, target[field], rel_tol=0, abs_tol=1e-6), 'Reference distance mismatch: ' + rid)
            else:
                require(value == target[field], 'Reference evidence mismatch: ' + rid)
        variants[key] = (payload, row['prompt_sha256'])
    require(set(variants) == EXPECTED, 'Incomplete question: ' + question['question_id'])
    require(variants['sequence_only', 'A'] == variants['sequence_only', 'B'], 'Sequence-only states distinguishable')
    a, b = [variants['coordinates', state][0] for state in ('A', 'B')]
    require(a['sequence'] == b['sequence'] and {digest_text(a['sequence'])} == set(question['sequence_group_ids']),
            'Sequence identity mismatch')
    require(a['query_atoms'] == b['query_atoms'] and a['coordinates'].keys() == b['coordinates'].keys(), 'Visibility mismatch')
    for state, original, opposite in [('A', a, b), ('B', b, a)]:
        audit_single_controls(original, opposite, variants, state)
    for condition, state in DUAL.items():
        first, second = [variants['coordinates', s][0]['coordinates'] for s in state]
        visible = variants[condition, state][0]
        common = {key: a[key] for key in BASE_KEYS}
        require(visible == {**common, 'task': 'ca_contact_change', 'coordinates_A': first, 'coordinates_B': second},
                'Double-state context or order mismatch')


def verify():
    plan = DEFAULT_OUT
    lock = verify_plan(plan)
    admissions = unique(read_jsonl(plan / 'admission_index.jsonl'), 'question_id')
    pools, overlaps = audit_placement(admissions)
    cohorts = load(plan / 'cohorts.json')
    scheduled = set()
    for pool, cohort in cohorts.items():
        ids = {q for q, row in admissions.items() if row['pool'] == pool}
        require(not cohort['model_outcomes_used'] and len(ids) == len(cohort['full_question_ids'])
                and ids == set(cohort['full_question_ids']) and set(cohort['diagnostic_question_ids']) <= ids,
                'Cohort inconsistent with admission: ' + pool)
        scheduled.update(ids)
    targets = unique(read_jsonl(plan / 'contact_targets_evaluator_only.jsonl'), 'request_id')
    total = len(targets)
    by_condition = Counter()
    with (plan / 'contact_requests.jsonl').open(encoding='utf-8') as stream:
        for qid, grouped in groupby(map(json.loads, stream), key=lambda row: row['question_id']):
            require(qid in scheduled, 'Repeated, quarantined or unscheduled question: ' + qid)
            scheduled.remove(qid)
            rows = list(grouped)
            audit_question(admissions[qid], rows, targets)
            by_condition.update(r['condition'] for r in rows)
    require(not scheduled and not targets, 'Unmatched scheduled question or private target')
    pocket, = [r for r in load(plan / 'task_registry.json') if r['tier'] == 'pocket_opening']
    require(pocket['accuracy'] is None and pocket['evaluation_status'] == 'not_evaluated' and pocket['eligible_questions'] == 0,
            'Pocket opening without validated labels must remain unscored')
    return {'frozen_experiment_sha256': sha256(plan / 'experiment.lock.json'), 'frozen_at_utc': lock['created_at_utc'],
            'locked_files_verified': sum(len(lock[k]) for k in ('files', 'inputs_sha256', 'code_sha256')),
            'pools': pools, 'development_heldout_overlap': overlaps, 'frozen_requests_checked': total,
            'requests_by_condition': dict(sorted(by_condition.items())), 'pocket_accuracy': None}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
