"""State-copy and chain-order controls on the frozen auxiliary tasks."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from conformation_grounding import release_task_recompute as geometry
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.paper_protocol import unique, verify_plan
from evaluation.offline_representation import PLAN, RELEASE, conservative_blocks, freeze_files, require, verify_files


DEFAULT = ROOT / 'experiments/local_followup_20261107/auxiliary_geometry'


def label(a, b, task, metric):
    if task == 'distance':
        return 'stable' if abs(b-a) <= .5 else ('increased' if b > a else 'decreased')
    cutoff = {'CA': 8., 'heavy': 4.5}.get(metric)
    require(cutoff is not None, 'Unrecognized interface metric: '+str(metric))
    return { (True, True):'retained', (True, False):'lost', (False, True):'gained', (False, False):'absent' }[a < cutoff, b < cutoff]


def directional(query, state, structure):
    left, right = state['chains']
    i, j = query['positions']
    def measure(p, q):
        a = geometry.residue_xyz(structure, left, p, query['metric'], state['assembly_id'])
        b = geometry.residue_xyz(structure, right, q, query['metric'], state['assembly_id'])
        return min(math.dist(x, y) for x in a for y in b)
    return measure(i, j), measure(j, i)


def run(output):
    verify_plan(PLAN)
    source = RELEASE/'tasks'
    manifest = load(source/'manifest.sha256.json')
    for rel in ('pairs.jsonl', 'questions.jsonl', 'recompute.py'):
        require(sha256(source/rel) == manifest[rel], 'Source package changed')
    require(sha256(geometry.__file__) == manifest['recompute.py'], 'Geometry implementation differs from the release')
    protocol = dict(post_hoc=True, source_plan=sha256(PLAN/'experiment.lock.json'), task_source=sha256(source/'manifest.sha256.json'),
         code_sha256=sha256(__file__), cohort='All admitted auxiliary_development and auxiliary_heldout cases, frozen routing. No quarantined cases.',
         controls='Symmetric interchain minimum of both residue orientations versus either single orientation; physical chain exchange with the symmetric minimum. For interface and distance tasks separately, copy A distance into B. Raw assembly-aware coordinates only.',
         evaluation='Compare each predicted contact transition or distance-change class to the frozen label. Descriptive question counts and fixed full-pool blocks, no population-level inference.')
    if (output/'protocol.json').exists():
        require(load(output/'protocol.json') == protocol, 'Changed auxiliary analysis protocol')
    else:
        dump(output/'protocol.json', protocol)
    if (output/'results.lock.json').exists():
        verify_files(output)
        return
    pairs = unique(read_jsonl(source/'pairs.jsonl'), 'pair_id')
    cases = read_jsonl(PLAN/'auxiliary_cases_evaluator_only.jsonl')
    public = unique(read_jsonl(source/'questions.jsonl'), 'question_id')
    unique(cases, 'question_id')
    groups = defaultdict(list)
    for q in cases:
        require(q['pool'] in ('auxiliary_development', 'auxiliary_heldout'), 'Unexpected auxiliary routing')
        require(all(q[k] == v for k,v in public[q['question_id']].items()), 'Public task differs from frozen case')
        groups[q['pair_id']].append(q)
    pools = {p: conservative_blocks([q for q in cases if q['pool'] == p]) for p in {q['pool'] for q in cases}}
    rows = []
    files = set()
    for pid, queries in groups.items():
        pair = pairs[pid]
        cache = {}
        for state, record in pair['states'].items():
            path = geometry.safe_path(source, record['path'])
            require(sha256(path) == record['sha256'], 'Raw CIF checksum differs')
            files.add(record['sha256'])
            structure = geometry.read_cif(path)
            geometry.check_state_identity(structure['doc'], record)
            for chain in record['chains']:
                require(structure['sequences'][chain['label_chain']] == chain['chemical_sequence'], 'Wrong chain chemistry')
            cache[state] = structure
        for q in queries:
            task, metric = q['task'], q.get('metric')
            query = {k:q[k] for k in ('task','positions','metric','definition') if k in q}
            distances, swap_distance, orientations = {}, {}, {}
            for s, state in pair['states'].items():
                structure = cache[s]
                distances[s] = geometry.distance_for(query, state, structure)
                if task == 'interface':
                    orientations[s] = directional(query, state, structure)
                    swap = dict(state, chains=state['chains'][::-1])
                    swap_distance[s] = geometry.distance_for(query, swap, structure)
                    require(abs(min(orientations[s])-distances[s]) < 1e-9 and abs(swap_distance[s]-distances[s]) < 1e-9, 'Symmetric interface depends on chain order')
            a, b = distances['A'], distances['B']
            predicted = {'geometry':label(a,b,task,metric), 'reuse_state_A':label(a,a,task,metric)}
            if task == 'interface':
                predicted.update(orientation_ij=label(orientations['A'][0],orientations['B'][0],task,metric),
                                 orientation_ji=label(orientations['A'][1],orientations['B'][1],task,metric),
                                 symmetric_chain_exchange=label(swap_distance['A'],swap_distance['B'],task,metric))
            diff = max(abs(distances[s]-q['distances_angstrom'][s]) for s in ('A','B'))
            require(diff < 1e-4 and predicted['geometry'] == q['label'], 'Frozen auxiliary label mismatch')
            rows.append(dict(question_id=q['question_id'], pair_id=pid, block_id=pools[q['pool']][pid], pool=q['pool'], tier=q['tier'],
                             task=task, truth=q['label'], distances=distances, directional_distances=orientations, predictions=predicted,
                             max_original_distance_error=diff))
    summary = {}
    for pool in pools:
        summary[pool] = {}
        for task in ('interface','distance'):
            subset = [r for r in rows if r['pool'] == pool and r['task'] == task]
            if not subset:
                continue
            summary[pool][task] = {}
            for tier in ['all'] + sorted({r['tier'] for r in subset}):
                local = [r for r in subset if tier == 'all' or r['tier'] == tier]
                summary[pool][task][tier] = dict(questions=len(local), pairs=len({r['pair_id'] for r in local}),
                    blocks=len({r['block_id'] for r in local}), true_labels=dict(Counter(r['truth'] for r in local)),
                    correct={k:sum(r['truth'] == r['predictions'][k] for r in local) for k in local[0]['predictions']})
    write_jsonl(output/'cases_private.jsonl', rows)
    dump(output/'summary.json', dict(cases=len(rows), unique_raw_CIF_files=len(files),
         max_coordinate_replay_error_angstrom=max(r['max_original_distance_error'] for r in rows), pools=summary,
         GPU_hours=0, upload_bytes=0, paid_API_calls=0, language_model_calls=0, pocket_opening_accuracy=None))
    freeze_files(output, ['protocol.json','cases_private.jsonl','summary.json'], 'results.lock.json')
    print('Completed auxiliary cases:',len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    run(parser.parse_args().output)
