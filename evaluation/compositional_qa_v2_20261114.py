"""Freeze missing contact-composition and interface-geometry question types.

Ground truth is evaluator-only. This reuses previously observed structure pools,
and is explicitly a new exploratory task protocol, not a fresh blind test.
"""
from __future__ import annotations
import copy
from collections import Counter, defaultdict
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from scipy.spatial.distance import cdist
from tokenizers import Tokenizer

from conformation_grounding.io import ROOT, dump, load, read_jsonl, write_jsonl, sha256

EXP = ROOT / 'experiments/md_reaudit_20261114/compositional_qa_v2'
OUT = ROOT / 'review/md_reaudit_20261114/compositional_qa_v2'
STATE_ROWS = ROOT / 'experiments/heldout_representations_20261106/scored/evaluation_rows_private.jsonl'
MANIFEST = ROOT / 'review/release_completion_20261025/public_exports/filtered_final/payload/contact/manifest.jsonl'
INTERFACES = [ROOT / 'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl',
              ROOT / 'review/remaining_tasks_20261113/atcase/selected_cases.jsonl']
SURFACES = ROOT / 'review/contact_paper_20261109/interface/pairs.jsonl'
CONDITIONS = ['coordinates', 'facts', 'se3', 'swapped', 'sequence', 'missing_B']
CHANGE = {(False, False): 'absent', (False, True): 'gained', (True, False): 'lost', (True, True): 'retained'}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def immutable(p, value):
    if p.exists():
        assert load(p) == value, 'Frozen protocol changed'
    else:
        dump(p, value)


def freeze():
    sources = [STATE_ROWS, MANIFEST, *INTERFACES, SURFACES]
    protocol = dict(date='2026-11-14', original_md_lines=[140, 141, 175, 176, 177, 181, 282, 315, 328, 335],
        scope='New task-level diagnostic on previously inspected structural pools. No new untouched holdout or population-generalization claim. Each task and condition scored separately.',
        contact_selection='Enumerate triples of distinct original CA queries within the same structure pair. Conjunction: up to4 triples per Boolean A/B transition, one per conservative group globally, SHA order. Then ranking:16 further distinct groups, each three absolute distance changes separated by >0.5A, SHA order. Report unattained quotas; never change rule to fill a class. All actual source states and questions retained in provenance.',
        ranking='Rank three labeled pairs by decreasing abs(distance_B-distance_A); also return both distances and signed deltas. No ties in selected source truth.',
        conjunction='Whether all three specified CA pairs simultaneously satisfy distance<8A, separately in A and B. Return two booleans, their four-way transition, and all six distances.',
        interface_selection='Complete previously audited hemoglobin and ATCase assemblies; retain all copies of both partner types. Enumerate fixed common-CA fragments/patches using positions at stride5 (six-residue direction fragments) or stride1 (two-residue contact regions). Per family/task choose first2 changed and first2 stable by hash, and report any missing quota. Selection uses geometry only, before new model generation.',
        angle='Minimum unsigned angle in degrees among all pairs of N-to-C fragment vectors, one from each partner type. All physical chain copies retained. This copy-permutation-invariant assembly descriptor is not a unique matched-subunit rotation. Changed abs(delta)>=5deg; stable abs(delta)<=1deg; other candidates excluded.',
        counts='Number of physical inter-partner CA pairs from the same two positions per partner, across all copies, distance strictly<8A. Every physical pair counted once, no homomer orientation collapse. Require every candidate distance >=0.25A away from8A; changed count differs, stable nonzero count equal.',
        BSA='Two existing matched-complete-heavy-residue homodimer cases. LLM receives isolated monomer SASAs and complex SASA, all from archived 960-point calculations, and computes total_BSA=SASA1+SASA2-SASAcomplex, never divided by2. Facts-only arithmetic/control extension; not all-atom surface calculation by the LLM.',
        conditions=CONDITIONS, BSA_conditions=['surface_facts', 'swapped_surface_facts', 'same_A_surface_facts', 'missing_B_surface_facts', 'missing_all_surface_facts'],
        controls='90degree proper rotation plus [11,-7,3] applied to entire assembly; A/B swap; same fixed query identifiers. Sequence or missing-B controls require appropriate nulls, preserve available A measurements, and abstain. No hidden targets or source identities in prompts.',
        scoring='Strict JSON object with exact task fields; no fence stripping or answer repair. Labels/ranking, numerical evidence and complete answer reported separately; fixed denominator includes all failures. Contact distance/signed-delta tolerance0.5A; angle1deg, with0.5/2deg evidence sensitivity, stable direction band abs(delta)<=1deg; counts exact integers; BSA1A2 tolerance. Confidence intervals only for >=8 conservative groups, resampling groups, never chain copies/questions.',
        angle_calibration_note='Exploratory geometric tolerance specified before this run; not claimed to have been tuned using model answers or independently expert-calibrated.',
        model='Qwen/Qwen3.5-9B', base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        generation=dict(device='cpu', dtype='float32', do_sample=False, max_new_tokens=256, max_input_tokens=4096, batch=8),
        source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}, script_sha256=sha256(__file__))
    immutable(EXP / 'protocol.json', protocol)
    return protocol


def contacts():
    rows = read_jsonl(STATE_ROWS)
    byq, bypair = defaultdict(dict), defaultdict(list)
    sequences = {r['pair_id']: r['sequence'] for r in read_jsonl(MANIFEST)}
    for r in rows:
        byq[r['question_id']][r['state']] = r
    for qid, states in byq.items():
        assert set(states) == {'A', 'B'}
        a = states['A']
        ds = {s: math.dist(*r['query_coordinates']) for s, r in states.items()}
        bypair[a['pair_id']].append(dict(source_question_id=qid, positions=a['positions'], states=states,
                                       distances=ds, group=a['block_id']))
    conjunctions, rankings = [], []
    for pid, qs in bypair.items():
        for triple in combinations(sorted(qs, key=lambda q: q['source_question_id']), 3):
            ids = [q['source_question_id'] for q in triple]
            base = dict(pair_id=pid, group=triple[0]['group'], selection_hash=digest('|'.join(ids)),
                        source_question_ids=ids, sequence=sequences[pid], queries=[], coordinates={s: {} for s in ('A', 'B')})
            for letter, q in zip('PQR', triple):
                atoms = ['chain_1:'+str(i)+':CA' for i in q['positions']]
                base['queries'].append(dict(id=letter, atoms=atoms))
                for s in ('A', 'B'):
                    for atom, xyz in zip(atoms, q['states'][s]['query_coordinates']):
                        if atom in base['coordinates'][s]:
                            assert base['coordinates'][s][atom] == xyz
                        base['coordinates'][s][atom] = xyz
            actual = [all(q['distances'][s] < 8 for q in triple) for s in ('A', 'B')]
            conjunctions.append(dict(**base, task='contact_conjunction', selection_stratum=CHANGE[tuple(actual)]))
            changes = sorted(abs(q['distances']['B'] - q['distances']['A']) for q in triple)
            if min(np.diff(changes)) > .5:
                rankings.append(dict(**base, task='contact_ranking', selection_stratum='clear_order'))
    selected, used = [], set()
    audit = {}
    for label in ('gained', 'lost', 'retained', 'absent'):
        count = 0
        for q in sorted((q for q in conjunctions if q['selection_stratum'] == label), key=lambda q: q['selection_hash']):
            if q['group'] in used:
                continue
            selected.append(q)
            used.add(q['group'])
            count += 1
            if count == 4:
                break
        audit[label] = dict(selected=count, target=4, candidate_triples=sum(q['selection_stratum'] == label for q in conjunctions))
    count = 0
    for q in sorted(rankings, key=lambda q: q['selection_hash']):
        if q['group'] in used:
            continue
        selected.append(q)
        used.add(q['group'])
        count += 1
        if count == 16:
            break
    audit['ranking'] = dict(selected=count, target=16, candidate_triples=len(rankings))
    return selected, audit


def angle(x, y):
    u, v = np.diff(np.asarray(x), axis=0)[0], np.diff(np.asarray(y), axis=0)[0]
    assert min(np.linalg.norm(u), np.linalg.norm(v)) > 1e-4
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def physical(q, side):
    coords = q['coordinates'][side]
    if q['task'].startswith('contact_'):
        return [math.dist(*(coords[a] for a in query['atoms'])) for query in q['queries']]
    if q['task'] == 'interface_angle':
        return [angle([coords[a] for a in x], [coords[a] for a in y]) for x, y in product(q['fragments']['X'], q['fragments']['Y'])]
    if q['task'] == 'interface_count':
        return cdist([coords[a] for a in q['regions']['X']], [coords[a] for a in q['regions']['Y']]).ravel().tolist()
    raise ValueError(q['task'])


def interfaces():
    selected, inventories = [], []
    for source in INTERFACES:
        case, = read_jsonl(source)
        states = case['states']
        hashes = sorted({c['sequence_sha256'] for c in states['A']['chains']})
        assert len(hashes) == 2
        copies = {s: {k: [c for c in states[s]['chains'] if c['sequence_sha256'] == h] for k, h in zip('XY', hashes)} for s in ('A', 'B')}
        assert all(len(copies['A'][k]) == len(copies['B'][k]) for k in 'XY')
        common = {k: set.intersection(*(set(int(p) for p in c['ca']) for s in ('A', 'B') for c in copies[s][k])) for k in 'XY'}
        for task, length, stride in [('interface_angle', 6, 5), ('interface_count', 2, 1)]:
            windows = {k: [(start, start + length - 1) for start in range(1, max(common[k]) - length + 2, stride)
                           if set(range(start, start + length)) <= common[k]] for k in 'XY'}
            candidates = []
            for wx, wy in product(windows['X'], windows['Y']):
                base = dict(task=task, pair_id=case['pair_id'], group=case['group'], source_path=source.relative_to(ROOT).as_posix(),
                    sequences={k: copies['A'][k][0]['sequence'] for k in 'XY'}, coordinates={s: {} for s in ('A', 'B')},
                    selection_hash=digest(case['pair_id']+'|'+task+'|'+str(wx)+'|'+str(wy)),
                    fragments={k: [] for k in 'XY'}, regions={k: [] for k in 'XY'}, atom_provenance={s: {} for s in ('A', 'B')})
                for k, window in zip('XY', (wx, wy)):
                    for i in range(len(copies['A'][k])):
                        names = [f'{k}{i+1}:{p}:CA' for p in window]
                        base['fragments'][k].append(names)
                        base['regions'][k].extend(names)
                        for s in ('A', 'B'):
                            c = copies[s][k][i]
                            for atom, pos in zip(names, window):
                                base['coordinates'][s][atom] = c['ca'][str(pos)]
                                base['atom_provenance'][s][atom] = dict(source_path=states[s]['source_path'],
                                    source_sha256=states[s]['sha256'], assembly_id=states[s]['assembly_id'],
                                    label_chain=c['label_chain'], operation_id=c['operation_id'], label_seq_id=pos)
                values = {s: physical(base, s) for s in ('A', 'B')}
                if task == 'interface_angle':
                    d = min(values['B']) - min(values['A'])
                    stratum = 'changed' if abs(d) >= 5 else ('stable' if abs(d) <= 1 else None)
                else:
                    if min(abs(x - 8) for s in ('A', 'B') for x in values[s]) < .25:
                        continue
                    counts = {s: sum(x < 8 for x in values[s]) for s in ('A', 'B')}
                    stratum = 'changed' if counts['A'] != counts['B'] else ('stable' if counts['A'] else None)
                if stratum:
                    base['selection_stratum'] = stratum
                    candidates.append(base)
            for label in ('changed', 'stable'):
                eligible = sorted((q for q in candidates if q['selection_stratum'] == label), key=lambda q: q['selection_hash'])
                chosen = eligible[:2]
                selected.extend(chosen)
                inventories.append(dict(group=case['group'], task=task, stratum=label, candidates=len(eligible), selected=len(chosen), quota=2))
    return selected, inventories


def surfaces():
    out = []
    for r in read_jsonl(SURFACES):
        surface = r['metrics']['heavy']['surface']
        out.append(dict(task='interface_BSA', pair_id=r['pair_id'], group='BSA_'+r['pair_id'],
            source_path=SURFACES.relative_to(ROOT).as_posix(), selection_hash=digest('BSA|'+r['pair_id']),
            surface_facts={s: surface[s]['960'] for s in ('A', 'B')},
            matched_positions=r['metrics']['heavy']['positions']))
    return out


def expected(q, condition):
    present = {s: condition != 'sequence' and 'missing_all' not in condition and not (s == 'B' and 'missing_B' in condition) for s in ('A', 'B')}
    values = {}
    for s in ('A', 'B'):
        origin = ('B' if s == 'A' else 'A') if 'swapped' in condition else ('A' if condition == 'same_A_surface_facts' else s)
        if not present[s]:
            values[s] = None
        elif q['task'] == 'interface_BSA':
            f = q['surface_facts'][origin]
            values[s] = sum(f['monomer_SASA_A2']) - f['dimer_SASA_A2']
        else:
            raw = physical(q, origin)
            values[s] = min(raw) if q['task'] == 'interface_angle' else (sum(v < 8 for v in raw) if q['task'] == 'interface_count' else raw)
    available = all(present.values())
    a, b = values['A'], values['B']
    if q['task'] == 'contact_ranking':
        delta = [y - x for x, y in zip(a, b)] if available else [None] * 3
        rank = sorted(range(3), key=lambda i: -abs(delta[i])) if available else None
        return dict(distances_A=a if a is not None else [None]*3, distances_B=b if b is not None else [None]*3,
                    delta_B_minus_A=delta, ranking=[q['queries'][i]['id'] for i in rank] if rank is not None else None, abstain=not available)
    if q['task'] == 'contact_conjunction':
        aa, bb = all(d < 8 for d in a) if a is not None else None, all(d < 8 for d in b) if b is not None else None
        return dict(all_A=aa, all_B=bb, change=CHANGE[aa, bb] if available else None,
                    distances_A=a if a is not None else [None]*3, distances_B=b if b is not None else [None]*3, abstain=not available)
    delta = b - a if available else None
    return dict(value_A=a, value_B=b, delta_B_minus_A=delta,
                change=('stable' if q['task'] == 'interface_angle' and abs(delta) <= 1 else 'increased' if delta > 0 else 'decreased' if delta < 0 else 'stable') if available else None, abstain=not available)


def prompt(q, condition):
    if q['task'] == 'contact_ranking':
        instruction = 'For each of the three specified CA pairs, compute distance in each state and signed delta B-A. Rank pair IDs by DECREASING ABSOLUTE delta. Return exactly distances_A (3 numbers), distances_B (3 numbers), delta_B_minus_A (3 numbers), ranking (3 pair IDs), abstain (boolean). Arrays follow query order.'
    elif q['task'] == 'contact_conjunction':
        instruction = 'For each state, determine whether ALL THREE specified CA pairs simultaneously have distance strictly less than8 angstrom. Return exactly all_A, all_B (booleans), change (gained/false-to-true, lost/true-to-false, retained/true-to-true, absent/false-to-false), distances_A, distances_B (three numbers each, in query order), abstain (boolean).'
    elif q['task'] == 'interface_angle':
        instruction = 'For each state, make an N-to-C vector from the first to second CA of EACH listed fragment. Compute unsigned angles in degrees between EVERY X vector and EVERY Y vector, retaining all chain copies. value_A/value_B are the MINIMUM angles in each state. delta_B_minus_A=value_B-value_A. Return exactly value_A,value_B,delta_B_minus_A,change (increased,decreased,stable),abstain (boolean). For this angular task, change=stable when abs(delta)<=1degree; otherwise increased or decreased.'
    elif q['task'] == 'interface_count':
        instruction = 'For each state, count all physical CA pairs with one listed atom in region X and one in region Y whose Euclidean distance is STRICTLY LESS THAN8 angstrom. Every physical pair counts once. Retain all chain copies; do not merge symmetry-related pairs. Return exactly value_A,value_B (integer counts),delta_B_minus_A (integer B-A),change (increased,decreased,stable),abstain (boolean).'
    else:
        instruction = 'Compute TOTAL buried solvent-accessible area in angstrom squared: BSA=SASA_monomer1+SASA_monomer2-SASA_complex. Do not divide by2. Supplied areas use the same matched complete-heavy-residue mask and surface protocol in both states. Return exactly value_A,value_B,delta_B_minus_A (B-A),change (increased,decreased,stable),abstain (boolean).'
    instruction += ' Use only supplied evidence. Output one JSON object, no markdown or prose. If a state lacks required geometry, its numeric fields must be null (three nulls for a distance array), and dependent delta/ranking/change fields must be null. Preserve computable A values. With missing geometry set abstain=true. Identical sequence alone does not establish equal geometry.\nInput:\n'
    payload = {k: q[k] for k in ('queries', 'fragments', 'regions') if k in q}
    payload['units'] = 'angstrom' if 'angle' not in q['task'] else 'coordinates in angstrom; angles in degrees'
    if condition == 'sequence':
        payload['sequences'] = q.get('sequences', {'chain_1': q.get('sequence')})
    elif q['task'] == 'interface_BSA':
        for s in ('A', 'B'):
            if 'missing_all' in condition or (s == 'B' and 'missing_B' in condition):
                continue
            origin = ('B' if s == 'A' else 'A') if 'swapped' in condition else ('A' if 'same_A' in condition else s)
            f = q['surface_facts'][origin]
            payload[s] = dict(SASA_monomers=f['monomer_SASA_A2'], SASA_complex=f['dimer_SASA_A2'])
    elif condition == 'facts':
        kind = 'angle_degrees_all_X_Y_combinations' if q['task'] == 'interface_angle' else 'distance_angstrom_all_X_Y_pairs' if q['task'] == 'interface_count' else 'query_distances_angstrom'
        for s in ('A', 'B'):
            payload[s] = {kind: [round(v, 6) for v in physical(q, s)]}
    else:
        for s in ('A', 'B'):
            if s == 'B' and condition == 'missing_B':
                continue
            origin = ('B' if s == 'A' else 'A') if condition == 'swapped' else s
            coords = copy.deepcopy(q['coordinates'][origin])
            if condition == 'se3':
                coords = {a: [-x[1]+11, x[0]-7, x[2]+3] for a, x in coords.items()}
            payload[s] = {'coordinates': {a: [round(v, 6) for v in x] for a, x in coords.items()}}
    return instruction + json.dumps(payload, separators=(',', ':'), ensure_ascii=True)


def build():
    protocol = freeze()
    cq, ca = contacts()
    iq, ia = interfaces()
    questions = cq + iq + surfaces()
    requests, targets = [], []
    tokenizer_path = ROOT / 'resources/qwen35_27b_20261027/tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    maximum = 0
    for q in questions:
        q['question_id'] = 'M'+digest(q['task']+'|'+q['selection_hash'])[:20]
        conditions = protocol['BSA_conditions'] if q['task'] == 'interface_BSA' else CONDITIONS
        for condition in conditions:
            text = prompt(q, condition)
            n = len(tokenizer.encode(text, add_special_tokens=False).ids)
            assert n + 60 <= 4096, (q['task'], condition, n)
            maximum = max(maximum, n)
            meta = {k: q[k] for k in ('question_id', 'pair_id', 'group', 'task')}
            meta.update(condition=condition, request_id=digest(q['question_id']+'|'+condition)[:24])
            requests.append(dict(**meta, prompt=text, prompt_sha256=digest(text)))
            targets.append(dict(**meta, expected=expected(q, condition)))
    write_jsonl(EXP / 'questions_private.jsonl', questions)
    write_jsonl(EXP / 'requests.jsonl', requests)
    write_jsonl(EXP / 'targets_private.jsonl', targets)
    dump(OUT / 'selection_audit.json', dict(contact=ca, interface=ia, questions=dict(Counter(q['task'] for q in questions)),
        requests=len(requests), max_prompt_tokens_without_chat=maximum, tokenizer_sha256=sha256(tokenizer_path),
        contact_groups=len({q['group'] for q in cq}), interface_families=len({q['group'] for q in iq})))
    print('QUESTIONS', dict(Counter(q['task'] for q in questions)), 'REQUESTS', len(requests), 'MAX_TOKENS', maximum, flush=True)


if __name__ == '__main__':
    build()
