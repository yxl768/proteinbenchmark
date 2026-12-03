"""Replay archived structure evidence and record the AI review for new controls."""

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.publication_contact import deposited_chemistry, known_preparation_reasons
from evaluation.distance_family_expansion_20261129 import AA
from evaluation.distance_panel_protocol_20261129 import classify, digest, question


NAME = 'distance_ai_review_20261201'
BASE = 'distance_family_expansion_20261129'
WAVES = ('functional_panel_expansion_20261129', 'functional_wave2_20261130',
         'functional_wave3_20261130', 'functional_wave45_20261201')
EXP = ROOT / 'experiments' / NAME
OUT = ROOT / 'review' / NAME
REVIEW = ROOT / 'review' / BASE
GEOMETRY_EPS = 1e-9
VISIBLE_EPS = 2e-4


def keyed(rows):
    by_id = {row['question_id']: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate question in source ledger')
    return by_id


def freeze(path, data):
    if path.exists():
        if load(path) != data:
            raise ValueError(f'Conflicting frozen artifact: {path}')
    else:
        dump(path, data)


def corpus():
    """Read the unchanged queues plus outstanding flagged rows outside the queues."""
    main_path = ROOT / 'experiments' / BASE / 'common_questions_private.json'
    quality_path = REVIEW / 'source_quality_audit.jsonl'
    queue_path = REVIEW / 'human_review_queue.json'
    joined_path = ROOT / 'experiments' / WAVES[-1] / 'family_components.json'
    group_path = ROOT / 'experiments' / BASE / 'family_components.json'
    qs, quality = keyed(load(main_path)), keyed(read_jsonl(quality_path))
    queue = keyed(load(queue_path))
    if len(qs) != 86 or qs.keys() != quality.keys() or len(queue) != 57 or not queue.keys() <= qs.keys():
        raise ValueError('Main question/quality/queue identity mismatch')
    if len({qs[i]['group'] for i in queue}) != len(queue):
        raise ValueError('The existing main queue must have one question per conservative group')
    joined = load(joined_path)['members']
    old_groups = load(group_path)['members']
    mapping = defaultdict(set)
    for q in qs.values():
        member = digest(q['sequence'])
        if old_groups[member]['group'] != q['group']:
            raise ValueError(f'Base family identity mismatch: {q["question_id"]}')
        mapping[q['group']].add(joined[member]['group'])
        if q['cohort'] == 'family_isolated' and joined[member]['exposure']:
            raise ValueError(f'New family exposure: {q["question_id"]}')
    if len(mapping) != 57 or any(len(g) != 1 for g in mapping.values()) or len(set.union(*mapping.values())) != 57:
        raise ValueError('Joined family graph changed the source group partition')
    files = [main_path, quality_path, queue_path, joined_path, group_path, REVIEW / 'independent_geometry.jsonl']
    evidence = keyed(read_jsonl(files[-1]))
    rows = []
    for rid, q in qs.items():
        if rid in queue or not quality[rid]['quality_qualified']:
            if rid in queue:
                entry = queue[rid]
                if entry['source_states'] != q['source_states'] or entry['patches'] != q['positions']:
                    raise ValueError(f'Main queue differs from its source question: {rid}')
            rows.append((BASE, q, q['group'], evidence[rid], 'distance_representative' if rid in queue else 'flagged_extra', quality[rid]))
    for wave in WAVES:
        # Use only the representation and result files selected by the existing 14-question index.
        qpath = ROOT / 'experiments' / wave / 'questions_private.json'
        rpath = ROOT / 'review' / wave / 'human_review_queue.json'
        epath = ROOT / 'review' / wave / 'independent_geometry.jsonl'
        files.extend([qpath, rpath, epath])
        prompts, work, independent = keyed(load(qpath)), keyed(load(rpath)), keyed(read_jsonl(epath))
        if prompts.keys() != work.keys() or prompts.keys() != independent.keys():
            raise ValueError(f'Functional sources differ: {wave}')
        for rid, q in prompts.items():
            entry = work[rid]
            if any(entry[k] != q[k] for k in ('source_states', 'positions', 'literature')):
                raise ValueError(f'Functional queue differs from its source question: {rid}')
            group = joined[digest(q['sequence'])]['group']
            rows.append((wave, q, group, independent[rid], 'functional', None))
    if len({row[1]['question_id'] for row in rows}) != len(rows):
        raise ValueError('Review question IDs must be unique')
    return rows, {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


@lru_cache(maxsize=192)
def read_chain(path, expected_sha, pdb_id, label, author):
    p = ROOT / path
    if sha256(p) != expected_sha:
        raise ValueError(f'Unexpected archived coordinate bytes: {pdb_id}')
    doc = MMCIF2Dict(str(p))
    if doc['_entry.id'][0].upper() != pdb_id:
        raise ValueError(f'Incorrect source PDB identity: {pdb_id}')
    entity = dict(zip(doc['_struct_asym.id'], doc['_struct_asym.entity_id']))[label]
    polymer = [(int(i), m) for e, i, m in zip(doc['_entity_poly_seq.entity_id'], doc['_entity_poly_seq.num'],
                 doc['_entity_poly_seq.mon_id']) if e == entity]
    if sorted(i for i, _ in polymer) != list(range(1, len(polymer) + 1)):
        raise ValueError(f'Noncanonical or ambiguous polymer indexing: {pdb_id}')
    sequence = dict(polymer)
    fields = ('label_asym_id', 'auth_asym_id', 'label_seq_id', 'auth_seq_id', 'pdbx_PDB_ins_code',
              'label_atom_id', 'label_comp_id', 'label_alt_id', 'occupancy', 'pdbx_PDB_model_num',
              'Cartn_x', 'Cartn_y', 'Cartn_z', 'B_iso_or_equiv')
    ca = defaultdict(list)
    models = set(doc['_atom_site.pdbx_PDB_model_num'])
    for row in zip(*(doc['_atom_site.'+name] for name in fields)):
        asym, auth, pos, author_pos, ins, atom, mon, alt, occ, model, x, y, z, b = row
        if (asym, auth, atom, model) != (label, author, 'CA', '1') or not pos.isdigit():
            continue
        ca[int(pos)].append({'mon': mon, 'alt': alt, 'occupancy': float(occ), 'xyz': tuple(map(float, (x, y, z))),
                            'author': author_pos if ins in ('.', '?') else author_pos + ins,
                            'b': None if b in ('.', '?') else float(b)})
    valid = {i: a[0] for i, a in ca.items() if len(a) == 1 and a[0]['mon'] == sequence[i]
             and a[0]['alt'] in ('.', '?') and a[0]['occupancy'] == 1.0}
    chem = deposited_chemistry(doc, author, label)
    meta = {'pdb_id': pdb_id, 'author_chain': author, 'label_chain': label, 'source_sha256': expected_sha,
            'method': doc.get('_exptl.method'), 'resolution': doc.get('_refine.ls_d_res_high', doc.get('_em_3d_reconstruction.resolution')),
            'title': doc.get('_struct.title', [''])[0], 'models': sorted(models), 'chemistry': chem,
            'polymer_length': len(sequence), 'valid_CA_count': len(valid)}
    return sequence, valid, meta


def fit_metrics(chains):
    seq, ca_a, _ = chains['A']
    _, ca_b, _ = chains['B']
    common = sorted(ca_a.keys() & ca_b.keys())
    a, b = [np.array([atoms[i]['xyz'] for i in common], dtype=float) for atoms in (ca_a, ca_b)]
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    u, _, vt = np.linalg.svd(b.T @ a)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return len(common) / len(seq), float(np.sqrt(np.mean(np.sum((b @ u @ vt - a) ** 2, axis=1))))


def audit_row(wave, q, group, prior, scope, archived_quality):
    rid = q['question_id']
    chains = {side: read_chain(s['path'], s['sha256'], s['pdb_id'], s['label_chain'], s['author_chain'])
              for side, s in q['source_states'].items()}
    raw, chemistry, errors, maps = {}, [], [], {}
    positions = q['positions']
    for side, (seq, ca, meta) in chains.items():
        if ''.join(AA[seq[i]] for i in sorted(seq)) != q['sequence']:
            errors.append(f'{side}:complete_construct_mismatch')
        if meta['models'] != ['1']:
            errors.append(f'{side}:not_single_model')
        if not all(i in ca for patch in positions for i in patch):
            errors.append(f'{side}:missing_or_ambiguous_query_CA')
            continue
        maps[side] = [[ca[i]['author'] for i in patch] for patch in positions]
        if scope == 'functional':
            expected = [[str(i) for i in patch] for patch in q['literature']['author_positions']]
            if maps[side] != expected:
                errors.append(f'{side}:literature_numbering_mismatch')
        centers = [tuple(math.fsum(ca[i]['xyz'][axis] for i in patch) / len(patch) for axis in range(3))
                   for patch in positions]
        raw[side] = math.dist(*centers)
        d_ref = prior['independent_distances'][side]
        if abs(raw[side] - d_ref) > GEOMETRY_EPS or abs(raw[side] - q['distances'][side]) > GEOMETRY_EPS:
            errors.append(f'{side}:raw_distance_mismatch')
        b = [ca[i]['b'] for patch in positions for i in patch if ca[i]['b'] is not None]
        meta = dict(meta, query_CA_count=sum(map(len, positions)), query_B_range=[min(b), max(b)] if b else None)
        chains[side] = seq, ca, meta
        chemistry += [side + ':' + reason for reason in meta['chemistry']['quarantine_reasons']]
    if chains['A'][0] != chains['B'][0]:
        errors.append('deposited_chemical_sequences_differ')
    a, b = (chains[s][2] for s in 'AB')
    if a['pdb_id'] == b['pdb_id']:
        errors.append('same_deposition_in_natural_pair')
    if a['chemistry']['disulfide_topology'] != b['chemistry']['disulfide_topology']:
        chemistry.append('disulfide_topology_mismatch')
    chemistry += known_preparation_reasons(a['pdb_id'], b['pdb_id'])
    chemistry = sorted(set(chemistry))
    if archived_quality is not None and chemistry != archived_quality['reasons']:
        errors.append('source_quality_ledger_mismatch')
    coverage, rmsd = fit_metrics(chains)
    strict_natural = scope == 'functional' or q['cohort'] == 'family_isolated'
    if strict_natural and (coverage < 0.8 or rmsd < 0.25):
        errors.append('original_natural_pair_admission')
    if abs(coverage - q['common_CA_coverage']) > GEOMETRY_EPS or abs(rmsd - q['global_CA_rmsd']) > GEOMETRY_EPS:
        errors.append('natural_pair_metric_mismatch')
    visible = question(q, 'paired')[1]
    raw_delta = raw['B'] - raw['A'] if len(raw) == 2 else None
    if raw_delta is not None:
        archived_delta = q.get('delta', q['distances']['B'] - q['distances']['A'])
        if abs(raw_delta - archived_delta) > GEOMETRY_EPS or classify(raw_delta) != q['change']:
            errors.append('raw_label_mismatch')
        if strict_natural and 0.25 < abs(raw_delta) <= 0.5:
            errors.append('original_distance_gray_zone')
        if visible['change'] != q['change'] or max(abs(visible['distance_'+s] - raw[s]) for s in 'AB') > VISIBLE_EPS:
            errors.append('visible_label_mismatch')
    return {'question_id': rid, 'wave': wave, 'scope': scope, 'group': group, 'cohort': q['cohort'],
            'family_exposure': q['family_exposure'], 'family_name': q.get('family_name'),
            'positions': positions, 'author_positions_by_state': maps, 'source_states': {s: x[2] for s, x in chains.items()},
            'distance_A': raw.get('A'), 'distance_B': raw.get('B'), 'delta': raw_delta, 'change': q['change'],
            'margin_to_nearest_class_threshold': None if raw_delta is None else abs(abs(raw_delta)-0.5),
            'common_CA_coverage': coverage, 'proper_fit_RMSD': rmsd, 'chemistry_flags': chemistry,
            'literature': q.get('literature'), 'errors': errors}


def prepare_evidence():
    rows, sources = corpus()
    results = []
    for i, fields in enumerate(rows, 1):
        results.append(audit_row(*fields))
        if i % 16 == 0 or i == len(rows):
            print(f'Archived evidence checked {i}/{len(rows)}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'geometry_evidence.jsonl'
    if path.exists():
        if read_jsonl(path) != results:
            raise ValueError('Evidence replay changed; preserve the prior run')
    else:
        write_jsonl(path, results)
    freeze(OUT / 'evidence_receipt.json', {'source_sha256': sources,
           'evidence_sha256': sha256(path), 'script_sha256': sha256(__file__),
           'scope_counts': dict(Counter(r['scope'] for r in results)),
           'issues': {r['question_id']: r['errors'] for r in results if r['errors']}})
    print('EVIDENCE', len(results), 'issues', Counter(e for r in results for e in r['errors']), flush=True)


def decide():
    """Use explicit AI literature and case judgments as the review input for the program."""
    evidence_path = OUT / 'geometry_evidence.jsonl'
    receipt_path = OUT / 'evidence_receipt.json'
    receipt = load(receipt_path)
    if sha256(evidence_path) != receipt['evidence_sha256'] or sha256(__file__) != receipt['script_sha256']:
        raise ValueError('Evidence receipt changed')
    for name, expected in receipt['source_sha256'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'Source changed since evidence replay: {name}')
    literature_path = EXP / 'ai_literature_judgments.json'
    policy_path = EXP / 'review_policy.json'
    literature = load(literature_path)
    policy = load(policy_path)
    evidence = read_jsonl(evidence_path)
    if {r['family_name'] for r in evidence if r['scope'] == 'functional'} != literature.keys():
        raise ValueError('Every functional family needs an explicit AI literature judgment')
    decisions = []
    for row in evidence:
        case = literature.get(row['family_name'])
        if row['errors']:
            decision = 'needs_discussion'
            reason = ', '.join(row['errors'])
        elif row['chemistry_flags']:
            decision = 'geometry_only_flagged'
            reason = 'The archived C-alpha label replays. The recorded chemistry flags restrict interpretation and eligibility for the new controls.'
        elif case and not case['supports_benchmark_region']:
            decision = 'needs_discussion'
            reason = case['judgment']
        else:
            decision = 'pass'
            reason = 'Deposited constructs, query atoms, frozen label and recorded family verified.'
        decisions.append({k: row[k] for k in ('question_id', 'wave', 'scope', 'group', 'cohort', 'change', 'chemistry_flags')}
                         | {'reviewer_type': 'AI', 'decision': decision, 'reason': reason,
                            'literature_review': case,
                            'eligible_for_controls': decision == 'pass' and row['scope'] in ('distance_representative', 'functional')})
    counts = Counter(r['decision'] for r in decisions)
    result = {'reviewer': 'Codex', 'reviewer_type': 'AI', 'human_approval_records': 0,
              'user_authorized_AI_substitution': policy['user_authorized_AI_substitution'],
              'reviewed_at_utc': datetime.now(timezone.utc).isoformat(), 'reviewed_items': len(decisions),
              'counts': dict(counts), 'scope_counts': receipt['scope_counts'],
              'eligible_for_controls': dict(Counter(r['scope'] for r in decisions if r['eligible_for_controls'])),
              'source_evidence_sha256': sha256(evidence_path), 'evidence_receipt_sha256': sha256(receipt_path),
              'policy_sha256': sha256(policy_path), 'literature_judgments_sha256': sha256(literature_path),
              'cases': decisions}
    path = OUT / 'ai_review.json'
    if path.exists():
        result['reviewed_at_utc'] = load(path)['reviewed_at_utc']
    freeze(path, result)
    print('AI_REVIEW', len(decisions), dict(counts), result['eligible_for_controls'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('evidence', 'decide'))
    args = parser.parse_args()
    (prepare_evidence if args.phase == 'evidence' else decide)()
