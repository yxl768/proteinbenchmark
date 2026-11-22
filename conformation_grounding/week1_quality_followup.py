"""Question-level development-only quality audit of the frozen 30-pair pilot.

No human decision, frozen label, question, split or benchmark inclusion is changed.
Run: python -m conformation_grounding.week1_quality_followup
"""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from .geometry import column
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .week1_audit import check, write_tsv


def dihedral(points):
    p = np.asarray(points, dtype=float)
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    norm = np.linalg.norm(b1)
    if norm < 1e-12:
        return None
    b1 = b1 / norm
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    if min(np.linalg.norm(v), np.linalg.norm(w)) < 1e-12:
        return None
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def unique_atom(residue, atom):
    rows = residue.get(atom, [])
    if len(rows) != 1 or rows[0]['altloc'] or rows[0]['occupancy'] <= 0:
        return None
    return rows[0]


def peptide_measurement(first, second):
    """Do not choose one altloc or infer a missing peptide atom."""
    a, c = unique_atom(first, 'CA'), unique_atom(first, 'C')
    n, b = unique_atom(second, 'N'), unique_atom(second, 'CA')
    cn = math.dist(c['xyz'], n['xyz']) if c and n else None
    cc = math.dist(a['xyz'], b['xyz']) if a and b else None
    omega = dihedral([x['xyz'] for x in (a, c, n, b)]) if all((a, c, n, b)) else None
    if cn is None:
        state = 'unassessable_missing_or_ambiguous_C_N'
    elif not 1.1 <= cn <= 1.6:
        state = 'C_N_outside_operational_range'
    elif omega is None:
        state = 'C_N_plausible_omega_unassessable'
    elif abs(omega) <= 30:
        state = 'cis_range_C_N_plausible'
    elif abs(omega) >= 150:
        state = 'trans_range_C_N_plausible'
    else:
        state = 'twisted_omega_C_N_plausible'
    return {'C_N_angstrom': cn, 'CA_CA_angstrom': cc, 'omega_degrees': omega,
            'classification': state,
            'CA_distance_unusual': cc is not None and not 2.9 <= cc <= 4.2}


def b_statistics(values):
    values = np.asarray(values, dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return {'median': median, 'MAD': mad, 'p90': float(np.percentile(values, 90)),
            'n': len(values), 'fraction_above_80': float(np.mean(values > 80))}


def b_outlier(value, stats):
    # Comparisons are within a chain/state, not between proteins/refinement protocols.
    z = (value - stats['median']) / (1.4826 * stats['MAD']) if stats['MAD'] > 1e-8 else None
    return {'robust_z': z, 'above_80': value > 80,
            'relative_outlier': z is not None and z > 3.5 and value > stats['p90']}


def read_atoms(doc, label):
    names = ('label_asym_id', 'label_seq_id', 'label_atom_id', 'label_comp_id',
             'label_alt_id', 'pdbx_PDB_model_num', 'occupancy', 'B_iso_or_equiv',
             'Cartn_x', 'Cartn_y', 'Cartn_z', 'auth_seq_id', 'pdbx_PDB_ins_code', 'id')
    size = len(column(doc, '_atom_site.id'))
    result = defaultdict(lambda: defaultdict(list))
    for row in zip(*[column(doc, '_atom_site.' + k, size) for k in names]):
        chain, pos, name, mon, alt, model, occ, b, x, y, z, auth, ins, rid = row
        if chain != label or not pos.isdigit() or model != '1':
            continue
        result[int(pos)][name].append({'atom_site_id': rid, 'residue_name': mon,
            'altloc': '' if alt in ('.', '?') else alt, 'occupancy': float(occ), 'B': float(b),
            'xyz': [float(x), float(y), float(z)], 'auth_seq_id': auth,
            'insertion_code': '' if ins in ('.', '?') else ins})
    return result


def local_flags(positions, atoms, bonds, stats):
    flags = defaultdict(list)
    for p in sorted(positions):
        residue = atoms.get(p, {})
        ca = unique_atom(residue, 'CA')
        if ca is None:
            flags['CA_missing_or_ambiguous'].append(p)
        else:
            if ca['occupancy'] < .8:
                flags['CA_occupancy_below_0_8'].append(p)
            bf = b_outlier(ca['B'], stats)
            if bf['above_80']:
                flags['CA_B_above_80_context_only'].append(p)
            if bf['relative_outlier']:
                flags['CA_B_relative_outlier_sensitivity'].append(p)
        missing = [name for name in ('N', 'CA', 'C', 'O') if unique_atom(residue, name) is None]
        if missing:
            flags['backbone_incomplete_or_ambiguous'].append(p)
        for start in (p - 1, p):
            if start in bonds and 'unassessable' in bonds[start]['classification']:
                flags['adjacent_peptide_unassessable_sensitivity'].append(start)
            if atoms and min(atoms) <= start < max(atoms) and start not in bonds:
                flags['adjacent_residue_gap_sensitivity'].append(start)
            if start in bonds and bonds[start]['classification'] == 'C_N_outside_operational_range':
                flags['adjacent_C_N_outside_range'].append(start)
            if start in bonds and bonds[start]['classification'] == 'twisted_omega_C_N_plausible':
                flags['adjacent_twisted_omega_sensitivity'].append(start)
    return {k: sorted(set(v)) for k, v in flags.items()}


def high_confidence(flags):
    # Operational endpoint screen, not a claim of experimentally verified precision.
    hard = ('CA_missing_or_ambiguous', 'CA_occupancy_below_0_8',
            'backbone_incomplete_or_ambiguous', 'adjacent_C_N_outside_range')
    return not any(flags.get(k) for k in hard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='review/week1_quality_followup_20261023')
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    check(out.is_relative_to(ROOT / 'review') and out != ROOT / 'review', 'Unsafe output directory')
    check(not (out / 'audit.lock.json').exists(), 'Frozen audit exists; use a new output directory')
    out.mkdir(parents=True, exist_ok=True)
    protected = load(ROOT / 'review/week1_20261023/protected_inputs.sha256.json')
    for p, h in protected.items():
        check(sha256(ROOT / p) == h, 'Protected input changed: ' + p)
    entries = read_jsonl(ROOT / 'data_manifest/pilot_manifest.jsonl')
    old = {x['pair_id']: x for x in read_jsonl(ROOT / 'review/automated_review.jsonl')}
    labels = read_jsonl(ROOT / 'labels_private/pilot_labels.jsonl')
    by_pair = defaultdict(list)
    for label in labels:
        by_pair[label['pair_id']].append(label)
    radius = load(ROOT / 'runs/pilot_v1/effective_config.json')['crop_radius_sequence_positions']
    contexts, question_rows, pair_rows, residue_rows, bond_rows, warning_rows = [], [], [], [], [], []
    all_bonds = {}
    sources = {}
    for entry in entries:
        pid = entry['pair_id']
        print('QUALITY', pid, flush=True)
        common = set(load(ROOT / f'structures/normalized/{pid}.json')['positions'])
        same = entry['raw_A'] == entry['raw_B']
        rmsd = old[pid]['common_CA_fitted_RMSD_angstrom']
        state_data = {}
        for state in ('A', 'B'):
            raw = ROOT / entry['raw_' + state]
            sources[raw.relative_to(ROOT).as_posix()] = sha256(raw)
            doc = MMCIF2Dict(str(raw))
            meta = entry['metadata_' + state]
            atoms = read_atoms(doc, meta['label_chain'])
            ca_values = [a['B'] for p in atoms if (a := unique_atom(atoms[p], 'CA')) is not None]
            stats = b_statistics(ca_values)
            bonds = {}
            for p in sorted(atoms):
                if p + 1 not in atoms:
                    continue
                bond = peptide_measurement(atoms[p], atoms[p + 1])
                bonds[p] = bond
                bond_rows.append({'pair_id': pid, 'state': state, 'position_i': p, 'position_j': p + 1, **bond})
            all_bonds[(pid, state)] = bonds
            for p in sorted(atoms):
                ca = unique_atom(atoms[p], 'CA')
                if ca:
                    residue_rows.append({'pair_id': pid, 'state': state, 'position': p,
                        'in_common_CA_input': p in common, 'auth_seq_id': ca['auth_seq_id'],
                        'occupancy': ca['occupancy'], 'B': ca['B'], **b_outlier(ca['B'], stats)})
            ctx = {'pair_id': pid, 'state': state, 'raw_source': entry['raw_' + state],
                'sha256': sources[entry['raw_' + state]], 'auth_chain': meta['auth_chain'],
                'label_chain': meta['label_chain'], 'B_chain_summary': stats,
                'title': column(doc, '_struct.title'), 'method': column(doc, '_exptl.method'),
                'resolution': column(doc, '_refine.ls_d_res_high'),
                'entity_descriptions': column(doc, '_entity.pdbx_description'),
                'construct_mutation': column(doc, '_entity.pdbx_mutation'),
                'construct_fragment': column(doc, '_entity.pdbx_fragment'),
                'citations_titles': column(doc, '_citation.title'),
                'citations_doi': column(doc, '_citation.pdbx_database_id_DOI'),
                'biological_interpretation': 'Metadata evidence only; ligand causality and native-state relevance not established.'}
            contexts.append(ctx)
            state_data[state] = (atoms, bonds, stats)
        for label in by_pair[pid]:
            positions = set(label['residues'])
            crop = {p for q in positions for p in range(q - radius, q + radius + 1)} & common
            endpoint, cropped = {}, {}
            for state, (atoms, bonds, stats) in state_data.items():
                endpoint[state] = local_flags(positions, atoms, bonds, stats)
                cropped[state] = local_flags(crop, atoms, bonds, stats)
            strict = all(high_confidence(v) for v in endpoint.values())
            b_sensitive = any(v.get('CA_B_relative_outlier_sensitivity') for v in endpoint.values())
            twist_sensitive = any(v.get('adjacent_twisted_omega_sensitivity') for v in endpoint.values())
            unresolved = any(v.get('adjacent_peptide_unassessable_sensitivity') or v.get('adjacent_residue_gap_sensitivity') for v in endpoint.values())
            special = pid in ('pair_0006', 'pair_0023', 'pair_0027')
            question_rows.append({'question_id': label['question_id'], 'pair_id': pid,
                'change': label['change'], 'query_positions': sorted(positions), 'crop_positions': sorted(crop),
                'endpoint_flags': endpoint, 'crop_flags': cropped,
                'all_frozen_questions': True, 'endpoint_high_confidence_operational': strict,
                'endpoint_high_confidence_without_relative_B_outliers': strict and not b_sensitive,
                'endpoint_high_confidence_without_relative_B_or_twisted_omega': strict and not b_sensitive and not twist_sensitive,
                'endpoint_high_confidence_with_local_peptides_resolved': strict and not unresolved and not twist_sensitive,
                'different_PDB_only': not same, 'exclude_special_contexts_sensitivity': not special,
                'same_PDB_chain_pair': same, 'large_RMSD_above_10_context_only': rmsd > 10,
                'biological_review_required': same or special, 'human_approved': False})
        pair_questions = [q for q in question_rows if q['pair_id'] == pid]
        count_strict = sum(q['endpoint_high_confidence_operational'] for q in pair_questions)
        count_b = sum(q['endpoint_high_confidence_without_relative_B_outliers'] for q in pair_questions)
        prompts = []
        if same:
            prompts.append('同一PDB不同链：接受为几何变化测试吗？不得写成独立生物状态证据；检查晶体/寡聚体环境。')
        if pid == 'pair_0006':
            prompts.append('RadA孪晶与左手螺旋上下文：大RMSD是否主要来自域/亚基布置；功能态解释须查原论文。')
        if pid == 'pair_0023':
            prompts.append('SporoSAG含镉结构与无镉条目：是否接受为构象例子；不能声称镉引发变化。')
        if pid == 'pair_0027':
            prompts.append('SPX与macroH2A1.1融合构建：是否仅按融合蛋白几何例子保留；不能写成天然SPX单体证据。')
        if count_strict < len(pair_questions):
            prompts.append('逐题核对低占有率、端点主链缺失/备选构象或异常肽键，决定保留/剔除及理由。')
        if count_b < count_strict:
            prompts.append('链内相对B离群题已单列；结合分辨率和密度证据确认，勿用B>80统一删除。')
        if any(w['type'] == 'unusual_adjacent_CA_distance' for w in old[pid]['warnings']):
            prompts.append('短CA间距已用C–N及omega复算；请确认cis肽键解释及其对任务的相关性。')
        if not prompts:
            prompts.append('复核序列映射、代表性变化/稳定题与原结构；确认几何范围和不作功能推断的表述。')
        pair_rows.append({'pair_id': pid, 'PDB_A': entry['raw_A'].split('/')[-1][:-4],
            'chain_A': entry['metadata_A']['auth_chain'], 'PDB_B': entry['raw_B'].split('/')[-1][:-4],
            'chain_B': entry['metadata_B']['auth_chain'], 'same_PDB': same,
            'fitted_common_CA_RMSD_angstrom': rmsd, 'old_warning_count': len(old[pid]['warnings']),
            'all_questions': len(pair_questions), 'endpoint_high_confidence_questions': count_strict,
            'endpoint_high_confidence_no_relative_B_outlier_questions': count_b,
            'priority': 'first' if same or rmsd > 10 or count_strict < len(pair_questions) else 'routine',
            'specific_human_checks': prompts, 'panel': f'review/panels/{pid}.png',
            'human_reviewer': '', 'human_decision': '', 'reason': '', 'date': '',
            'human_review_status': 'pending_not_AI_approval'})
        for w in old[pid]['warnings']:
            positions = set(w['positions'])
            affected = [q['question_id'] for q in pair_questions if positions & set(q['query_positions'])]
            crop_affected = [q['question_id'] for q in pair_questions if positions & set(q['crop_positions'])]
            measurements = []
            if w['type'] == 'unusual_adjacent_CA_distance':
                measurements = [{'position_i': p, **state_data[w['state']][1][p]} for p in sorted(positions)]
            warning_rows.append({'pair_id': pid, 'state': w['state'], 'warning': w['type'],
                'positions': w['positions'], 'affected_query_questions': affected,
                'affected_crop_questions': crop_affected, 'followup_peptide_measurements': measurements,
                'interpretation': 'Cis-range with plausible C-N is not a broken-chain finding.' if measurements else
                    ('Low occupancy is separate from B; use question-level operational screen.' if 'occupancy' in w['type'] else
                     'Absolute B is context only; within-chain relative-B sensitivity is provided.')})
    prior_anomalies = load(ROOT / 'review/source_backbone_anomalies.json')['anomalies']
    anomaly_checks = []
    for a in prior_anomalies:
        m = all_bonds[(a['pair_id'], a['state'])][a['residues'][0]]
        check(abs(m['C_N_angstrom'] - a['measurements']['C_N_angstrom']) < 1e-9, 'C-N recheck mismatch')
        check(abs(m['omega_degrees'] - a['peptide_omega_degrees']) < 1e-8, 'Omega recheck mismatch')
        anomaly_checks.append({'pair_id': a['pair_id'], 'state': a['state'], 'residues': a['residues'], **m})
    selectors = ['all_frozen_questions', 'endpoint_high_confidence_operational',
        'endpoint_high_confidence_without_relative_B_outliers',
        'endpoint_high_confidence_without_relative_B_or_twisted_omega',
        'endpoint_high_confidence_with_local_peptides_resolved',
        'different_PDB_only', 'exclude_special_contexts_sensitivity']
    subsets = {}
    for selector in selectors:
        qs = [q for q in question_rows if q[selector]]
        groups = defaultdict(set)
        for q in qs:
            groups[q['pair_id']].add(q['change'])
        subsets[selector] = {'questions': len(qs), 'pairs_with_any_question': len(groups),
            'pairs_with_changed_and_stable': sum(bool(v & {'gained', 'lost'}) and bool(v & {'retained', 'absent'}) for v in groups.values()),
            'label_counts': dict(Counter(q['change'] for q in qs)),
            'question_ids': [q['question_id'] for q in qs]}
    write_jsonl(out / 'question_quality.jsonl', question_rows)
    write_tsv(out / 'question_quality.tsv', question_rows)
    write_tsv(out / 'pair_review_form.tsv', pair_rows)
    write_tsv(out / 'warning_followup.tsv', warning_rows)
    write_tsv(out / 'residue_CA_quality.tsv', residue_rows)
    write_tsv(out / 'peptide_bonds.tsv', bond_rows)
    write_jsonl(out / 'source_contexts.jsonl', contexts)
    dump(out / 'sensitivity_subsets.json', subsets)
    dump(out / 'source_hashes.json', sources)
    dump(out / 'prior_peptide_anomaly_recheck.json', anomaly_checks)
    check(all(sha256(ROOT / p) == h for p, h in protected.items()), 'Protected inputs changed during audit')
    summary = {'created_at_utc': stamp(), 'scope': 'Original 30-pair pilot; AI-assisted development diagnostics only.',
        'pairs': len(entries), 'questions': len(question_rows), 'old_warning_pairs_revisited': sum(bool(x['warnings']) for x in old.values()),
        'old_warning_records': len(warning_rows), 'same_PDB_pairs_revisited': sum(r['same_PDB'] for r in pair_rows),
        'source_C_N_omega_rechecks': len(anomaly_checks), 'peptide_bonds_measured': len(bond_rows),
        'query_CA_missing_or_ambiguous_questions': sum(any(s.get('CA_missing_or_ambiguous') for s in q['endpoint_flags'].values()) for q in question_rows),
        'query_low_occupancy_questions': sum(any(s.get('CA_occupancy_below_0_8') for s in q['endpoint_flags'].values()) for q in question_rows),
        'query_absolute_B_above_80_questions': sum(any(s.get('CA_B_above_80_context_only') for s in q['endpoint_flags'].values()) for q in question_rows),
        'query_relative_B_outlier_questions': sum(any(s.get('CA_B_relative_outlier_sensitivity') for s in q['endpoint_flags'].values()) for q in question_rows),
        'subsets': {k: {n: v for n, v in s.items() if n != 'question_ids'} for k, s in subsets.items()},
        'human_approvals': 0, 'frozen_inputs_unchanged': True, 'formal_test_authorization_changed': False,
        'screening_thresholds': {'CA_occupancy_min': .8, 'C_N_operational_range_angstrom': [1.1, 1.6],
            'cis_omega_degrees': [-30, 30], 'trans_abs_omega_min': 150,
            'relative_B': 'within chain/state robust z>3.5 AND B>90th percentile; diagnostic sensitivity only'},
        'limitations': ['Operational high-confidence is not human approval or experimental coordinate-precision validation.',
            'No electron-density or deposited structure-factor re-refinement; no unvalidated function labels.',
            'Endpoint screen does not require all supplied crop atoms to be pristine: crop flags are separately exposed.',
            'B MAD=0 leaves relative outlier undefined; does not treat B as calibrated uncertainty.']}
    dump(out / 'summary.json', summary)
    dump(out / 'audit.lock.json', {'created_at_utc': stamp(), 'script_sha256': sha256(__file__),
        'files': {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}})
    print({k: v for k, v in summary.items() if k not in ('subsets', 'limitations')})
    print(summary['subsets'])


if __name__ == '__main__':
    main()
