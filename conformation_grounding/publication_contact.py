"""Evaluator-only all-frozen-pair contact truth/quality audit.

The two raw-coordinate routes are Bio.PDB MMCIF2Dict and Gemmi's object model
from week2_contact_gate. Neither route reads normalized coordinates or a model.
Original files/splits are immutable. Test-candidate truth is audited solely as
dataset curation and is never an authorization for model evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import Bio
import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from .geometry import CANONICAL, column
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .week1_quality_followup import (b_statistics, high_confidence, local_flags,
                                    peptide_measurement, read_atoms, unique_atom)
from .week2_contact_gate import (CONTACT, TOLERANCE, primary_contact, primary_distance,
                                read_primary, read_verifier, verifier_contact,
                                verifier_distance, control_cases)

OUT = ROOT / 'review/publication_candidate_20261025/contact_v2'


def qualified_id(dataset_root, local_id):
    """Never collapse pair_0001 in two different frozen datasets."""
    root = str(dataset_root).replace('\\', '/').strip('/') or '.'
    return root + '::' + local_id


def compare_parsers(primary, verifier):
    if primary['chemical_sequence'] != verifier['chemical_sequence']:
        raise ValueError('independent_full_sequence_disagreement')
    if set(primary['coords']) != set(verifier['coords']):
        raise ValueError('independent_usable_CA_disagreement')
    maximum = 0.
    for position, coord in primary['coords'].items():
        p, v = primary['mapping'][position], verifier['mapping'][position]
        for field in ('atom_site_id', 'position', 'auth_chain', 'label_chain',
                      'auth_seq_id', 'residue_name', 'entity_id'):
            if p[field] != v[field]:
                raise ValueError('independent_mapping_disagreement:' + field)
        if p['insertion_code'].strip('.? ') != v['insertion_code'].strip('.? '):
            raise ValueError('independent_insertion_code_disagreement')
        if abs(p['occupancy'] - v['occupancy']) > 1e-6:
            raise ValueError('independent_occupancy_disagreement')
        error = max(abs(x-y) for x, y in zip(coord, verifier['coords'][position]))
        if not math.isfinite(error) or error > TOLERANCE:
            raise ValueError('independent_coordinate_disagreement')
        maximum = max(maximum, error)
    return maximum


def deposited_chemistry(doc, auth, label):
    """Metadata curation only; unknown experimental preparation stays unknown."""
    reasons, topology = [], []
    if auth in column(doc, '_pdbx_struct_mod_residue.auth_asym_id'):
        reasons.append('annotated_polymer_modification')
    kinds = column(doc, '_struct_conn.conn_type_id')
    for i, kind in enumerate(kinds):
        left = column(doc, '_struct_conn.ptnr1_label_asym_id', len(kinds))[i]
        right = column(doc, '_struct_conn.ptnr2_label_asym_id', len(kinds))[i]
        if label not in (left, right):
            continue
        if kind.lower().startswith('covale'):
            reasons.append('covalent_adduct_or_crosslink')
        if kind.lower() == 'disulf':
            if left != label or right != label:
                reasons.append('interchain_disulfide')
            else:
                ends = [column(doc, '_struct_conn.ptnr'+n+'_label_seq_id', len(kinds))[i] for n in ('1','2')]
                if all(x.isdigit() for x in ends):
                    topology.append(sorted(int(x) for x in ends))
                else:
                    reasons.append('unresolved_disulfide_mapping')
    # Multiple atom/altloc records can describe one disulfide edge. Chemical
    # topology is an undirected edge SET, never the count of struct_conn rows.
    return {'quarantine_reasons': sorted(set(reasons)),
            'disulfide_topology': [list(edge) for edge in sorted({tuple(edge) for edge in topology})]}


def known_preparation_reasons(pdb_a, pdb_b):
    # Primary article DOI 10.3389/fmicb.2022.903146, archived JATS: apo was
    # unmethylated; metal-bound preparations methylated. Bound/bound sitewise
    # modification equality is also unverified; no silent assumption of equality.
    ids = {pdb_a.upper(), pdb_b.upper()}
    methylated = {'7T50', '7T51', '7T5A'}
    if '7T4Z' in ids and ids & methylated:
        return ['known_ModA_apo_bound_preparation_methylation_mismatch']
    if len(ids & methylated) == 2:
        return ['ModA_sitewise_methylation_equivalence_unverified']
    return []


def label_reasons(positions, label, distances):
    reasons = []
    if len(positions) != 2 or positions[1]-positions[0] < CONTACT['minimum_sequence_separation']:
        reasons.append('invalid_query_sequence_separation')
    if not label['clear_subset']:
        reasons.append('contact_threshold_buffer')
    if label['change'] in ('retained', 'absent') and abs(label['delta_angstrom']) > .5:
        reasons.append('stable_control_delta_above_0_5')
    if label['change'] == 'absent' and max(distances.values()) > 14:
        reasons.append('absent_control_distance_above_14')
    return reasons


def assess_endpoint(positions, parsed, atoms, bonds, stats):
    flags = local_flags(set(positions), atoms, bonds, stats)
    reasons = []
    for position in positions:
        if position not in parsed['coords']:
            reasons.append(parsed['excluded'].get(position, 'missing_required_CA'))
        elif parsed['mapping'][position]['occupancy'] < .8:
            reasons.append('CA_occupancy_below_0_8')
    for key in ('CA_missing_or_ambiguous', 'backbone_incomplete_or_ambiguous', 'adjacent_C_N_outside_range'):
        if flags.get(key):
            reasons.append(key)
    # A NaN/Inf backbone must not masquerade as a valid atom in local_flags.
    for position in positions:
        for name in ('N', 'CA', 'C', 'O'):
            for atom in atoms.get(position, {}).get(name, []):
                if not math.isfinite(atom['occupancy']) or not 0 < atom['occupancy'] <= 1:
                    reasons.append('invalid_endpoint_backbone_occupancy')
                if not all(math.isfinite(v) for v in atom['xyz']):
                    reasons.append('nonfinite_endpoint_backbone_coordinate')
    return flags, sorted(set(reasons))


def run(output=OUT):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / 'review') or output == ROOT / 'review':
        raise ValueError('output_must_be_review_subdirectory')
    if (output/'manifest.lock.json').exists():
        raise ValueError('immutable_audit_exists_use_new_output')
    output.mkdir(parents=True, exist_ok=True)
    inputs = {}

    def protect(path, expected=None):
        path = Path(path).resolve()
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError('frozen_source_hash_mismatch:' + str(path))
        inputs[path.relative_to(ROOT).as_posix()] = digest
        return digest

    for path in [Path(__file__), ROOT/'conformation_grounding/week2_contact_gate.py',
                 ROOT/'conformation_grounding/week1_quality_followup.py', ROOT/'conformation_grounding/geometry.py',
                 ROOT/'conformation_grounding/io.py']:
        protect(path)
    split_path = ROOT/'splits/family_holdout_v2/split_manifest.jsonl'
    domain_path = ROOT/'splits/family_domain_quarantine_v1/candidate_registry.jsonl'
    ai_path = ROOT/'review/week1_ai_review_20261023/pair_assessments.jsonl'
    visual_path = ROOT/'datasets/expanded_v2/review/agent_visual_decisions.json'
    moda_path = ROOT/'resources/week1_literature_fulltext_20261023/moda.xml'
    for path in (split_path, domain_path, ai_path, visual_path, moda_path):
        protect(path)
    splits = {qualified_id(r['dataset_root'],r['pair_id']): r for r in read_jsonl(split_path)}
    domains = {qualified_id(r['dataset_root'],r['pair_id']): r for r in read_jsonl(domain_path)}
    prior_ai = {r['pair_id']: r for r in read_jsonl(ai_path)}
    prior_visual = load(visual_path)
    protocol = {'created_at_utc': stamp(), 'scope': 'all frozen contact pairs; evaluator-side curation only',
        'roots': ['.', 'datasets/expanded_v2'], 'namespacing': 'dataset_root::local_id',
        'coordinate_route_primary': 'fresh Bio.PDB MMCIF2Dict raw-table label_seq/id mapping + numpy norm',
        'coordinate_route_verifier': 'fresh Gemmi object-model own label_seq/id mapping + scalar math.hypot',
        'same_sequence_definition': 'complete deposited chemical monomer sequence; missing residues retained in sequence',
        'preparation_limit': 'deposited monomer identity does not certify unannotated preparation chemistry',
        'contact': CONTACT, 'distance_tolerance_angstrom': TOLERANCE,
        'quality': {'minimum_query_CA_occupancy': .8, 'ambiguous_or_missing_CA': 'quarantine',
                    'nonfinite_coordinates': 'quarantine', 'query_backbone_missing_or_ambiguous': 'quarantine',
                    'adjacent_C_N_outside_1_1_to_1_6': 'quarantine',
                    'high_B_and_twisted_omega': 'sensitivity only; never blanket discard'},
        'test_candidate_curation': 'user-requested complete dataset audit; no model access/scoring or split change',
        'model_runs_added': 0, 'human_approvals_added': 0, 'formal_test_authorized': False,
        'versions': {'numpy': np.__version__, 'biopython': Bio.__version__, 'gemmi': gemmi.__version__}}
    dump(output/'protocol.json', protocol)
    cache, parser_rows, questions, pair_rows, controls = {}, [], [], [], []

    def parse(path, digest, metadata):
        key = (str(path), metadata['auth_chain'], metadata['label_chain'])
        if key in cache:
            return cache[key]
        protect(path, digest)
        p = read_primary(path, metadata['auth_chain'], metadata['label_chain'])
        v = read_verifier(path, metadata['auth_chain'], metadata['label_chain'])
        maximum = compare_parsers(p, v)
        doc = MMCIF2Dict(str(path))
        atoms = read_atoms(doc, metadata['label_chain'])
        bvalues = [a['B'] for residue in atoms.values() if (a := unique_atom(residue, 'CA')) is not None and math.isfinite(a['B'])]
        stats = b_statistics(bvalues) if bvalues else {'median': 0., 'MAD': 0., 'p90': 0., 'n': 0, 'fraction_above_80': None}
        bonds = {pos: peptide_measurement(atoms[pos], atoms[pos+1]) for pos in atoms if pos+1 in atoms}
        chemistry = deposited_chemistry(doc, metadata['auth_chain'], metadata['label_chain'])
        parser_id = str(len(parser_rows)+1)
        record = {'parser_id': parser_id, 'path': path.relative_to(ROOT).as_posix(), 'sha256': digest,
            'auth_chain': metadata['auth_chain'], 'label_chain': metadata['label_chain'],
            'full_chemical_sequence': p['chemical_sequence'], 'usable_CA_count': len(p['coords']),
            'missing_or_excluded_CA_positions': sorted(set(range(1,len(p['chemical_sequence'])+1))-set(p['coords'])),
            'primary_excluded_positions': p['excluded'], 'verifier_excluded_positions': v['excluded'],
            'max_coordinate_difference_angstrom': maximum, 'metadata_chemistry': chemistry,
            'B_chain_statistics': stats, 'title': column(doc, '_struct.title'),
            'resolution': column(doc, '_refine.ls_d_res_high'), 'method': column(doc, '_exptl.method'),
            'construct_mutation': column(doc, '_entity.pdbx_mutation'),
            'status': 'independent_parsers_agree'}
        parser_rows.append(record)
        cache[key] = (p, v, atoms, bonds, stats, chemistry, parser_id)
        return cache[key]

    for relative_root in protocol['roots']:
        root = ROOT / relative_root
        manifest = root/'data_manifest/pilot_manifest.jsonl'
        label_path = root/'labels_private/pilot_labels.jsonl'
        automated_path = root/'review/automated_review.jsonl'
        for path in (manifest, label_path, automated_path):
            protect(path)
        entries, frozen_labels = read_jsonl(manifest), read_jsonl(label_path)
        if len({r['question_id'] for r in frozen_labels}) != len(frozen_labels):
            raise ValueError('duplicate_local_question_id')
        old_quality = {r['pair_id']: r for r in read_jsonl(automated_path)}
        by_pair = defaultdict(list)
        for frozen in frozen_labels:
            by_pair[frozen['pair_id']].append(frozen)
        if set(by_pair) != {e['pair_id'] for e in entries}:
            raise ValueError('manifest_label_pair_set_disagreement')
        for entry in entries:
            pid = qualified_id(relative_root, entry['pair_id'])
            print('CONTACT', pid, flush=True)
            owner = splits[pid]
            parsed, sources, pair_reasons = {}, {}, []
            for state in ('A', 'B'):
                path = root/entry['raw_'+state]
                parsed[state] = parse(path, entry['raw_sha256_'+state], entry['metadata_'+state])
                sources[state] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': entry['raw_sha256_'+state],
                                  'parser_id': parsed[state][-1]}
                pair_reasons.extend(state+':'+r for r in parsed[state][5]['quarantine_reasons'])
            chemical = parsed['A'][0]['chemical_sequence']
            if chemical != parsed['B'][0]['chemical_sequence']:
                pair_reasons.append('complete_chemical_sequence_mismatch')
            if any(mon not in CANONICAL for mon in chemical):
                pair_reasons.append('noncanonical_or_modified_polymer')
                sequence = None
            else:
                sequence = ''.join(CANONICAL[mon] for mon in chemical)
                if hashlib.sha256(sequence.encode()).hexdigest() != entry['sequence_group_id']:
                    pair_reasons.append('frozen_sequence_group_hash_disagreement')
            if len(chemical) != entry['sequence_length']:
                pair_reasons.append('frozen_sequence_length_disagreement')
            if parsed['A'][5]['disulfide_topology'] != parsed['B'][5]['disulfide_topology']:
                pair_reasons.append('disulfide_topology_mismatch')
            pair_reasons += known_preparation_reasons(Path(entry['raw_A']).stem, Path(entry['raw_B']).stem)
            ai = prior_ai.get(entry['pair_id']) if relative_root == '.' else None
            if ai and ai['decision'] in ('exclude_pair','needs_more_evidence'):
                pair_reasons.append('inherited_AI_pair_hold')
            start = len(questions)
            for frozen in by_pair[entry['pair_id']]:
                qid = qualified_id(relative_root, frozen['question_id'])
                positions = frozen['residues']
                groups = [[pos] for pos in positions]
                reasons, flags, witnesses = list(pair_reasons), {}, {}
                for state in ('A','B'):
                    p, v, atoms, bonds, stats, _, _ = parsed[state]
                    flags[state], endpoint_reasons = assess_endpoint(positions,p,atoms,bonds,stats)
                    reasons += [state+':'+r for r in endpoint_reasons]
                    witnesses[state] = [{'position':pos, 'primary':p['mapping'].get(pos),
                        'independent':v['mapping'].get(pos), 'primary_xyz':p['coords'].get(pos),
                        'independent_xyz':v['coords'].get(pos)} for pos in positions]
                recomputed, label, alternate, distances, independent, error, frozen_error = False,None,None,{}, {}, None,None
                if all(all(pos in parsed[s][0]['coords'] and pos in parsed[s][1]['coords'] for pos in positions) for s in ('A','B')):
                    distances = {s:primary_distance(parsed[s][0]['coords'],groups) for s in ('A','B')}
                    independent = {s:verifier_distance(parsed[s][1]['coords'],groups) for s in ('A','B')}
                    label = primary_contact(distances['A'],distances['B'])
                    alternate = verifier_contact(independent['A'],independent['B'])
                    error = max(abs(distances[s]-independent[s]) for s in ('A','B'))
                    frozen_error = max(abs(distances[s]-frozen['distance_'+s+'_angstrom']) for s in ('A','B'))
                    mismatched = any(label[k] != alternate[k] for k in ('change','contact_A','contact_B','clear_subset'))
                    if error > TOLERANCE or mismatched:
                        reasons.append('independent_recomputation_disagreement')
                    if (frozen_error > TOLERANCE or label['change'] != frozen['change'] or
                        label['contact_A'] != frozen['contact_A'] or label['contact_B'] != frozen['contact_B'] or
                        abs(label['delta_angstrom']-frozen['delta_distance_angstrom']) > TOLERANCE):
                        reasons.append('frozen_truth_disagreement')
                    reasons += label_reasons(positions,label,distances)
                    recomputed = True
                    if label['clear_subset']:
                        coords = {s:{pos:list(parsed[s][0]['coords'][pos]) for pos in positions} for s in ('A','B')}
                        controls.extend(control_cases(qid, 'contact', coords['A'],coords['B'],groups))
                else:
                    reasons.append('uncomputable_required_CA')
                if ai and frozen['question_id'] in ai.get('excluded_question_ids',[]):
                    reasons.append('inherited_AI_question_exclusion')
                reasons = sorted(set(reasons))
                questions.append({'question_id':qid,'pair_id':pid,'dataset_root':relative_root,
                    'local_question_id':frozen['question_id'],'local_pair_id':entry['pair_id'],
                    'sequence_group_id':entry['sequence_group_id'],'family_component_id':owner['family_component_id'],
                    'frozen_split':owner['split'],'domain_status':domains.get(pid,{}).get('status','not_in_candidate_registry'),
                    'task':'intrachain_CA_contact','unit':'angstrom','query_positions':positions,
                    'source_files':sources,'atom_witnesses':witnesses,'primary_distances':distances,
                    'independent_distances':independent,'primary_label':label,'independent_label':alternate,
                    'max_independent_error_angstrom':error,'max_frozen_error_angstrom':frozen_error,
                    'recomputed':recomputed,'endpoint_quality_flags':flags,
                    'quality_qualified':not reasons,'quarantine_reasons':reasons,
                    'relative_B_sensitive':any(v.get('CA_B_relative_outlier_sensitivity') for v in flags.values()),
                    'local_peptide_unresolved_or_twisted':any(any(v.get(k) for k in ('adjacent_peptide_unassessable_sensitivity',
                        'adjacent_residue_gap_sensitivity','adjacent_twisted_omega_sensitivity')) for v in flags.values()),
                    'review_scope':'inherited_AI_assisted_pilot_review' if ai else 'machine_curation_only',
                    'human_approved':False,'formal_test_authorized':False,'evaluator_only_truth':True})
            current = questions[start:]
            admitted = [q for q in current if q['quality_qualified']]
            categories = {q['primary_label']['change'] for q in admitted}
            pair_rows.append({'pair_id':pid,'dataset_root':relative_root,'local_pair_id':entry['pair_id'],
                'sequence_group_id':entry['sequence_group_id'],'sequence':sequence,'sequence_length':len(chemical),
                'family_component_id':owner['family_component_id'],'frozen_split':owner['split'],
                'domain_status':domains.get(pid,{}),'raw_sources':sources,
                'full_deposited_chemical_sequence_equal':chemical == parsed['B'][0]['chemical_sequence'],
                'preparation_chemistry_status':'known_conflict_or_unverified_modification' if known_preparation_reasons(Path(entry['raw_A']).stem,Path(entry['raw_B']).stem) else 'not_independently_verified_beyond_deposited_metadata',
                'same_PDB':Path(entry['raw_A']).stem==Path(entry['raw_B']).stem,
                'pair_quarantine_reasons':sorted(set(pair_reasons)),'total_questions':len(current),
                'recomputed_questions':sum(q['recomputed'] for q in current),'qualified_questions':len(admitted),
                'qualified_label_counts':dict(Counter(q['primary_label']['change'] for q in admitted)),
                'has_qualified_changed_and_stable':bool(categories & {'gained','lost'} and categories & {'retained','absent'}),
                'inherited_automated_warnings':old_quality[entry['pair_id']]['warnings'],
                'inherited_source_context':old_quality[entry['pair_id']]['context'],
                'inherited_AI_assessment':ai,
                'inherited_expanded_visual_note':prior_visual['decisions'].get(entry['pair_id']) if relative_root != '.' else None,
                'current_review':'machine_full_truth_and_quality_audit','human_approved':False})
    if len({q['question_id'] for q in questions}) != len(questions):
        raise ValueError('cross_dataset_question_identity_collision')
    for relative, digest in inputs.items():
        if sha256(ROOT/relative) != digest:
            raise ValueError('input_changed_during_audit:'+relative)
    if any(not row['passed'] for row in controls):
        raise ValueError('deterministic_control_failed')
    qualified = [q for q in questions if q['quality_qualified']]
    held = [q for q in questions if not q['quality_qualified']]
    summary = {'created_at_utc':stamp(),'status':'full_frozen_contact_audit_completed',
        'pairs':len(pair_rows),'questions':len(questions),'recomputed':sum(q['recomputed'] for q in questions),
        'quality_qualified_questions':len(qualified),'quality_quarantined_questions':len(held),
        'pairs_with_qualified_questions':sum(p['qualified_questions']>0 for p in pair_rows),
        'pairs_with_qualified_changed_and_stable':sum(p['has_qualified_changed_and_stable'] for p in pair_rows),
        'qualified_label_counts':dict(Counter(q['primary_label']['change'] for q in qualified)),
        'quarantine_reason_counts':dict(Counter(r for q in held for r in q['quarantine_reasons'])),
        'frozen_split_counts':dict(Counter(p['frozen_split'] for p in pair_rows)),
        'test_candidate_pairs_curated':sum(p['frozen_split']=='test_candidate' for p in pair_rows),
        'independent_parser_chain_states':len(parser_rows),
        'maximum_independent_error_angstrom':max(q['max_independent_error_angstrom'] or 0 for q in questions),
        'maximum_frozen_error_angstrom':max(q['max_frozen_error_angstrom'] or 0 for q in questions),
        'numeric_or_frozen_truth_disagreement_questions':sum(any(r in ('independent_recomputation_disagreement','frozen_truth_disagreement') for r in q['quarantine_reasons']) for q in questions),
        'deterministic_controls_passed':len(controls),'source_files_unchanged':len(inputs),
        'by_root':{root:{'pairs':sum(p['dataset_root']==root for p in pair_rows),
            'questions':sum(q['dataset_root']==root for q in questions),
            'qualified':sum(q['dataset_root']==root for q in qualified)} for root in protocol['roots']},
        'human_approvals_added':0,'model_runs_added':0,'formal_test_authorized':False,
        'limitations':['Qualification is deposited-coordinate label quality; no electron-density or biological-mechanism validation.',
            'Only original 30 pairs inherit complete AI-assisted pair review; expanded pairs have machine audit and 19 historical visual notes.',
            'Sequence/metadata equality does not guarantee undeposited chemical-preparation equality; known ModA mismatch quarantined.',
            'Quality-qualified test candidates remain subject to frozen family/domain admission and model evaluation authorization.',
            'Same-PDB chain pairs and inherited biological-context restrictions must be reported as separate sensitivity strata.']}
    for filename, rows in [('questions_evaluator_only.jsonl',questions),('qualified_questions_evaluator_only.jsonl',qualified),
                           ('quarantined_questions.jsonl',held),('pair_inventory.jsonl',pair_rows),
                           ('independent_parser_evidence.jsonl',parser_rows),('deterministic_controls.jsonl',controls)]:
        write_jsonl(output/filename,rows)
    dump(output/'input_files.sha256.json',inputs)
    dump(output/'summary.json',summary)
    dump(output/'manifest.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),
        'files':{p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!='manifest.lock.json'}})
    print(summary,flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(OUT))
    run(parser.parse_args().output)
