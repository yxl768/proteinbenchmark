"""Independent geometry, mapping, paired-output, cost and screening-count audit."""
from collections import Counter, defaultdict
from itertools import product
import hashlib
import json
import math
from zipfile import ZipFile

import gemmi

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256

OUT = ROOT / 'review/native_supplement_20261115'
ARCHIVE = OUT / 'received_complete/native_supplement_snapshot.zip'
PACKETS = ['native_controls_20261115', 'native_family_qa_20261115']


def remap(value, aliases, offset):
    if isinstance(value, str):
        parts = value.split(':')
        if len(parts) == 3 and parts[0] in aliases and parts[1].isdigit():
            return aliases[parts[0]] + ':' + str(int(parts[1]) - offset) + ':' + parts[2]
        return value
    if isinstance(value, list):
        return [remap(v, aliases, offset) for v in value]
    if isinstance(value, dict):
        return {remap(k, aliases, offset): remap(v, aliases, offset) for k, v in value.items()}
    return value


def native_audit():
    receipt = load(OUT / 'received_complete/transfer_receipt.json')
    assert sha256(ARCHIVE) == receipt['remote_sha256']
    records, comparisons, panel, costs = [], [], [], []
    with ZipFile(ARCHIVE) as z:
        for packet in PACKETS:
            exp = ROOT / 'experiments' / packet
            requests = read_jsonl(exp / 'requests.jsonl')
            targets = {r['request_id']: r for r in read_jsonl(exp / 'targets_private.jsonl')}
            scores = {r['request_id']: r for r in read_jsonl(OUT / 'scored' / packet / 'per_request.jsonl')}
            responses = {r['request_id']: r for r in (json.loads(z.read(n)) for n in z.namelist()
                         if n.startswith(packet + '/results/') and '/responses/' in n and n.endswith('.json'))}
            bases = {r['question_id']: r for r in requests if r['condition'] == 'paired'}
            for r in requests:
                base = bases[r['question_id']]
                target, bt = targets[r['request_id']], targets[base['request_id']]
                data, bd = (json.loads(x['prompt'].split('Data: ', 1)[1]) for x in (r, base))
                aliases = dict(zip(data['structure_blocks_in_order'][0]['chain_map'], bd['structure_blocks_in_order'][0]['chain_map']))
                offset = 100 if r['condition'] == 'renumber' else 0
                assert remap(data['query_groups'], aliases, offset) == bd['query_groups']
                assert remap(target['states'], aliases, offset) == bt['states']
                assert target['change'] == bt['change']
                assert r['sequence_sha256'] == base['sequence_sha256']
                assert target['insufficient'] == (r['condition'] == 'sequence')
                if r['condition'] == 'sequence':
                    assert not r['pdb_files'] and not r['projection_fusion'] and not data['structure_evidence_supplied']
                max_error = 0.0
                for block, file in zip(data['structure_blocks_in_order'], r['pdb_files']):
                    path = exp / file['path']
                    assert sha256(path) == file['sha256']
                    st = gemmi.read_structure(str(path))[0]
                    assert len(st) == len(block['chain_map'])
                    xyz = {}
                    for alias, mapping in block['chain_map'].items():
                        residues = list(st[mapping['pdb_chain']])
                        assert len(residues) == mapping['residues']
                        assert [residues[0].seqid.num, residues[-1].seqid.num] == mapping['pdb_residue_numbers']
                        for residue in residues:
                            for atom in residue:
                                if atom.name == 'CA':
                                    xyz[alias + ':' + str(residue.seqid.num) + ':CA'] = list(atom.pos)
                    side = block['state']
                    groups = data['query_groups'][side]
                    pairs = [(a, b) for a, b in product(*groups)
                             if not data.get('distinct_chains_required') or a.split(':')[0] != b.split(':')[0]]
                    distance = min(math.dist(xyz[a], xyz[b]) for a, b in pairs)
                    error = abs(distance - target['states'][side]['distance'])
                    assert error < .002
                    assert target['states'][side]['answer'] == ('contact' if distance < 8 else 'no_contact')
                    witness = target['states'][side]['witness']
                    assert tuple(witness) in pairs and abs(math.dist(xyz[witness[0]], xyz[witness[1]]) - distance) < .002
                    max_error = max(max_error, error)
                records.append(dict(packet=packet, request_id=r['request_id'], question_id=r['question_id'],
                    pair_id=r['pair_id'], condition=r['condition'], query_mapping_matches=True,
                    biological_truth_matches=True, geometry_error_A=max_error, native_structure_blocks=len(r['pdb_files'])))
                if r['condition'] in ('renumber', 'anonymous'):
                    a, b = scores[base['request_id']], scores[r['request_id']]
                    valid = a['schema_valid'] and b['schema_valid']
                    normalized = remap(b['parsed'], aliases, offset)
                    comparisons.append(dict(packet=packet, pair_id=r['pair_id'], task=r['task'], question_id=r['question_id'],
                        condition=r['condition'], jointly_schema_valid=valid,
                        valid_field_consistency=valid and a['parsed'] == normalized,
                        jointly_correct=a['complete_answer_correct'] and b['complete_answer_correct'],
                        raw_text_equal=responses[base['request_id']]['raw_response'] == responses[r['request_id']]['raw_response']))
            for pair in sorted({r['pair_id'] for r in requests}):
                for condition in ('paired', 'sequence', 'renumber', 'anonymous'):
                    rr = [r for r in requests if r['pair_id'] == pair and r['condition'] == condition]
                    ss = [scores[r['request_id']] for r in rr]
                    raw = [responses[r['request_id']] for r in rr]
                    panel.append(dict(packet=packet, pair_id=pair, task=rr[0]['task'], condition=condition,
                        n=len(rr), actual=len(raw), unique_prompt_hashes=len({r['prompt_sha256'] for r in rr}),
                        unique_input_embedding_hashes=len({r['input_embeddings_sha256'] for r in raw}),
                        unique_output_texts=len({r['raw_response'] for r in raw}),
                        min_output_tokens=min(r['output_tokens'] for r in raw), max_output_tokens=max(r['output_tokens'] for r in raw),
                        json_valid=sum(s['json_valid'] for s in ss), schema_valid=sum(s['schema_valid'] for s in ss),
                        complete_correct=sum(s['complete_answer_correct'] for s in ss), at_token_limit=sum(s['at_token_limit'] for s in ss)))
            summary = load(OUT / 'scored' / packet / 'summary.json')
            assert '--partition=freecpuQ' in summary['submission']['command']
            for line in summary['slurm']['sacct'].splitlines():
                actual, array, status, code, seconds, cpus, end = line.split('|')
                assert status == 'COMPLETED' and code == '0:0'
                costs.append(dict(packet=packet, actual_job=actual, array_job=array, state=status, exit_code=code,
                    elapsed_seconds=int(seconds), allocated_cpus=int(cpus), allocated_cpu_hours=int(seconds)*int(cpus)/3600,
                    end_Asia_Shanghai=end, gpu_hours=0))
    control_summary = []
    for pair, condition in sorted({(r['pair_id'], r['condition']) for r in comparisons}):
        rows = [r for r in comparisons if r['pair_id'] == pair and r['condition'] == condition]
        valid = sum(r['jointly_schema_valid'] for r in rows)
        consistent = sum(r['valid_field_consistency'] for r in rows)
        control_summary.append(dict(pair_id=pair, condition=condition, n=len(rows), jointly_valid=valid,
            valid_consistent=consistent, consistency_fixed_denominator=consistent/len(rows),
            consistency_conditional_on_valid=consistent/valid if valid else None,
            jointly_correct=sum(r['jointly_correct'] for r in rows), raw_text_equal=sum(r['raw_text_equal'] for r in rows),
            raw_equality_is_not_geometry_success=True))
    write_jsonl(OUT / 'audit/geometry_and_query_mapping.jsonl', records)
    write_jsonl(OUT / 'audit/per_control.jsonl', comparisons)
    dump(OUT / 'audit/control_summary.json', control_summary)
    dump(OUT / 'audit/per_family_conditions.json', panel)
    dump(OUT / 'audit/cost.json', dict(jobs=costs, allocated_cpu_hours=sum(r['allocated_cpu_hours'] for r in costs),
        gpu_hours=0, cash_charge_not_inferred=True, scope='Only these six successful freecpuQ tasks; no batch/extern duplication or historical jobs included.'))
    dump(OUT / 'audit/summary.json', dict(passed=True, audited_requests=len(records), independent_pairs=3,
        max_geometry_error_A=max(r['geometry_error_A'] for r in records), scientific_scorer_sha256=sha256(ROOT/'evaluation/score_remaining_qa_20261113.py'),
        postrun_targets_sha256={p:sha256(ROOT/'experiments'/p/'targets_private.jsonl') for p in PACKETS},
        postrun_target_hash_scope='Recorded at audit time; scientific truth independently recalculated from immutable submitted input PDBs.',
        source_archive_sha256=sha256(ARCHIVE), audit_script_sha256=sha256(__file__)))
    print('NATIVE_GEOMETRY_AND_MAPPING_PASSED', len(records))


def pocket_counts():
    paths = ['review/pocket_family_blind_20261115/geometry_cases.jsonl',
             'review/pocket_blind_siblings_20261115/cases.jsonl',
             'review/pocket_blind_remaining_references_20261115/cases.jsonl',
             'review/pocket_blind_metadata_retry_20261116/geometry_cases.jsonl']
    seen, all_rows, batches, repetitions = set(), [], [], []
    for name in paths:
        rows = read_jsonl(ROOT / name)
        within = set()
        for r in rows:
            c = r['candidate']
            # Ignore the target chain to avoid counting unresolved/reselected chains as new source specs.
            key = (c['apo'], c['holo'], c['holo_chain'], c['ligand'])
            within.add(key)
            if key in seen:
                repetitions.append(dict(batch=name, entry_reference_site_key=key))
            seen.add(key)
        all_rows.extend(rows)
        batches.append(dict(file=name, sha256=sha256(ROOT/name), executions=len(rows), unique_source_site_specs=len(within),
            strict_positive_specs=sum(r['classification'] != 'evidence_insufficient' for r in rows),
            full_geometry_cases=sum('checks' in r for r in rows)))
    original = load(ROOT/'experiments/pocket_family_blind_20261115/qualified_candidates.json')
    repaired = load(ROOT/'experiments/pocket_blind_metadata_retry_20261116/qualified_candidates.json')
    sets = {r['conservative_family'] for r in original + repaired}
    full = [r for r in all_rows if 'checks' in r]
    report = dict(batches=batches, specification_executions=len(all_rows), source_site_specifications_after_dedup=len(seen),
        duplicate_executions=repetitions, unique_unordered_entry_pairs=len({tuple(sorted([r['candidate']['apo'],r['candidate']['holo']])) for r in all_rows}),
        dedup_key='target_PDB,reference_PDB,reference_chain,reference_ligand; target chain ignored conservatively',
        qualified_APObind_specs=len(original)+len(repaired), qualified_CATH_domain_sets=len(sets),
        domain_set_count_is_not_independent_family_count=True, strict_positive_specs=0,
        full_geometry_cases=[dict(candidate={k:r['candidate'].get(k) for k in ['apo','holo','apo_chain','holo_chain','ligand']}, checks=r['checks'],delta_aperture=r['delta_aperture']) for r in full],
        model_generations=0, blind_QA_complete=False, thresholds_unchanged=True)
    assert all(r['classification'] == 'evidence_insufficient' for r in all_rows)
    dump(OUT / 'audit/pocket_screen_counts.json', report)
    print('POCKET_COUNTS', json.dumps(report))


if __name__ == '__main__':
    native_audit()
    pocket_counts()
