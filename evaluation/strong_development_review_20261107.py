"""Recompute paired development diagnostics from the authenticated 27B export."""
from collections import Counter
import json

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from conformation_grounding.paper_protocol import unique
from conformation_grounding.week3_strong_20261029 import verify_development, name_for
from evaluation.week3_paired_controls import (
    PLAN, MODES, read_experiment, pair_groups, transitions, input_interventions,
    insufficiency, dual_controls, tool_replay,
)

BASE = ROOT / 'review/missing_runs_20261107'
ACCEPTED = BASE / 'strong_development'
ARCHIVE = BASE / 'received/strong_dev_20261107/strong/results.zip'
ARCHIVE_SHA = '2c115e05b3aa04d7d4200b00e1fd53d8168d8e5f5ebfc4724b4c0203073fbddd'


def analyze():
    packet = ROOT / 'deliverables/week3_strong_20261029'
    spec, requests = verify_development(packet)
    receipt = load(ACCEPTED / 'import_receipt.json')
    manifest = load(ARCHIVE.with_name('results.manifest.json'))
    if (sha256(ARCHIVE) != ARCHIVE_SHA or receipt['archive_sha256'] != ARCHIVE_SHA
            or manifest['archive_sha256'] != ARCHIVE_SHA
            or receipt['packet_lock_sha256'] != sha256(packet / 'packet.lock.json')):
        raise ValueError('Authenticated export identity changed')
    for relative, expected in manifest['files'].items():
        if sha256(ACCEPTED / relative) != expected:
            raise ValueError('Imported evidence changed: ' + relative)

    old_requests, targets, units, old_runs, old_hashes = read_experiment()
    if requests != old_requests:
        raise ValueError('27B and 9B task inputs differ')
    tolerance = load(PLAN / 'protocol.json')['evidence_tolerance_angstrom']
    groups = pair_groups(units, targets)
    runs, hashes, errors, metrics = {}, {}, {}, {}
    for mode in MODES:
        directory = ACCEPTED / 'runs' / name_for(mode)
        done = load(directory / 'completion.json')
        rows = read_jsonl(directory / 'responses.jsonl')
        records = unique(rows, 'request_id')
        if (not done['completed'] or set(records) != set(spec['runs'][name_for(mode)]['request_ids'])
                or done['responses_sha256'] != sha256(directory / 'responses.jsonl')):
            raise ValueError('Incomplete or changed run: ' + mode)
        runs[mode], hashes[mode] = records, done['responses_sha256']
        errors[mode] = dict(Counter((r.get('error') or {}).get('type', 'none') for r in rows))
        metrics[mode] = load(ACCEPTED / 'scored' / name_for(mode) / 'metrics.json')['results']['contact/coordinates']

    paired = {mode: transitions(units, groups, targets, rows, 'coordinates', tolerance)
              for mode, rows in runs.items()}
    for mode, grouped in paired.items():
        correct = sum(g['both_states_correct'] for g in grouped.values())
        if abs(correct / len(units) - metrics[mode]['pair_acc_macro_group']) > 1e-12:
            raise ValueError('Paired recount and frozen scorer differ: ' + mode)
    paired['hf_facts'] = transitions(units, groups, targets, runs['hf'], 'facts', tolerance)
    sensitivity, invariant = input_interventions(requests, units, groups, targets, runs['hf'], tolerance)
    return {
        'scope': '12-pair/24-question development diagnostic; not heldout or the main leaderboard',
        'new_inference_calls_in_this_analysis': 0,
        'archive_sha256': ARCHIVE_SHA,
        'responses': sum(map(len, runs.values())),
        'response_sha256_by_mode': hashes,
        'errors_by_mode': errors,
        'coordinate_metrics_by_mode': metrics,
        'paired_27b_results': paired,
        'paired_9b_reference': {mode: transitions(units, groups, targets, rows, 'coordinates', tolerance)
                                for mode, rows in old_runs.items()},
        'response_sha256_9b': old_hashes,
        'structure_replacement_same_nominal_state': sensitivity,
        'geometry_preserving_variants': invariant,
        'insufficient_inputs': insufficiency(requests, units, targets, runs['hf'], tolerance),
        'two_state_controls': dual_controls(requests, units, groups, targets, runs['hf'], tolerance),
        'independently_replayed_tools': {mode: tool_replay(requests, runs[mode]) for mode in MODES[1:]},
        'agent_interface_scope': spec['protocol']['agent_prompt_status'],
        'reviewer_type': 'AI',
    }


if __name__ == '__main__':
    report = analyze()
    destination = BASE / 'strong_development_review.json'
    if destination.exists() and load(destination) != report:
        raise ValueError('Preserve the previous review before replacing it')
    dump(destination, report)
    print(json.dumps({k: report[k] for k in ('responses', 'paired_27b_results', 'independently_replayed_tools')}, indent=2))
