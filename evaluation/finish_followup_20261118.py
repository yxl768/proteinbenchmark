"""Archive receipts, descriptive diagnostics and development-only admission.

No model reruns, target changes or retrospective promotion to a blind test.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.followup_diagnostics_20261117 import stats, consistency
from evaluation.pocket_family_blind_20261115 import freeze

OUT = ROOT / 'review/completion_20261118'
PANELS = {
    'cdk': ('native_cdk2_exact_partners_20261117', 'native_cdk2_qa_20261117',
            'cdk17_results.zip', '4f874a06271d0b716c7e9ee4b96b67f13eb9d8232fcf1d87e8d6a843e1920116'),
    'gate': ('cryptobank_aperture_20261118', 'cryptobank_aperture_qa_20261118',
             'ca18_results.zip', '94a566898c8412c9af893364777bbba00520ea726d2c3f7d39a6cb1a492635bf'),
}


def archive_diagnostics():
    reports = {}
    for key, (folder, experiment, filename, expected) in PANELS.items():
        root = ROOT / 'review' / folder
        archive = root / 'received' / filename
        assert sha256(archive) == expected
        scored = load(root / 'scored_summary.json')
        assert scored['complete'] and scored['source_archive_sha256'] == expected
        rows = read_jsonl(root / 'per_request.jsonl')
        targets = {r['request_id']: r for r in read_jsonl(
            ROOT / 'experiments' / experiment / 'targets_private.jsonl')}
        with ZipFile(archive) as z:
            assert z.testzip() is None
            raw = {r['request_id']: r for n in z.namelist()
                   if '/responses/' in n and n.endswith('.json')
                   for r in [json.loads(z.read(n))]}
            receipt = json.loads(z.read('receipt.json'))
            assert len(raw) == len(rows) == len(targets) == receipt['response_count']
            if key == 'gate':
                dest = root / 'received' / 'transfer_receipt.json'
                if not dest.exists():
                    dump(dest, dict(received_at=datetime.now(timezone.utc).isoformat(),
                        bytes=archive.stat().st_size, sha256=expected, remote_sha256=expected,
                        crc_passed=True, archive_members=len(z.namelist()),
                        transport='Original remote ZIP encoded by base64, read through logged-in sidebar file preview using Select All / Copy, decoded locally without altering payload',
                        remote_encoded_file='ca18_results.b64.txt', remote_receipt=receipt,
                        remote_hash_proof='review/followup_20261117/remote_completed_20261118.png'))
        conditions = {}
        for c in sorted({r['condition'] for r in rows}):
            rr = [r for r in rows if r['condition'] == c]
            conditions[c] = dict(pooled=stats(rr, targets, raw),
                by_group={g: stats([r for r in rr if r['group'] == g], targets, raw)
                          for g in sorted({r['group'] for r in rr})})
        reports[key] = dict(exploratory=True, original_scores_changed=False,
            source_archive_sha256=expected, conditions=conditions,
            consistency=consistency(rows, targets),
            requests=len(raw), input_tokens=sum(r['input_tokens'] for r in raw.values()),
            output_tokens=sum(r['output_tokens'] for r in raw.values()),
            actual_generations=len(raw), technical_failures=sum(bool(r.get('technical_error')) for r in raw.values()),
            token_cap_hits=sum(r['at_token_limit'] for r in rows),
            failure_counts=dict(Counter(
                'invalid_json' if not r['json_valid'] else 'schema_failure' if not r['schema_valid']
                else 'complete_correct' if r['complete_answer_correct'] else 'valid_but_incorrect'
                for r in rows)),
            allocated_cpu_hours=scored['allocated_cpu_hours'], gpu_hours=0,
            uncertainty='Descriptive only: 4 gate groups / 1 new native family. No invented probability scores; frozen schema has no probability field.')
        dump(root / 'diagnostics_20261118.json', reports[key])
    dump(OUT / 'model_diagnostics.json', reports)
    return reports


def development_admission():
    data = ROOT / 'datasets/development_extension_20261118'
    review = ROOT / 'review/development_extension_20261118'
    exp = ROOT / 'experiments/development_extension_20261118'
    members = read_jsonl(data / 'data_manifest/pilot_manifest.jsonl')
    questions = read_jsonl(data / 'labels_private/development_qualified.jsonl')
    evidence = {r['question_id']: r for r in read_jsonl(data / 'review/independent_evidence.jsonl')}
    controls = read_jsonl(data / 'review/deterministic_controls.jsonl')
    registry = load(exp / 'exclusion_registry.json')
    families = {r['candidate_id']: r for r in read_jsonl(review / 'family_audit.jsonl')}
    ecod = {r['candidate_id']: r for r in read_jsonl(review / 'official_ECOD_audit.jsonl')}
    assert all(r['passed'] for r in controls)
    assert len(questions) == len(evidence) == 16 and len(members) == 2
    assert {q['question_id'] for q in questions} == evidence.keys()
    for q in questions:
        assert evidence[q['question_id']]['quality_qualified']
        assert evidence[q['question_id']]['label']['change'] == q['change']
    # Audit selected members against one another with the unchanged homology rule.
    fasta = review / 'admitted_sequences.fasta'
    body = ''.join('>' + m['sequence_group_id'] + '\n' + m['sequence'] + '\n' for m in members)
    if fasta.exists():
        assert fasta.read_text('ascii') == body
    else:
        fasta.write_text(body, encoding='ascii')
    align = review / 'admitted_within.tsv'
    if not align.exists():
        args = [str(ROOT / 'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'),
            'easy-search', str(fasta), str(fasta), str(align), str(review / 'admitted_mmseqs_work'),
            '--min-seq-id', '0.3', '-s', '7.5', '-e', '0.001', '-c', '0',
            '--max-seqs', '100000', '--threads', '4', '--format-output',
            'query,target,pident,alnlen,qcov,tcov']
        with (review / 'admitted_mmseqs.log').open('w') as f:
            subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)
    cross_hits = []
    for line in align.read_text().splitlines():
        a, b, pid, length, qa, qb = line.split('\t')
        if a != b and ((float(pid) >= 30 and min(float(qa), float(qb)) >= .8)
                       or (float(pid) >= 40 and int(length) >= 80)):
            cross_hits.append(line)
    assert not cross_hits
    features = []
    admission = []
    public_questions = []
    for member in members:
        candidate = member['source_candidate']
        cid = candidate['candidate_id']
        assert families[cid]['status'] == 'family_isolated_candidate' and ecod[cid]['reason'] == 'pass'
        assert not set(candidate['CATH']) & set(registry['CATH'])
        assert not set(candidate['Pfam']) & set(registry['Pfam'])
        f = {('CATH', x) for x in candidate['CATH']} | {('Pfam', x) for x in candidate['Pfam']}
        f |= {tuple(x) for x in candidate['ECOD_H']}
        assert all(not f & prior for prior in features)
        features.append(f)
        for side in 'AB':
            assert sha256(data / member['raw_' + side]) == member['raw_sha256_' + side]
        normalized = data / 'structures/normalized' / (member['pair_id'] + '.json')
        assert sha256(normalized) == member['normalized_sha256']
        qrows = [q for q in questions if q['pair_id'] == member['pair_id']]
        assert any(q['change'] in {'gained', 'lost'} for q in qrows)
        assert any(q['change'] in {'retained', 'absent'} for q in qrows)
        group = 'development18/' + hashlib.sha256(json.dumps(sorted(f)).encode()).hexdigest()[:16]
        admission.append(dict(pair_id=member['pair_id'], candidate_id=cid, group=group,
            split='development_only', admitted_questions=len(qrows), model_outputs=0,
            training_updates=0, native_multichain=False, scope='intrachain_CA_only',
            source_method_A=member['metadata_A']['experimental_method'],
            source_method_B=member['metadata_B']['experimental_method'],
            domain_keys=sorted(f), review='independent coordinate parsers, deterministic controls and AI review; no human expert signature',
            original_test_membership_changed=False))
        for q in qrows:
            public_questions.append(dict(question_id=q['question_id'], pair_id=q['pair_id'],
                group=group, split='development_only', task='ca_contact_change',
                query_chain='chain_1', query_residues=q['residues'], atom='CA',
                cutoff_angstrom=8.0, normalized_structure=normalized.relative_to(data).as_posix(),
                sequence=member['sequence']))
    write_jsonl(data / 'splits/development_admission_20261118.jsonl', admission)
    write_jsonl(data / 'questions/development_questions_20261118.jsonl', public_questions)
    report = dict(admitted=True, pairs=len(members), questions=len(questions), independent_groups=2,
        previous_development_pairs=57, previous_development_questions=606, previous_development_groups=15,
        combined_available_pairs=59, combined_available_questions=622, combined_available_groups=17,
        historical_E6_training_pool_unchanged=True, new_training_updates=0, new_model_outputs=0,
        deterministic_controls=len(controls), all_controls_passed=True,
        max_independent_distance_error_A=max(r['max_independent_error_angstrom'] for r in evidence.values()),
        isolated_from_all_prior_benchmark_families=True,
        conservative_choice='Excluding all prior benchmark families is stronger than the original test-family isolation requirement; the MD does not require this stronger exclusion.',
        remaining_pairs_to_100=41, within_admitted_mmseqs_sha256=sha256(align),
        metadata_unresolved_specs=load(review / 'family_summary.json')['status_counts'].get('domain_metadata_unresolved', 0))
    dump(review / 'admission_summary.json', report)
    artifacts = {p.relative_to(ROOT).as_posix(): sha256(p) for p in data.rglob('*') if p.is_file()}
    artifacts.update({p.relative_to(ROOT).as_posix(): sha256(p)
                      for p in exp.glob('*.json')})
    freeze(review / 'admission.lock.json', dict(files=artifacts,
        summary_sha256=sha256(review / 'admission_summary.json'),
        admitted_split_sha256=sha256(data / 'splits/development_admission_20261118.jsonl'),
        model_targets_separated=True, original_test_changed=False))
    return report


def screen_aggregate():
    sources = [
        ROOT / 'review/cryptobank_pocket_20261117/geometry_cases.jsonl',
        ROOT / 'review/cryptobank_remainder_20261117/technical_recovery/reconciled_cases.jsonl',
        ROOT / 'review/cryptobank_high_resolution_20261117/geometry_cases.jsonl',
        ROOT / 'review/strict_reference_extension_20261118/geometry_cases.jsonl',
    ]
    rows = [r for p in sources for r in read_jsonl(p)]
    keys = [r['candidate']['physical_sampling_sha256'] for r in rows]
    assert len(keys) == len(set(keys))
    positive = [r for r in rows if r['classification'] != 'evidence_insufficient']
    report = dict(geometry_preflight_specs=len(rows), unique_spec_keys=len(set(keys)),
        unordered_PDB_pairs=len({tuple(sorted([r['candidate']['apo'], r['candidate']['holo']])) for r in rows}),
        domain_annotation_sets=sorted({r['candidate']['conservative_family'] for r in rows}),
        note='Domain annotation sets are not independent connected families; sampling specifications are not independent proteins. These are completed preflight screens, not full grid measurements for every specification.',
        strict_positive_specs=len(positive), new_strict_blind_model_questions=0,
        reasons=dict(Counter(r.get('reason', 'measured') for r in rows)),
        source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})
    dump(OUT / 'strict_screen_aggregate.json', report)
    return report


if __name__ == '__main__':
    models = archive_diagnostics()
    dev = development_admission()
    screen = screen_aggregate()
    dump(OUT / 'completion_summary.json', dict(
        model_panels={k: {n: v for n, v in r.items() if n not in ['conditions', 'consistency']}
                      for k, r in models.items()}, development=dev, strict_screen=screen,
        all_original_scientific_goals_complete=False))
    print(json.dumps(dict(models={k: dict(requests=r['requests'], cap_hits=r['token_cap_hits'],
        input_tokens=r['input_tokens'], output_tokens=r['output_tokens']) for k, r in models.items()},
        development=dev, strict_specs=screen['geometry_preflight_specs']), ensure_ascii=False))
