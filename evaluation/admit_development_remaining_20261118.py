"""Admit independently verified development data and count connected family groups."""
from collections import defaultdict
import hashlib
import json
import subprocess

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze

NAMES = ['development_remaining_20261118', 'development_remaining_recovery_20261118']
OUT = ROOT / 'review/development_remaining_admission_20261118'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    members, questions, evidence, controls = [], [], {}, []
    roots, features, provenance = {}, {}, {}
    for name in NAMES:
        data, review, exp = [ROOT / d / name for d in ['datasets', 'review', 'experiments']]
        final = review / ('recovery_summary.json' if 'recovery' in name else 'screen_summary.json')
        assert final.exists(), 'Screen must finish before admission'
        if not (data / 'data_manifest/pilot_manifest.jsonl').exists():
            assert load(final)['qualified_for_geometry'] == 0
            continue
        mm = read_jsonl(data / 'data_manifest/pilot_manifest.jsonl')
        ee = {e['question_id']: e for e in read_jsonl(data / 'review/independent_evidence.jsonl')}
        cc = read_jsonl(data / 'review/deterministic_controls.jsonl')
        assert all(c['passed'] for c in cc)
        qq = [q for q in read_jsonl(data / 'labels_private/pilot_labels.jsonl') if ee[q['question_id']]['quality_qualified']]
        write_jsonl(data / 'labels_private/development_qualified.jsonl', qq)
        registry = load(exp / 'exclusion_registry.json')
        fam = {r['candidate_id']: r for r in read_jsonl(review / 'family_audit.jsonl')}
        ecod = {r['candidate_id']: r for r in read_jsonl(review / 'official_ECOD_audit.jsonl')}
        for m in mm:
            pid, c = m['pair_id'], m['source_candidate']
            cid = c['candidate_id']
            assert fam[cid]['status'] == 'family_isolated_candidate' and ecod[cid]['reason'] == 'pass'
            assert not set(c['CATH']) & set(registry['CATH'])
            assert not set(c['Pfam']) & set(registry['Pfam'])
            f = {('CATH', k) for k in c['CATH']} | {('Pfam', k) for k in c['Pfam']} | {tuple(k) for k in c['ECOD_H']}
            assert f and m['chemical_sequence_identical']
            for side in 'AB':
                assert sha256(data / m['raw_' + side]) == m['raw_sha256_' + side]
            assert sha256(data / 'structures/normalized' / (pid + '.json')) == m['normalized_sha256']
            qrows = [q for q in qq if q['pair_id'] == pid]
            assert any(q['change'] in {'gained', 'lost'} for q in qrows)
            assert any(q['change'] in {'retained', 'absent'} for q in qrows)
            for q in qrows:
                assert ee[q['question_id']]['label']['change'] == q['change']
            roots[pid], features[pid] = data, f
            provenance[pid] = name
        members.extend(mm)
        questions.extend(qq)
        assert not evidence.keys() & ee.keys()
        evidence.update(ee)
        controls.extend(cc)
    assert len({m['source_group'] for m in members}) == len(members)
    assert len({m['sequence_group_id'] for m in members}) == len(members)
    parents = {m['pair_id']: m['pair_id'] for m in members}
    def root(k):
        while parents[k] != k:
            k = parents[k]
        return k
    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            parents[max(a,b)] = min(a,b)
    for i, a in enumerate(members):
        for b in members[:i]:
            if features[a['pair_id']] & features[b['pair_id']]:
                join(a['pair_id'], b['pair_id'])
    align = OUT / 'admitted_within.tsv'
    if members:
        fasta = OUT / 'admitted_sequences.fasta'
        body = ''.join('>' + m['pair_id'] + '\n' + m['sequence'] + '\n' for m in members)
        if fasta.exists():
            assert fasta.read_text('ascii') == body
        else:
            fasta.write_text(body, encoding='ascii')
        if not align.exists():
            cmd = [str(ROOT / 'resources/mmseqs2/18-8cc5c/mmseqs/mmseqs.bat'), 'easy-search',
                str(fasta), str(fasta), str(align), str(OUT / 'mmseqs_work'),
                '--min-seq-id', '0.3', '-s', '7.5', '-e', '0.001', '-c', '0',
                '--max-seqs', '100000', '--threads', '4', '--format-output', 'query,target,pident,alnlen,qcov,tcov']
            with (OUT / 'mmseqs.log').open('w') as out:
                subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
        for line in align.read_text().splitlines():
            a,b,pid,n,ac,bc = line.split('\t')
            if a != b and ((float(pid) >= 30 and min(float(ac),float(bc)) >= .8) or (float(pid) >= 40 and int(n) >= 80)):
                join(a,b)
    components = defaultdict(list)
    for m in members:
        components[root(m['pair_id'])].append(m['pair_id'])
    groups = {pid: 'development18remaining/' + hashlib.sha256('|'.join(sorted(component)).encode()).hexdigest()[:16]
              for component in components.values() for pid in component}
    public, split = [], []
    for m in members:
        pid, data = m['pair_id'], roots[m['pair_id']]
        qq = [q for q in questions if q['pair_id'] == pid]
        split.append(dict(pair_id=pid, dataset_root=data.relative_to(ROOT).as_posix(),
            group=groups[pid], split='development_only', admitted_questions=len(qq),
            source_group=m['source_group'], domain_keys=sorted(features[pid]),
            source_candidate=m['source_candidate'], model_outputs=0, training_updates=0,
            original_test_membership_changed=False, scope='intrachain_CA_only',
            review='Independent coordinate parsers, endpoint quality, deterministic controls and AI review; no human expert signature'))
        for q in qq:
            public.append(dict(question_id=q['question_id'], pair_id=pid, group=groups[pid],
                split='development_only', task='ca_contact_change', query_chain='chain_1',
                query_residues=q['residues'], atom='CA', cutoff_angstrom=8.0,
                normalized_structure=(data/'structures/normalized'/(pid+'.json')).relative_to(ROOT).as_posix(),
                sequence=m['sequence']))
    write_jsonl(OUT / 'development_admission.jsonl', split)
    write_jsonl(OUT / 'development_questions.jsonl', public)
    summary = dict(admitted=True, pairs=len(members), questions=len(questions), independent_groups=len(components),
        combined_available_pairs=59+len(members), combined_available_questions=622+len(questions),
        combined_available_groups=17+len(components), remaining_pairs_to_100=max(0,41-len(members)),
        historical_E6_training_pool_unchanged=True, new_training_updates=0, new_model_outputs=0,
        deterministic_controls=len(controls), all_controls_passed=True,
        max_independent_distance_error_A=max((r['max_independent_error_angstrom'] for r in evidence.values()), default=0),
        qualified_questions=len(questions), raw_questions=len(evidence),
        isolated_from_all_prior_benchmark_families=True, within_admitted_mmseqs_sha256=sha256(align) if members else None,
        human_expert_signatures=0, groups_are_connected_components=True,
        source_membership={name:sum(provenance[m['pair_id']]==name for m in members) for name in NAMES})
    dump(OUT / 'admission_summary.json', summary)
    artifacts = {p.relative_to(ROOT).as_posix():sha256(p) for name in NAMES for p in (ROOT/'datasets'/name).rglob('*') if p.is_file()}
    artifacts.update({p.relative_to(ROOT).as_posix():sha256(p) for name in NAMES for p in (ROOT/'experiments'/name).glob('*.json')})
    artifacts.update({p.relative_to(ROOT).as_posix():sha256(p) for p in OUT.iterdir() if p.is_file() and p.name != 'admission.lock.json'})
    freeze(OUT / 'admission.lock.json', dict(files=artifacts, model_targets_separated=True, original_test_changed=False))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
