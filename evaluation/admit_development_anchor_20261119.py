"""Standalone admission after exact-sequence development conformation curation."""
from collections import Counter
import json
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding.geometry import read_chain
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation import development_anchor_curate_20261119 as curate

EXP,OUT,DATA=curate.EXP,curate.OUT,curate.DATA


def main():
    if (OUT/'admission.lock.json').exists():
        for p,h in load(OUT/'admission.lock.json')['files'].items():assert sha256(ROOT/p)==h,p
        print('ALREADY_ADMITTED',json.dumps(load(OUT/'admission_summary.json')),flush=True);return
    impl=load(EXP/'curation_implementation.json')
    assert sha256(ROOT/'evaluation/development_anchor_curate_20261119.py')==impl['script_sha256']
    for p,h in impl['unchanged_source_hashes'].items():assert sha256(ROOT/p)==h,p
    freeze(EXP/'admission_implementation_v2.json',dict(script_sha256=sha256(__file__),curation_sha256=impl['script_sha256'],
        earlier_implementation_sha256=sha256(EXP/'admission_implementation.json'),
        serialization_recovery='The first standalone admission comparison stopped on Python coordinate tuples versus their JSON list representation. Normalize recomputed evidence through the same lossless JSON serialization before exact comparison. Numerical values, atom identities, labels and eligibility rules are unchanged; earlier code is archived.',
        reason='Curation reached its prespecified37pair cap. The integrated admission reader stopped on an older supplementary split that stores its dataset root in the file location, not a dataset_root column. This standalone admission supplies that explicit known root, leaves the curation code and scientific selections untouched, and revalidates all inputs, quality evidence and existing partition membership.',
        partition_rule='Every new exact full-sequence conformation inherits its approved anchor homology group and development-only partition. Prior nondevelopment PDB conflicts are excluded from admission and reported; no historical member is moved.',
        original_test_unchanged=True,training_updates=0,model_outputs=0))
    mm=read_jsonl(DATA/'data_manifest/pilot_manifest.jsonl');audit=read_jsonl(DATA/'data_manifest/audit.jsonl')
    labels=read_jsonl(DATA/'labels_private/pilot_labels.jsonl');ee=read_jsonl(DATA/'review/independent_evidence.jsonl')
    cc=read_jsonl(DATA/'review/deterministic_controls.jsonl');byq={e['question_id']:e for e in ee}
    assert len(mm)==37 and len({m['pair_id'] for m in mm})==37
    assert all(c['passed'] for c in cc)
    anchors={a['anchor']:a for a in load(EXP/'anchors.json')}
    members=read_jsonl(ROOT/'splits/release_joint_v3/members.jsonl')
    old={m['dataset_root']+'::'+m['pair_id']:m for m in members}
    groups={k:m['homology_component_id'] for k,m in old.items() if m['recommended_partition']=='development'}
    first=ROOT/'datasets/development_extension_20261118/splits/development_admission_20261118.jsonl'
    groups.update({'datasets/development_extension_20261118::'+r['pair_id']:r['group'] for r in read_jsonl(first)})
    remaining=ROOT/'review/development_remaining_admission_20261118/development_admission.jsonl'
    groups.update({r['dataset_root']+'::'+r['pair_id']:r['group'] for r in read_jsonl(remaining)})
    assert len({groups[k] for k in anchors})==21
    nondev={p.upper() for m in members if m['recommended_partition']!='development' for p in m['pdb_ids']}
    qualified=[];split=[];public=[];review=[];checks=[];accepted=[]
    endpoints={}
    for m in mm:
        a=anchors[m['development_anchor']];pid=m['pair_id'];key=a['anchor'];group=groups[key]
        assert m['sequence']==a['sequence'] and m['sequence_group_id']==a['sequence_sha256']
        assert m['source_group']==a['source_group'] and m['domain_keys']==a['domain_keys']
        assert m['pair_aligned_RMSD_A']>=.25 and max(m['nearest_previous_endpoint_RMSD_A'])>=.25
        conflict=sorted({m['source_candidate']['pdb_'+s] for s in 'AB'}&nondev)
        review.append(dict(pair_id=pid,prior_nondevelopment_PDB_conflicts=conflict,admitted=not conflict))
        if conflict:continue
        paths=[];chains=[]
        for s in 'AB':
            p=DATA/m['raw_'+s];assert sha256(p)==m['raw_sha256_'+s]
            paths.append(p);chains.append(read_chain(p,m['metadata_'+s]['reference']))
        assert sha256(DATA/'structures/normalized'/(pid+'.json'))==m['normalized_sha256']
        qq=[q for q in labels if q['pair_id']==pid]
        independent,control=curate.release.independently_validate(paths,chains,qq,pid)
        assert json.loads(json.dumps(independent))==[e for e in ee if e['pair_id']==pid]
        assert all(c['passed'] for c in control)
        checks.extend(control)
        qq=[q for q in qq if byq[q['question_id']]['quality_qualified']]
        assert any(q['change'] in {'gained','lost'} for q in qq) and any(q['change'] in {'retained','absent'} for q in qq)
        # Independently recompute the stated nonredundancy against all earlier states.
        if key not in endpoints:
            endpoints[key]=[read_chain(ROOT/r['path'],dict(kind='auth',chain=r['chain'])) for r in a['raw'].values()]
        rmsd=curate.aligned_rmsd(chains[0],chains[1])
        nearest=[min(curate.aligned_rmsd(ch,oldch) for oldch in endpoints[key]) for ch in chains]
        # Curation stored A/B before its deterministic display swap.
        recorded=list(m['nearest_previous_endpoint_RMSD_A'])
        if m['display_states_swapped']:recorded.reverse()
        assert abs(rmsd-m['pair_aligned_RMSD_A'])<1e-8
        assert all(abs(x-y)<1e-8 for x,y in zip(nearest,recorded))
        assert rmsd>=.25 and max(nearest)>=.25
        endpoints[key].extend(chains)
        qualified.extend(qq);accepted.append(m)
        split.append(dict(pair_id=pid,dataset_root=DATA.relative_to(ROOT).as_posix(),group=group,split='development_only',development_anchor=key,
            source_group=m['source_group'],domain_keys=m['domain_keys'],admitted_questions=len(qq),new_independent_families=0,
            pair_aligned_RMSD_A=rmsd,nearest_previous_endpoint_RMSD_A=nearest,training_updates=0,model_outputs=0,original_test_membership_changed=False))
        for q in qq:
            public.append(dict(question_id=q['question_id'],pair_id=pid,group=group,split='development_only',task='ca_contact_change',query_chain='chain_1',
                query_residues=q['residues'],atom='CA',cutoff_angstrom=8.,normalized_structure=(DATA/'structures/normalized'/(pid+'.json')).relative_to(ROOT).as_posix(),sequence=m['sequence']))
    write_jsonl(DATA/'labels_private/development_qualified.jsonl',qualified)
    write_jsonl(OUT/'development_admission.jsonl',split);write_jsonl(OUT/'development_questions.jsonl',public)
    write_jsonl(OUT/'admission_review.jsonl',review)
    result=dict(admitted=True,pairs=len(accepted),geometry_accepted_before_admission=len(mm),questions=len(qualified),raw_questions=len(labels),
        anchors_with_admissions=len({m['development_anchor'] for m in accepted}),new_independent_families=0,combined_available_pairs=63+len(accepted),
        combined_available_questions=663+len(qualified),combined_available_groups=21,remaining_pairs_to_100=max(0,37-len(accepted)),
        audited_candidates=len(audit),candidate_specs=361,prespecified_target_reached=len(mm)==37,
        unmeasured_after_target_cap=361-len(audit),reasons=dict(Counter(r.get('reason') for r in audit if r['status']=='rejected')),
        deterministic_controls=len(cc),admission_controls_recomputed=len(checks),all_controls_passed=True,
        max_independent_distance_error_A=max(e['max_independent_error_angstrom'] for e in ee),
        prior_nondevelopment_PDB_conflicts=sum(bool(r['prior_nondevelopment_PDB_conflicts']) for r in review),
        same_anchor_versions_same_partition=True,new_training_updates=0,new_model_outputs=0,human_expert_signatures=0)
    dump(OUT/'admission_summary.json',result)
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for d in [EXP,OUT,DATA] for p in d.rglob('*') if p.is_file() and p.name!='admission.lock.json'}
    hashes.update({p:sha256(ROOT/p) for p in ['evaluation/admit_development_anchor_20261119.py','evaluation/development_anchor_curate_20261119.py']})
    freeze(OUT/'admission.lock.json',dict(files=hashes,original_test_changed=False,model_targets_separated=True))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
