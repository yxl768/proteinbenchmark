"""Freeze an audited expansion without turning curation into model exposure."""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl


def freeze(dataset):
    dataset=Path(dataset).resolve()
    if not dataset.is_relative_to(ROOT/'datasets'):
        raise ValueError('Expansion must be inside workspace datasets')
    if (dataset/'dataset.lock.json').exists():
        lock=load(dataset/'dataset.lock.json')
        for rel,digest in lock['files'].items():
            if sha256(dataset/rel)!=digest:raise ValueError('Frozen file changed: '+rel)
        return lock
    if (dataset/'parallel_execution').is_dir():
        completion=load(dataset/'parallel_execution/completion.json')
        assert completion['successful_exit'],'Parallel execution not complete'
        for relative,digest in completion['checkpoint_sha256'].items():
            assert sha256(dataset/relative)==digest,'Parallel checkpoint changed after completion: '+relative
    pairs=read_jsonl(dataset/'data_manifest/pilot_manifest.jsonl')
    questions=read_jsonl(dataset/'labels_private/pilot_labels.jsonl')
    evidence=read_jsonl(dataset/'review/independent_evidence.jsonl')
    controls=read_jsonl(dataset/'review/deterministic_controls.jsonl')
    candidates=read_jsonl(dataset/'data_manifest/candidates.jsonl')
    audit=read_jsonl(dataset/'data_manifest/audit.jsonl')
    final={r['candidate_id']:r for r in audit}
    ids={p['pair_id'] for p in pairs}
    qids={q['question_id'] for q in questions}
    assert len(ids)==len(pairs) and len(qids)==len(questions)
    assert len({p['sequence_group_id'] for p in pairs})==len(pairs)
    assert {q['question_id'] for q in evidence}==qids and len(evidence)==len(questions)
    assert all(q['pair_id'] in ids for q in questions)
    assert all(c['passed'] for c in controls)
    assert len(controls)==23*len(questions)
    assert max((r['max_independent_error_angstrom'] for r in evidence),default=0)<1e-8
    assert not any(r['status']=='pipeline_error' for r in final.values()),'Unresolved runtime error'
    for pair in pairs:
        for state in ('A','B'):
            assert sha256(dataset/pair['raw_'+state])==pair['raw_sha256_'+state]
        assert sha256(dataset/'structures/normalized'/f"{pair['pair_id']}.json")==pair['normalized_sha256']
        clean={r['label']['change'] for r in evidence if r['pair_id']==pair['pair_id'] and r['quality_qualified']}
        assert clean&{'gained','lost'} and clean&{'retained','absent'}
        assert not pair['model_exposed'] and not pair['human_approved']
    accepted_groups={p['source_group'] for p in pairs}
    decisions=[]
    for c in candidates:
        if c['candidate_id'] in final:row=final[c['candidate_id']]
        else:
            row={'candidate_id':c['candidate_id'],'source_group':c['source_group'],
                 'status':'not_assessed', 'reason':'group_already_selected' if c['source_group'] in accepted_groups else 'not_reached_in_acquisition_phase'}
        decisions.append(row)
    write_jsonl(dataset/'data_manifest/final_candidate_decisions.jsonl',decisions)
    summary=load(dataset/'summary.json')
    summary.update(final_candidate_status_counts=dict(Counter(r['status'] for r in decisions)),
        final_rejections=dict(Counter(r.get('reason') for r in final.values() if r['status']=='rejected')),
        historical_implementation_error_attempts=sum(r['status']=='pipeline_error' for r in audit),
        qualified_label_counts=dict(Counter(r['label']['change'] for r in evidence if r['quality_qualified'])),
        quality_quarantined_questions=sum(not r['quality_qualified'] for r in evidence),
        full_candidate_pool_exhausted=all(r['status']!='not_assessed' or r['reason']=='group_already_selected' for r in decisions),
        human_approvals=0, version_status='geometry_and_quality_frozen_pending_joint_split')
    dump(dataset/'summary.json',summary)
    files={p.relative_to(dataset).as_posix():sha256(p) for p in sorted(dataset.rglob('*')) if p.is_file() and p.name!='dataset.lock.json' and not p.name.endswith('.part')}
    lock={'created_at_utc':stamp(),'files':files,'source_code_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in (Path(__file__),ROOT/'conformation_grounding/release_contact_expansion.py')},
          'no_model_runs':True,'formal_test_authorized':False,'independent_geometry_verified':True}
    if (dataset/'parallel_execution').is_dir():
        parallel=ROOT/'conformation_grounding/release_parallel_expansion.py'
        lock['source_code_sha256'][parallel.relative_to(ROOT).as_posix()]=sha256(parallel)
        lock['execution_code_snapshot']=str((dataset/'parallel_execution/executed_parallel_expansion.py').relative_to(ROOT))
    dump(dataset/'dataset.lock.json',lock)
    return {'dataset':str(dataset),'pairs':len(pairs),'questions':len(questions),'files_locked':len(files)}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);args=p.parse_args()
    print(freeze(args.dataset))
