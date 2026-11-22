"""Check final technical evidence without granting a public license or test access."""
from collections import Counter
from pathlib import Path
from .io import ROOT, dump, load, read_jsonl, sha256, stamp
from .week2_closeout import require, verify_manifest

OUT = ROOT/'review/publication_candidate_20261025'


def main():
    require(not (OUT/'closeout.json').exists(), 'Final closeout already exists')
    historical = verify_manifest(load(ROOT/'review/week2_20261025/protected_before.sha256.json'))
    previous_week2 = verify_manifest(load(ROOT/'review/week2_20261025/acceptance.lock.json')['files'])
    source_count = verify_manifest(load(OUT/'contact_v2/input_files.sha256.json'))
    split_sources = verify_manifest(load(OUT/'splits/source_inputs.sha256.json'))
    locked = {}
    for relative in ('contact_v2/manifest.lock.json','splits/splits.lock.json',
                     'release_audit/audit.lock.json','visual/preparation.lock.json','visual/review.lock.json','admission/admission.lock.json'):
        path = OUT/relative
        record = load(path)
        for name,digest in record['files'].items():
            candidates = [path.parent/name, ROOT/name]
            require(any(p.is_file() and sha256(p)==digest for p in candidates), 'Artifact changed: '+name)
        locked[relative] = len(record['files'])
    for directory, module in (('contact_v2','publication_contact'),('splits','publication_splits')):
        path = OUT/directory/('manifest.lock.json' if directory=='contact_v2' else 'splits.lock.json')
        require(load(path)['script_sha256']==sha256(ROOT/'conformation_grounding'/ (module+'.py')), 'Generator changed')
    tests=load(OUT/'validation/tests.json')
    staged_tests=load(OUT/'staged_tests.json')
    require(staged_tests['success'] and not staged_tests['skipped'], 'Staged full regression suite incomplete')
    verify_manifest(load(OUT/'admission/input_files.sha256.json'))
    require(load(OUT/'admission/admission.lock.json')['script_sha256']==sha256(ROOT/'conformation_grounding/publication_admission.py'), 'Admission generator changed')
    require(tests['success'] and not tests['skipped'], 'Regression checks incomplete')
    verify_manifest(tests['tested_sources_sha256'])
    reproduction=load(OUT/'isolated_reproduction.json')
    comparison=load(OUT/'reproduction_comparison.json')
    require(reproduction['complete'] and reproduction['all_passed'] and comparison['all_equal'], 'Reproduction failed')
    questions=read_jsonl(OUT/'contact_v2/questions_evaluator_only.jsonl')
    pairs=read_jsonl(OUT/'contact_v2/pair_inventory.jsonl')
    members=read_jsonl(OUT/'splits/members.jsonl')
    gates=[r for r in read_jsonl(ROOT/'review/week2_20261025/contact_gate/labels_and_independent_evidence.jsonl') if r['task']=='gate']
    checks={
        'all_contact_questions_recomputed': len(questions)==2540 and all(r['recomputed'] for r in questions),
        'all_original_pairs_audited': len(pairs)==246,
        'quality_admission_separate_from_split': sum(r['quality_qualified'] for r in questions)==2517,
        'strict_gate_7_verified': len(gates)==7 and all(r['max_independent_error_angstrom']<1e-8 for r in gates),
        'interface_ca_390': len(read_jsonl(ROOT/'review/week2_20261025/interface/ca_eligible_labels.jsonl'))==390,
        'interface_heavy_160': len(read_jsonl(ROOT/'review/week2_20261025/interface/heavy_eligible_labels.jsonl'))==160,
        'pocket_all_64_quarantined': load(ROOT/'review/week2_20261025/pocket/summary.json')['benchmark_admission_counts']=={'quarantine':64},
        'cross_task_split_6_candidates': sum(r['recommended_partition']=='heldout_candidate_not_authorized' for r in members)==6,
        'all_formal_evaluation_permissions_false': all(not r['evaluation_authorized'] for r in members),
        'isolated_reproduction_exactly_matches': comparison['all_equal'],
        'regression_tests_passed': tests['success'],
        'staged_regression_tests_passed': staged_tests['success'],
    }
    require(all(checks.values()), 'Technical acceptance failed: '+str(checks))
    status={
        'created_at_utc':stamp(), 'technical_acceptance':True, 'public_final_release_ready':False,
        'release_status':'INTERNAL_REPRODUCIBLE_CANDIDATE', 'checks':checks,
        'historical_files_unchanged':historical, 'prior_week2_files_unchanged':previous_week2,
        'contact_source_files_unchanged':source_count, 'split_source_files_unchanged':split_sources,
        'component_lock_files_verified':locked, 'regression_tests':{k:v for k,v in tests.items() if k!='tested_sources_sha256'},
        'staged_regression_tests':{k:v for k,v in staged_tests.items() if k!='tested_sources_sha256'},
        'reproduction_jobs':len(reproduction['runs']), 'exactly_equal_reproduction_files':len(comparison['checks']),
        'admission_summary':load(OUT/'admission/summary.json'),
        'release_gate_resolution':{
            'STANDALONE_REPRODUCTION':'CLOSED: all-track fresh-folder rerun with original-workspace data reads blocked; exact artifact comparison',
            'ALL_ROWS_SCIENTIFIC_ADMISSION':'CLOSED for audited, explicit admission strata; not a claim all rows are formal test samples',
            'UPSTREAM_PROMISE_RIGHTS':'OPEN for public redistribution of inherited compilation',
            'PROJECT_OWNER_LICENSE':'OPEN: rights holder has not selected/granted project licenses',
            'MIXED_DOMAIN_ANNOTATION_RIGHTS':'OPEN for redistribution of complete mixed caches',
        },
        'scientific_claim_limits':[
            'Only six independent-test candidates in five conservative domain groups; original large frozen-test target not reached.',
            'Strict gates have one PotF statistical dependency group; interface has one HIV pair.',
            'No genuine pocket opening labels and no full BSA labels.',
            'AI review is disclosed; no human signatures or electron-density validation.',
            'No new model performance, training or generalization conclusions were generated.'
        ],
        'external_uploads':0, 'human_signatures_added':0, 'model_runs_added':0,
    }
    dump(OUT/'closeout.json',status)
    print({k:status[k] for k in ('technical_acceptance','public_final_release_ready','historical_files_unchanged','prior_week2_files_unchanged','reproduction_jobs','exactly_equal_reproduction_files')})


if __name__=='__main__': main()
