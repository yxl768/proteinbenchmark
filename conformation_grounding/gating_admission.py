"""Development completion and formal-release gates, without changing frozen approvals."""
from collections import Counter
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .gating import DIRECTORY, verified_lock

def main():
    verified_lock(DIRECTORY,'dataset.lock.json')
    domain_dir=ROOT/'review/domain_release_audit_v1'
    verified_lock(domain_dir,'audit.lock.json')
    pairs=read_jsonl(domain_dir/'pair_audit.jsonl')
    quarantine=ROOT/'splits/family_domain_quarantine_v1'
    if not (quarantine/'quarantine.lock.json').exists():
        registry=[]
        for row in pairs:
            if row['split'] != 'test_candidate': continue
            status='quarantined_domain_connection' if row['quarantine_cross_split_domain_component'] else 'unresolved_domain_coverage' if not row['both_states_annotated'] else 'candidate_without_detected_domain_connection'
            registry.append({k:row[k] for k in ('dataset_root','pair_id','sequence_group_id','family_component_id','domain_component_id')} | {'status':status,'evaluation_authorized':False})
        write_jsonl(quarantine/'candidate_registry.jsonl',registry)
        dump(quarantine/'protocol.json',{'created_at_utc':stamp(),'scope':'Conservative candidate quarantine, not a replacement formal-test split',
              'source_split_lock_sha256':sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
              'domain_audit_lock_sha256':sha256(domain_dir/'audit.lock.json'),
              'counts':dict(Counter(r['status'] for r in registry)),
              'evaluation_authorized':False,'old_frozen_files_modified':False})
        dump(quarantine/'quarantine.lock.json',{'files':{p.name:sha256(p) for p in quarantine.iterdir() if p.is_file()}})
    verified_lock(quarantine,'quarantine.lock.json')
    runs={}
    recovered_path=ROOT/'runs/gating_v1/recovered_summary.json'
    recovered=load(recovered_path) if recovered_path.exists() else {}
    for name in ('geometry_control_v1','qwen35_gate_all_v1','qwen35_gate_fixed_v1','qwen35_gate_agent_v1'):
        path=ROOT/'runs/gating_v1'/name/'metrics.json'
        if path.exists():
            value=load(path)
            runs[name]={'status':'completed_and_metrics_local' if value['received_responses']==value['selected_requests'] else 'incomplete',
                        'selected_requests':value['selected_requests'],'received_responses':value['received_responses'],
                        'metrics_sha256':sha256(path)}
        elif name in recovered.get('runs',{}):
            value=recovered['runs'][name]
            runs[name]={'status':'remote_complete_aggregate_imported_full_raw_not_local',
                        'selected_requests':value['selected_requests'],'received_responses':value['received_responses'],
                        'remote_responses_sha256':value['responses_sha256'],
                        'remote_metrics_sha256':value['remote_metrics_sha256']}
        else: runs[name]={'status':'no_local_complete_metrics'}
    staging_path=ROOT/'resources/prot2chat/full_staging.json'
    staging=load(staging_path) if staging_path.exists() else {}
    environment_path=ROOT/'resources/prot2chat/native_environment_recovery.json'
    environment=load(environment_path) if environment_path.exists() else {}
    native_resources={'local_checkpoint_complete':staging.get('complete',False),
                      'local_checkpoint_files':len(staging.get('files',[])),
                      'local_checkpoint_bytes':staging.get('bytes'),
                      'checkpoint_revision':staging.get('revision'),
                      'local_manifest_sha256':sha256(staging_path) if staging_path.exists() else None,
                      'remote_environment':environment,
                      'native_inference_completed':False}
    report={'created_at_utc':stamp(),'formal_release_status':'NOT_APPROVED','evaluation_authorized':False,
            'development_dataset':load(DIRECTORY/'summary.json'),'local_run_evidence':runs,
            'development_dataset_summary_scope':'Immutable build-time snapshot; model_runs_completed inside it is not current status. See local_run_evidence.',
            'completed_model_runs_remote':sum(r.get('received_responses',0)==r.get('selected_requests',-1) for name,r in runs.items() if name!='geometry_control_v1'),
            'native_eligibility':load(ROOT/'experiments/gating_native_dev_v1/summary.json'),
            'native_resource_status':native_resources,
            'domain_review':load(domain_dir/'summary.json'),
            'expert_status':'deferred at user request; 0 approvals; no invitation sent',
            'formal_test_blockers':['Existing 155-pair contact holdout has 147 conservative domain-linked quarantines and 1 coverage-unknown pair; 7 remaining candidates are not a validated gate test set.',
              'No independent family-isolated gate holdout with frozen site definitions exists.',
              'Prot2Chat native or stronger-model comparison has no completed gate predictions yet.',
              'Human/expert approval remains deferred; automated provenance checks are not approval.'],
            'next_admissible_steps':['Import complete raw development model outputs locally and re-score; accounting and aggregate recovery are complete. Do not score holdout.',
              'Transfer the locally verified 17.48 GB native checkpoint to the isolated cluster environment, verify all hashes, then run a budget-capped smoke test before strict-coverage inference; alternatively obtain a no-paid-API stronger local model.',
              'Review domain conflicts and collect additional genuinely isolated gate families; freeze a new version, preserving the old split.',
              'Explicit formal release decision only after required protocol checks; never auto-unlock from development performance.'],
            'api_budget_usd':0,'gpu_total_cap_hours':8,
            'verified_completed_GPU_hours':recovered.get('total_GPU_hours'),
            'remaining_GPU_hours':recovered.get('remaining_GPU_hours'),
            'scope_warning':'Development model success does not itself satisfy formal-test admission.'}
    dump(ROOT/'review/gating_distance_dev_v1/admission.json',report)
    print(report['formal_release_status'])

if __name__ == '__main__':main()
