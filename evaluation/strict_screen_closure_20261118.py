"""Reconcile geometry, chemical-state review, source failures and cohort scope."""
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from conformation_grounding.publication_contact import deposited_chemistry


def main():
    latest=ROOT/'review/strict_resolution_remaining_20261118'
    records=[]
    for r in read_jsonl(latest/'geometry_cases.jsonl'):
        if r['classification']=='evidence_insufficient':continue
        chemistry={k:deposited_chemistry(MMCIF2Dict(str(ROOT/p['path'])),
            r['candidate']['holo_chain' if k=='R' else 'apo_chain'],p['label_chain'])
            for k,p in r['provenance'].items()}
        reasons=sorted({why for c in chemistry.values() for why in c['quarantine_reasons']})
        if chemistry['R']['disulfide_topology']!=chemistry['T']['disulfide_topology']:
            reasons.append('disulfide_topology_mismatch')
        records.append(dict(candidate_id=r['candidate']['physical_sampling_sha256'],
            pair=[r['candidate']['holo'],r['candidate']['apo']],
            geometric_classification=r['classification'],chemistry=chemistry,
            admitted=not reasons,exclusion_reasons=reasons,
            raw_sha256={k:p['sha256'] for k,p in r['provenance'].items()}))
    chemical=dict(geometry_positive=len(records),final_admitted=sum(r['admitted'] for r in records),
        records=records,source_geometry_sha256=sha256(latest/'geometry_cases.jsonl'),
        source_MD_requirement='Full chemical state and covalent-adduct review, not canonical sequence equality alone',
        new_blind_questions=0,model_generations=0)
    dump(latest/'chemical_admission.json',chemical)
    sources=[ROOT/'review/cryptobank_pocket_20261117/geometry_cases.jsonl',
        ROOT/'review/cryptobank_remainder_20261117/technical_recovery/reconciled_cases.jsonl',
        ROOT/'review/cryptobank_high_resolution_20261117/geometry_cases.jsonl',
        ROOT/'review/strict_reference_extension_20261118/geometry_cases.jsonl',
        latest/'geometry_cases.jsonl',
        ROOT/'review/strict_test_family_extension_20261118/geometry_cases.jsonl']
    rows=[r for p in sources for r in read_jsonl(p)]
    keys=[r['candidate']['physical_sampling_sha256'] for r in rows]
    assert len(keys)==len(set(keys)) and not chemical['final_admitted']
    result=dict(unique_physical_specs=len(keys),unique_unordered_PDB_pairs=len({tuple(sorted([r['candidate']['apo'],r['candidate']['holo']])) for r in rows}),
        historical_stronger_exclusion_specs=1116,new_stronger_exclusion_specs=4,declared_task_transfer_specs=16,
        geometry_positive_specs=sum(r['classification']!='evidence_insufficient' for r in rows),
        new_final_admitted_specs=chemical['final_admitted'],new_blind_model_questions=0,
        full_grid_screened_new_specs=1,new_sensitivity_measurements=24,
        original_all_historical_exclusion_unchanged=True,task_transfer_is_all_project_untouched_blind=False,
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
        latest_screen=load(latest/'summary.json'),latest_chemical_admission=chemical,
        metadata_recovery=load(ROOT/'review/strict_resolution_recovery_20261118/recovery_summary.json'),
        task_transfer=load(ROOT/'review/strict_test_family_extension_20261118/summary.json'),
        unresolved_source_PDB=['9CKN'],unresolved_source_specs_in_current_cohort=4,
        source_failure_note='Same unavailable entry as the earlier 9CKN recovery; not four biological negative results.',
        no_geometry_threshold_changes=True)
    dump(ROOT/'review/completion_20261118/strict_screen_latest.json',result)
    scoped=ROOT/'review/development_scoped_extension_20261118'
    geometry=load(ROOT/'datasets/development_scoped_extension_20261118/summary.json')
    assert geometry['accepted_pairs']==0
    dump(scoped/'admission_summary.json',dict(admitted_pairs=0,admitted_questions=0,
        audited_candidates=geometry['audited_candidates'],qualification=load(scoped/'qualification.json'),
        all_metadata_transport_failures_resolved=True,new_training_updates=0,new_model_outputs=0,
        existing_development_pairs=63,existing_development_questions=663,existing_development_groups=21,
        scope='Separate development-only-family acquisition, not newly independent families or a blind test.',
        original_E6_unchanged=True))
    print(dict(strict_specs=len(keys),geometry_positive=chemical['geometry_positive'],admitted=chemical['final_admitted'],
        metadata_recovery_unresolved=result['metadata_recovery']['still_unresolved']))


if __name__=='__main__':main()
