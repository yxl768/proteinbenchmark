"""Check published numerator/denominator pairs against recomputed release tables."""
from pathlib import Path
import argparse
import json
import csv
from collections import Counter

BASE=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',default=str(BASE/'results'))
    p.add_argument('--output',default='claims_verification.json')
    args=p.parse_args();folder=Path(args.results)
    results=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    checks=[]
    def check(dataset,model,condition,metric,correct,n,subset='all',macro=None):
        selected=[r for r in results if (r['dataset'],r['model'],r['condition'],r['metric'],r['subset'])==(dataset,model,condition,metric,subset)]
        assert len(selected)==1,(dataset,model,condition,metric,subset)
        row=selected[0];assert (row['correct'],row['n'])==(correct,n),row
        if macro is not None:assert round(row['macro']*100,2)==macro,row
        checks.append(dict(dataset=dataset,model=model,condition=condition,metric=metric,subset=subset,correct=correct,n=n,macro_percent=macro))
    for model,good,evid,macro in [('Qwen3.5-9B BF16',659,13,33.89),('Qwen3.5-27B BF16',741,98,38.39),('GPT-OSS-20B MXFP4',1449,1101,73.61)]:
        check('contact',model,'coordinates','pair_correct',good,2006,macro=macro)
        check('contact',model,'coordinates','evidence_pair_correct',evid,2006)
    for model,counts in [('Qwen3.5-9B GPU BF16',[0,54,17,1]),('Fold2Reason GPU BF16',[2,46,45,1]),('Llama3-8B GPU FP16',[0,0,0,0]),('Qwen3.5-27B CPU FP32',[1,59,59,49])]:
        for condition,count in zip(['paired','facts','fixed_tools','agent'],counts):
            check('distance',model,condition,'complete_correct',count,59,'primary_quality')
    for model,counts in [('Qwen3.5-9B CPU FP32',[0,4,0,0]),('Fold2Reason CPU FP32',[0,7,8,1]),('Llama3-8B CPU FP32',[0,0,0,0]),('Qwen3.5-27B CPU FP32',[0,14,14,7])]:
        for condition,count in zip(['paired','facts','fixed_tools','agent'],counts):
            check('functional',model,condition,'complete_correct',count,14)
    for subset,n,counts in [('functional',14,[5,9,6,2]),('distance',48,[1,36,1,1])]:
        for condition,count in zip(['paired','sequence_only','identical_A','renumbered'],counts):
            check('gpt_distance_controls','GPT-OSS-20B MXFP4',condition,'complete_correct',count,n,subset)
    for model,good,evidence in [('27B direct',23,3),('27B fixed tools',64,64),('27B autonomous tools',58,46)]:
        check('contact_tools',model,'coordinates','pair_correct',good,64)
        check('contact_tools',model,'coordinates','evidence_pair_correct',evidence,64)
    for condition,count in [('full_atoms',0),('swapped_atoms',0),('se3_atoms',0),('surface_facts',5),('sequence_only',6),('missing_B',0)]:
        check('bsa_six_groups','GPT-OSS-20B MXFP4',condition,'complete_correct',count,6)
    for task,n,coord,facts in [('contact_ranking',16,0,12),('contact_conjunction',16,0,1),('interface_angle',8,0,7),('interface_count',8,2,0)]:
        for condition,count in [('coordinates',coord),('facts',facts)]:
            check('composition','Qwen3.5-9B CPU FP32',task+':'+condition,'complete_correct',count,n)
    for condition,count in [('coordinates',13),('distances',45),('sequence',50)]:
        check('atlas','Qwen3.5-9B CPU FP32',condition,'free_correct',count,50)
    training=json.loads((folder/'training_results.json').read_text())
    for arm,nlabel,ncomplete in [('single_state',53,4),('paired',58,4),('paired_plus_invariance',57,4),('paired_plus_evidence',49,5)]:
        for metric,count in [('labels_correct',nlabel),('complete_answer_correct',ncomplete)]:
            r=next(r for r in training if r['arm']==arm and r['metric']==metric)
            assert (r['correct'],r['n'])==(count,192);checks.append(r)
    for dataset in ['pocket_ppt','pocket_prpp']:
        for cond,count,n in [('full_atoms',0,13),('se3_full_atoms',0,13),('facts',16,16),('swapped_facts',13,13)]:
            part=[r for r in results if r['dataset']==dataset and r['condition']==cond and r['metric']=='complete_answer_correct']
            assert (sum(r['correct'] for r in part),sum(r['n'] for r in part))==(count,n),(dataset,cond)
            checks.append(dict(dataset=dataset,condition=cond,correct=count,n=n))
    native_model='EvoLlama CPU FP32'
    for subset,n in [('all',27),('IDH3',9),('甘氨酸脱羧酶',9),('支链酮酸脱氢酶',9)]:
        check('native_interface_json',native_model,'paired','schema_valid',0,n,subset)
        check('native_interface_json',native_model,'paired','complete_answer_correct',0,n,subset)
    for condition,greedy,restricted in [('native_AB',0,13),('swapped',0,11),('sequence',0,14),('text_facts',12,16)]:
        check('native_interface_choice',native_model,condition,'greedy_correct',greedy,54)
        check('native_interface_choice',native_model,condition,'restricted_correct',restricted,54)
    for system,restricted in [('IDH3',5),('甘氨酸脱羧酶',3),('支链酮酸脱氢酶',5)]:
        check('native_interface_choice',native_model,'native_AB','restricted_correct',restricted,18,system)
    for condition in ['paired','swapped','same_A','se3','renumber','anonymous','sequence','missing_B','facts']:
        check('native_regional_count',native_model,condition,'schema_valid',0,3)
        check('native_regional_count',native_model,condition,'complete_correct',0,3)
    native=json.loads((folder/'native_results.json').read_text(encoding='utf-8'))
    assert (native['responses'],native['history_responses'],native['regional_responses'])==(450,423,27)
    for system,record in native['systems'].items():
        assert (record['questions'],record['menu_presentations'])==(9,18)
        assert (record['changed_native_and_swap_correct'],record['changed_same_answer_after_swap'])==(0,6)
        checks.append(dict(dataset='native_interface_choice',system=system,metric='changed_native_and_swap_correct',correct=0,n=6))
    failure=list(csv.DictReader((folder/'failure_records.csv').open(encoding='utf-8-sig',newline='')))
    assert len(failure)==21531
    for model,counts in [('Qwen3.5-9B BF16',[0,0,2015,1826,171]),('Qwen3.5-27B BF16',[0,40,1784,1509,679]),('GPT-OSS-20B MXFP4',[263,346,43,505,2855])]:
        c=Counter(r['failure_type'] for r in failure if r['dataset']=='contact' and r['model']==model)
        assert sum(c.values())==4012
        assert [c[k] for k in ['blank_final_text','invalid_schema','wrong_label_or_inappropriate_refusal','wrong_or_missing_evidence','complete']]==counts
    for condition in ('native_structure','native_replaced','native_se3','sequence_only'):
        check('prot2chat','Prot2Chat FP32',condition,'pair_correct',0,146)
    for dataset,n,facts in [('legacy_heavyatom',64,64),('legacy_heterointerface',16,7),('legacy_gate',3,0),('legacy_atcase',10,2)]:
        for condition,count in [('paired',0),('facts',facts)]:
            check(dataset,'Qwen3.5-9B CPU FP32',condition,'complete_answer_correct',count,n)

    for model,counts in [('Qwen3.5-9B CPU FP32',[0,1,0,0]),('Fold2Reason CPU FP32',[0,2,2,0]),
                         ('Llama3-8B CPU FP32',[0,0,0,0]),('Qwen3.5-27B CPU FP32',[0,3,3,2])]:
        for condition,count in zip(['paired','facts','fixed_tools','agent'],counts):
            check('functional_extension',model,condition,'complete_correct',count,3)
    for dataset,task,n,coordinate,facts in [('composition_extension','interface_angle',8,0,7),
            ('composition_extension','interface_count',6,1,5),('composition_confirmation','interface_angle',4,0,4),
            ('composition_confirmation','interface_count',4,0,1)]:
        for condition,count in [('coordinates',coordinate),('facts',facts)]:
            check(dataset,'Qwen3.5-9B CPU FP32',task+':'+condition,'complete_correct',count,n)
    for condition in ('full_atoms','swapped_atoms','se3_atoms','surface_facts','sequence_only','missing_B'):
        check('bsa_extension','GPT-OSS-20B MXFP4',condition,'complete_correct',int(condition=='sequence_only'),1)
    extension=json.loads((folder/'family_extension_metrics.json').read_text(encoding='utf-8'))
    assert extension['native_provenance']['responses']==222
    assert extension['coverage']['functional']==dict(questions=17,families=11,e6_clear_questions=11,e6_clear_families=9)
    assert extension['coverage']['interface_angle']==dict(questions=20,families=3,new_confirmation_families=1)
    assert extension['coverage']['interface_count']==dict(questions=18,families=3,new_confirmation_families=1)
    assert extension['coverage']['BSA_matched']==dict(questions=7,families=5,new_confirmation_families=1)
    assert extension['functional_confirmation_classes']==dict(increased=0,decreased=1,stable=2)
    for row in extension['confirmation_precision']:
        assert row['planned_families']==93 and not row['recruitment_target_met']
        assert row['missing_families']==93-row['families']
    checks.append(dict(metric='family_extension_native_rows',value=222))
    checks.append(dict(metric='joint_family_coverage',value=extension['coverage']))
    def pooled(panel,model,condition,correct,n,families,subset='all'):
        part=[r for r in extension['pooled_same_configuration'] if
              (r['panel'],r['model'],r['condition'],r['subset'])==(panel,model,condition,subset)]
        assert len(part)==1
        row=part[0];assert (row['correct'],row['n'],row['families'])==(correct,n,families),row
        checks.append(dict(metric='pooled_same_configuration',**row))
    for model,counts in [('Qwen3.5-9B CPU FP32',[0,5,0,0]),('Fold2Reason CPU FP32',[0,9,10,1]),
                         ('Llama3-8B CPU FP32',[0,0,0,0]),('Qwen3.5-27B CPU FP32',[0,17,17,9])]:
        for condition,count in zip(['paired','facts','fixed_tools','agent'],counts):
            pooled('functional',model,condition,count,17,11)
    for condition,count in zip(['paired','facts','fixed_tools','agent'],[0,11,11,7]):
        pooled('functional','Qwen3.5-27B CPU FP32',condition,count,11,9,'E6_clear')
    for panel,model,n,families,conditions,counts in [
        ('BSA','GPT-OSS-20B MXFP4',7,5,['full_atoms','surface_facts'],[0,5]),
        ('interface_angle','Qwen3.5-9B CPU FP32',20,3,['coordinates','facts'],[0,18]),
        ('interface_count','Qwen3.5-9B CPU FP32',18,3,['coordinates','facts'],[3,6])]:
        for condition,count in zip(conditions,counts):pooled(panel,model,condition,count,n,families)
    source=json.loads((folder/'family_source_verification.json').read_text(encoding='utf-8'))
    assert source['passed'] and source['raw_cif_files']==17 and source['parsed_atoms']==89325
    assert source['functional_state_distances']==6 and source['assembly_CA_lookups']==208
    assert source['dual_parser_max_coordinate_error']==source['assembly_max_coordinate_error']==0
    checks.append(dict(metric='extension_source_geometry',value=source))

    extended=json.loads((folder/'extended_metrics.json').read_text(encoding='utf-8'))
    def equal(label,observed,expected):
        assert observed==expected,(label,observed,expected)
        checks.append(dict(metric=label,value=observed))
    models=['Qwen3.5-9B BF16','Qwen3.5-27B BF16','GPT-OSS-20B MXFP4']
    classification_expected=[[49.78,49.87,34.14,13.37],[54.54,54.62,44.69,24.30],[83.75,83.75,90.65,82.74]]
    calibration_expected=[[3990,.4745,.4745],[3972,.4481,.4484],[3401,.0127,.0104]]
    strata_expected=[[38.34,31.39,33.56,34.74,33.85],[41.91,36.05,38.85,40.08,37.70],[73.84,74.53,76.18,76.70,70.03]]
    strata=['medium_6_23','long_24_plus','before_2015','2015_to_2019','2020_onwards']
    for model,cls,cal,st in zip(models,classification_expected,calibration_expected,strata_expected):
        r=extended['contact'][model]
        equal(model+'/classification',
            [round(r['single_state']['metrics'][k]['value']*100,2) for k in ('accuracy','balanced_accuracy','macro_f1')]
            +[round(r['derived_change']['metrics']['macro_f1']['value']*100,2)],cls)
        equal(model+'/classification_denominators',[r['single_state']['n'],r['derived_change']['n'],r['single_state']['groups']],[4012,2006,132])
        equal(model+'/calibration',[r['calibration']['valid'],round(r['calibration']['brier'],4),round(r['calibration']['ece_10_bins'],4)],cal)
        equal(model+'/strata',[round(r['strata'][k]['pair_acc']['macro']*100,2) for k in strata],st)
        equal(model+'/strata_denominators',[r['strata'][k]['pair_acc']['n'] for k in strata],[698,1308,551,307,1148])
    for model,expected in zip(models,[[.19,.46,1.55],[1.94,4.51,11.19],[56.03,56.34,56.73]]):
        part=[r for r in extended['tolerance_sensitivity'] if r['dataset']=='contact' and r['model']==model]
        equal(model+'/tolerance',[round(r['macro']*100,2) for r in part],expected)
        equal(model+'/tolerance_values',[r['tolerance_angstrom'] for r in part],[.25,.5,1.])
    for arm,count,n,macro in [('base',21,64,32.81),('single_state',53,192,27.60),('paired',58,192,30.21),
            ('paired_plus_invariance',57,192,29.69),('paired_plus_evidence',49,192,25.52)]:
        r=extended['training_triplet'][arm]
        equal(arm+'/TripletAcc',[r['correct'],r['n'],r['groups'],round(r['macro']*100,2)],[count,n,32,macro])
    for model,strict,relaxed in [('Qwen3.5-9B GPU BF16',[0,54,17,1],[0,56,54,1]),
            ('Fold2Reason GPU BF16',[2,46,45,1],[2,46,45,1]),('Llama3-8B GPU FP16',[0,0,0,0],[0,0,0,0]),
            ('Qwen3.5-27B CPU FP32',[1,59,59,49],[4,59,59,51])]:
        for condition,a,b in zip(('paired','facts','fixed_tools','agent'),strict,relaxed):
            r=next(r for r in extended['format_diagnostics'] if (r['dataset'],r['model'],r['condition'])==('distance',model,condition))
            equal(model+'/'+condition+'/format',[r['n'],r['strict_complete'],r['fence_only_complete']],[59,a,b])
    for dataset,n in [('prot2chat',1168),('legacy_heavyatom',512),('legacy_heterointerface',128),('legacy_gate',24),('legacy_atcase',80)]:
        equal(dataset+'/responses',sum(r['dataset']==dataset for r in failure),n)
    sequence=[r for r in failure if r['dataset']=='prot2chat' and r['condition']=='sequence_only']
    equal('prot2chat/sequence_abstention',[len(sequence),sum(int(r['label_correct']) for r in sequence)],[292,0])
    for model,mae,n in zip(models,[4.2822,1.9128,.0402],[3990,3972,3270]):
        r=extended['contact'][model]['distance_mae']
        equal(model+'/distance_MAE',[round(r['value'],4),r['numeric_predictions'],r['denominator']],[mae,n,4012])
    for model,values in [('Qwen3.5-9B GPU BF16',[(.9988,49),(.2188,57),(.5528,20),(1.4884,56)]),
            ('Fold2Reason GPU BF16',[(.7916,54),(.3690,59),(.3588,59),(.7587,58)]),
            ('Qwen3.5-27B CPU FP32',[(.6877,8),(0.,59),(0.,59),(.1727,55)])]:
        for condition,(value,n) in zip(('paired','facts','fixed_tools','agent'),values):
            r=next(r for r in extended['distance_mae'] if (r['dataset'],r['model'],r['condition'],r['field'])==('distance',model,condition,'delta'))
            equal(model+'/'+condition+'/delta_MAE',[round(r['mae'],4),r['numeric_predictions'],r['denominator']],[value,n,59])
    equal('Llama3/distance_numeric_predictions',len([r for r in extended['distance_mae'] if r['dataset']=='distance' and r['model']=='Llama3-8B GPU FP16']),0)
    for model,values in [('Qwen3.5-9B GPU BF16',[[43,15,0],[38,15,0]]),('Fold2Reason GPU BF16',[[53,32,2],[53,16,0]]),
            ('Llama3-8B GPU FP16',[[0,0,0],[0,0,0]]),('Qwen3.5-27B CPU FP32',[[3,1,0],[2,1,0]])]:
        for condition,expected in zip(('swapped','se3'),values):
            r=next(r for r in extended['controls'] if (r['dataset'],r['model'],r['condition'])==('distance',model,condition))
            equal(model+'/'+condition+'/consistency',[r[k] for k in ('both_valid','label_and_numeric_consistent','both_complete')],expected)
    curve=extended['contact']['GPT-OSS-20B MXFP4']['calibration']['risk_coverage']
    equal('GPT-OSS/risk_coverage_endpoints',[round(r[k]*100,2) for r in (curve[0],curve[-1]) for k in ('coverage','risk')],[6.36,7.84,84.77,1.21])
    audit=json.loads((folder/'screening_input_audit.json').read_text(encoding='utf-8'))
    equal('distance/frozen_and_current_denominators',
        [audit['screening']['total'],audit['screening']['primary'],audit['screening']['primary_frozen_groups'],
         audit['current_joint_graph']['clear_primary'],audit['current_joint_graph']['clear_primary_groups']], [86,59,45,57,43])
    equal('distance/cohort_quality_counts',
        [r['n'] for r in audit['screening']['cohort_quality_counts']],[12,59,1,14])
    equal('inputs/coverage',[sum(r[k] for r in audit['input_inventory']) for k in
        ('responses','prompt_metadata_verified','visible_prompts_verified','recorded_input_token_hashes','nested_token_trace_rounds','expected_token_hash_matches')],
        [21531,21495,21147,8019,359,50])
    equal('inputs/token_hash_multiple_prompts',len(audit['token_hash_multiple_prompts']),0)
    equal('inputs/cache_identity_audit',audit['cache_identity_audit'],dict(records=9576,unique_model_cache_keys=9430,reused_records=146,multiple_prompt_keys=[]))
    equal('e6/split_pairs',audit['e6_split']['pairs'],dict(train=92,validation=8,frozen_test=32))
    for model,counts in [('Qwen3.5-9B GPU BF16',[0,52,16,1]),('Fold2Reason GPU BF16',[2,44,43,1]),
                         ('Llama3-8B GPU FP16',[0,0,0,0]),('Qwen3.5-27B CPU FP32',[1,57,57,48])]:
        selected=[r for r in audit['current_joint_graph']['sensitivity'] if r['model']==model]
        equal(model+'/current_isolation',[next(r['metric']['sum'] for r in selected if r['condition']==c)
            for c in ('paired','facts','fixed_tools','agent')],counts)
    e3=json.loads((folder/'e3_controls.json').read_text(encoding='utf-8'))
    equal('E3/table_and_geometry_counts',[len(e3['tables']),e3['guide_state_distances_verified']],[266,110])
    for model,label,full in [('Qwen3.5-9B CPU FP32',3,0),('Fold2Reason CPU FP32',3,0),('Qwen3.5-9B CPU FP32 agent',4,3)]:
        r=next(r for r in e3['tables'] if (r['dataset'],r['model'],r['condition'])==('guide_gate_controls',model,'paired'))
        equal(model+'/guide_neutral',[r['metrics']['label']['sum'],r['metrics']['complete']['sum'],r['metrics']['complete']['n']],[label,full,5])
    equal('E3/failure_examples',len(json.loads((folder/'e3_failure_examples.json').read_text(encoding='utf-8'))),178)
    equal('E3/false_hint_prediction_changes',sum(r['predictions']['paired']!=r['predictions']['conflicting_hint'] for r in e3['hint_pairs']),0)
    comp=json.loads((folder/'single_dual_comparison.json').read_text(encoding='utf-8'))
    equal('protocol/checkpoints',len(comp['checkpoints']),13)
    for arm,single,dual in [('base',8,21),('single_state',19,53),('paired',13,58),('paired_plus_invariance',6,57),('paired_plus_evidence',6,49)]:
        m=next(r['metrics'] for r in comp['arms'] if r['arm']==arm)
        equal(arm+'/single_dual_counts',[m['single_pair']['sum'],m['dual_pair']['sum'],m['dual_triplet']['sum']],[single,dual,dual])
    tool=json.loads((folder/'tool_error_audit.json').read_text(encoding='utf-8'))
    equal('tools/calls_and_execution_errors',[len(tool['calls']),sum(not r['execution_correct'] for r in tool['calls'])],[357,0])
    equal('pocket/intake_eligible',json.loads((folder/'pocket_intake_verification.json').read_text(encoding='utf-8'))['independent_families'],0)
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(success=True,published_checks=len(checks),failure_records=len(failure),checks=checks),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Published claims verified:',len(checks),'Failure records:',len(failure))


if __name__=='__main__':main()
