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
    assert len(failure)==22579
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
         audit['current_joint_graph']['clear_primary'],audit['current_joint_graph']['clear_primary_groups']], [86,59,45,54,40])
    equal('distance/cohort_quality_counts',
        [r['n'] for r in audit['screening']['cohort_quality_counts']],[12,59,1,14])
    historical=[r for r in audit['input_inventory'] if r['dataset'] not in ('visual_contact','natural_outside','visual_choice','functional_cinnamomin')]
    equal('inputs/historical_coverage',[sum(r[k] for r in historical) for k in
        ('responses','prompt_metadata_verified','visible_prompts_verified','recorded_input_token_hashes','nested_token_trace_rounds','expected_token_hash_matches')],
        [21531,21495,21147,8019,359,50])
    equal('inputs/token_hash_multiple_prompts',len(audit['token_hash_multiple_prompts']),0)
    equal('inputs/cache_identity_audit',audit['cache_identity_audit'],dict(records=9576,unique_model_cache_keys=9430,reused_records=146,multiple_prompt_keys=[]))
    equal('e6/split_pairs',audit['e6_split']['pairs'],dict(train=92,validation=8,frozen_test=32))
    for model,counts in [('Qwen3.5-9B GPU BF16',[0,49,16,1]),('Fold2Reason GPU BF16',[2,41,41,1]),
                         ('Llama3-8B GPU FP16',[0,0,0,0]),('Qwen3.5-27B CPU FP32',[1,54,54,45])]:
        selected=[r for r in audit['current_joint_graph']['sensitivity'] if r['model']==model]
        equal(model+'/current_isolation',[next(r['metric']['sum'] for r in selected if r['condition']==c)
            for c in ('paired','facts','fixed_tools','agent')],counts)
    e3=json.loads((folder/'e3_controls.json').read_text(encoding='utf-8'))
    oldtables=[r for r in e3['tables'] if r['dataset'] not in ('visual_contact','natural_outside','functional_cinnamomin')]
    equal('E3/historical_table_and_geometry_counts',[len(oldtables),e3['guide_state_distances_verified']],[266,110])
    for model,label,full in [('Qwen3.5-9B CPU FP32',3,0),('Fold2Reason CPU FP32',3,0),('Qwen3.5-9B CPU FP32 agent',4,3)]:
        r=next(r for r in e3['tables'] if (r['dataset'],r['model'],r['condition'])==('guide_gate_controls',model,'paired'))
        equal(model+'/guide_neutral',[r['metrics']['label']['sum'],r['metrics']['complete']['sum'],r['metrics']['complete']['n']],[label,full,5])
    oldfailures=[r for r in json.loads((folder/'e3_failure_examples.json').read_text(encoding='utf-8')) if r['dataset'] not in ('visual_contact','natural_outside','functional_cinnamomin')]
    equal('E3/historical_failure_examples',len(oldfailures),178)
    equal('E3/false_hint_prediction_changes',sum(r['predictions']['paired']!=r['predictions']['conflicting_hint'] for r in e3['hint_pairs']),0)
    comp=json.loads((folder/'single_dual_comparison.json').read_text(encoding='utf-8'))
    equal('protocol/checkpoints',len(comp['checkpoints']),13)
    for arm,single,dual in [('base',8,21),('single_state',19,53),('paired',13,58),('paired_plus_invariance',6,57),('paired_plus_evidence',6,49)]:
        m=next(r['metrics'] for r in comp['arms'] if r['arm']==arm)
        equal(arm+'/single_dual_counts',[m['single_pair']['sum'],m['dual_pair']['sum'],m['dual_triplet']['sum']],[single,dual,dual])
    tool=json.loads((folder/'tool_error_audit.json').read_text(encoding='utf-8'))
    oldcalls=[r for r in tool['calls'] if r['dataset']!='functional_cinnamomin']
    equal('tools/historical_calls_and_execution_errors',[len(oldcalls),sum(not r['execution_correct'] for r in oldcalls)],[357,0])
    equal('tools/current_execution_errors',sum(not r['execution_correct'] for r in tool['calls']),0)
    completion=json.loads((folder/'completion_metrics.json').read_text(encoding='utf-8'))
    equal('completion/original_answers',completion['provenance']['responses'],1048)
    equal('completion/calibration_answers',completion['provenance']['calibration_responses'],18)
    equal('completion/functional_coverage',completion['coverage'],dict(questions=19,families=11,E6_clear_questions=12,E6_clear_families=9))
    equal('completion/functional_direction_families',completion['direction_families'],dict(increased=0,decreased=2,stable=3))
    for model,full,clear in [('Qwen3.5-9B CPU FP32',[0,5,0,0],[0,2,0,0]),
            ('Fold2Reason CPU FP32',[0,10,11,1],[0,5,5,0]),('Llama3-8B CPU FP32',[0,0,0,0],[0,0,0,0]),
            ('Qwen3.5-27B CPU FP32',[0,19,19,9],[0,12,12,6])]:
        for subset,expected,n in [('all',full,19),('E6_clear',clear,12)]:
            part={r['condition']:r['metric'] for r in completion['functional_pooled'] if r['model']==model and r['subset']==subset}
            equal(model+'/'+subset+'/current_functional_counts',[part[k]['correct'] for k in ('paired','facts','fixed_tools','agent')],expected)
            equal(model+'/'+subset+'/current_functional_denominators',[part[k]['n'] for k in ('paired','facts','fixed_tools','agent')],[n]*4)
    equal('completion/interface_coverage',completion['current_interfaces']['coverage'],dict(BSA=dict(questions=7,families=4),interface_angle=dict(questions=20,families=3),interface_count=dict(questions=18,families=3)))
    equal('completion/current_distance',[completion['distance_current']['clear_primary'],completion['distance_current']['clear_primary_families']],[54,40])
    equal('completion/strict_fixed_sites',sum(r['fixed_sites'] for r in completion['screening_verification'].values()),1081)
    equal('completion/strict_unique_sites',completion['screening_totals']['unique_sites'],1080)
    equal('completion/strict_unique_chain_pairs',completion['screening_totals']['unordered_chain_pairs'],243)
    equal('completion/full_joint_graph',[completion['joint_graph_verification'][k] for k in ('parent_graphs','sequences','components','unique_nonself_sequence_edges')],[12,4081,1012,15670])
    equal('completion/strict_admitted',sum(r['admitted'] for r in completion['screening_verification'].values()),0)
    equal('completion/visual_requests',sum(r['questions'] for r in completion['visual_and_natural']['tables']),480)
    visual_tables={r['condition']:r for r in completion['visual_and_natural']['tables']}
    for cond,n,valid,pair,triplet,limit in [('V',64,0,0,0,64),('C',64,64,19,19,0),('F',64,64,64,46,0),
            ('S',64,45,45,45,0),('N_local',32,32,19,19,0),('N_outside',32,32,19,19,0),('N_facts',32,32,32,19,0)]:
        r=visual_tables[cond]
        equal('completion/visual/'+cond,[r['questions'],r['metrics']['schema_valid']['group']['correct'],
            r['metrics']['pair_correct']['group']['correct'],r['metrics']['triplet_correct']['group']['correct'],r['output_limit_hits']],
            [n,valid,pair,triplet,limit])
    for cond in ('N_local','N_outside'):
        equal('completion/natural/'+cond+'/strata',visual_tables[cond]['by_target_change'],
            dict(retained=dict(n=19,pair_correct=19,triplet_correct=19),absent=dict(n=13,pair_correct=0,triplet_correct=0)))
    equal('completion/choice_requests',completion['visual_choice']['requests'],512)
    equal('completion/choice_questions',completion['visual_choice']['questions'],64)
    equal('completion/e6_current_isolation',[completion['e6_current'][k] for k in ('frozen_questions','clear_questions','clear_groups','E6_connected_questions')],[64,32,16,32])
    for arm,n,pair,complete in [('base',32,11,0),('single_state',96,32,0),('paired',96,31,0),('paired_plus_invariance',96,30,0),('paired_plus_evidence',96,25,1)]:
        row=next(r for r in completion['e6_current']['tables'] if r['arm']==arm and r['subset']=='E6_clear')
        equal('completion/e6_clear/'+arm,[row['metrics']['labels_correct']['n'],row['metrics']['labels_correct']['correct'],row['metrics']['complete_answer_correct']['correct']],[n,pair,complete])
    for arm,values in [('base',[5,11,2,0]),('single_state',[14,32,5,0]),('paired',[9,31,5,0]),('paired_plus_invariance',[5,30,2,0]),('paired_plus_evidence',[5,25,2,1])]:
        row=next(r for r in completion['e6_current']['protocol_tables'] if r['arm']==arm and r['subset']=='E6_clear')
        equal('completion/protocol_clear/'+arm,[row['metrics'][k]['correct'] for k in ('single_pair','dual_pair','single_complete','dual_complete')],values)
    for row in completion['functional_precision']:
        equal(row['model']+'/confirmation_n_and_gap',[row['families'],row['planned_families'],row['missing_families']],[3,93,90])
    for ds,n in [('visual_contact',320),('natural_outside',160),('visual_choice',512),('functional_cinnamomin',56)]:
        inv=next(r for r in audit['input_inventory'] if r['dataset']==ds)
        equal(ds+'/answer_prompt_coverage',[inv['responses'],inv['prompt_metadata_verified'],inv['visible_prompts_verified']],[n,n,n])
    # Every new published endpoint is tied to the recomputed raw-answer table.
    expected_file=BASE/'configs/completion_20261210/published_endpoints.json'
    for row in json.loads(expected_file.read_text(encoding='utf-8')):
        check(**row)
    equal('pocket/intake_eligible',json.loads((folder/'pocket_intake_verification.json').read_text(encoding='utf-8'))['independent_families'],0)
    numeric=json.loads((folder/'continuous_errors.json').read_text(encoding='utf-8'))
    costs=json.loads((folder/'success_cost.json').read_text(encoding='utf-8'))
    published=json.loads((BASE/'configs/delivery_20261210/published_metrics.json').read_text(encoding='utf-8'))
    for row in published['numeric_rows']:
        key=('dataset','model','condition','task','field')
        actual=next(r for r in numeric['summary'] if all(r[k]==row[k] for k in key))
        equal('delivery/numeric/'+'/'.join(str(row[k]) for k in key),actual,row)
    for row in published['cost_rows']:
        key=('dataset','model','condition')
        actual=next(r for r in costs['rows'] if all(r[k]==row[k] for k in key))
        equal('delivery/cost/'+'/'.join(str(row[k]) for k in key),actual,row)
    equal('delivery/numeric_fields',len(numeric['numeric_rows']),1257)
    equal('delivery/cost_coverage',[costs['answer_records'],len(costs['rows']),costs['zero_success_conditions']],[22579,513,248])
    equal('delivery/PRPP_thresholds',numeric['pocket_PRPP_geometric_thresholds'],{'(40, 0.15)':True,'(50, 0.2)':True,'(60, 0.25)':False})
    equal('delivery/allocated_CPU_seconds',costs['completion_accounting']['allocated_cpu_seconds'],538408)
    reviewed=json.loads((folder/'ai_review_evidence.json').read_text(encoding='utf-8'))
    equal('delivery/AI_review_coverage',[reviewed['strata'],reviewed['sampled_requests'],len(reviewed['pocket_and_BSA_cases']),len(reviewed['distance_quality_exclusions']),len(reviewed['full_grid_rejections'])],[170,335,9,13,8])
    history=json.loads((folder/'historical_provenance.json').read_text(encoding='utf-8'))
    equal('delivery/historical_27B',[history['qwen27b']['answers'],history['qwen27b']['verified_files'],history['qwen27b']['weight_shards']],[128,23,11])
    nine=history['qwen9b']
    equal('delivery/historical_9B',nine['status'],'recovered_historical_preflight_chain')
    equal('delivery/9B_checkpoint_files',[nine['verified_files'],nine['weight_shards']],[13,4])
    equal('delivery/9B_original_answer_matches',nine['exact_original_answer_matches'],4012)
    equal('delivery/9B_prompt_and_cache_identities',nine['prompt_and_cache_identities_verified'],4012)
    equal('delivery/9B_historical_job',nine['job'],'20458916')
    equal('delivery/9B_provenance_checks',nine['checks_passed'],44)
    equal('delivery/9B_checkpoint_identity',nine['checkpoint_identity_sha256'],'452f94126f5fab63f3b623c2bf3781e30600740d8b733b5f622ed618332ea46e')
    equal('delivery/9B_added_model_answers',nine['independent_rerun']['new_model_answers'],0)
    common=json.loads((folder/'common_panel_metrics.json').read_text(encoding='utf-8'))
    equal('plan/common_probe_estimates',common['archived_common_probe_estimates_verified'],42)
    equal('plan/common_probe_questions',len(common['common_probe_question_ids']),1991)
    equal('plan/common_qa_questions',len(common['common_qa_question_ids']),146)
    for model,n in [('Qwen3.5-9B BF16',48),('Qwen3.5-27B BF16',51),('GPT-OSS-20B MXFP4',113),('Prot2Chat FP32',0)]:
        row=next(r for r in common['qa'] if r['model']==model and r['panel']=='common_146' and r['subset']=='all' and r['metric']=='pair_correct')
        equal('plan/common_146/'+model,[row['success'],row['questions'],row['groups']],[n,146,12])
    disposition=json.loads((folder/'answer_disposition.json').read_text(encoding='utf-8'))
    equal('plan/answer_disposition_coverage',[disposition['responses'],disposition['datasets']],[22633,30])
    equal('plan/answer_disposition_counts',disposition['response_status_counts'],dict(valid_answer=16884,abstention=730,technical_failure=5019))
    precision=json.loads((folder/'confirmation_precision.json').read_text(encoding='utf-8'))
    equal('plan/confirmation_contrasts',len(precision['contrasts']),21)
    equal('plan/confirmation_counts',{r['panel']:r['confirmation_families'] for r in precision['deficits']},dict(functional=3,strict_pocket=0,BSA=1,interface_angle=1,interface_count=1))
    equal('plan/old_pool_unmeasured',precision['candidate_closure']['unmeasured_remaining_nominees'],0)
    equal('plan/old_pool_ready_unrun',precision['candidate_closure']['ready_unrun_qualified_cases'],0)
    probe=json.loads((folder/'probe_family_audit.json').read_text(encoding='utf-8'))
    equal('plan/probe_current_isolation',[probe[k] for k in ('family_isolated_questions','family_isolated_pairs','family_isolated_families')],[1284,143,127])
    equal('plan/probe_current_overlap',[probe['excluded_questions'],probe['excluded_pairs'],len(probe['overlapping_current_families'])],[722,80,2])
    equal('plan/probe_isolated_common_support',probe['family_isolated_common_support_questions'],1269)
    equal('plan/probe_mapping_and_score_rows',[len(probe['question_mapping']),len(probe['metrics'])],[2006,168])
    equal('plan/probe_historical_overlap',sum(len(v) for v in probe['historical_id_overlap'].values()),0)
    equal('plan/probe_frozen_heads',[probe['protocol_record']['training_questions'],probe['protocol_record']['heads'],probe['protocol_record']['heldout_examples_used_as_recorded']],[606,28,0])
    for track,expected in [('esm3',[37.87,31.84,43.95]),('dplm2_tokenizer',[39.84,33.88,45.96])]:
        row=next(r for r in probe['metrics'] if (r['track'],r['capacity'],r['panel'],r['subset'])==(track,'linear','family_isolated','changed'))
        equal('plan/probe_isolated_changed/'+track,[round(v*100,2) for v in [row['family_macro']]+row['family_ci95']],expected)
    visual=json.loads((folder/'visual_information_audit_verification.json').read_text(encoding='utf-8'))
    equal('plan/visual_information_review',[visual[k] for k in ('image_count','main_images','deliberately_insufficient_images','removed_main_questions')],[128,64,16,0])
    equal('plan/visual_information_images',[visual[k] for k in ('sufficient_images','control_images','reviewed_contact_sheets','single_image_rechecks')],[112,64,32,4])
    equal('plan/visual_information_linked_choices',[visual['linked_single_letter_presentations'],visual['main_pngs_shared_with_single_letter_protocol']],[128,64])
    equal('plan/visual_information_retained_denominator',visual['retained_main_denominator'],64)
    seq=json.loads((folder/'sequence_controls_results.json').read_text(encoding='utf-8'))
    equal('plan/sequence_expected_responses',seq['expected_response_records'],480)
    equal('plan/sequence_combined_response_count',seq['combined_completed_response_records'],22579+seq['completed_response_records'])
    equal('plan/sequence_imported_response_count',[seq['observed_response_records'],seq['completed_response_records']],[54,54])
    equal('plan/sequence_archive_members',seq['archive_manifest_verification']['members_verified'],214)
    cpu=next(r for r in seq['distance'] if r['arm']=='qwen27b')
    equal('plan/sequence_27B_CPU_refusal',[cpu['metrics']['strict_refusal_correct']['correct'],cpu['questions'],cpu['groups']],[54,54,40])
    equal('plan/sequence_27B_CPU_technical_failures',cpu['metrics']['technical_failure']['correct'],0)
    equal('plan/sequence_27B_CPU_family_refusal',[cpu['family_all_queries_refusal']['correct'],cpu['family_all_queries_refusal']['denominator']],[40,40])
    equal('plan/sequence_27B_CPU_family_interval',[round(v*100,2) for v in cpu['family_all_queries_refusal']['wilson95']],[91.24,100.0])
    equal('plan/sequence_27B_CPU_tokens',cpu['usage_tokens'],dict(input_tokens=34520,output_tokens=1890))
    equal('plan/sequence_27B_CPU_resources',[seq['scheduler']['allocated_cpu_seconds'],seq['scheduler']['allocated_gpu_seconds']],[48976,0])
    observation=json.loads((BASE/'configs/sequence_distance_20261210/job_observations.json').read_text(encoding='utf-8'))
    equal('plan/sequence_observed_remote_counts',[sum(r['observed'] for r in observation['jobs']),sum(r['planned']-r['observed'] for r in observation['jobs'])],[54,426])
    equal('plan/sequence_snapshot_hash',observation['snapshot']['sha256'],'25078253f37e95641a7b36474f3a28579d558f97aa70fc2eac5d9080e3d9c864')
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(success=True,published_checks=len(checks),failure_records=len(failure),checks=checks),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Published claims verified:',len(checks),'Failure records:',len(failure))


if __name__=='__main__':main()
