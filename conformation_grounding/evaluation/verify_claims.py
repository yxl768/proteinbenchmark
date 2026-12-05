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
    assert len(failure)==19342
    for model,counts in [('Qwen3.5-9B BF16',[0,0,2015,1826,171]),('Qwen3.5-27B BF16',[0,40,1784,1509,679]),('GPT-OSS-20B MXFP4',[263,346,43,505,2855])]:
        c=Counter(r['failure_type'] for r in failure if r['dataset']=='contact' and r['model']==model)
        assert sum(c.values())==4012
        assert [c[k] for k in ['blank_final_text','invalid_schema','wrong_label_or_inappropriate_refusal','wrong_or_missing_evidence','complete']]==counts
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(success=True,published_checks=len(checks),failure_records=len(failure),checks=checks),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Published claims verified:',len(checks),'Failure records:',len(failure))


if __name__=='__main__':main()
