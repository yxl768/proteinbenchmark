"""Read-only reanalysis of frozen results; no inference or protocol modification.

New error strata and fixed-prediction comparisons are post-hoc descriptions.
All output is internal: it contains heldout targets and must not reach models.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics
import numpy as np

from .io import ROOT, load, dump, read_jsonl, write_jsonl, sha256, stamp
from .paper_protocol import verify_plan
from .paper_evaluate import summarize, group_statistics
from .evaluate import score
from .prompts import parse_payload
from .run import extract_json

PLAN = ROOT/'experiments/paper_core_v2_20261026'
FORMAL = ROOT/'review/formal_heldout_scored_20261029'
NAME = 'qwen35_9b_heldout_coordinates_20261027'
OUT = ROOT/'review/cpu_paper_progress_20261031'
LABELS = ('gained','lost','retained','absent')


def unique(rows, key):
    result = {r[key]:r for r in rows}
    if len(result)!=len(rows): raise ValueError('Duplicate '+key)
    return result


def close(a,b):
    if a is None or b is None: return a is b
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=0)


def change(a,b):
    return {('no_contact','contact'):'gained',('contact','no_contact'):'lost',
            ('contact','contact'):'retained',('no_contact','no_contact'):'absent'}[(a,b)]


def block_members(rows):
    """Same union of homology OR dependency, canonicalized for exported identities."""
    meta={r['pair_id']:r for r in rows};parent={p:p for p in meta}
    def find(p):
        if parent[p]!=p:parent[p]=find(parent[p])
        return parent[p]
    seen={}
    for pid,r in sorted(meta.items()):
        for field in ('homology_component_id','dependency_group_id'):
            k=field,r[field]
            if k in seen:parent[find(pid)]=find(seen[k])
            else:seen[k]=pid
    blocks=defaultdict(list)
    for pid in meta:blocks[find(pid)].append(pid)
    return {p:min(members) for members in blocks.values() for p in members}


def aggregation(rows, field):
    return group_statistics(rows,field)


def audit_runtime():
    run=FORMAL/'runs'/NAME;config=load(run/'run_config.json')
    pre=load(run/'preflight.json');runtime=load(run/'runtime.json')
    expected=load(ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json')
    checkpoint=pre['checkpoint']
    if checkpoint['files']!=expected['files'] or checkpoint.get('all_matched') is not True or checkpoint['checkpoint_identity_sha256']!=config['revision']:
        raise ValueError('Checkpoint verification provenance differs')
    lengths=unique(pre['token_lengths'],'request_id');responses=read_jsonl(run/'responses.jsonl')
    if set(lengths)!=set(config['selected_request_ids']) or not pre['no_truncation']:
        raise ValueError('Formal token inventory differs')
    if any(r['usage']['input_tokens']!=lengths[r['request_id']]['tokens'] for r in responses):
        raise ValueError('Runtime token lengths differ from preflight')
    maximum=max(x['tokens'] for x in lengths.values())
    if maximum!=pre['max_observed'] or maximum>config['max_input_tokens']:
        raise ValueError('Formal context bound differs')
    return {'checkpoint_identity_sha256':config['revision'],'checkpoint_files_verified':len(checkpoint['files']),
        'checkpoint_verification_basis':'Separate preflight full-file SHA256 inventory, all_matched=true; not the legacy backend weight_sha256_status text',
        'model_class':runtime['backend']['model_class'],'dtype_as_recorded':runtime['backend']['dtype'],
        'gpu_as_recorded':runtime['backend']['gpu'],'torch':runtime['backend']['torch'],
        'transformers':runtime['backend']['transformers'],'cuda':runtime['backend']['cuda'],
        'slurm_job_id':runtime['slurm_job_id'],'token_lengths_cross_checked':len(responses),
        'maximum_formal_input_tokens':maximum,'input_limit':config['max_input_tokens'],
        'output_limit':config['max_new_tokens'],'thinking':config['thinking'],
        'independent_formal_token_ID_retokenization_performed':False,
        'note':'Actual recorded dtype is reported without inferring native hardware acceleration support.',
        'evidence_sha256':{p.name:sha256(p) for p in (run/'preflight.json',run/'runtime.json',run/'run_config.json')}}


def plots(out,summary,dev,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    dest=out/'figures';dest.mkdir()
    def save(fig,name):
        for ext in ('png','pdf','svg'):fig.savefig(dest/(name+'.'+ext),dpi=300,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.7,4.1),layout='constrained')
    names=['Qwen3.5-9B','Always contact','Always no-contact','Coordinate oracle']
    vals=[summary['primary']['pair_acc_macro_group'],summary['analytic_references']['always_contact']['macro_group'],
          summary['analytic_references']['always_no_contact']['macro_group'],1.]
    cis=[summary['primary']['pair_acc_ci95'],summary['analytic_references']['always_contact']['ci95'],
         summary['analytic_references']['always_no_contact']['ci95'],[1.,1.]]
    x=np.arange(4);y=np.array(vals)*100
    ax.bar(x,y,color=['#276FBF','#9DA9B5','#BBC3CB','#2F8C78'],width=.64)
    ax.errorbar(x,y,yerr=np.array([[v-lo for v,(lo,hi) in zip(vals,cis)],
        [hi-v for v,(lo,hi) in zip(vals,cis)]])*100,fmt='none',color='#23384D',capsize=4)
    for i,v in enumerate(y):ax.text(i,v+2.7,f'{v:.2f}%',ha='center')
    ax.set(xticks=x,xticklabels=names,ylim=(0,111),ylabel='A/B PairAcc (%)',
        title='Formal heldout contact task: equal weight per conservative block')
    ax.text(.01,-.24,'223 structure pairs | 2,006 questions | 132 blocks\nFixed predictions and coordinate oracle are analytic references, not additional LLM runs.',transform=ax.transAxes,fontsize=9)
    save(fig,'formal_pair_accuracy')
    matrix=np.array([[summary['transition_confusion_counts'][a].get(b,0) for b in (*LABELS,'unavailable')] for a in LABELS])
    rates=matrix/matrix.sum(axis=1,keepdims=True)*100
    fig,ax=plt.subplots(figsize=(8,4.7),layout='constrained');im=ax.imshow(rates,cmap='Blues',vmin=0,vmax=100)
    for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,f'{v}\n{rates[i,j]:.1f}%',ha='center',va='center',color='white' if rates[i,j]>55 else '#18354B',fontsize=10)
    ax.set(xticks=range(5),xticklabels=['Gained','Lost','Retained','Absent','Abstain/error'],
        yticks=range(4),yticklabels=['Gained','Lost','Retained','Absent'],xlabel='Predicted transition',ylabel='Coordinate-derived transition',
        title='Heldout transition confusion: counts and within-row percentages')
    fig.colorbar(im,ax=ax,label='Within-row percentage');save(fig,'transition_confusion')
    configs=[('coordinates','Coordinates'),('facts','Geometric facts'),('se3','SE(3)'),('renumber','Renumbered'),
             ('anonymized','Anonymized'),('structure_replaced','Structure replaced'),('dual','Dual input'),('dual_swapped','Dual swapped'),('identical','Identical input')]
    names=[label for key,label in configs]+['Fixed tools','Agent (0 tool calls)']
    vals=[dev['results']['hf']['contact/'+k]['pair_acc_macro_group'] for k,label in configs]+[
        dev['results'][m]['contact/coordinates']['pair_acc_macro_group'] for m in ('hf_fixed_tools','hf_agent')]
    fig,ax=plt.subplots(figsize=(8.3,5.8),layout='constrained');yy=np.arange(len(names))
    ax.barh(yy,np.array(vals)*100,color=['#276FBF']*9+['#2F8C78','#BF793B'])
    for i,v in enumerate(vals):ax.text(v*100+1,i,f'{v:.1%}',va='center',fontsize=9)
    ax.set(yticks=yy,yticklabels=names,xlim=(0,115),xlabel='A/B PairAcc (%)',title='Development diagnostic only: 12 pairs, 24 questions')
    ax.invert_yaxis();ax.text(0,-.15,'One checkpoint; input formats have different information access.\nSequence-only and missing-atom diagnostics are reported separately, with accuracy=null.',transform=ax.transAxes,fontsize=9)
    save(fig,'development_controls')


def main(output=OUT):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh output; preserve previous analysis')
    lock=verify_plan(PLAN)
    acceptance=load(ROOT/'review/week3_20261026/acceptance.lock.json')
    for rel,h in acceptance['files'].items():
        if sha256(ROOT/rel)!=h:raise ValueError('Frozen text acceptance changed: '+rel)
    run=FORMAL/'runs'/NAME;config=load(run/'run_config.json')
    saved=load(FORMAL/'scored'/NAME/'metrics.json')['results']['contact/coordinates']
    responses=read_jsonl(run/'responses.jsonl');response_map=unique(responses,'request_id')
    selected=config['selected_request_ids']
    if len(set(selected))!=4012 or set(selected)!=set(response_map):raise ValueError('Formal run inventory differs')
    alltargets=unique(read_jsonl(PLAN/'contact_targets_evaluator_only.jsonl'),'request_id')
    allrequests=unique(read_jsonl(PLAN/'contact_requests.jsonl'),'request_id')
    targets=[alltargets[rid] for rid in selected]
    if config['plan_lock_sha256']!=sha256(PLAN/'experiment.lock.json') or sha256(run/'responses.jsonl')!=load(FORMAL/'scored'/NAME/'metrics.json')['provenance']['responses_sha256']:
        raise ValueError('Run provenance differs')
    primary=summarize(targets,responses,True)
    for field in ('pair_acc_micro','pair_acc_macro_protein','pair_acc_macro_group','pair_acc_ci95',
                  'changed_pair_acc','stable_pair_acc','evidence_pair_acc_macro_protein','technical_failure_count','abstain_count'):
        if not close(primary[field],saved[field]):raise ValueError('Saved score differs on '+field)
    byq=defaultdict(list);state_rows=[];max_delta=0.;raw_validated=0
    for target in targets:
        rid=target['request_id'];request=allrequests[rid];response=response_map[rid]
        if target['pool']!='main_heldout' or target['condition']!='coordinates' or target['protocol']!='single':raise ValueError('Unexpected scope')
        if request['prompt_sha256']!=response['prompt_sha256'] or hashlib.sha256(request['prompt'].encode()).hexdigest()!=target['prompt_sha256']:raise ValueError('Prompt identity differs')
        payload=parse_payload(request['prompt']);atoms=payload['query_atoms'];coordinates=payload['coordinates']
        dist=math.dist(coordinates[atoms[0]],coordinates[atoms[1]])
        max_delta=max(max_delta,abs(dist-target['distance_angstrom']))
        truth='contact' if dist<payload['contact_cutoff_angstrom'] else 'no_contact'
        if truth!=target['answer'] or set(atoms)!=set(target['atom_pair']) or abs(dist-target['distance_angstrom'])>1e-8:raise ValueError('Independent coordinate truth differs')
        pred=response.get('prediction') if not response.get('error') else None
        if not response.get('error'):
            if extract_json(response['raw_response'])!=pred:raise ValueError('Raw and derived prediction differ')
            raw_validated+=1
        s=score(pred,target,.5);valid=pred is not None and not s['technical_failure'] and not s['abstain']
        evidence=pred.get('evidence',{}) if pred else {};reported=evidence.get('distance_angstrom')
        finite=isinstance(reported,(int,float)) and not isinstance(reported,bool) and math.isfinite(reported)
        self_conflict=valid and finite and pred['answer']!=('contact' if reported<8 else 'no_contact')
        row={**target,**s,'predicted_answer':pred.get('answer') if valid else None,'confidence':pred.get('confidence') if pred else None,
             'valid_nonabstaining_answer':valid,'reported_distance_angstrom':reported,'reported_atom_pair':evidence.get('atom_pair'),
             'label_distance_contradiction':bool(self_conflict),'distance_within_tolerance':valid and finite and abs(reported-dist)<=.5,
             'correct_distance_wrong_label':bool(valid and finite and abs(reported-dist)<=.5 and not s['correct']),
             'high_confidence_wrong':bool(valid and pred['confidence']>=.9 and not s['correct']),
             'independently_recomputed_distance_angstrom':dist,'raw_response':response['raw_response'],
             'query_coordinates':{a:coordinates[a] for a in atoms}}
        state_rows.append(row);byq[target['question_id']].append(row)
    pairs=[]
    for qid,rows in byq.items():
        rows=sorted(rows,key=lambda x:x['state'])
        if len(rows)!=2 or [r['state'] for r in rows]!=['A','B']:raise ValueError('Broken A/B pair')
        a,b=rows
        for k in ('pair_id','homology_component_id','dependency_group_id','sequence_group_id'):
            if a[k]!=b[k]:raise ValueError('Pair metadata mismatch')
        truechange=change(a['answer'],b['answer']);valid=all(r['valid_nonabstaining_answer'] for r in rows)
        predchange=change(a['predicted_answer'],b['predicted_answer']) if valid else 'unavailable'
        pairs.append({**{k:a[k] for k in ('question_id','pair_id','homology_component_id','dependency_group_id','sequence_group_id')},
            'true_change':truechange,'predicted_change':predchange,'correct':all(r['correct'] for r in rows),
            'evidence_correct':all(r['evidence_correct'] for r in rows),'changed':truechange in ('gained','lost'),
            'valid_both':valid,'same_answer':valid and a['predicted_answer']==b['predicted_answer'],
            'any_label_distance_contradiction':any(r['label_distance_contradiction'] for r in rows),
            'always_contact_correct':a['answer']==b['answer']=='contact',
            'always_no_contact_correct':a['answer']==b['answer']=='no_contact',
            'coordinate_oracle_correct':True,'request_ids':[r['request_id'] for r in rows]})
    block=block_members(pairs)
    for row in pairs:row['statistical_block_id']=block[row['pair_id']]
    protein_rows=[]
    for pid in sorted(block):
        selected_rows=[r for r in pairs if r['pair_id']==pid]
        protein_rows.append({'pair_id':pid,'statistical_block_id':block[pid],'questions':len(selected_rows),
          'changed_questions':sum(r['changed'] for r in selected_rows),
          **{f:statistics.mean(float(r[f]) for r in selected_rows) for f in ('correct','evidence_correct','always_contact_correct','always_no_contact_correct')}})
    block_rows=[]
    for bid in sorted(set(block.values())):
        selected_rows=[r for r in protein_rows if r['statistical_block_id']==bid]
        block_rows.append({'statistical_block_id':bid,'pairs':len(selected_rows),'questions':sum(r['questions'] for r in selected_rows),
          'members':[r['pair_id'] for r in selected_rows],**{f:statistics.mean(r[f] for r in selected_rows) for f in ('correct','evidence_correct','always_contact_correct','always_no_contact_correct')}})
    diff=np.array([r['correct']-r['always_contact_correct'] for r in block_rows])
    rng=np.random.default_rng(20261031);boot=diff[rng.integers(0,len(diff),size=(10000,len(diff)))].mean(axis=1)
    confusion={label:dict(Counter(r['predicted_change'] for r in pairs if r['true_change']==label)) for label in LABELS}
    answered=[r for r in state_rows if r['valid_nonabstaining_answer']]
    changed=[r for r in pairs if r['changed']];valid_changed=[r for r in changed if r['valid_both']]
    admission=read_jsonl(PLAN/'admission_index.jsonl');inventory=[]
    for pool,tier in sorted(set((r['pool'],r['tier']) for r in admission)):
        rows=[r for r in admission if (r['pool'],r['tier'])==(pool,tier)]
        inventory.append({'pool':pool,'tier':tier,'questions':len(rows),'structure_pairs':len({r['pair_id'] for r in rows}),
                          'homology_components':len({r['homology_component_id'] for r in rows})})
    devmeta=[r for r in admission if r['pool']=='main_development'];testmeta=[r for r in admission if r['pool']=='main_heldout']
    overlaps={k:sorted({r[k] for r in devmeta}&{r[k] for r in testmeta}) for k in ('pair_id','homology_component_id','dependency_group_id')}
    devsequences={s for r in devmeta for s in r['sequence_group_ids']};testsequences={s for r in testmeta for s in r['sequence_group_ids']}
    overlaps['sequence_group_id']=sorted(devsequences&testsequences)
    if any(overlaps.values()):raise ValueError('Development/test identity overlap')
    dev=load(ROOT/'review/week3_20261026/acceptance.json')
    summary={'schema':'cpu_frozen_result_reanalysis_v1','date':'2026-10-31','created_at_utc':stamp(),
       'scope':'One Qwen3.5-9B checkpoint, local CA text contact only; new strata are post-hoc descriptive',
       'contains_heldout_targets':True,'deploy_to_models':False,'primary':primary,
       'analytic_references':{label:aggregation(pairs,field) for label,field in [('always_contact','always_contact_correct'),('always_no_contact','always_no_contact_correct'),('coordinate_oracle','coordinate_oracle_correct')]},
       'posthoc_model_minus_always_contact':{'macro_block_difference':float(diff.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_replicates':10000,'seed':20261031,'unit':'paired conservative blocks; both policies compared on identical questions'},
       'strata':{label:aggregation([r for r in pairs if r['true_change']==label],'correct') for label in LABELS},
       'transition_confusion_counts':confusion,
       'answer_distribution':dict(Counter(r['predicted_answer'] if r['valid_nonabstaining_answer'] else 'abstain_or_error' for r in state_rows)),
       'exploratory_errors':{'nonabstaining_states':len(answered),'label_distance_contradictions':sum(r['label_distance_contradiction'] for r in answered),
           'correct_distance_wrong_label':sum(r['correct_distance_wrong_label'] for r in answered),'high_confidence_wrong':sum(r['high_confidence_wrong'] for r in answered),
           'changed_questions':len(changed),'changed_with_both_valid_answers':len(valid_changed),'changed_same_answer':sum(r['same_answer'] for r in valid_changed),
           'changed_same_answer_fraction_conditional_on_valid_both':sum(r['same_answer'] for r in valid_changed)/len(valid_changed),
           'distance_absolute_error_quantiles_angstrom':dict(zip(('p50','p90','p95'),np.quantile([r['distance_error'] for r in answered if r['distance_error'] is not None],[.5,.9,.95]).tolist()))},
       'data_inventory':inventory,'development_heldout_overlap_checks':overlaps,
       'validation':{'frozen_plan_hash':sha256(PLAN/'experiment.lock.json'),'frozen_plan_artifacts_checked':sum(len(lock[k]) for k in ('files','code_sha256','inputs_sha256')),
           'frozen_text_acceptance_files_checked':len(acceptance['files']),'independent_coordinate_checks':len(state_rows),
           'coordinate_truth_max_abs_delta_angstrom':max_delta,'raw_predictions_reparsed':raw_validated,'primary_metrics_match_saved':True},
       'model_status':{'qwen35_9b_text':'completed','qwen35_27b':'prepared_not_run','prot2chat_native':'prepared_not_run','strong_agent':'prepared_not_run'},
       'pocket':{'status':'not_evaluated','accuracy':None},'GPU_jobs_submitted':0,'paid_API_calls':0,
       'interpretation_limits':['Analytic policies and coordinate oracle are not additional language models.',
           'Post-hoc descriptions do not identify causal architectural bottlenecks.',
           'Development controls do not establish heldout robustness or other-model behavior.',
           'No labels, splits, prompts, thresholds, model predictions or primary scoring rules changed.']}
    output.mkdir(parents=True)
    dump(output/'runtime_audit.json',audit_runtime())
    for filename,data in [('summary.json',summary),('tables/data_inventory.json',inventory),('tables/protein_macro.json',protein_rows),('tables/conservative_blocks.json',block_rows)]:dump(output/filename,data)
    write_jsonl(output/'private_state_analysis.jsonl',state_rows);write_jsonl(output/'private_paired_analysis.jsonl',pairs)
    cases={}
    for flag in ('label_distance_contradiction','correct_distance_wrong_label','high_confidence_wrong'):
        cases[flag]=sorted([r for r in state_rows if r[flag]],key=lambda r:r['request_id'])[:3]
    cases['changed_pair_ignored']=[{'pair':r,'states':byq[r['question_id']]} for r in sorted(pairs,key=lambda r:r['question_id']) if r['changed'] and r['same_answer']][:3]
    dump(output/'private_auditable_cases.json',{'selection':'First three sorted IDs satisfying each predeclared script predicate; illustrative, not random or representative','cases':cases})
    plots(output,summary,dev,pairs)
    print(json.dumps({'output':str(output),'primary':primary['pair_acc_macro_group'],'analytic_contact':summary['analytic_references']['always_contact']['macro_group'],
          'difference':summary['posthoc_model_minus_always_contact'],'errors':summary['exploratory_errors'],'validation':summary['validation']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    main(parser.parse_args().output)
