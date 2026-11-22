"""Exploratory, task-separated original-MD analyses of frozen actual responses."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from statistics import mean
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256
from evaluation.guide_extended_metrics_20261116 import categorical
from evaluation.supplementary_metrics_20261113 import finite

OUT = ROOT/'review/followup_20261117'
COHORTS = ['aperture_followup_20261117', 'native_extension_qa_20261117']
FLIP = {'increased':'decreased', 'decreased':'increased', 'stable':'stable',
        'gained':'lost', 'lost':'gained', 'retained':'retained', 'absent':'absent'}


def declare():
    path = OUT/'diagnostics_protocol.json'
    value = dict(
        exploratory=True,
        timing='Declared after the first 72 terminal records were received and scored; not prospective preregistration.',
        original_scoring_changed=False,
        categorical='Same JSON-level label semantics as frozen scorer. Fixed denominators; invalid/absent labels incorrect. Balanced accuracy and macro-F1 use truth-present classes, publishing every support.',
        numerical='Conditional MAE only for finite visible-state values; report finite-value coverage and all required fields. Delta MAE uses paired visible states only. No sequence/missing-state fabricated numbers admitted. Units angstrom.',
        subsets='Natural stable versus changed uses paired-condition truth, excludes artificial A/A and missing-evidence conditions. Family and task remain separate.',
        consistency='Compare paired against swapped (invert directional label and exchange distances), SE(3), renumber, anonymous. Publish strict JSON label consistency, finite two-distance consistency within unchanged task tolerance, and both-before-and-after full correctness. Invalids never count as consistent. These are label/numeric consistency, not witness identity consistency.',
        controls_baseline='9B numbering controls matched by question to previously completed aperture512_20261116, with old artifacts unchanged.',
        efficiency='Sum every actual generation input/output count, including intermediate agent generations. CPU allocation from validated Slurm only. No invented cash price or per-request latency from batched logs.',
        uncertainty='No new confidence interval with 6 aperture groups or 1 native family; no Brier score without elicited probability fields.',
        script_sha256=sha256(__file__))
    if path.exists():
        previous=load(path)
        assert {k:v for k,v in previous.items() if k!='declared_at'} == value
    else:
        value['declared_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        dump(path,value)


def valid_change(row, task):
    value=row['parsed'].get('change')
    allowed={'increased','decreased','stable'} if task=='gate' else {'gained','lost','retained','absent'}
    return value if row['json_valid'] and isinstance(value,str) and value in allowed|{'insufficient_evidence'} else None


def stats(rows, targets, raw):
    truth=[];pred=[];state_truth=[];state_pred=[];errors=[];deltas=[];needed=0;pair_needed=0
    failure=Counter();natural=defaultdict(list)
    for r in rows:
        t=targets[r['request_id']];p=r['parsed'];c=r['condition'];rr=raw[r['request_id']]
        failure['technical_failure' if rr.get('technical_error') else 'invalid_JSON' if not r['json_valid'] else
                'schema_failure' if not r['schema_valid'] else 'complete_correct' if r['complete_answer_correct'] else 'valid_but_incorrect']+=1
        if not t['side']:
            truth.append('insufficient_evidence' if t['insufficient'] else t['change']);pred.append(valid_change(r,t['task']))
        for s in ([t['side']] if t['side'] else ['A','B']):
            absent=c=='sequence' or (c=='missing' and s=='B')
            suffix='' if t['side'] else '_'+s
            if not absent:
                needed+=1
                v=p.get('distance'+suffix)
                if r['json_valid'] and finite(v):errors.append(abs(v-t['states'][s]['distance']))
            if t['task']!='gate':
                state_truth.append('insufficient_evidence' if absent else t['states'][s]['answer'])
                v=p.get('answer'+suffix)
                state_pred.append(v if r['json_valid'] and isinstance(v,str) and v in {'contact','no_contact','insufficient_evidence'} else None)
        if not t['side'] and not t['insufficient']:
            pair_needed+=1;pa,pb=p.get('distance_A'),p.get('distance_B')
            if r['json_valid'] and finite(pa) and finite(pb):deltas.append(abs((pb-pa)-(t['states']['B']['distance']-t['states']['A']['distance'])))
        if c=='paired':
            key='natural_stable' if t['change'] in {'stable','retained','absent'} else 'natural_changed'
            natural[key].append(r)
    generations=[g for r in rows for g in raw[r['request_id']].get('generations',[raw[r['request_id']]])]
    return dict(requests=len(rows),groups=len({r['group'] for r in rows}),change=categorical(truth,pred),state_labels=categorical(state_truth,state_pred),
        distance=dict(required_fields=needed,finite_fields=len(errors),conditional_MAE_A=mean(errors) if errors else None),
        delta_distance=dict(required_pairs=pair_needed,finite_pairs=len(deltas),conditional_MAE_A=mean(deltas) if deltas else None),
        natural_subsets={k:dict(n=len(v),groups=len({x['group'] for x in v}),change_correct=sum(x['change_correct'] for x in v),full_correct=sum(x['complete_answer_correct'] for x in v)) for k,v in natural.items()},
        terminal_outcomes=dict(failure),model_generations=len(generations),input_tokens=sum(g['input_tokens'] for g in generations),output_tokens=sum(g['output_tokens'] for g in generations),
        generation_token_cap_hits=sum(g['output_tokens']==(512 if rows[0]['task']=='gate' else 256) for g in generations))


def consistency(rows, targets, baseline=None):
    originals={r['question_id']:r for r in (baseline if baseline is not None else rows) if r['condition']=='paired'}
    bycondition=defaultdict(list)
    for r in rows:
        if r['condition'] not in {'swapped','se3','renumber','anonymous'}:continue
        p=originals[r['question_id']];t=targets[r['request_id']];task=t['task']
        a,b=valid_change(p,task),valid_change(r,task)
        expected=FLIP.get(a) if r['condition']=='swapped' else a
        label_ok=a is not None and b is not None and a!='insufficient_evidence' and b==expected
        distances=[]
        for side in ['A','B']:
            origside=({'A':'B','B':'A'}[side] if r['condition']=='swapped' else side)
            x,y=p['parsed'].get('distance_'+origside),r['parsed'].get('distance_'+side)
            distances.append(p['json_valid'] and r['json_valid'] and finite(x) and finite(y) and abs(x-y)<=.5+1e-10)
        bycondition[r['condition']].append(dict(question_id=r['question_id'],group=r['group'],label_consistent=label_ok,numbers_consistent=all(distances),
            baseline_correct=p['complete_answer_correct'],transformed_correct=r['complete_answer_correct'],both_correct=p['complete_answer_correct'] and r['complete_answer_correct']))
    return {c:dict(questions=len(rr),groups=len({r['group'] for r in rr}),**{k:sum(r[k] for r in rr) for k in ['label_consistent','numbers_consistent','baseline_correct','transformed_correct','both_correct']},cases=rr) for c,rr in bycondition.items()}


def main(archive, expected):
    declare();assert sha256(archive)==expected
    overall=load(OUT/'summary.json');assert overall['complete'] and overall['archive_sha256']==expected
    old=read_jsonl(ROOT/'review/aperture512_20261116/scored/per_request.jsonl')
    reports={}
    with ZipFile(archive) as z:
        assert z.testzip() is None
        for cohort in COHORTS:
            rows=read_jsonl(OUT/cohort/'per_request.jsonl');targets={r['request_id']:r for r in read_jsonl(ROOT/'experiments'/cohort/'targets_private.jsonl')}
            raw={r['request_id']:r for n in z.namelist() if n.startswith(cohort+'/results/') and '/responses/' in n and n.endswith('.json') for r in [json.loads(z.read(n))]}
            assert len(raw)==len(rows)==len(targets)
            arms={}
            for arm in sorted({r['arm'] for r in rows}):
                rr=[r for r in rows if r['arm']==arm];subsets={}
                for c in sorted({r['condition'] for r in rr}):
                    ss=[r for r in rr if r['condition']==c]
                    subsets[c]=dict(pooled=stats(ss,targets,raw),by_group={g:stats([r for r in ss if r['group']==g],targets,raw) for g in sorted({r['group'] for r in ss})})
                arms[arm]=dict(conditions=subsets,consistency=consistency(rr,targets,old if arm=='qwen9b_controls' else None))
            gens=[g for r in raw.values() for g in r.get('generations',[r])]
            reports[cohort]=dict(arms=arms,requests=len(raw),actual_model_generations=len(gens),input_tokens=sum(g['input_tokens'] for g in gens),output_tokens=sum(g['output_tokens'] for g in gens),
                actual_agent_tool_calls=sum(r.get('tool_calls',0) for r in raw.values()),allocated_cpu_hours=overall['cohorts'][cohort]['allocated_cpu_hours'])
    result=dict(exploratory=True,original_scoring_changed=False,archive_sha256=expected,script_sha256=sha256(__file__),cohorts=reports,
        baseline_scored_sha256=sha256(ROOT/'review/aperture512_20261116/scored/per_request.jsonl'),
        probability_metrics='Not estimable: frozen answer schema did not elicit calibrated probabilities.')
    dump(OUT/'diagnostics.json',result)
    print(json.dumps({n:{k:v for k,v in r.items() if k!='arms'} for n,r in reports.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path,nargs='?');p.add_argument('--sha256');p.add_argument('--declare',action='store_true');a=p.parse_args()
    declare() if a.declare else main(a.archive,a.sha256)
