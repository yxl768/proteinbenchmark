"""Recompute supplementary statistics from the archived model responses."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import re

import numpy as np
from frozen.contact import score as contact_score, numeric
from frozen.distance import score as distance_score
from frozen.pairs import metric

SEED = 20261209
DRAWS = 5000
STATE_LABELS = ['no_contact', 'contact']
CHANGE_LABELS = ['absent', 'gained', 'lost', 'retained']


def save(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def jsonl(path, values):
    Path(path).write_text(''.join(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n' for v in values),encoding='utf-8')


def classification(records, labels):
    """Pooled confusion metrics with complete group resampling."""
    groups=sorted({r['group'] for r in records}); index={g:i for i,g in enumerate(groups)}
    k=len(labels);counts=np.zeros((len(groups),k,k+1),dtype=np.int64)
    for r in records:
        pred=labels.index(r['prediction']) if r['prediction'] in labels else k
        counts[index[r['group']],labels.index(r['truth']),pred]+=1
    confusion=counts.sum(axis=0)
    def measures(m):
        true=m.sum(axis=-1);pred=m.sum(axis=-2)[...,:k]
        tp=np.diagonal(m[...,:k],axis1=-2,axis2=-1)
        with np.errstate(divide='ignore',invalid='ignore'):
            return dict(accuracy=tp.sum(axis=-1)/true.sum(axis=-1),
                balanced_accuracy=(tp/true).mean(axis=-1),macro_f1=(2*tp/(true+pred)).mean(axis=-1))
    weights=np.random.default_rng(SEED).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=DRAWS)
    boot=measures((weights@counts.reshape(len(groups),-1)).reshape(DRAWS,k,k+1))
    estimates={}
    for name,value in measures(confusion).items():
        finite=boot[name][np.isfinite(boot[name])]
        estimates[name]=dict(value=float(value),ci95=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None,
            estimable_draws=len(finite))
    return dict(n=len(records),groups=len(groups),labels=labels,
        prediction_columns=labels+['invalid_or_abstained'],confusion=confusion.tolist(),
        invalid_or_abstained=int(confusion[:,-1].sum()),metrics=estimates)


def hierarchy(records, field):
    rows=[dict(r,block_id=r.get('group',r.get('block_id'))) for r in records]
    v=metric(rows,field)
    return dict(n=v['n'],groups=v['blocks'],pairs=v['pairs'],correct=int(v['sum']),
        micro=float(v['sum']/v['n']),macro=v['group_macro'],ci95=v['CI95'])


def calibration(records, denominator):
    ties=defaultdict(list)
    for r in records:ties[r['confidence']].append(r)
    curve=[];n=correct=0
    for confidence,part in sorted(ties.items(),reverse=True):
        n+=len(part);correct+=sum(r['correct'] for r in part)
        curve.append(dict(threshold=confidence,answered=n,total=denominator,
            coverage=n/denominator,risk=1-correct/n))
    bins=[]
    for b in range(10):
        part=[r for r in records if min(int(r['confidence']*10),9)==b]
        if part:bins.append(dict(lower=b/10,upper=(b+1)/10,n=len(part),
            mean_confidence=float(np.mean([r['confidence'] for r in part])),
            accuracy=float(np.mean([r['correct'] for r in part]))))
    brier=float(np.mean([(r['confidence']-r['correct'])**2 for r in records])) if records else None
    ece=sum(b['n']*abs(b['mean_confidence']-b['accuracy']) for b in bins)/len(records) if records else None
    return dict(valid=len(records),denominator=denominator,brier=brier,ece_10_bins=ece,
        confidence_source='reported confidence in the emitted contact label',bins=bins,risk_coverage=curve)


def compute(all_scores, base, output):
    dates={r['pair_id']:r for r in (json.loads(s) for s in (base/'mapping/contact_release_dates.jsonl').read_text(encoding='utf-8').splitlines())}
    mapping={r['pair_id']:r for r in json.loads((base/'mapping/contact_states.json').read_text(encoding='utf-8'))}
    for pid,d in dates.items():
        if pid in mapping:
            observed=[min(mapping[pid]['states'][s]['metadata']['release_date']) for s in 'AB']
            assert observed==d['release_dates'] and max(observed)==d['pair_available'],pid
    contact={};tolerances=[];record_export=[];by_model=defaultdict(list)
    for r in all_scores['contact']:by_model[r['model']].append(r)
    for model,rows in sorted(by_model.items()):
        states=[];paired=defaultdict(dict);confidence=[]
        for row in rows:
            t=row['request'];s=row['score'];p=row['response'].get('prediction') or {}
            pred=p.get('answer') if not s['technical_failure'] and not s['abstain'] else None
            if pred not in STATE_LABELS:pred=None
            state=dict(request_id=t['request_id'],question_id=t['question_id'],pair_id=t['pair_id'],
                group=t['block_id'],truth=t['answer'],prediction=pred,correct=s['correct'])
            states.append(state);paired[t['question_id']][t['state']]=row
            if pred is not None:
                confidence.append(dict(state,confidence=p['confidence']))
        pairs=[]
        for qid,sides in sorted(paired.items()):
            assert set(sides)=={'A','B'}
            a,b=(sides[s] for s in 'AB');t=a['request']
            truth=CHANGE_LABELS[2*(a['request']['answer']=='contact')+(b['request']['answer']=='contact')]
            pp=[]
            for row in (a,b):
                p=row['response'].get('prediction') or {};s=row['score']
                pp.append(p.get('answer') if not s['technical_failure'] and not s['abstain'] else None)
            prediction=CHANGE_LABELS[2*(pp[0]=='contact')+(pp[1]=='contact')] if all(p in STATE_LABELS for p in pp) else None
            positions=[int(atom.split(':')[1]) for atom in t['atom_pair']]
            gap=abs(positions[1]-positions[0]);d=dates[t['pair_id']]
            epoch='before_2015' if d['pair_available']<'2015-01-01' else '2015_to_2019' if d['pair_available']<'2020-01-01' else '2020_onwards'
            rec=dict(question_id=qid,pair_id=t['pair_id'],group=t['block_id'],truth=truth,prediction=prediction,
                correct=all(row['score']['correct'] for row in (a,b)),
                evidence=all(row['score']['evidence_correct'] for row in (a,b)),
                sequence_gap=gap,range='medium_6_23' if gap<24 else 'long_24_plus',
                release_epoch=epoch,pair_available=d['pair_available'])
            assert rec['correct']==(prediction==truth)
            pairs.append(rec);record_export.append(dict(rec,model=model))
        strata={}
        for field in ('range','release_epoch'):
            for value in sorted({p[field] for p in pairs}):
                part=[p for p in pairs if p[field]==value]
                strata[value]=dict(pair_acc=hierarchy(part,'correct'),evidence_pair_acc=hierarchy(part,'evidence'))
        errors=[r['score']['distance_error'] for r in rows if r['score']['distance_error'] is not None]
        contact[model]=dict(single_state=classification(states,STATE_LABELS),
            derived_change=classification(pairs,CHANGE_LABELS),strata=strata,
            calibration=calibration(confidence,len(rows)),
            distance_mae=dict(value=float(np.mean(errors)) if errors else None,numeric_predictions=len(errors),denominator=len(rows)))
        for tolerance in (.25,.5,1.):
            scored=[]
            for qid,sides in sorted(paired.items()):
                t=sides['A']['request']
                good=all(contact_score(r['response'].get('prediction') if not r['response'].get('error') else None,r['request'],tolerance)['evidence_correct'] for r in sides.values())
                scored.append(dict(question_id=qid,pair_id=t['pair_id'],group=t['block_id'],correct=good))
            tolerances.append(dict(dataset='contact',model=model,condition='coordinates',tolerance_angstrom=tolerance,**hierarchy(scored,'correct')))
            if tolerance==.5:assert sum(r['correct'] for r in scored)==sum(p['evidence'] for p in pairs)

    # Explicit three-label correctness for each training arm and fixed seed set.
    training=defaultdict(list)
    for r in all_scores['training']:
        if r['request']['condition']!='paired':continue
        arm=r['model'].split('/')[0];s=r['score'];q=r['request']
        training[arm].append(dict(question_id=q['question_id'],pair_id=q['pair_id'],group=q['group'],
            correct=bool(s['labels_correct'] and s['change_correct']),model=r['model']))
    triplet={arm:dict(**hierarchy(part,'correct'),seeds=len({r['model'] for r in part}),
        unique_questions=len({r['question_id'] for r in part})) for arm,part in sorted(training.items())}

    formats=[];diagnostic_rows=[];distance_errors=[];controls=[]
    for name in ('distance','functional','gpt_distance_controls'):
        buckets=defaultdict(list)
        for r in all_scores[name]:
            q=r['request']
            if name=='distance' and not(q['cohort']=='family_isolated' and q['quality_qualified']):continue
            buckets[r['model'],q['condition']].append(r)
        for (model,condition),part in sorted(buckets.items()):
            summary=Counter();mae=defaultdict(list)
            for r in part:
                raw=r['response']['raw_response'];strict=r['score'];clean=raw
                match=re.fullmatch(r'\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*',raw,re.S|re.I)
                fenced=bool(match and '```' not in match[1])
                if fenced:clean=match[1]
                relaxed=distance_score(r['request']['target'],dict(r['response'],raw_response=clean))
                summary['strict_complete']+=strict['complete_correct'];summary['strict_schema']+=strict['schema_valid']
                summary['fenced']+=fenced;summary['fence_only_complete']+=relaxed['complete_correct']
                diagnostic_rows.append(dict(dataset=name,model=model,condition=condition,request_id=r['request']['request_id'],
                    raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),outer_fence_removed=fenced,
                    strict_complete=strict['complete_correct'],fence_only_complete=relaxed['complete_correct']))
                for field,error in strict['absolute_error'].items():
                    if error is not None and math.isfinite(error):mae[field].append(error)
            formats.append(dict(dataset=name,model=model,condition=condition,n=len(part),**summary))
            for field,errors in sorted(mae.items()):
                distance_errors.append(dict(dataset=name,model=model,condition=condition,field=field,
                    mae=float(np.mean(errors)),numeric_predictions=len(errors),denominator=len(part)))
            for tolerance in (.25,.5,1.):
                rr=[]
                for r in part:
                    s=r['score'];q=r['request']
                    good=bool(s['schema_valid'] and s['change_correct'] and s['witness_correct'] and
                        all(e is not None and math.isfinite(e) and e<=tolerance for e in s['absolute_error'].values()))
                    if tolerance==.5:assert good==s['complete_correct'],(name,q['request_id'])
                    rr.append(dict(question_id=q['question_id'],pair_id=q.get('pair_id',q['question_id']),group=q['group'],correct=good))
                tolerances.append(dict(dataset=name,model=model,condition=condition,tolerance_angstrom=tolerance,**hierarchy(rr,'correct')))
        for model in sorted({r['model'] for r in all_scores[name]}):
            by={(r['request']['question_id'],r['request']['condition']):r for r in all_scores[name] if r['model']==model}
            for condition in ('swapped','se3','renumbered'):
                part=[r for (qid,c),r in by.items() if c==condition]
                if not part:continue
                both=valid=consistent=0
                for r in part:
                    a=by[r['request']['question_id'],'paired']['score'];b=r['score']
                    both+=bool(a['complete_correct'] and b['complete_correct'])
                    if not(a['schema_valid'] and b['schema_valid']):continue
                    valid+=1;x=a['parsed'];y=b['parsed'];keys=('distance_A','distance_B','delta')
                    expected=(x['distance_B'],x['distance_A'],-x['delta']) if condition=='swapped' else tuple(x[k] for k in keys)
                    label={'increased':'decreased','decreased':'increased','stable':'stable'}.get(x['change']) if condition=='swapped' else x['change']
                    consistent+=bool(y['change']==label and all(numeric(y[k]) and numeric(v) and abs(y[k]-v)<=.5 for k,v in zip(keys,expected)))
                controls.append(dict(dataset=name,model=model,condition=condition,n=len(part),both_valid=valid,
                    label_and_numeric_consistent=consistent,both_complete=both))
    result=dict(analysis_date='2026-12-09',bootstrap_draws=DRAWS,
        bootstrap_seeds=dict(classification=SEED,pair_group_metrics=20261127),
        contact=contact,training_triplet=triplet,format_diagnostics=formats,distance_mae=distance_errors,controls=controls,
        tolerance_sensitivity=tolerances)
    save(output/'extended_metrics.json',result)
    jsonl(output/'contact_classification_rows.jsonl',record_export)
    jsonl(output/'format_diagnostic_rows.jsonl',diagnostic_rows)
    flat=[]
    for model,stats in contact.items():
        for task in ('single_state','derived_change'):
            for name,v in stats[task]['metrics'].items():
                flat.append(dict(dataset='contact',model=model,task=task,metric=name,n=stats[task]['n'],
                    value=v['value'],ci_low=v['ci95'][0],ci_high=v['ci95'][1]))
    with (output/'extended_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    return dict(contact_models=len(contact),contact_pairs_per_model=2006,training_arms=len(triplet),
        tolerance_rows=len(tolerances),format_rows=len(diagnostic_rows))
