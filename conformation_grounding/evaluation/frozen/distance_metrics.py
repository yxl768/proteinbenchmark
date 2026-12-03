import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .distance import score

METRICS=['schema_valid','change_correct','strict_change_correct','distances_correct','delta_correct','witness_correct','evidence_correct','complete_correct']

def assessed(target,response):
    value=score(target,response)
    value['strict_change_correct']=bool(value['schema_valid'] and value['change_correct'])
    def safe(v):
        if isinstance(v,float) and not math.isfinite(v):return str(v)
        if isinstance(v,list):return [safe(x) for x in v]
        if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
        return v
    value['parsed']=safe(value['parsed'])
    return value

def interval(values):
    mean=float(np.mean(values));n=len(values)
    if n<8:return dict(mean=mean,groups=n,ci95=None)
    rng=np.random.default_rng(20261129)
    estimates=np.mean(np.asarray(values)[rng.integers(0,n,(10000,n))],axis=1)
    return dict(mean=mean,groups=n,ci95=np.quantile(estimates,[.025,.975]).tolist(),bootstrap_degenerate=len(set(values))==1)

def wilson(success,n):
    if n<8:return None
    z=1.959963984540054;p=success/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    result=dict(questions=len(rows),groups=len(groups),responses=sum(not r['score']['missing'] for r in rows),metrics={})
    for metric in METRICS:
        family_means=[sum(r['score'][metric] for r in v)/len(v) for v in groups.values()]
        all_correct=sum(all(r['score'][metric] for r in v) for v in groups.values())
        result['metrics'][metric]=dict(correct=sum(r['score'][metric] for r in rows),denominator=len(rows),family=interval(family_means),
            completely_correct_families=dict(correct=all_correct,denominator=len(groups),wilson95=wilson(all_correct,len(groups))))
    for metric in ('distance_A','distance_B','delta'):
        nums=[r['score']['absolute_error'].get(metric) for r in rows]
        vals=[v for v in nums if v is not None]
        result[metric+'_MAE']=dict(value=float(np.mean(vals)) if vals else None,numeric_predictions=len(vals),denominator=len(rows),
            family=interval([np.mean([r['score']['absolute_error'][metric] for r in v if r['score']['absolute_error'].get(metric) is not None])
                 for v in groups.values() if any(r['score']['absolute_error'].get(metric) is not None for r in v)]) if vals else None)
    return result

def consistency(rows):
    """Prediction-to-prediction checks on the preselected control subset."""
    by={(r['question_id'],r['condition']):r for r in rows}
    result={}
    for condition in ('swapped','se3'):
        selected=[r for r in rows if r['condition']==condition]
        families=defaultdict(list);valid=0;correct=0
        for r in selected:
            base=by.get((r['question_id'],'paired'));ok=False
            if base and base['score']['schema_valid'] and r['score']['schema_valid']:
                valid+=1;a=base['score']['parsed'];b=r['score']['parsed']
                keys=('distance_A','distance_B','delta')
                expected=(a['distance_B'],a['distance_A'],-a['delta']) if condition=='swapped' else tuple(a[k] for k in keys)
                label={'increased':'decreased','decreased':'increased','stable':'stable'}.get(a['change']) if condition=='swapped' else a['change']
                ok=all(math.isfinite(b[k]) and abs(b[k]-v)<=.5 for k,v in zip(keys,expected)) and b['change']==label
            correct+=int(ok);families[r['group']].append(int(ok))
        if selected:result[condition]=dict(denominator=len(selected),valid_output_pairs=valid,consistent=correct,
            family=interval([np.mean(v) for v in families.values()]),note='Consistency does not imply correctness; invalid outputs fail.')
    return result
