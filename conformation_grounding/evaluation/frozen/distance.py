"""Label-free gate question interface, deterministic tools, and strict scoring.

This module has no dependencies on private labels or structure caches and is the
only geometry/scoring interface shipped to compute nodes (scoring stays local).
"""
import copy
import hashlib
import json
import math


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def distance(data, side):
    s = data[side]
    if s['coordinates'] is None:
        raise ValueError('missing_coordinates')
    patches = s['query_patches']
    if len(patches) != 2 or not all(patches):
        raise ValueError('invalid_patches')
    centers = [[math.fsum(s['coordinates'][p][i] for p in patch)/len(patch)
                for i in range(3)] for patch in patches]
    return dict(state=side, distance=math.dist(*centers), witness=patches)


def classify(delta):
    return 'increased' if delta > .5 else 'decreased' if delta < -.5 else 'stable'


def fixed(data):
    a, b = [distance(data, s) for s in 'AB']
    return dict(distance_A=a['distance'], distance_B=b['distance'],
        delta=b['distance']-a['distance'], change=classify(b['distance']-a['distance']),
        witness_A=a['witness'], witness_B=b['witness'])


AGENT = ('You can call the centroid_distance tool using exactly '
         '{"tool":"centroid_distance","state":"A"} or state B. '
         'One tool call per turn, up to three calls and four generations. '
         'Tool use is your choice. Otherwise return the final JSON. Never invent tool outputs.\n')


def question(q, condition):
    patches = [[str(p)+':CA' for p in group] for group in q['positions']]
    data = {s:dict(coordinates={str(p)+':CA':xyz for p,xyz in q['atoms'][s].items()},
                   query_patches=patches) for s in 'AB'}
    if condition == 'swapped':
        data = dict(A=data['B'], B=data['A'])
    if condition == 'se3':
        for s in 'AB':
            data[s]['coordinates'] = {p:[-v[1]+11,v[0]-7,v[2]+3] for p,v in data[s]['coordinates'].items()}
    target = fixed(data)
    trace = []
    if condition == 'facts':
        data = {s:{k:v for k,v in distance(data,s).items() if k!='state'} for s in 'AB'}
    elif condition == 'fixed_tools':
        trace = [dict(tool='centroid_distance', result=distance(data,s)) for s in 'AB']
        data = dict(tool_results=trace)
    elif condition == 'missing':
        data['B'] = dict(coordinates=None, missing_state=True)
        target.update(distance_B=None,delta=None,change='insufficient_evidence',witness_B=None)
    prompt = ('For each state, measure the Euclidean distance between the arithmetic means of '
        'the C-alpha coordinates in the two specified query_patches. Distances are in angstrom. '
        'Set delta=distance_B-distance_A. Use change=increased when delta>0.5, decreased when '
        'delta< -0.5, and stable otherwise. This measures patch separation only. '
        'If a required state is missing, its distance and witness are null, delta is null, '
        'and change is insufficient_evidence. Any supplied measured facts or tool results are exact inputs. '
        'Return only one JSON object with exactly these keys: '
        '{"distance_A":number_or_null,"distance_B":number_or_null,"delta":number_or_null,'
        '"change":"increased/decreased/stable/insufficient_evidence","witness_A":array_or_null,'
        '"witness_B":array_or_null}. Each witness must be the two exact input patch atom lists. Data: '
        + json.dumps(data,separators=(',',':'),allow_nan=False))
    return prompt,target,trace


def strict_json(text):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('duplicate_key')
            out[k]=v
        return out
    def invalid(value):raise ValueError('nonfinite_json')
    obj=json.loads(text,object_pairs_hook=pairs,parse_constant=invalid)
    if not isinstance(obj,dict):raise ValueError('not_object')
    return obj


def number(v):
    return type(v) in (int,float) and math.isfinite(v)


def witness(value, expected):
    if expected is None:return value is None
    return (isinstance(value,list) and len(value)==2 and
        all(isinstance(p,list) and all(isinstance(a,str) for a in p) and len(p)==len(set(p)) for p in value) and
        sorted(tuple(sorted(p)) for p in value)==sorted(tuple(sorted(p)) for p in expected))


def score(target,response):
    error=None;p={}
    try:
        if response is None:raise ValueError('missing_response')
        p=strict_json(response['raw_response'])
    except (ValueError,TypeError,KeyError) as exc:error=str(exc)
    keys={'distance_A','distance_B','delta','change','witness_A','witness_B'}
    schema=error is None and set(p)==keys
    numeric={};errors={}
    for k in ('distance_A','distance_B','delta'):
        if target[k] is None:
            numeric[k]=k in p and p[k] is None
            schema=bool(schema and numeric[k])
        else:
            ok=number(p.get(k));schema=bool(schema and ok)
            errors[k]=abs(p[k]-target[k]) if ok else None
            numeric[k]=bool(ok and errors[k]<=.5)
    witness_ok=all(k in p and witness(p[k],target[k]) for k in ('witness_A','witness_B'))
    for k in ('witness_A','witness_B'):
        schema=bool(schema and (p.get(k) is None if target[k] is None else isinstance(p.get(k),list)))
    schema=bool(schema and p.get('change') in ('increased','decreased','stable','insufficient_evidence'))
    change=bool(error is None and p.get('change')==target['change'])
    return dict(parsed=p,parse_error=error,schema_valid=schema,change_correct=change,
        distances_correct=numeric['distance_A'] and numeric['distance_B'],delta_correct=numeric['delta'],
        witness_correct=witness_ok,evidence_correct=bool(schema and all(numeric.values()) and witness_ok),
        complete_correct=bool(schema and all(numeric.values()) and witness_ok and change),
        absolute_error=errors,missing=response is None)
