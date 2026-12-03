import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .metrics import strict_object, finite, near

def score(req,target,response):
    error='missing_response' if response is None else None;obj={}
    if response is not None:
        try:obj=strict_object(response['raw_response'])
        except (TypeError,ValueError) as e:error=str(e)
    expected=target['expected'];schema=error is None and set(obj)==set(expected)
    correct={}
    for k,v in expected.items():
        if v is None:correct[k]=k in obj and obj[k] is None;schema &= correct[k]
        elif k=='more_open':
            correct[k]=obj.get(k)==v;schema &= obj.get(k) in ('A','B','insufficient_evidence')
        elif k.startswith('reachable'):
            correct[k]=type(obj.get(k)) is int and obj[k]==v;schema &= type(obj.get(k)) is int
        else:
            tolerance=.1 if k.startswith('aperture') else max(1,.02*v)
            correct[k]=near(obj.get(k),v,tolerance);schema &= finite(obj.get(k))
    return {k:req[k] for k in ('request_id','question_id','pair_id','group','condition','shard')}|dict(
        json_valid=error is None,schema_valid=bool(schema),label_correct=correct['more_open'],
        apertures_correct=all(correct['aperture_'+s] for s in ('A','B')),volumes_correct=all(correct['volume_'+s] for s in ('A','B')),
        reachable_counts_correct=all(correct['reachable_'+s] for s in ('A','B')),
        complete_answer_correct=bool(schema and all(correct.values())),missing=response is None,
        at_token_limit=response is not None and response['output_tokens']>=256,error=error,
        parsed=obj,correct_fields=correct)
