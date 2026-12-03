import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

FIELDS = ('area_A', 'area_B', 'delta_B_minus_A')

KEYS = {'answer', 'convention', *FIELDS}

def strict_object(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError('duplicate_key')
            d[k] = v
        return d
    def bad_constant(s):
        raise ValueError('nonfinite_constant')
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)
    if not isinstance(result, dict):
        raise ValueError('not_object')
    return result

def finite(x):
    return type(x) in (float, int) and math.isfinite(x)

def grade(raw, target):
    obj = {}
    error = 'missing_response' if raw is None else None
    if raw is not None:
        try:
            obj = strict_object(raw)
        except (ValueError, TypeError) as exc:
            error = str(exc)
    valid = error is None
    schema = (valid and set(obj) == KEYS and obj.get('answer') in ('increased','decreased','stable','insufficient')
              and type(obj.get('convention')) is str and all(obj.get(k) is None or finite(obj[k]) for k in FIELDS))
    label = valid and obj.get('answer') == target['answer']
    convention = valid and obj.get('convention') == 'BSA_total'
    numeric = {k: bool(valid and k in obj and (obj[k] is None if target[k] is None
                   else finite(obj[k]) and abs(obj[k]-target[k]) <= 50 + 1e-10)) for k in FIELDS}
    return dict(parsed=obj, parse_error=error, json_valid=valid, schema_valid=schema,
                answer_correct=label, convention_correct=convention, numeric_correct=numeric,
                absolute_errors={k: abs(obj[k]-target[k]) if target[k] is not None and finite(obj.get(k)) else None for k in FIELDS},
                unsupported_numeric_fields=[k for k in FIELDS if target[k] is None and finite(obj.get(k))],
                complete_correct=bool(schema and label and convention and all(numeric.values())), missing=raw is None)
