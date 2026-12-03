import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .metrics import strict_object, finite, near, atom_pair
from .motion import move_input

def score_row(req, truth, response):
    parsed = {}; error = 'missing_response' if response is None else None
    if response is not None:
        try: parsed = strict_object(response['raw_response'])
        except (ValueError, TypeError) as exc: error = str(exc)
    valid = error is None
    side = req['condition'][-1] if req['condition'].startswith('single_') else None
    data = truth['input']
    if req['condition'] in ('se3', 'renumber'):
        data = move_input(data, motion=req['condition'] == 'se3', renumber=req['condition'] == 'renumber')
    labels = []; distances = []; witnesses = []; types = []; keys = set()
    for s in ([side] if side else ['A', 'B']):
        suffix = '' if side else '_' + s
        a, d, w = 'answer' + suffix, 'distance' + suffix, 'atoms' + suffix
        keys.update((a, d, w))
        labels.append(parsed.get(a) == truth['targets'][s]['answer'])
        distances.append(near(parsed.get(d), truth['targets'][s]['distance'], .5))
        witnesses.append(atom_pair(parsed.get(w), data[s]['query_atoms']))
        types.extend((parsed.get(a) in ('contact', 'no_contact'), finite(parsed.get(d)), isinstance(parsed.get(w), list)))
    change = None
    if not side:
        keys.add('change'); change = parsed.get('change') == truth['change']
        types.append(parsed.get('change') in ('gained', 'lost', 'retained', 'absent'))
    schema = valid and set(parsed) == keys and all(types)
    result = {k: req[k] for k in ('request_id', 'question_id', 'pair_id', 'group', 'condition')}
    result.update(parsed=parsed, parse_error=error, json_valid=valid, schema_valid=schema,
                  labels_correct=bool(valid and all(labels)), change_correct=bool(valid and change) if change is not None else None,
                  distances_correct=bool(valid and all(distances)), witnesses_correct=bool(valid and all(witnesses)),
                  complete_answer_correct=bool(schema and all(labels + distances + witnesses) and change is not False),
                  missing=response is None, at_token_limit=response is not None and response['output_tokens'] == 128)
    return result
