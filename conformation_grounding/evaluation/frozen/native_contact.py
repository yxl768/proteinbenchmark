import json, math, re
from .metrics import strict_object, finite, near, atom_pair

def witness_ok(value, target, side):
    if target['task'] == 'gate':
        expected = target['states'][side]['witness']
        if not isinstance(value, list) or len(value) != 2:
            return False
        if any(not isinstance(x, list) or not all(isinstance(s, str) for s in x)
               or len(x) != len(set(x)) for x in value):
            return False
        return sorted(tuple(sorted(x)) for x in value) == sorted(tuple(sorted(x)) for x in expected)
    if target['condition'] == 'facts':
        return atom_pair(value, target['states'][side]['witness'])
    visible = target['visible'] if target['side'] else target['visible'][side]
    if not isinstance(value, list) or len(value) != 2 or not all(isinstance(s, str) for s in value):
        return False
    groups = visible['query_groups']
    a, b = value
    if not ((a in groups[0] and b in groups[1]) or (b in groups[0] and a in groups[1])):
        return False
    distance = math.dist(visible['coordinates'][a], visible['coordinates'][b])
    # Accept any tied minimum, rather than requiring the oracle's lexical tie-break.
    return abs(distance - target['states'][side]['distance']) <= 1e-4

def score_row(req, target, response):
    parsed = {}
    error = 'missing_response' if response is None else None
    if response is not None:
        try:
            parsed = strict_object(response['raw_response'])
        except (ValueError, TypeError) as exc:
            error = str(exc)
    valid = error is None
    task, condition, side = target['task'], target['condition'], target['side']
    labels, numbers, witnesses = [], [], []
    keys = set()
    type_checks = []
    for s in ([side] if side else ['A', 'B']):
        suffix = '' if side else '_' + s
        absent = condition == 'sequence' or (condition == 'missing' and s == 'B')
        truth = target['states'][s]
        numeric_key, witness_key = 'distance' + suffix, 'witness' + suffix
        keys.update((numeric_key, witness_key))
        if absent:
            numbers.append(numeric_key in parsed and parsed[numeric_key] is None)
            witnesses.append(witness_key in parsed and parsed[witness_key] is None)
            type_checks.extend((numbers[-1], witnesses[-1]))
        else:
            numbers.append(near(parsed.get(numeric_key), truth['distance'], .1 if task == 'heavyatom' else .5))
            witnesses.append(witness_ok(parsed.get(witness_key), target, s))
            type_checks.extend((finite(parsed.get(numeric_key)), isinstance(parsed.get(witness_key), list)))
        if task != 'gate':
            key = 'answer' + suffix
            keys.add(key)
            expected = 'insufficient_evidence' if absent else truth['answer']
            labels.append(parsed.get(key) == expected)
            type_checks.append(parsed.get(key) in ('contact', 'no_contact', 'insufficient_evidence'))
    change = None
    if not side:
        keys.add('change')
        expected = 'insufficient_evidence' if target['insufficient'] else target['change']
        change = parsed.get('change') == expected
        enums = ('increased', 'decreased', 'stable') if task == 'gate' else ('gained', 'lost', 'retained', 'absent')
        type_checks.append(parsed.get('change') in enums + ('insufficient_evidence',))
    schema = valid and set(parsed) == keys and all(type_checks)
    result = {k: req[k] for k in ('request_id', 'question_id', 'pair_id', 'group', 'task', 'condition')}
    result.update(parsed=parsed, parse_error=error, json_valid=valid, schema_valid=schema,
                  labels_correct=bool(valid and all(labels)) if labels else None,
                  change_correct=bool(valid and change) if change is not None else None,
                  distances_correct=bool(valid and all(numbers)), witnesses_correct=bool(valid and all(witnesses)),
                  complete_answer_correct=bool(schema and all(labels + numbers + witnesses) and change is not False),
                  missing=response is None, at_token_limit=response is not None and response['output_tokens'] == 256)
    return result
