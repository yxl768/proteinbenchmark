"""Strict label-only scorer for the frozen visual/natural paired protocol."""
import json


def score(raw, target):
    try:
        pred = json.loads(raw)
    except (ValueError, TypeError):
        pred = None
    valid = isinstance(pred, dict) and set(pred) == {'answer_A', 'answer_B', 'change', 'abstain'}
    valid = valid and type(pred['abstain']) is bool
    valid = valid and pred['answer_A'] in ('contact', 'no_contact', None)
    valid = valid and pred['answer_B'] in ('contact', 'no_contact', None)
    valid = valid and pred['change'] in ('gained', 'lost', 'retained', 'absent', None)
    pair = bool(valid and all(pred[k] == target[k] for k in ('answer_A', 'answer_B')))
    triplet = bool(pair and all(pred[k] == target[k] for k in ('change', 'abstain')))
    return dict(schema_valid=bool(valid), pair_correct=pair, triplet_correct=triplet,
                abstention_correct=bool(valid and pred['abstain'] == target['abstain']),
                complete_correct=triplet,prediction=pred if valid else None)
