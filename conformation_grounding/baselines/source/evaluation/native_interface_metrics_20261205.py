"""Reconstruct the frozen five-option EvoLlama readout from saved logits."""
import math
import re

from evaluation.native_idh_choice_20261122 import logsum


def score_choice(request, target, response):
    options = request['options']
    scores = response['option_scores']
    if set(options) != set('ABCDE') or set(scores) != set(options):
        raise ValueError('Incomplete five-option readout')
    if target['expected'] not in options.values():
        raise ValueError('Target is absent from the option menu')
    if not all(len(values) == 2 and all(math.isfinite(v) for v in values)
               for values in scores.values()):
        raise ValueError('Nonfinite or incomplete saved option scores')

    raw = response['raw_response']
    letter = raw.strip() if re.fullmatch(r' ?[A-E]', raw) else None
    greedy = options.get(letter)
    log_scores = {letter: logsum(values) for letter, values in scores.items()}
    restricted = options[max(log_scores, key=log_scores.get)]
    mass = math.exp(logsum(list(log_scores.values())) - response['vocabulary_logsumexp'])
    if not 0 <= mass <= 1.0001:
        raise ValueError('Saved option probability mass is outside its valid range')
    return dict(
        greedy_valid=letter is not None,
        greedy_correct=greedy == target['expected'],
        restricted_category=restricted,
        restricted_correct=restricted == target['expected'],
        option_mass=mass,
        expected=target['expected'],
    )
