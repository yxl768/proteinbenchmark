"""Supplementary deterministic baseline using only each request's visible JSON.

The coordinate-only baseline was frozen with the panels. This supplementary
adapter covers facts, fixed tool output and missing-state controls as well;
it is computed during result collection, never used to repair model answers.
"""
import json
import math
from conformation_grounding.io import ROOT, load, dump, sha256, read_jsonl, write_jsonl
from evaluation.distance_panel_protocol_20261129 import digest, score
from evaluation.score_distance_panel_20261129 import summarize


FUNCTIONAL = ['functional_panel_expansion_20261129', 'functional_wave2_20261130',
              'functional_wave3_20261130', 'functional_wave45_20261201']


def predict(prompt):
    data = json.loads(prompt.split('Data: ', 1)[1])
    if 'tool_results' in data:
        supplied = [item['result'] for item in data['tool_results']]
        assert len(supplied) == 2 and {item['state'] for item in supplied} == {'A', 'B'}
        data = {item['state']: item for item in supplied}
    measured = {}
    for side in ('A', 'B'):
        state = data[side]
        if state.get('missing_state') is True and state.get('coordinates') is None:
            measured[side] = (None, None)
        elif 'distance' in state:
            assert math.isfinite(state['distance'])
            measured[side] = (state['distance'], state['witness'])
        else:
            patches = state['query_patches']; coordinates = state['coordinates']
            assert len(patches) == 2 and all(patches)
            centers = [[math.fsum(coordinates[atom][axis] for atom in patch)/len(patch)
                        for axis in range(3)] for patch in patches]
            value = math.sqrt(math.fsum((a-b)**2 for a, b in zip(*centers)))
            measured[side] = (value, patches)
    a, wa = measured['A']; b, wb = measured['B']
    delta = b-a if a is not None and b is not None else None
    change = ('insufficient_evidence' if delta is None else
              'increased' if delta > .5 else 'decreased' if delta < -.5 else 'stable')
    return dict(distance_A=a, distance_B=b, delta=delta, change=change, witness_A=wa, witness_B=wb)


def main():
    out = ROOT/'review/distance_family_expansion_20261129'
    predictions, sources = {}, {}
    experiments = ['distance_family_expansion_20261129', *FUNCTIONAL]
    # Generate all predictions before loading any private target or grouping data.
    for experiment in experiments:
        path = ROOT/'experiments'/experiment/'requests.jsonl'
        rows = read_jsonl(path); generated = []
        for row in rows:
            assert digest(row['prompt']) == row['prompt_sha256']
            generated.append(dict(request_id=row['request_id'], question_id=row['question_id'],
                condition=row['condition'], prompt_sha256=row['prompt_sha256'],
                prediction=predict(row['prompt'])))
        predictions[experiment] = generated
        sources[experiment] = dict(requests_sha256=sha256(path))
    write_jsonl(out/'visible_program_predictions.jsonl',
                [dict(experiment=e, **r) for e, rows in predictions.items() for r in rows])
    panels = {'main': [], 'functional': []}
    members = load(ROOT/'experiments/functional_wave45_20261201/family_components.json')['members']
    for experiment in experiments:
        path = ROOT/'experiments'/experiment/'targets_private.jsonl'
        targets = {r['request_id']: r for r in read_jsonl(path)}
        assert targets.keys() == {r['request_id'] for r in predictions[experiment]}
        sources[experiment]['targets_sha256'] = sha256(path)
        cohort = 'functional' if experiment in FUNCTIONAL else 'main'
        groups = {}
        if cohort == 'functional':
            for q in load(ROOT/'experiments'/experiment/'questions_private.json'):
                groups[q['question_id']] = members[digest(q['sequence'])]['group']
        for prediction in predictions[experiment]:
            target = targets[prediction['request_id']]
            assert target['prompt_sha256'] == prediction['prompt_sha256']
            row = dict(target, tag='visible_program', score=score(target['target'],
                dict(raw_response=json.dumps(prediction['prediction'], allow_nan=False))))
            row['score']['strict_change_correct'] = bool(row['score']['schema_valid'] and row['score']['change_correct'])
            if groups:
                row['group'] = groups[row['question_id']]
            panels[cohort].append(row)
    assert len(panels['main']) == 515 and len(panels['functional']) == 86
    result = dict(sources=sources, implementation_sha256=sha256(__file__),
        predictions_sha256=sha256(out/'visible_program_predictions.jsonl'),
        interpretation='Supplementary non-learned visible-input baseline computed during result collection. '
        'No targets, source structures or private family data are passed to predict(). '
        'This extends the pre-existing coordinate-only 86/86 and 14/14 baseline to every frozen request and control. '
        'It does not modify model outputs, scoring rules, private targets or frozen inference packets.', panels={})
    for panel, rows in panels.items():
        result['panels'][panel] = dict(requests=len(rows), complete_correct=sum(r['score']['complete_correct'] for r in rows),
            conditions={c:summarize([r for r in rows if r['condition'] == c]) for c in sorted({r['condition'] for r in rows})})
        write_jsonl(out/(panel+'_visible_program_scores.jsonl'), rows)
    dump(out/'visible_program_baseline.json', result)
    print('VISIBLE_PROGRAM_BASELINE', {k:(v['complete_correct'], v['requests']) for k,v in result['panels'].items()})


if __name__ == '__main__':
    main()
