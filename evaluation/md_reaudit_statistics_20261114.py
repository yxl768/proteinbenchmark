"""Post hoc full-cohort uncertainty and development-only learning curves.

No new heldout model inference, no test-dependent model selection, no edits to
the original experiment. Each protocol is written before its new calculation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.evaluate import score
from conformation_grounding.run import extract_json
from conformation_grounding.probe_controls import fit
from evaluation.offline_representation import training_weights

EXP = ROOT / 'experiments/md_reaudit_20261114'
OUT = ROOT / 'review/md_reaudit_20261114'
NINE = ROOT / 'review/formal_heldout_scored_20261029/runs/qwen35_9b_heldout_coordinates_20261027'
REP = ROOT / 'experiments/heldout_representations_20261106/scored'
DEV = ROOT / 'experiments/offline_representation_20261105'
PLAN = ROOT / 'experiments/paper_core_v2_20261026'


def freeze(name, specification, sources):
    p = EXP / (name + '_protocol.json')
    protocol = dict(date='2026-11-14', script_sha256=sha256(__file__),
                    source_sha256={str(x.relative_to(ROOT)).replace('\\', '/'): sha256(x) for x in sources},
                    **specification)
    if p.exists():
        assert load(p) == protocol, 'Frozen protocol changed; use a new version'
    else:
        dump(p, protocol)
    return p


def group_mean(rows, field):
    """Average observations within structure pair, then pair within block."""
    pairs = defaultdict(list)
    blocks = defaultdict(list)
    routing = {}
    for row in rows:
        if row.get(field) is not None:
            pairs[row['pair_id']].append(float(row[field]))
            routing[row['pair_id']] = row['block_id']
    for pid, values in pairs.items():
        blocks[routing[pid]].append(float(np.mean(values)))
    return {b: float(np.mean(v)) for b, v in sorted(blocks.items())}


def describe(rows, field, interval=True):
    usable = [r for r in rows if r.get(field) is not None]
    values = np.array(list(group_mean(rows, field).values()))
    ci = None
    if interval and len(values) >= 8:
        rng = np.random.default_rng(20261114)
        ci = np.quantile(values[rng.integers(len(values), size=(5000, len(values)))].mean(1), [.025, .975]).tolist()
    return dict(observations=len(usable), full_denominator=len(rows),
                conditional_micro=float(np.mean([r[field] for r in usable])) if usable else None,
                conditional_group_macro=float(values.mean()) if len(values) else None,
                groups_with_observations=len(values), group_bootstrap_ci95=ci)


def risk_curve(rows, score_field):
    # Include an entire confidence tie, never select a favorable order within it.
    result = []
    for threshold in sorted({r[score_field] for r in rows if r.get(score_field) is not None}, reverse=True):
        selected = [r for r in rows if r.get(score_field) is not None and r[score_field] >= threshold]
        result.append(dict(threshold=threshold, answered=len(selected), total=len(rows),
                           coverage=len(selected) / len(rows),
                           risk=1 - float(np.mean([r['correct'] for r in selected])),
                           group_macro_risk=1 - float(np.mean(list(group_mean(selected, 'correct').values())))))
    return result


def uncertainty():
    sources = [NINE / 'responses.jsonl', NINE / 'completion.json',
               REP / 'evaluation_rows_private.jsonl', PLAN / 'contact_targets_evaluator_only.jsonl']
    pp = freeze('uncertainty', dict(
        original_md_lines=[306, 310, 313, 314, 317, 328, 335],
        scope='Exploratory analysis of every frozen main-heldout Qwen3.5-9B coordinate response. No new inference or calibration fit.',
        confidence='The original prompt specified only confidence in [0,1]. For exploratory binary Brier, interpret it as probability of the chosen answer, not a validated probability semantics. Do not claim predeclared calibration.',
        denominator='All 4012 state requests / 2006 paired questions remain in accuracy and coverage. Brier and numeric MAE are conditional on available valid answers; show their denominator and group coverage explicitly.',
        selective_risk='Every distinct confidence threshold, including all ties. Paired ranking uses min(confidence_A,confidence_B) as a heuristic score only; no paired Brier or independence assumption.',
        aggregation='Observations within pair, then pair within fixed conservative block; 5000 group bootstrap draws, seed20261114. Conditional metric intervals do not compensate for refusals.',
        numeric='Single distances and B-minus-A differences derived from archived separate-state answers. A derived difference is not an explicitly answered change question. Freeze 0.5A stable band and 0.5A evidence tolerance from existing protocols.',
        cost=dict(new_model_generations=0, GPU_seconds=0, paid_API_calls=0)), sources)
    receipt = load(NINE / 'completion.json')
    assert receipt['completed'] and receipt['responses_sha256'] == sha256(NINE / 'responses.jsonl')
    responses = {r['request_id']: r for r in read_jsonl(NINE / 'responses.jsonl')}
    targets = {r['request_id']: r for r in read_jsonl(PLAN / 'contact_targets_evaluator_only.jsonl')}
    source_rows = read_jsonl(REP / 'evaluation_rows_private.jsonl')
    assert len(source_rows) == len(responses) == 4012
    rows, byq = [], defaultdict(dict)
    for r in source_rows:
        raw, target = responses[r['request_id']], targets[r['request_id']]
        assert raw['prompt_sha256'] == r['prompt_sha256'] == target['prompt_sha256']
        p = raw['prediction'] if not raw.get('error') else None
        if p is not None:
            assert extract_json(raw['raw_response']) == p
        s = score(p, target, .5)
        valid = p is not None and not s['technical_failure'] and not s['abstain']
        truth_d = math.dist(*r['query_coordinates'])
        assert abs(truth_d - target['distance_angstrom']) < 1e-8
        distance = p.get('evidence', {}).get('distance_angstrom') if valid else None
        if type(distance) not in (float, int) or not math.isfinite(distance):
            distance = None
        confidence = float(p['confidence']) if valid else None
        probability = (confidence if p['answer'] == 'contact' else 1 - confidence) if valid else None
        row = {k: r[k] for k in ('request_id', 'question_id', 'pair_id', 'block_id', 'state')}
        row.update(correct=bool(s['correct']), evidence_correct=bool(s['evidence_correct']),
                   valid=valid, technical_failure=bool(s['technical_failure']), abstain=bool(s['abstain']),
                   target=int(r['target']), predicted=int(p['answer'] == 'contact') if valid else None,
                   confidence=confidence, probability_contact=probability,
                   brier=(probability - r['target']) ** 2 if valid else None,
                   true_distance=truth_d, predicted_distance=distance,
                   distance_abs_error=abs(distance - truth_d) if distance is not None else None)
        rows.append(row)
        byq[r['question_id']][r['state']] = row
    paired = []
    for qid, states in sorted(byq.items()):
        assert set(states) == {'A', 'B'}
        a, b = states['A'], states['B']
        valid = a['valid'] and b['valid']
        td = b['true_distance'] - a['true_distance']
        pd = b['predicted_distance'] - a['predicted_distance'] if all(r['predicted_distance'] is not None for r in (a, b)) else None
        direction = lambda d: 'increase' if d > .5 else ('decrease' if d < -.5 else 'stable')
        paired.append(dict(question_id=qid, pair_id=a['pair_id'], block_id=a['block_id'],
                           correct=a['correct'] and b['correct'], evidence_correct=a['evidence_correct'] and b['evidence_correct'],
                           valid=valid, confidence_min=min(a['confidence'], b['confidence']) if valid else None,
                           true_change=td, derived_predicted_change=pd,
                           delta_abs_error=abs(pd - td) if pd is not None else None,
                           derived_direction_correct=pd is not None and direction(pd) == direction(td),
                           true_direction=direction(td), contact_changed=a['target'] != b['target']))
    bins = []
    for lo in np.arange(0, 1, .1):
        hi = min(1., float(lo + .1))
        subset = [r for r in rows if r['valid'] and lo <= r['confidence'] and (r['confidence'] < hi or hi == 1.)]
        bins.append(dict(low=float(lo), high=hi, n=len(subset), mean_confidence=float(np.mean([r['confidence'] for r in subset])) if subset else None,
                         accuracy=float(np.mean([r['correct'] for r in subset])) if subset else None))
    nvalid = sum(r['valid'] for r in rows)
    ece = sum(r['n'] * abs(r['mean_confidence'] - r['accuracy']) for r in bins if r['n']) / nvalid
    summary = dict(protocol_sha256=sha256(pp), states=len(rows), pairs=len(paired),
                   structure_pairs=len({r['pair_id'] for r in rows}), groups=len({r['block_id'] for r in rows}),
                   valid_states=nvalid, abstentions=sum(r['abstain'] for r in rows), technical_failures=sum(r['technical_failure'] for r in rows),
                   state_metrics={k: describe(rows, k) for k in ('correct', 'evidence_correct', 'brier', 'distance_abs_error')},
                   pair_metrics={k: describe(paired, k) for k in ('correct', 'evidence_correct', 'delta_abs_error', 'derived_direction_correct')},
                   derived_direction_by_truth={key: describe([r for r in paired if r['true_direction'] == key], 'derived_direction_correct') for key in ('increase', 'decrease', 'stable')},
                   exploratory_ece_10_fixed_bins=ece, reliability_bins=bins,
                   state_risk_curve=risk_curve(rows, 'confidence'), paired_risk_curve=risk_curve(paired, 'confidence_min'))
    write_jsonl(OUT / 'uncertainty/state_results_private.jsonl', rows)
    write_jsonl(OUT / 'uncertainty/pair_results_private.jsonl', paired)
    dump(OUT / 'uncertainty/summary.json', summary)
    assert sum(r['correct'] for r in paired) == 659
    print({k: summary[k] for k in ('states', 'pairs', 'groups', 'valid_states', 'abstentions', 'technical_failures')}, flush=True)
    print('BRIER', summary['state_metrics']['brier'], flush=True)


def learning():
    splitfile = ROOT / 'experiments/e6_adapter_20261110/development_pairs_private.jsonl'
    sources = [DEV / 'samples_private.jsonl', DEV / 'features.npz', splitfile]
    pp = freeze('learning_curve', dict(
        original_md_lines=[230, 337, 410, 425],
        scope='Development-only fixed-capacity representation-probe learning curves; not another LLM training ablation and not a new heldout score.',
        split='Reuse exact pre-existing E6 development train/validation question assignment (12 groups/575 questions vs 3 groups/31 questions). No original main-heldout features or labels are read.',
        schedule='Nested prefixes of 1,2,4,8,12 train groups, sorted by SHA256(seed|block), seeds7/17/27; same groups and questions across six representations for each seed/size. All examples from selected groups included.',
        representations=['esm3', 'dplm2_multimodal', 'dplm2_sequence', 'dplm2_tokenizer', 'sequence', 'distance'],
        fitting='Linear and 32-hidden tanh probes, original BCE optimizer 400 full-batch steps, lr0.1 L2=1e-4. Train-subset-only scaling and equal block, then pair, then state weights. Same seed/parameters/steps for each representation. No early stopping or validation-dependent selection.',
        reporting='All180 fits and seed distributions. Validation fixed denominator31 paired questions/3 groups. Descriptive only; no confidence interval with three validation groups. Actual input pairs, facts, parameters, updates and timings recorded.',
        cost=dict(encoder_forwards=0, LLM_generations=0, GPU_seconds=0, paid_API_calls=0)), sources)
    rows = read_jsonl(DEV / 'samples_private.jsonl')
    splitting = {r['question_id']: r for r in read_jsonl(splitfile)}
    assert set(splitting) == {r['question_id'] for r in rows}
    for r in rows:
        assert r['block_id'] == splitting[r['question_id']]['block']
    train_blocks = sorted({r['block_id'] for r in rows if splitting[r['question_id']]['split'] == 'train'})
    val_idx = [i for i, r in enumerate(rows) if splitting[r['question_id']]['split'] == 'validation']
    val_rows = [rows[i] for i in val_idx]
    assert len(train_blocks) == 12 and len(val_rows) == 62 and len({r['block_id'] for r in val_rows}) == 3
    assert not set(train_blocks) & {r['block_id'] for r in val_rows}
    features = dict(np.load(DEV / 'features.npz'))
    all_results, predictions = [], []
    started = time.perf_counter()
    for seed in (7, 17, 27):
        order = sorted(train_blocks, key=lambda b: hashlib.sha256(f'{seed}|{b}'.encode()).hexdigest())
        for size in (1, 2, 4, 8, 12):
            selected = set(order[:size])
            ix = [i for i, r in enumerate(rows) if r['block_id'] in selected]
            tr = [rows[i] for i in ix]
            y, weights = np.array([r['target'] for r in tr]), training_weights(tr)
            assert abs(weights.sum() - 1) < 1e-10
            for name in ('esm3', 'dplm2_multimodal', 'dplm2_sequence', 'dplm2_tokenizer', 'sequence', 'distance'):
                x, v = features[name][ix], features[name][val_idx]
                mu, sigma = x.mean(0), x.std(0)
                sigma[sigma < 1e-8] = 1
                x, v = (x - mu) / sigma, (v - mu) / sigma
                for hidden in (0, 32):
                    t0 = time.perf_counter()
                    with threadpool_limits(limits=2):
                        head = fit(x, y, weights, seed, hidden=hidden, steps=400, lr=.1)
                        h = np.tanh(v @ head['w1'] + head['b1']) if hidden else v
                        logits = h @ head['w2'] + head['b2']
                    prob = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
                    tag = f'{name}_groups{size}_seed{seed}_h{hidden}'
                    modelpath = OUT / 'learning_curve/heads' / (tag + '.npz')
                    modelpath.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(modelpath, mean=mu, scale=sigma, **head)
                    local = []
                    for r, p in zip(val_rows, prob):
                        pred = dict(run=tag, sample_id=r['sample_id'], question_id=r['question_id'], pair_id=r['pair_id'], block_id=r['block_id'],
                                    probability=float(p), target=r['target'], correct=bool((p >= .5) == r['target']))
                        predictions.append(pred)
                        local.append(pred)
                    byq = defaultdict(list)
                    for r in local:
                        byq[r['question_id']].append(r)
                    paired = [dict(question_id=q, pair_id=rr[0]['pair_id'], block_id=rr[0]['block_id'], correct=all(r['correct'] for r in rr)) for q, rr in byq.items()]
                    assert all(len(rr) == 2 for rr in byq.values())
                    all_results.append(dict(run=tag, representation=name, hidden_units=hidden, seed=seed,
                                            train_groups=size, selected_train_groups=order[:size],
                                            training_pairs=len({r['pair_id'] for r in tr}), training_questions=len(tr) // 2,
                                            validation_questions=len(paired), validation_groups=3, parameters=65 if not hidden else 2113,
                                            updates=400, actual_state_examples_seen=400 * len(tr),
                                            fit_and_evaluate_wall_seconds=time.perf_counter() - t0,
                                            validation_pair_metrics=describe(paired, 'correct', interval=False),
                                            head_sha256=sha256(modelpath)))
            print('LEARNING_PREFIX', seed, size, 'questions', len(tr) // 2, flush=True)
    assert len(all_results) == 180 and len(predictions) == 180 * 62
    summary = dict(protocol_sha256=sha256(pp), completed_fits=len(all_results), updates=sum(r['updates'] for r in all_results),
                   validation_state_predictions=len(predictions), wall_seconds=time.perf_counter() - started,
                   validation_questions=31, validation_groups=3, test_questions_used=0, results=all_results)
    dump(OUT / 'learning_curve/summary.json', summary)
    write_jsonl(OUT / 'learning_curve/predictions_private.jsonl', predictions)
    print('LEARNING_COMPLETE', len(all_results), len(predictions), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['uncertainty', 'learning'])
    args = p.parse_args()
    (uncertainty if args.mode == 'uncertainty' else learning)()
