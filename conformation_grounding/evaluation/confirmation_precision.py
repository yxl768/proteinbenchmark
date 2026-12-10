"""Current family confirmation counts and finite-sample paired binary intervals."""
from collections import defaultdict
from itertools import combinations
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def binomial_tail(n, k, p, upper):
    if p == 0:
        return float(k <= 0) if upper else 1.0
    if p == 1:
        return 1.0 if upper else float(k >= n)
    values = range(k, n + 1) if upper else range(k + 1)
    return math.fsum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                    + j * math.log(p) + (n - j) * math.log1p(-p)) for j in values)


def clopper_pearson(k, n, alpha=.05):
    if n < 1 or not 0 <= k <= n:
        raise ValueError('A nonempty binomial sample is required')
    bounds = []
    for upper_tail in (True, False):
        if upper_tail and k == 0:
            bounds.append(0.0)
            continue
        if not upper_tail and k == n:
            bounds.append(1.0)
            continue
        lo, hi = 0.0, 1.0
        for _ in range(70):
            mid = (lo + hi) / 2
            value = binomial_tail(n, k, mid, upper_tail)
            if (value < alpha / 2) == upper_tail:
                lo = mid
            else:
                hi = mid
        bounds.append((lo + hi) / 2)
    return bounds


def paired_interval(pairs):
    n = len(pairs)
    if not n:
        return dict(families=0, difference_B_minus_A=None, ci95=None, observed_full_width=None,
                    discordant_B_only=0, discordant_A_only=0)
    positive = sum(not a and b for a, b in pairs)
    negative = sum(a and not b for a, b in pairs)
    # Each marginal interval has error .025; the union bound gives joint error <= .05.
    pos = clopper_pearson(positive, n, .025)
    neg = clopper_pearson(negative, n, .025)
    ci = [max(-1., pos[0] - neg[1]), min(1., pos[1] - neg[0])]
    return dict(families=n, difference_B_minus_A=(positive - negative) / n, ci95=ci,
                observed_full_width=ci[1] - ci[0], discordant_B_only=positive,
                discordant_A_only=negative)


def candidate_closure(base):
    source = load(base/'data_manifest/completion_sources_20261210.json')
    archive = base/source['archive_path']
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == source['archive_sha256']
    with zipfile.ZipFile(archive) as z:
        read = lambda name: json.loads(z.read(name))
        remaining = read('review/completion_candidate_coverage_20261210/remaining_nominees.json')
        final = read('experiments/strict_remaining_constructs_20261210/pocket_physical_nomination.json')
        protocol = read('experiments/strict_remaining_constructs_20261210/protocol.json')
        assert hashlib.sha256(z.read('review/completion_candidate_coverage_20261210/remaining_nominees.json')).hexdigest() == protocol['source_sha256']
        original_ids = {r['physical_sampling_sha256'] for r in remaining}
        covered_ids = {r['physical_sampling_sha256'] for r in final}
        assert len(original_ids) == len(remaining) == len(final) == 583 and original_ids == covered_ids
        pockets, interfaces = [], []
        for name in source['screening']:
            prefix = 'experiments/'+name+'/'
            sites = read(prefix+'pocket_fixed_sites.json')
            records = [json.loads(s) for s in z.read('review/'+name+'/pocket_screen.jsonl').decode().splitlines()]
            nominated = {r['site_sampling_sha256'] for r in sites}
            measured = {r['candidate']['site_sampling_sha256'] for r in records}
            assert len(sites) == len(records) and nominated == measured
            admitted = read(prefix+'pocket_admitted.json')
            assert not admitted
            pockets.append(dict(batch=name, nominated_sites=len(sites), screened_sites=len(records),
                                unmeasured_sites=len(nominated-measured), admitted_sites=len(admitted)))
            interface_path = 'review/'+name+'/interface_summary.json'
            if interface_path in z.namelist():
                summary = read(interface_path)
                records = [json.loads(s) for s in z.read('review/'+name+'/interface_screen.jsonl').decode().splitlines()]
                assert len(records) == summary['nominated_pairs']
                admitted = read(prefix+'interface_admitted.json')
                assert not admitted and summary['admitted_pairs'] == 0
                interfaces.append(dict(batch=name,nominated_pairs=len(records),screened_pairs=len(records),
                                       unmeasured_pairs=0,admitted_pairs=0))
    return dict(source_archive=source['archive_path'],source_sha256=source['archive_sha256'],
                scope='Four frozen December10 pocket batches and their two interface batches; excludes unsearched external sources.',
                previously_remaining_physical_nominees=583,covered_by_final_batch=583,
                unmeasured_remaining_nominees=len(original_ids-covered_ids),pocket_batches=pockets,interface_batches=interfaces,
                ready_unrun_qualified_cases=0)


def compute(scores, base, output):
    base, output = Path(base), Path(output)
    path = output / 'completion_metrics.json'
    current = load(path if path.exists() else base / 'results/completion_metrics.json')
    target = load(base / 'configs/independent_families_20261209/precision_targets.json')
    register = load(base / 'configs/completion_20261210/confirmation_register.json')
    design = current['current_pilot_design']
    primary_target = design['confirmation_families']
    class_target = design['per_class_families']
    difference_target = design['paired_difference_families']
    primary = {r['family']: r['primary_question'] for r in register['functional']}
    assert primary == current['functional_primary']
    function = scores['functional_extension'] + scores['functional_cinnamomin']
    models = sorted({r['model'] for r in function})
    selected = []
    for model in models:
        for family, question in sorted(primary.items()):
            choices = [r for r in function if r['model'] == model and r['request']['question_id'] == question]
            conditions = {r['request']['condition']: bool(r['score']['complete_correct']) for r in choices}
            assert len(conditions) == len(choices) and {'paired', 'facts', 'fixed_tools', 'agent'} <= set(conditions)
            assert all(r['request']['group'] == family for r in choices)
            selected.append(dict(panel='functional', family=family, question=question, model=model,
                                 baseline='paired', conditions=conditions))
    for p in current['current_interfaces']['confirmation_primary']:
        dataset = 'bsa_extension' if p['panel'] == 'BSA' else 'composition_confirmation'
        choices = [r for r in scores[dataset] if r['model'] == p['model'] and r['request']['question_id'] == p['question']]
        conditions = {r['request']['condition']: bool(r['score']['complete_correct']) for r in choices}
        assert len(conditions) == len(choices)
        assert conditions[p['condition']] == p['correct']
        selected.append(dict(panel=p['panel'], family=p['family'], question=p['question'], model=p['model'],
                             baseline=p['condition'], conditions=conditions))
    contrasts = []

    def add(panel, model_a, model_b, condition_a, condition_b, rows):
        result = paired_interval([(r['A'], r['B']) for r in rows])
        result.update(panel=panel, model_A=model_a, model_B=model_b, condition_A=condition_a,
                      condition_B=condition_b, family_records=rows,
                      planned_families=difference_target, missing_families=max(0, difference_target - len(rows)),
                      planned_normal_approximation_full_width=target['paired_difference_full_width'],
                      achieved_planned_family_count=len(rows) >= difference_target)
        contrasts.append(result)

    for panel, model in sorted({(r['panel'], r['model']) for r in selected}):
        part = [r for r in selected if r['panel'] == panel and r['model'] == model]
        baseline = part[0]['baseline']
        candidate_conditions = ('facts', 'fixed_tools', 'agent') if panel == 'functional' else (('surface_facts',) if panel == 'BSA' else ('facts',))
        for condition in candidate_conditions:
            if not all(condition in r['conditions'] for r in part):
                continue
            rr = [dict(family=r['family'], question=r['question'], A=r['conditions'][baseline], B=r['conditions'][condition]) for r in part]
            add(panel, model, model, baseline, condition, rr)
    for a, b in combinations(models, 2):
        left = {r['family']: r for r in selected if r['panel'] == 'functional' and r['model'] == a}
        right = {r['family']: r for r in selected if r['panel'] == 'functional' and r['model'] == b}
        assert set(left) == set(right) == set(primary)
        rr = [dict(family=f, question=left[f]['question'], A=left[f]['conditions']['paired'], B=right[f]['conditions']['paired']) for f in sorted(left)]
        add('functional', a, b, 'paired', 'paired', rr)
    family_counts = {panel: len({r['family'] for r in selected if r['panel'] == panel})
                     for panel in ('functional', 'strict_pocket', 'BSA', 'interface_angle', 'interface_count')}
    deficits = [dict(panel=p, confirmation_families=n, primary_target=primary_target, primary_missing=max(0,primary_target-n),
                     paired_difference_target=difference_target, paired_difference_missing=max(0,difference_target-n),
                     achieved_primary_target=n >= primary_target) for p, n in family_counts.items()]
    class_rows = []
    for model in models:
        for direction in ('increased', 'decreased', 'stable'):
            part = [r for r in function if r['model'] == model and r['request']['condition'] == 'paired'
                    and r['request']['change_stratum'] == direction]
            by_family = defaultdict(list)
            for r in part:
                by_family[r['request']['group']].append(r)
            # The frozen upstream packet already selected a pair per family and direction.
            assert all(len(rr) == 1 for rr in by_family.values())
            n = len(part)
            k = sum(bool(r['score']['complete_correct']) for r in part)
            assert n == current['direction_families'][direction]
            class_rows.append(dict(model=model, direction=direction, families=n, correct=k,
                                   exact_binomial_ci95=clopper_pearson(k,n) if n else None,
                                   planned_families=class_target, missing_families=max(0,class_target-n),
                                   family_questions={g: rr[0]['request']['question_id'] for g,rr in sorted(by_family.items())}))
    closure = candidate_closure(base)
    result = dict(status='passed', family_primary_rows=selected, contrasts=contrasts, deficits=deficits,
                  candidate_closure=closure,
                  functional_class_precision=class_rows,
                  method=dict(unit='One registered binary complete-correctness score per independent family.',
                  interval='Bonferroni combination of two 97.5% Clopper-Pearson intervals for B-only and A-only discordance proportions; subtract their bounds.',
                  coverage='Pointwise at least 95% under independent identically distributed family sampling.',
                  planning='171 families remains the frozen normal-approximation planning target, not a guarantee for this finite-sample interval width.',
                  primary_selection='Existing family register, unchanged; no selection on model outcomes.'),
                  source_files={p: hashlib.sha256((base/p).read_bytes()).hexdigest() for p in
                  ('configs/completion_20261210/confirmation_register.json','configs/independent_families_20261209/precision_targets.json')})
    output.mkdir(parents=True, exist_ok=True)
    (output/'confirmation_precision.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    return dict(status='passed',contrasts=len(contrasts),primary_families=family_counts,
                functional_class_rows=len(class_rows),all_primary_targets_met=all(r['achieved_primary_target'] for r in deficits))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    from reproduce import BASE, replay_answers
    _, _, _, all_scores = replay_answers(load(BASE/'data_manifest/dataset_registry.json'))
    print(json.dumps(compute(all_scores, BASE, args.output)))
