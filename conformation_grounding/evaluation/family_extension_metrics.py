"""Replay family confirmation statistics and exact native-response provenance."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
from design_family_extension import wilson


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def verify_native_archive(base):
    record = load(base / 'data_manifest/family_extension_results_20261209.json')
    path = base / record['archive_path']
    assert sha256(path.read_bytes()).hexdigest() == record['archive_sha256']
    exported = {(d['id'], r['model'], r['response']['request_id']): r['response']
        for d in record['datasets'] for r in rows(base / d['response_path'])}
    observed = set()
    with ZipFile(path) as z:
        index = json.loads(z.read('ARCHIVE_MANIFEST.json'))
        assert set(z.namelist()) == set(index) | {'ARCHIVE_MANIFEST.json'}
        for member, spec in index.items():
            b = z.read(member)
            assert len(b) == spec['bytes'] and sha256(b).hexdigest() == spec['sha256'], member
        for item in record['responses']:
            key = item['dataset'], item['model'], item['request_id']
            assert key not in observed
            assert json.loads(z.read(item['member'])) == exported[key], key
            observed.add(key)
    assert observed == set(exported) and len(observed) == record['original_response_rows'] == 222
    return dict(responses=len(observed), archive_members=len(index), native_fields_exact=True)


def compute(scores, base, output):
    required = {'functional_extension', 'composition_extension', 'composition_confirmation', 'bsa_extension'}
    if not required <= scores.keys():
        return dict(status='not_registered')
    provenance = verify_native_archive(base)
    source = load(base / 'data_manifest/family_extension_20261209.json')
    archive = base / source['archive']['path']
    assert sha256(archive.read_bytes()).hexdigest() == source['archive']['sha256']
    with ZipFile(archive) as z:
        graph_bytes = z.read(source['joint_graph']['member'])
    assert sha256(graph_bytes).hexdigest() == source['joint_graph']['sha256']
    graph = json.loads(graph_bytes)['members']
    def family(seq): return graph[sha256(seq.encode()).hexdigest()]['group']
    def exposed(group): return any(r.startswith(('E6', 'pilot')) for v in graph.values() if v['group'] == group for r in v['roles'])
    def no_e6(group): return not any(r.startswith('E6') for v in graph.values() if v['group'] == group for r in v['roles'])
    register = load(base / 'configs/independent_families_20261209/confirmation_register.json')
    func_primary = {r['family']: r['primary_question'] for r in register['functional']}
    selected = []
    for dataset in sorted(required):
        for r in scores[dataset]:
            t = r['request']
            panel = t['task'] if dataset.startswith('composition') else 'functional' if dataset.startswith('functional') else 'BSA'
            selected.append(dict(dataset=dataset, panel=panel, model=r['model'], condition=t['condition'],
                question=t['question_id'], family=t['group'], correct=bool(r['score']['complete_correct']),
                score=r['score'], request=t))
    diagnostic_groups = {r['family'] for r in selected if r['dataset'] == 'composition_extension'}
    assert len(diagnostic_groups) == 1 and all(not no_e6(g) and exposed(g) for g in diagnostic_groups)
    tables = []
    by = defaultdict(list)
    for r in selected: by[r['dataset'], r['panel'], r['model'], r['condition']].append(r)
    for (dataset, panel, model, condition), part in sorted(by.items()):
        families = defaultdict(list)
        for r in part: families[r['family']].append(r['correct'])
        means = [sum(v) / len(v) for v in families.values()]
        tables.append(dict(dataset=dataset, panel=panel, model=model, condition=condition,
            correct=sum(r['correct'] for r in part), n=len(part), families=len(families),
            family_macro=float(np.mean(means))))
    primary = []
    for dataset in ('functional_extension', 'composition_confirmation', 'bsa_extension'):
        candidates = [r for r in selected if r['dataset'] == dataset and r['condition'] in ('paired', 'coordinates', 'full_atoms')]
        by_family = defaultdict(list)
        for r in candidates:
            assert not exposed(r['family']), (dataset, r['family'])
            by_family[r['panel'], r['model'], r['family']].append(r)
        for (panel, model, group), part in sorted(by_family.items()):
            qid = func_primary[group] if dataset == 'functional_extension' else min(part, key=lambda r: sha256(r['question'].encode()).hexdigest())['question']
            chosen, = [r for r in part if r['question'] == qid]
            primary.append({k: chosen[k] for k in ('panel', 'model', 'question', 'family', 'correct', 'condition')})
    precision = []
    by = defaultdict(list)
    for r in primary: by[r['panel'], r['model']].append(r)
    for (panel, model), part in sorted(by.items()):
        n = len(part); k = sum(r['correct'] for r in part); ci = wilson(k, n)
        precision.append(dict(panel=panel, model=model, correct=k, families=n, ci95=ci,
            observed_full_width=ci[1]-ci[0], planned_full_width=.20,
            planned_families=93, missing_families=93-n, recruitment_target_met=n >= 93))
    precision.append(dict(panel='strict_pocket', correct=None, families=0, ci95=None,
        observed_full_width=None, planned_full_width=.20, planned_families=93, missing_families=93, recruitment_target_met=False))

    # All questions, directions and conditions stay within their complete family component.
    func_rows = []
    old = load(base / 'labels_private/functional_source_cases.json')
    for q in old:
        func_rows.append(dict(question=q['question_id'], family=family(q['sequence'])))
    for r in scores['functional_extension']:
        if r['request']['condition'] == 'paired':
            row = dict(question=r['request']['question_id'], family=r['request']['group'])
            if row not in func_rows: func_rows.append(row)
    coverage = dict(functional=dict(questions=len(func_rows), families=len({r['family'] for r in func_rows}),
        e6_clear_questions=sum(no_e6(r['family']) for r in func_rows),
        e6_clear_families=len({r['family'] for r in func_rows if no_e6(r['family'])})))
    assert coverage['functional'] == dict(questions=17, families=11, e6_clear_questions=11, e6_clear_families=9)
    qfamilies = {}
    for q in rows(base / 'questions/composition.jsonl'):
        if q.get('task') in ('interface_angle', 'interface_count') and q['condition'] == 'sequence':
            seqs = json.loads(q['prompt'].split('Input:\n')[1])['sequences']
            groups = {family(s) for s in seqs.values()}; assert len(groups) == 1
            qfamilies[q['question_id']] = next(iter(groups))
    for panel in ('interface_angle', 'interface_count'):
        covered = {}
        for dataset in ('composition', 'composition_extension', 'composition_confirmation'):
            for r in scores[dataset]:
                t = r['request']
                if t['task'] == panel and t['condition'] == 'coordinates':
                    covered[t['question_id']] = qfamilies[t['question_id']] if dataset == 'composition' else t['group']
        coverage[panel] = dict(questions=len(covered), families=len(set(covered.values())),
            new_confirmation_families=len({r['family'] for r in primary if r['panel'] == panel}))
    assert coverage['interface_angle'] == dict(questions=20, families=3, new_confirmation_families=1)
    assert coverage['interface_count'] == dict(questions=18, families=3, new_confirmation_families=1)
    aa = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(), 'ARNDCQEGHILKMFPSTWYV'))
    bsa_groups = set(); bsa_map = {}
    for q in rows(base / 'questions/bsa_six_groups.jsonl'):
        if q['condition'] == 'sequence_only':
            seqs = json.loads(q['prompt'].split('Data follows.\n')[1])['sequences']
            groups = {family(''.join(aa[a] for a in seq)) for seq in seqs}
            assert len(groups) == 1
            bsa_groups.update(groups); bsa_map[q['question_id']] = next(iter(groups))
    bsa_groups.update(r['family'] for r in primary if r['panel'] == 'BSA')
    coverage['BSA_matched'] = dict(questions=7, families=len(bsa_groups), new_confirmation_families=1)
    assert len(bsa_groups) == 5
    function_map = {r['question']: r['family'] for r in func_rows}
    for r in selected:
        if r['panel'] in ('interface_angle', 'interface_count'): qfamilies[r['question']] = r['family']
        elif r['panel'] == 'BSA': bsa_map[r['question']] = r['family']
    pooled = []
    for panel, datasets, family_map in [
        ('functional', ('functional', 'functional_extension'), function_map),
        ('BSA', ('bsa_six_groups', 'bsa_extension'), bsa_map),
        ('interface_angle', ('composition', 'composition_extension', 'composition_confirmation'), qfamilies),
        ('interface_count', ('composition', 'composition_extension', 'composition_confirmation'), qfamilies)]:
        buckets = defaultdict(list)
        for dataset in datasets:
            for r in scores[dataset]:
                t = r['request']
                if panel.startswith('interface_') and t['task'] != panel: continue
                group = family_map[t['question_id']]
                for subset in (('all', 'E6_clear') if panel == 'functional' else ('all',)):
                    if subset == 'E6_clear' and not no_e6(group): continue
                    buckets[r['model'], t['condition'], subset].append((group, bool(r['score']['complete_correct'])))
        for (model, condition, subset), part in sorted(buckets.items()):
            by_group = defaultdict(list)
            for group, good in part: by_group[group].append(good)
            values = np.array([np.mean(v) for v in by_group.values()])
            ci = None
            if len(values) >= 8:
                rng = np.random.default_rng(20261209)
                ci = np.quantile(values[rng.integers(0, len(values), (10000, len(values)))].mean(axis=1), [.025, .975]).tolist()
            pooled.append(dict(panel=panel, model=model, condition=condition, subset=subset,
                correct=sum(good for _, good in part), n=len(part), families=len(values),
                family_macro=float(values.mean()), family_bootstrap_ci95=ci))
    class_coverage = {label: len({r['family'] for r in selected if r['panel'] == 'functional' and
        r['condition'] == 'paired' and r['request']['change_stratum'] == label}) for label in ('increased', 'decreased', 'stable')}
    assert class_coverage == dict(increased=0, decreased=1, stable=2)
    primary_by = {(r['panel'], r['model'], r['family']): r for r in primary}
    contrasts = []
    models = sorted({r['model'] for r in primary if r['panel'] == 'functional'})
    for a, b in combinations(models, 2):
        groups = sorted({r['family'] for r in primary if r['panel'] == 'functional'})
        diff = np.array([int(primary_by['functional', b, g]['correct']) - int(primary_by['functional', a, g]['correct']) for g in groups])
        rng = np.random.default_rng(20261209)
        boot = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
        ci = np.quantile(boot, [.025, .975]).tolist()
        contrasts.append(dict(model_A=a, model_B=b, difference_B_minus_A=float(diff.mean()), families=len(diff),
            family_bootstrap_ci95=ci, observed_full_width=ci[1]-ci[0], bootstrap_degenerate=len(set(diff)) == 1,
            planned_full_width=.30, planned_families=171, missing_families=171-len(diff)))
    result = dict(date='2026-12-09', native_provenance=provenance, source_graph_sha256=source['joint_graph']['sha256'],
        coverage=coverage, functional_confirmation_classes=class_coverage,
        new_condition_results=tables, pooled_same_configuration=pooled, confirmation_primary_rows=primary,
        confirmation_precision=precision, primary_model_contrasts=contrasts,
        diagnostic_composition=dict(systems=2, families=1, e6_exposed=True, confirmation_families=0))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'family_extension_metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return dict(status='passed', raw_answers=222, coverage=coverage, primary_endpoints=len(precision))
