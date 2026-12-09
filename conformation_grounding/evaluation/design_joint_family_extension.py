"""Reconcile pilot units with the complete source and partner union graph."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import argparse
import json

from design_family_extension import wilson, required_n

BASE = Path(__file__).resolve().parents[1]
AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(), 'ARNDCQEGHILKMFPSTWYV'))


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=BASE / 'configs/independent_families_20261209/joint_sample_size.json')
    args = cli.parse_args()
    index = load(BASE / 'data_manifest/family_extension_20261209.json')
    archive = BASE / index['archive']['path']
    assert sha256(archive.read_bytes()).hexdigest() == index['archive']['sha256']
    with ZipFile(archive) as z:
        raw = z.read(index['joint_graph']['member'])
    assert sha256(raw).hexdigest() == index['joint_graph']['sha256']
    graph = json.loads(raw)['members']
    def group(sequences):
        values = {graph[sha256(s.encode()).hexdigest()]['group'] for s in sequences}
        assert len(values) == 1, values
        return next(iter(values))
    cases = {q['question_id']: q for q in load(BASE / 'labels_private/functional_source_cases.json')}
    bsa = {}
    for q in rows(BASE / 'questions/bsa_six_groups.jsonl'):
        if q['condition'] == 'sequence_only':
            p = json.loads(q['prompt'].split('Data follows.\n')[1])
            bsa[q['question_id']] = group([''.join(AA[a] for a in seq) for seq in p['sequences']])
    comp = {}
    for q in rows(BASE / 'questions/composition.jsonl'):
        if q.get('task') in ('interface_angle', 'interface_count') and q['condition'] == 'sequence':
            p = json.loads(q['prompt'].split('Input:\n')[1])
            comp[q['question_id']] = group(p['sequences'].values())
    pocket = {}
    for panel, feature in [('pocket_ppt', 'CATH:3.90.470.20'), ('pocket_prpp', 'CATH:3.40.50.2020')]:
        values = {v['group'] for v in graph.values() if feature in v['features']}
        assert len(values) == 1
        pocket[panel] = next(iter(values))
    old = load(BASE / 'configs/independent_families_20261209/sample_size.json')
    pilots = []
    for item in old['pilot_all_rows']:
        r = dict(item); panel = r['dataset']; question = r['question']
        r['previous_family'] = r['family']
        if panel == 'functional': r['family'] = group([cases[question]['sequence']])
        elif panel == 'bsa_six_groups': r['family'] = bsa[question]
        else: r['family'] = pocket[panel]
        r['panel'] = 'strict_pocket' if panel.startswith('pocket_') else panel
        pilots.append(r)
    previous_composition = load(BASE / 'configs/independent_families_20261209/composition_sample_size.json')
    for item in previous_composition['pilot_primary_rows']:
        pilots.append(dict(item, panel=item['task'], model=previous_composition['model'],
            question=item['question_id'], previous_family=item['family'], family=comp[item['question_id']]))
    grouped = defaultdict(list)
    for r in pilots: grouped[r['panel'], r['model'], r['family']].append(r)
    primary = [min(v, key=lambda r: sha256(r['question'].encode()).hexdigest()) for v in grouped.values()]
    by = defaultdict(list)
    for r in primary: by[r['panel'], r['model']].append(r)
    panels = []
    for (panel, model), part in sorted(by.items()):
        n = len(part); k = sum(r['correct'] for r in part)
        panels.append(dict(panel=panel, model=model, pilot_families=n, pilot_correct=k,
            pilot_ci95=wilson(k, n), planning_rate_envelope=[0, 1], primary_full_width=.20,
            required_families=required_n(.20)))
    result = dict(date='2026-12-09', graph_sha256=index['joint_graph']['sha256'],
        precision_targets_sha256=old['precision_targets_sha256'],
        method='Merge historical pilot rows by the complete joint graph, then keep the predeclared SHA256(question_id) primary within each model and endpoint. Fixed width and conservative planning envelope unchanged.',
        pilot_primary_rows=primary, panel_design=panels, confirmation_families=93,
        per_class_families=old['per_class_families'], paired_difference_planning_families=old['paired_difference_planning_families'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(panels, ensure_ascii=False))


if __name__ == '__main__':
    main()
