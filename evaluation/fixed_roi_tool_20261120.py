"""Prompt-only deterministic control for the frozen continuous pocket questions.

This is a fixed program, not an LLM or an agent.  Generation never opens gold,
raw structures, earlier geometry outputs, or the original geometry functions.
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
NAME = 'fixed_roi_tool_20261120'
EXP = ROOT / 'experiments' / NAME
OUT = ROOT / 'review' / NAME
SOURCE = ROOT / 'experiments/fixed_roi_blind_qa_20261119'
FIELDS = ['aperture_A', 'aperture_B', 'delta_aperture', 'volume_A',
          'volume_B', 'delta_volume', 'reachable_A', 'reachable_B']
RADII = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines()]


def save(path, obj, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        assert load(path) == obj, 'Frozen artifact differs: ' + str(path)
        return
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def freeze():
    verifier = ROOT / 'evaluation/score_followup_20261119.py'
    helper = ROOT / 'evaluation/score_native_positive_20261119.py'
    llm_plan = load(SOURCE / 'scoring_plan.json')
    assert sha(verifier) == llm_plan['scorer_sha256']
    assert sha(helper) == llm_plan['strict_parse_helper_sha256']
    requests = rows(SOURCE / 'requests.jsonl')
    assert len(requests) == 36 and len({r['question_id'] for r in requests}) == 6
    protocol = dict(
        kind='Deterministic fixed-flow geometry program, not LLM inference or an agent',
        original_MD_sha256=sha(ROOT / '同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        implementation_sha256=sha(__file__), requests_sha256=sha(SOURCE / 'requests.jsonl'),
        source_protocol_sha256=sha(SOURCE / 'protocol.json'),
        private_gold_sha256=llm_plan['private_gold_sha256'],
        frozen_llm_verifier_sha256=sha(verifier), strict_json_helper_sha256=sha(helper),
        questions=6, independent_families=6, requests=36,
        conditions=load(SOURCE / 'protocol.json')['conditions'],
        inputs='Exactly the36frozen prompt strings and metadata; no raw-coordinate or geometry-label file is opened during generation. Every atom row is retained. Facts are used only when explicitly supplied; sequence-only geometry returns null.',
        calculation='Independent prompt parser, rigid least-squares local-anchor fit, per-element nearest-atom distances for the full voxel mask, and six-neighbour connected-component labelling. Same6A sphere/0.5A lattice/1.4A probe, radii, conservative half-diagonal inflation, exterior connectivity, query rounding andB-minus-A convention as stated in each prompt.',
        missing='Do not infer geometry from identical sequences. MissingBfacts retain availableAmeasurements and null everyB-dependent field.',
        scoring='Apply the exact strict JSON parser and numeric/type/tolerance AST from the already frozen LLM verifier, without editing the original files. Complete correctness needs all eight fields. Each condition has denominator6;36requests are not36independent proteins.',
        freeze_timing='Before this fixed program generates any answer or reads the private gold. Source-derived facts already exist inside the frozen prompts; selection is not changed.',
        language_model_calls=0, training_updates=0, new_strict_opening_positives=0,
        original_model_scores_changed=False)
    save(EXP / 'protocol.json', protocol, immutable=True)
    print('FIXED_TOOL_PROTOCOL_FROZEN', flush=True)


def verify():
    p = load(EXP / 'protocol.json')
    assert sha(__file__) == p['implementation_sha256']
    assert sha(SOURCE / 'requests.jsonl') == p['requests_sha256']
    assert sha(SOURCE / 'protocol.json') == p['source_protocol_sha256']
    return p


def parse_atoms(prompt):
    import numpy as np
    body = prompt.split('Complete deposited target-chain polymer heavy atoms in each state.\n', 1)[1]
    lines = body.splitlines()
    meta = json.loads(lines[0])
    assert lines[1].startswith('Query_locations_milliangstrom=')
    query = np.asarray(json.loads(lines[1].split('=', 1)[1]), dtype=float) / 1000
    states = {}
    i = 2
    while i < len(lines):
        label = lines[i].removeprefix('STATE ')
        assert label in ('A', 'B') and label not in states
        assert lines[i + 1].startswith('Sequence=')
        sequence = lines[i + 1].split('=', 1)[1]
        assert lines[i + 2].startswith('CA_rows=') and lines[i + 3] == 'Atoms:'
        ca_rows = {int(k): v for k, v in json.loads(lines[i + 2].split('=', 1)[1]).items()}
        atom_rows = []
        i += 4
        while i < len(lines) and not lines[i].startswith('STATE '):
            element, x, y, z = lines[i].split()
            assert element in RADII
            atom_rows.append((element, [int(x), int(y), int(z)]))
            i += 1
        xyz = np.asarray([a[1] for a in atom_rows], dtype=float) / 1000
        assert len(xyz) > 0 and all(1 <= v <= len(xyz) for v in ca_rows.values())
        assert all(1 <= k <= len(sequence) for k in ca_rows)
        states[label] = dict(xyz=xyz, elements=np.asarray([a[0] for a in atom_rows]),
                             ca={k: xyz[v - 1] for k, v in ca_rows.items()}, sequence=sequence)
    assert set(states) == {'A', 'B'} and states['A']['sequence'] == states['B']['sequence']
    return meta, query, states


def grid_metrics(xyz, elements, query):
    import numpy as np
    from scipy.ndimage import generate_binary_structure, label
    from scipy.spatial import cKDTree
    spacing, probe, radius = .5, 1.4, 6.
    center = query.mean(axis=0)
    margin = max(7., max(RADII[e] for e in elements) + probe + 2 * math.sqrt(3) * spacing)
    bound = np.vstack((xyz, query, center - radius, center + radius))
    lower = np.floor((bound.min(axis=0) - center - margin) / spacing).astype(int)
    upper = np.ceil((bound.max(axis=0) - center + margin) / spacing).astype(int)
    shape = tuple((upper - lower + 1).tolist())
    origin = center + lower * spacing
    count = math.prod(shape)
    free = np.ones(count, dtype=bool)
    inside = np.zeros(count, dtype=bool)
    trees = [(RADII[e] + probe + math.sqrt(3) * spacing / 2,
              cKDTree(xyz[elements == e])) for e in sorted(set(elements))]
    for start in range(0, count, 65536):
        stop = min(count, start + 65536)
        indices = np.column_stack(np.unravel_index(np.arange(start, stop), shape))
        points = origin + indices * spacing
        inside[start:stop] = np.square(points - center).sum(axis=1) <= radius ** 2
        for exclusion, tree in trees:
            distance = tree.query(points, workers=1)[0]
            free[start:stop] &= distance >= exclusion
    free = free.reshape(shape)
    # The declared margin puts every bounding face outside every inflated atom.
    assert all(np.all(np.take(free, side, axis=axis)) for axis in range(3) for side in (0, -1))
    components, component_count = label(free, structure=generate_binary_structure(3, 1))
    outside = int(components[0, 0, 0])
    assert outside != 0
    exterior = components == outside
    target_index = np.rint((query - origin) / spacing).astype(int)
    assert np.all(target_index >= 0) and np.all(target_index < np.asarray(shape))
    reachable = int(exterior[tuple(target_index.T)].sum())
    volume = float(np.count_nonzero(exterior.ravel() & inside) * spacing ** 3)
    return volume, reachable, dict(shape=shape, voxel_count=count, free_components=int(component_count))


def answer(request):
    import numpy as np
    prompt, condition = request['prompt'], request['condition']
    result = {k: None for k in FIELDS}
    detail = {}
    if condition == 'sequence':
        assert 'Only full amino acid sequences are available.' in prompt
        return result, dict(source='sequence_only_no_geometry')
    if condition in ('facts', 'swapped_facts', 'missing_B_facts'):
        line, = [s for s in prompt.splitlines() if s.startswith('Primary=')]
        facts = json.loads(line.split('=', 1)[1])
        assert set(facts) == ({'A'} if condition == 'missing_B_facts' else {'A', 'B'})
        for state, values in facts.items():
            for metric in ('aperture', 'volume', 'reachable'):
                result[metric + '_' + state] = values[metric]
        detail['source'] = 'explicit_input_facts'
    else:
        assert condition in ('full_atoms', 'se3_full_atoms')
        meta, query, states = parse_atoms(prompt)
        reference = meta['site_reference']
        positions = meta['local_anchor_CA_positions']
        ref = np.asarray([states[reference]['ca'][p] for p in positions])
        detail = dict(source='complete_prompt_atom_tables', states={})
        for state, data in states.items():
            patches = [np.asarray([data['ca'][p] for p in patch]).mean(axis=0) for patch in meta['patches']]
            result['aperture_' + state] = float(np.linalg.norm(patches[0] - patches[1]))
            xyz = data['xyz']
            if state != reference:
                moving = np.asarray([data['ca'][p] for p in positions])
                a, b = moving - moving.mean(axis=0), ref - ref.mean(axis=0)
                u, _, vt = np.linalg.svd(a.T @ b)
                flip = np.eye(3)
                flip[-1, -1] = np.linalg.det(u @ vt)
                rotation = u @ flip @ vt
                translation = ref.mean(axis=0) - moving.mean(axis=0) @ rotation
                xyz = xyz @ rotation + translation
            volume, reachable, diagnostic = grid_metrics(xyz, data['elements'], query)
            result['volume_' + state], result['reachable_' + state] = volume, reachable
            detail['states'][state] = dict(atoms=len(xyz), reconstructed_atoms=0, cropped_atoms=0, **diagnostic)
    for metric in ('aperture', 'volume'):
        a, b = result[metric + '_A'], result[metric + '_B']
        result['delta_' + metric] = None if a is None or b is None else b - a
    for key, value in result.items():
        if value is not None and not key.startswith('reachable'):
            result[key] = round(float(value), 3)
    return result, detail


def run():
    protocol = verify()
    assert not (OUT / 'answers.jsonl').exists(), 'Do not overwrite a frozen baseline run'
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    import numpy as np
    import scipy
    wall, cpu = time.monotonic(), time.process_time()
    outputs = []
    for request in rows(SOURCE / 'requests.jsonl'):
        assert hashlib.sha256(request['prompt'].encode()).hexdigest() == request['prompt_sha256']
        started = time.monotonic()
        obj, detail = answer(request)
        outputs.append({k: request[k] for k in request if k != 'prompt'} | dict(
            raw_response=json.dumps(obj, separators=(',', ':'), allow_nan=False),
            calculation=detail, elapsed_seconds=time.monotonic() - started))
        print('FIXED_TOOL', len(outputs), '/', 36, request['condition'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'answers.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in outputs), encoding='utf-8')
    save(OUT / 'runtime.json', dict(complete=True, requests=len(outputs), protocol_sha256=sha(EXP / 'protocol.json'),
        implementation_sha256=sha(__file__), requests_sha256=protocol['requests_sha256'],
        answers_sha256=sha(OUT / 'answers.jsonl'), numpy=np.__version__, scipy=scipy.__version__,
        elapsed_seconds=time.monotonic() - wall, process_cpu_seconds=time.process_time() - cpu,
        language_model_calls=0, gpu_hours=0))


def frozen_criterion(protocol):
    helper = ROOT / 'evaluation/score_native_positive_20261119.py'
    verifier = ROOT / 'evaluation/score_followup_20261119.py'
    assert sha(helper) == protocol['strict_json_helper_sha256']
    assert sha(verifier) == protocol['frozen_llm_verifier_sha256']
    strict = next(n for n in ast.parse(helper.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'strict_json')
    roi = next(n for n in ast.parse(verifier.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'roi')
    loop = next(n for n in roi.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'q')
    start = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'obj')
    end = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'append')
    criterion = [n for n in loop.body[start:end] if not (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'expected_values')]
    function = ast.parse('def grade(raw, expected_values):\n    pass').body[0]
    function.body = copy.deepcopy(criterion) + ast.parse("return dict(json_valid=obj is not None, schema_valid=bool(schema), complete_correct=bool(schema and all(fields.values())), correct_fields=fields, parsed=obj)").body
    namespace = dict(json=json, math=math)
    module = ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(strict), function], type_ignores=[]))
    exec(compile(module, '<unchanged frozen numeric criterion AST>', 'exec'), namespace)
    ast_sha = hashlib.sha256(ast.dump(ast.Module(body=criterion, type_ignores=[]), include_attributes=False).encode()).hexdigest()
    return namespace['grade'], ast_sha


def score():
    protocol = verify()
    runtime = load(OUT / 'runtime.json')
    assert runtime['complete'] and runtime['answers_sha256'] == sha(OUT / 'answers.jsonl')
    assert sha(SOURCE / 'targets_private.jsonl') == protocol['private_gold_sha256']
    targets = {r['request_id']: r for r in rows(SOURCE / 'targets_private.jsonl')}
    grade, criterion_sha = frozen_criterion(protocol)
    answers = rows(OUT / 'answers.jsonl')
    assert {r['request_id'] for r in answers} == set(targets) and len(answers) == 36
    scored = [{k: r[k] for k in ('request_id', 'question_id', 'group', 'condition')} |
              grade(r['raw_response'], targets[r['request_id']]['expected']) for r in answers]
    counts = []
    for condition in protocol['conditions']:
        rr = [r for r in scored if r['condition'] == condition]
        assert len(rr) == 6
        counts.append(dict(condition=condition, n=6, **{k: sum(r[k] for r in rr) for k in ('json_valid', 'schema_valid', 'complete_correct')},
            component_correct={k: sum(r['correct_fields'][k] for r in rr) for k in FIELDS}))
    summary = dict(complete=True, requests=36, questions=6, independent_families=6,
        complete_correct=sum(r['complete_correct'] for r in scored), by_condition=counts,
        criterion_extracted_verbatim_from_frozen_llm_verifier=True, criterion_AST_sha256=criterion_sha,
        scorer_implementation_sha256=sha(__file__), answers_sha256=sha(OUT / 'answers.jsonl'),
        baseline='fixed deterministic program', language_model_calls=0, agent_calls=0,
        new_strict_opening_positives=0, original_LLM_scores_changed=False, runtime=runtime)
    (OUT / 'per_request.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in scored), encoding='utf-8')
    save(OUT / 'scored_summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['freeze', 'run', 'score'])
    args = parser.parse_args()
    {'freeze': freeze, 'run': run, 'score': score}[args.step]()
