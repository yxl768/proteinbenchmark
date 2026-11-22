"""Paired Qwen scores and exact Prot2Chat output comparisons on frozen heldout requests."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from conformation_grounding.cpu_paper_progress_20261031 import FORMAL, NAME, PLAN
from conformation_grounding.evaluate import score
from conformation_grounding.extension_runner_20261027 import verify
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.paper_protocol import digest_text, unique, verify_plan
from conformation_grounding.run import extract_json
from evaluation.contact_change_diagnostic import describe_change, state_values
from evaluation.offline_representation import block_means, freeze_files, require, verify_files
from evaluation.score_heldout_representations_20261106 import bootstrap


RECOVERED = ROOT / 'review/missing_runs_20261107'
DEFAULT = ROOT / 'experiments/local_followup_20261107/matched_qa'
REPS = ROOT / 'experiments/heldout_representations_20261106'
MODELS = ('9B', '27B')
NATIVE = ('native_structure', 'native_replaced', 'native_se3', 'sequence_only')


def read_run(directory, selected_ids, expected_digest, digest_field='plan_lock_sha256'):
    config = load(directory / 'run_config.json')
    done = load(directory / 'completion.json')
    require(done['completed'] and done['config_sha256'] == sha256(directory/'run_config.json') and
            done['responses_sha256'] == sha256(directory/'responses.jsonl') and config['pool'] == 'main_heldout' and
            config[digest_field] == expected_digest, 'Run provenance differs: '+directory.name)
    rows = unique(read_jsonl(directory / 'responses.jsonl'), 'request_id')
    ids = config['selected_request_ids']
    require(len(rows) == len(ids) == done['attempt_records'] and set(rows) == set(selected_ids) == set(ids), 'Wrong request set')
    return rows, done['responses_sha256']


def matched_qwen(output, plan_digest):
    packet = ROOT / 'deliverables/strong_evaluation_20261027'
    spec, requests = verify(packet)
    tag = 'qwen35_27b_heldout_diagnostic'
    ids = set(spec['runs'][tag]['request_ids'])
    targets = unique([t for t in read_jsonl(PLAN/'contact_targets_evaluator_only.jsonl') if t['pool'] == 'main_heldout' and t['condition'] == 'coordinates'], 'request_id')
    raw, hashes = {}, {}
    raw['9B'], hashes['9B'] = read_run(FORMAL/'runs'/NAME, targets, plan_digest)
    raw['27B'], hashes['27B'] = read_run(RECOVERED/'strong_heldout/runs'/tag, ids, plan_digest)
    verify_files(REPS, 'inputs.lock.json')
    routing = unique(read_jsonl(REPS/'heldout_inputs.jsonl'), 'request_id')
    require(ids <= set(raw['9B']) and set(targets) == set(routing), 'Frozen overlap missing')
    tolerance = load(PLAN/'protocol.json')['evidence_tolerance_angstrom']
    core = {}
    with (PLAN/'contact_requests.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            r = json.loads(line)
            if r['request_id'] in ids:
                core[r['request_id']] = r
    require(core == {i: requests[i] for i in ids}, 'Diagnostic request differs from full-cohort request')
    grouped = defaultdict(dict)
    disagreements = []
    for rid in sorted(ids):
        r, t = requests[rid], targets[rid]
        require(r['prompt_sha256'] == routing[rid]['prompt_sha256'] and (r['question_id'], r['state']) == (t['question_id'], t['state']), 'Request identity mismatch')
        item = {'request_id': rid, 'target': t['answer'], 'distance_Angstrom': t['distance_angstrom'], 'query_atoms': t['atom_pair']}
        for model in MODELS:
            response = raw[model][rid]
            truth, distance, answer = state_values(r, t, response)
            s = score(response['prediction'], t, tolerance)
            item[model] = dict(answer=answer, reported_distance=distance, correct=s['correct'], evidence_correct=s['evidence_correct'],
                               abstain=s['abstain'], format_failure=s['technical_failure'], output_tokens=response['usage']['output_tokens'])
        group = grouped[r['question_id']]
        require(r['state'] not in group, 'Duplicate paired state')
        group[r['state']] = item
    rows = []
    for q, states in sorted(grouped.items()):
        a, b = states['A'], states['B']
        meta = routing[a['request_id']]
        require(routing[b['request_id']]['block_id'] == meta['block_id'] and routing[b['request_id']]['pair_id'] == meta['pair_id'], 'Broken pair')
        change = {('contact','contact'):'retained', ('no_contact','no_contact'):'absent', ('no_contact','contact'):'gained', ('contact','no_contact'):'lost'}[a['target'], b['target']]
        row = dict(question_id=q, pair_id=meta['pair_id'], block_id=meta['block_id'], change=change, states=states)
        for model in MODELS:
            row[model] = {key: a[model][key] and b[model][key] for key in ('correct', 'evidence_correct')}
            if change in ('gained', 'lost'):
                row[model]['distance_diagnostic'] = describe_change(*[(s['distance_Angstrom'], s[model]['reported_distance'], s[model]['answer']) for s in (a, b)])
        rows.append(row)
        if row['9B']['correct'] != row['27B']['correct']:
            disagreements.append(dict(question_id=q, pair_id=meta['pair_id'], change=change,
                states={s: dict(target=i['target'], distance_Angstrom=i['distance_Angstrom'], query_atoms=i['query_atoms'],
                                query_coordinates=routing[i['request_id']]['query_coordinates'], request_id=i['request_id'],
                                raw_responses={m:raw[m][i['request_id']]['raw_response'] for m in MODELS}) for s,i in states.items()},
                human_review=None))
    out, units = {}, []
    for subset, selection in [('all', rows), ('changed', [r for r in rows if r['change'] in ('gained','lost')]),
                              ('stable', [r for r in rows if r['change'] in ('retained','absent')])]:
        stats = {m:{} for m in MODELS}
        delta = {}
        for field in ('correct', 'evidence_correct'):
            blocks = {}
            for model in MODELS:
                block_rows = [dict(r, correct=r[model][field]) for r in selection]
                blocks[model] = block_means(block_rows)
                stats[model][field] = dict(**bootstrap(list(blocks[model].values())), count=sum(r['correct'] for r in block_rows))
                if field == 'correct':
                    for k, v in blocks[model].items():
                        units.append(dict(level='block', subset=subset, model=model, block_id=k, pair_acc=v))
                    for pid in sorted({r['pair_id'] for r in block_rows}):
                        local = [r for r in block_rows if r['pair_id'] == pid]
                        units.append(dict(level='conformation_pair', subset=subset, model=model, pair_id=pid,
                                          block_id=local[0]['block_id'], questions=len(local), pair_acc=sum(r['correct'] for r in local)/len(local)))
            require(blocks['9B'].keys() == blocks['27B'].keys(), 'Unpaired statistical blocks')
            delta[field] = bootstrap([blocks['27B'][k]-v for k,v in blocks['9B'].items()])
        margins = Counter((r['9B']['correct'],r['27B']['correct']) for r in selection)
        out[subset] = dict(questions=len(selection), models=stats, delta_27b_minus_9b=delta,
            both=margins[True,True], only_9B=margins[True,False], only_27B=margins[False,True], neither=margins[False,False])
    official = load(RECOVERED/'strong_heldout/scored'/tag/'metrics.json')['results']['contact/coordinates']
    require(abs(out['all']['models']['27B']['correct']['mean']-official['pair_acc_macro_group']) < 1e-12, '27B official score mismatch')
    changed = [r for r in rows if r['change'] in ('gained','lost')]
    change_evidence = {m:{key:sum(r[m]['distance_diagnostic'][key] for r in changed) for key in ('direction_correct','threshold_pair_correct','label_pair_correct')} for m in MODELS}
    write_jsonl(output/'matched_questions_private.jsonl', rows)
    write_jsonl(output/'pair_and_group_scores.jsonl', units)
    write_jsonl(output/'disagreements_for_review_private.jsonl', disagreements)
    return dict(scope='Exact same frozen model-visible text, geometry, query atoms, state and evaluator target in both checkpoints.',
                requests_per_model=len(ids), pairs=len({r['pair_id'] for r in rows}), blocks=len({r['block_id'] for r in rows}),
                scores=out, changed_distance_counts=change_evidence, raw_sha256=hashes, human_reviews=0,
                disagreement_cases=len(disagreements), bootstrap='5000 paired resamples of full-pool conservative blocks, seed 20261106; conditional on fixed archived predictions.')


def native_text(output, plan_digest):
    packet = ROOT/'deliverables/native_evaluation_20261027'
    spec, requests = verify(packet)
    require(spec['source_plan_sha256'] == plan_digest, 'Native packet was prepared for a different plan')
    packet_digest = sha256(packet/'packet.lock.json')
    grouped = defaultdict(dict)
    hashes, conditions = {}, defaultdict(list)
    for tag, declared in spec['runs'].items():
        if declared['pool'] != 'main_heldout':
            continue
        responses, hashes[tag] = read_run(RECOVERED/'native_heldout/runs'/tag, declared['request_ids'], packet_digest, 'packet_sha256')
        for rid, res in responses.items():
            r = requests[rid]
            c, state = r['condition'], r['state']
            require(digest_text(r['prompt']) == r['prompt_sha256'] == res['prompt_sha256'] and bool(res['raw_response'].strip()), 'Bad native response')
            try:
                extract_json(res['raw_response'])
            except json.JSONDecodeError:
                require(res['error']['type'] == 'JSONDecodeError' and res['prediction'] is None, 'Unexpected parser decision')
            else:
                raise ValueError('Archived format-failure claim differs')
            usage, transport = res['usage'], r['transport']
            if c == 'sequence_only':
                require(not transport and usage['structure_tokens'] == 0, 'Sequence condition received a structure')
            else:
                require(usage['encoder_input_sha256'] == transport['pdb_sha256'] and usage['structure_tokens'] > 0, 'Wrong structure input')
            item = dict(request_id=rid, pair_id=r['pair_id'], prompt=r['prompt_sha256'], input=transport['pdb_sha256'] if transport else None,
                        features=usage.get('encoder_feature_sha256'), text=hashlib.sha256(res['raw_response'].encode('utf8')).hexdigest(), tokens=usage['output_tokens'])
            unit = grouped[r['question_id']]
            require((c,state) not in unit, 'Duplicated native state')
            unit[c,state] = item
            conditions[c].append(item)
    comparisons = defaultdict(list)
    for q, g in sorted(grouped.items()):
        require(set(g) == {(c,s) for c in NATIVE for s in ('A', 'B')}, 'Native question is incomplete')
        def compare(name, left, right):
            a, b = g[left], g[right]
            require(a['pair_id'] == b['pair_id'], 'Cross-protein comparison')
            comparisons[name].append(dict(question_id=q, pair_id=a['pair_id'], left=a['request_id'], right=b['request_id'],
                 identical_prompt=a['prompt'] == b['prompt'], identical_input=a['input'] == b['input'],
                 identical_feature_hash=(a['features'] == b['features']) if a['features'] and b['features'] else None,
                 identical_text=a['text'] == b['text']))
        for c in NATIVE:
            require(g[c,'A']['prompt'] == g[c,'B']['prompt'], 'Prompt leaks A/B identity')
            compare(c+'_A_vs_B', (c,'A'), (c,'B'))
        for state, other in [('A','B'),('B','A')]:
            ref = g['native_structure',state]
            require(ref['input'] != g['native_structure',other]['input'] and ref['input'] != g['native_se3',state]['input'] and
                    ref['input'] == g['native_replaced',other]['input'] and ref['prompt'] == g['native_se3',state]['prompt'] == g['native_replaced',other]['prompt'], 'Intervention routing mismatch')
            for label, right in [('same_state_replacement',('native_replaced',state)), ('same_state_SE3',('native_se3',state)),
                                 ('replacement_replay_of_same_physical_input',('native_replaced',other)), ('remove_structure_and_change_to_sequence_prompt',('sequence_only',state))]:
                compare(label, ('native_structure',state), right)
    summary = {key:dict(comparisons=len(items), identical_text=sum(r['identical_text'] for r in items),
                        identical_input=sum(r['identical_input'] for r in items), identical_prompt=sum(r['identical_prompt'] for r in items),
                        identical_feature_hash=sum(r['identical_feature_hash'] is True for r in items), comparable_feature_hashes=sum(r['identical_feature_hash'] is not None for r in items))
               for key, items in comparisons.items()}
    write_jsonl(output/'native_text_pairs_private.jsonl', [dict(contrast=k, **r) for k,v in comparisons.items() for r in v])
    return dict(questions=len(grouped), pairs=len({r['pair_id'] for r in conditions['native_structure']}), raw_sha256=hashes,
                conditions={k:dict(responses=len(v), unique_texts=len({r['text'] for r in v}), most_common_text_count=Counter(r['text'] for r in v).most_common(1)[0][1],
                              at_512_tokens=sum(r['tokens'] == 512 for r in v), median_output_tokens=median(r['tokens'] for r in v)) for k,v in conditions.items()},
                comparisons=summary, metric='Exact unmodified UTF-8 output equality. Byte-level feature hashes describe identity only. No semantic rescoring or replacement of the frozen JSON score.')


def run(output):
    verify_plan(PLAN)
    plan_digest = sha256(PLAN/'experiment.lock.json')
    if (output/'results.lock.json').exists():
        verify_files(output)
        return
    spec = dict(post_hoc=True, plan_sha256=plan_digest, code_sha256=sha256(__file__),
         qwen='All questions in the 27B frozen diagnostic, matched against the 9B full run by exact request and prompt bytes. Paired 27B minus 9B group bootstrap; no tuning.',
         prot2chat='All native-eligible questions. A/B exact raw text equality, same-state SE3/replacement and exact input replay. Retain every invalid answer.',
         review='All matched Qwen PairAcc disagreements, no human review performed.')
    if (output/'protocol.json').exists():
        require(load(output/'protocol.json') == spec, 'Changed paired-analysis protocol')
    else:
        dump(output/'protocol.json', spec)
    qwen = matched_qwen(output, plan_digest)
    prot = native_text(output, plan_digest)
    dump(output/'summary.json', dict(matched_qwen=qwen, prot2chat=prot, new_model_calls=0, GPU_hours=0, upload_bytes=0, paid_API_calls=0))
    freeze_files(output, [p.name for p in output.iterdir() if p.is_file()], 'results.lock.json')
    print('Matched questions:', qwen['scores']['all']['questions'], 'Native questions:', prot['questions'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    run(parser.parse_args().output)
