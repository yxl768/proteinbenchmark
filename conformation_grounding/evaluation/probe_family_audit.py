"""Reconcile frozen probe development/test identities with the latest family graph."""
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
from zipfile import ZipFile

import numpy as np
from frozen.pairs import metric


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def compute(base, output):
    base, output = Path(base), Path(output)
    files = dict(split='splits/contact_members.json', mapping='mapping/contact_states.json',
                 training='labels_private/evidence/heldout_representations_20261106/training_samples_private.jsonl',
                 test='labels_private/probes/evaluation_rows_private.jsonl',
                 inputs_lock='configs/evidence/heldout_representations_20261106/inputs.lock.json',
                 heads_lock='configs/evidence/heldout_representations_20261106/heads/heads.lock.json',
                 training_log='results/evidence/heldout_representations_20261106/heads/training.json',
                 protocol='configs/evidence/heldout_representations_20261106/protocol.json',
                 summary='results/probes/summary.json', predictions='results/probes/predictions.npz',
                 support='results/probes/support.npz')
    split, mapping = load(base/files['split']), load(base/files['mapping'])
    training, test = rows(base/files['training']), rows(base/files['test'])
    protocol, summary = load(base/files['protocol']), load(base/files['summary'])
    training_log, heads = load(base/files['training_log']), load(base/files['heads_lock'])
    inputs = load(base/files['inputs_lock'])
    assert digest(base/files['training']) == inputs['files']['training_samples_private.jsonl']
    assert digest(base/files['protocol']) == inputs['files']['protocol.json']
    assert digest(base/files['training_log']) == heads['files']['training.json']
    assert digest(base/files['inputs_lock']) == summary['input_lock_sha256'] == training_log['input_lock_sha256']
    assert digest(base/files['heads_lock']) == summary['heads_lock_sha256']
    for name, expected in heads['files'].items():
        if name.endswith('.npz'):
            assert digest(base/'baselines/probes/heads'/name) == expected
    assert training_log['heldout_examples_used'] == summary['heldout_examples_used_for_fitting_or_tuning'] == 0
    assert datetime.fromisoformat(training_log['completed_at_utc']) < datetime.fromisoformat(summary['completed_at_utc'])
    assert {r['pair_id'] for r in training} == set(split['main_development']['pair_id'])
    assert {r['pair_id'] for r in test} == set(split['main_heldout']['pair_id'])
    assert {r['pair_id'] for r in mapping} == set(split['main_heldout']['pair_id'])
    assert {r['sequence_group_id'] for r in mapping} == set(split['main_heldout']['sequence_group_id'])
    historical_overlap = {k: sorted(set(split['main_development'][k]) & set(split['main_heldout'][k]))
                          for k in split['main_development']}
    assert all(not values for values in historical_overlap.values())
    index = load(base/'data_manifest/completion_sources_20261210.json')
    assert digest(base/index['archive_path']) == index['archive_sha256']
    with ZipFile(base/index['archive_path']) as z:
        graph_bytes = z.read(index['joint_graph']['member'])
    assert sha256(graph_bytes).hexdigest() == index['joint_graph']['sha256']
    graph = json.loads(graph_bytes)['members']
    sequences = {k: set(v['sequence_group_id']) for k,v in split.items()}
    assert all(ss <= set(graph) for ss in sequences.values())
    families = {k: {graph[s]['group'] for s in ss} for k,ss in sequences.items()}
    overlap = families['main_development'] & families['main_heldout']
    family_sequences = defaultdict(lambda: defaultdict(list))
    for cohort, ss in sequences.items():
        for seq in sorted(ss):
            family_sequences[graph[seq]['group']][cohort].append(seq)
    pair_map = {r['pair_id']: r for r in mapping}
    question_rows = defaultdict(list)
    for i,r in enumerate(test): question_rows[r['question_id']].append(i)
    record = []
    pred, support = np.load(base/files['predictions']), np.load(base/files['support'])
    valid = np.logical_and.reduce([support[k] for k in support.files])
    for qid, ix in sorted(question_rows.items()):
        assert len(ix) == 2 and {test[i]['state'] for i in ix} == {'A','B'}
        q = test[ix[0]]; pair = pair_map[q['pair_id']]; seq = pair['sequence_group_id']
        family = graph[seq]['group']
        record.append(dict(question_id=qid, pair_id=q['pair_id'], sequence_sha256=seq,
                           historical_block=q['block_id'], historical_homology=q['homology_component_id'],
                           historical_dependency=q['dependency_group_id'], current_family=family,
                           development_connected=family in overlap, common_support=bool(valid[ix].all()),
                           change=q['change']))
    table = []
    for track in sorted({name.rsplit('_h',1)[0] for name in pred.files}):
        for capacity,names in [('linear',[track+'_h0_s7']),('MLP32_mean3',[track+'_h32_s'+str(s) for s in (7,17,27)])]:
            scored=[]
            for r in record:
                ix=question_rows[r['question_id']]
                correct=float(np.mean([all(int(pred[name][i]) == test[i]['target'] for i in ix) for name in names]))
                scored.append(dict(r,block_id=r['current_family'],correct=correct))
            panels = [('all_2006',scored),('common_support',[r for r in scored if r['common_support']]),
                      ('family_isolated',[r for r in scored if not r['development_connected']]),
                      ('family_isolated_common_support',[r for r in scored if not r['development_connected'] and r['common_support']])]
            for panel,population in panels:
                for subset,part in [('all',population),('changed',[r for r in population if r['change'] in ('gained','lost')]),
                                    ('stable',[r for r in population if r['change'] not in ('gained','lost')])]:
                    m=metric(part,'correct')
                    table.append(dict(track=track,capacity=capacity,panel=panel,subset=subset,questions=m['n'],
                                      pairs=m['pairs'],current_families=m['blocks'],micro=m['sum']/m['n'],
                                      family_macro=m['group_macro'],family_ci95=m['CI95'],
                                      bootstrap_degenerate=m['CI95'] is not None and m['CI95'][0]==m['CI95'][1]))
    excluded = [r for r in record if r['development_connected']]
    clear = [r for r in record if not r['development_connected']]
    result=dict(status='passed', split_counts={k:dict(pairs=len(split[k]['pair_id']),sequences=len(sequences[k]),
                current_families=len(families[k])) for k in split},historical_id_overlap=historical_overlap,
                overlapping_current_families=sorted(overlap),excluded_questions=len(excluded),
                excluded_pairs=len({r['pair_id'] for r in excluded}),family_isolated_questions=len(clear),
                family_isolated_pairs=len({r['pair_id'] for r in clear}),family_isolated_families=len({r['current_family'] for r in clear}),
                family_isolated_common_support_questions=sum(r['common_support'] for r in clear),
                overlapping_family_sequences={k:dict(family_sequences[k]) for k in sorted(overlap)},
                question_mapping=record,metrics=table,
                protocol_record=dict(training_questions=len({r['question_id'] for r in training}),
                                     heads=len(heads['files'])-1,heads_frozen_at_utc=training_log['completed_at_utc'],
                                     scores_completed_at_utc=summary['completed_at_utc'],
                                     heldout_examples_used_as_recorded=training_log['heldout_examples_used'],
                                     primary_readout=protocol['primary_readout']),
                method=dict(selection='Remove test questions in a current joint family containing any frozen development sequence; selection uses identities only.',
                            scoring='Frozen predictions and heads unchanged. Questions averaged within conformation pairs, then pairs within current families, then equal-family macro.',
                            seed_aggregation='MLP32 averages all three frozen seeds within each question.',
                            uncertainty='5000 current-family bootstrap resamples, seed 20261127; separately per panel and change class.',
                            support='all includes unsupported-as-incorrect frozen predictions; common support requires all tracks and both states.',
                            historical_record='Head hashes, input membership and recorded freeze order are verified; this audit does not reconstruct undocumented decisions.'),
                source_hashes={v:digest(base/v) for v in files.values()},
                graph=dict(archive=index['archive_path'],archive_sha256=index['archive_sha256'],**index['joint_graph']))
    output.mkdir(parents=True,exist_ok=True)
    (output/'probe_family_audit.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
    with (output/'probe_family_scores.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    return {k:result[k] for k in ('status','overlapping_current_families','excluded_questions','excluded_pairs',
                                  'family_isolated_questions','family_isolated_pairs','family_isolated_families',
                                  'family_isolated_common_support_questions')}


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--output',type=Path,required=True);args=cli.parse_args()
    print(json.dumps(compute(Path(__file__).resolve().parents[1],args.output)))
