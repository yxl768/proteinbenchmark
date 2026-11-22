"""Separate operational-family summaries; never overwrite sequence summaries."""
import argparse
from collections import defaultdict
from .evaluate import macro,bootstrap_ci
from .io import ROOT,dump,load,read_jsonl,sha256


def family_rows(rows):
    if any(not isinstance(r.get('family_component_id'),str) or not r['family_component_id'] for r in rows):
        raise ValueError('Family components missing; cannot pretend sequence groups are families')
    # Reuse the established bootstrap implementation on an explicitly relabelled
    # in-memory grouping key. Original records and sequence IDs are never edited.
    return [{**r,'sequence_group_id':r['family_component_id']} for r in rows]


def calculate(directory):
    config=load(directory/'run_config.json')
    if not config.get('request_set'):raise ValueError('Need a family-annotated request set')
    lock_path=ROOT/config['request_set'];lock=load(lock_path)
    if sha256(lock_path)!=config['request_set_sha256']:raise ValueError('Request-set lock changed')
    for prefix in ('source_dataset_lock','source_split_lock'):
        if lock.get(prefix+'_path') and sha256(ROOT/lock[prefix+'_path'])!=lock[prefix+'_sha256']:
            raise ValueError('Source lock changed: '+prefix)
    primary=load(directory/'metrics.json');scored=load(directory/'scored.json')
    if lock.get('evaluation_authorized') is False and primary['is_language_model']:
        raise ValueError('Candidate test not approved for language-model scoring')
    if [r['request_id'] for r in scored]!=config['selected_request_ids']:raise ValueError('Scored routing changed')
    if sha256(directory/'responses.jsonl')!=primary['responses_sha256']:raise ValueError('Response source changed')
    targets={r['request_id']:r for r in read_jsonl(ROOT/lock['targets_path'])}
    if sha256(ROOT/lock['targets_path'])!=lock['targets_sha256']:raise ValueError('Targets changed')
    if any(r.get('family_component_id')!=targets[r['request_id']].get('family_component_id') for r in scored):
        raise ValueError('Scoring family assignment mismatch')
    variants=defaultdict(list)
    for row in scored:variants[row['variant']].append(row)
    results={}
    for variant,original in variants.items():
        rows=family_rows(original)
        result={'requests':len(rows),'family_components':len({r['family_component_id'] for r in rows}),
            'accuracy_macro_family':macro(rows,'correct'),'accuracy_ci95_family':bootstrap_ci(rows,'correct'),
            'evidence_accuracy_macro_family':macro(rows,'evidence_correct')}
        if rows[0]['protocol']=='single':
            questions=defaultdict(dict)
            for row in rows:questions[row['question_id']][row['state']]=row
            pairs=[]
            for states in questions.values():
                sample=next(iter(states.values()))
                pairs.append({'sequence_group_id':sample['family_component_id'],
                    'correct':set(states)=={'A','B'} and all(r['correct'] for r in states.values()),
                    'evidence_correct':set(states)=={'A','B'} and all(r['evidence_correct'] for r in states.values())})
            result.update(paired_questions=len(pairs),pair_acc_macro_family=macro(pairs,'correct'),
                pair_ci95_family=bootstrap_ci(pairs,'correct'),evidence_pair_acc_macro_family=macro(pairs,'evidence_correct'))
        else:result['triplet_acc_macro_family']=result['accuracy_macro_family']
        results[variant]=result
    summary={'run_name':config['name'],'is_language_model':primary['is_language_model'],
        'statistical_unit':'equal-weight operational homology/Pfam family components; not proof of zero remote homology',
        'bootstrap':'2000 family-cluster draws for each metric, seed 20261008; no between-model comparison or formal-test approval implied',
        'release_status':lock.get('status'),'source_scored_sha256':sha256(directory/'scored.json'),
        'source_request_set_sha256':sha256(lock_path),'metrics':results,
        'primary_sequence_metrics_preserved':True,'QA_only':not primary['is_language_model']}
    dump(directory/'metrics_family.json',summary)
    print(config['name'],[(k,v['family_components'],v['accuracy_macro_family']) for k,v in results.items()])
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    calculate(ROOT/'runs/pilot_v1'/args.run)

if __name__=='__main__':main()
