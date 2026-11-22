"""Describe matched pocket effects across seeds and independent families as data arrive."""
from collections import defaultdict
from statistics import mean, stdev

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256


OUT=ROOT/'review/strict_transfer_20261121'
EXP=ROOT/'experiments/strict_transfer_20261121'


def run():
    receipt=load(OUT/'latest_verified.json')
    path=ROOT/receipt['scored_rows']
    assert sha256(path)==receipt['rows_sha256']
    protocol=load(EXP/'protocol.json');requests=read_jsonl(EXP/'requests.jsonl')
    assert sha256(EXP/'requests.jsonl')==protocol['files']['requests.jsonl']
    runs={r['id'] for r in protocol['checkpoints']}
    arms=defaultdict(dict)
    for run_name in sorted(runs-{'base'}):
        arm,seed=run_name.rsplit('_',1);arms[arm][int(seed)]=run_name
    assert len(arms)==4 and all(set(seeds)=={7,17,27} for seeds in arms.values())
    scores={(r['run'],r['request_id']):int(r['complete_answer_correct']) for r in read_jsonl(path) if r['run'] in runs}
    assert len(scores)==receipt['verified_greedy']
    results={}
    for condition in sorted({q['condition'] for q in requests}):
        questions=[q for q in requests if q['condition']==condition]
        groups=sorted({q['group'] for q in questions})
        assert len(questions)==4 and len(groups)==3
        units={}
        for arm,training in arms.items():
            eligible={}
            for seed,run_name in sorted(training.items()):
                if any((key,q['request_id']) not in scores for q in questions for key in ('base',run_name)):continue
                per_family={}
                for fam in groups:
                    ids=[q['request_id'] for q in questions if q['group']==fam]
                    base=mean(scores['base',i] for i in ids);trained=mean(scores[run_name,i] for i in ids)
                    per_family[fam]=dict(n=len(ids),base=base,trained=trained,change=trained-base)
                eligible[seed]=dict(families=per_family,macro=mean(v['trained'] for v in per_family.values()),
                    paired_change=mean(v['change'] for v in per_family.values()))
            summary=dict(complete_seeds=list(eligible),per_seed=eligible)
            if len(eligible)==3:
                rates=[v['macro'] for v in eligible.values()];delta=[v['paired_change'] for v in eligible.values()]
                summary.update(three_seed_family_macro=mean(rates),between_seed_SD=stdev(rates),
                    paired_family_macro_change=mean(delta),families=groups,physical_pairs=4,complete_comparisons=12)
            units[arm]=summary
        results[condition]=units
    output=dict(job=receipt['job'],input_archive=receipt['source_archive'],input_archive_sha256=receipt['archive_sha256'],
        scored_rows_sha256=receipt['rows_sha256'],scientific_units=dict(physical_pairs=4,independent_families=3),
        population_interval=None,conditions=results)
    dump(OUT/'training_arm_effects.json',output)
    return output


if __name__=='__main__':run()
