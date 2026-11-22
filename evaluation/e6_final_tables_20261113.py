"""Final-only, all-seed E6 tables and actual training-budget audit."""
import argparse
from collections import defaultdict
from pathlib import Path
import statistics
import numpy as np
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256
from cluster.e6_train_20261111 import ARMS
from evaluation.supplementary_metrics_20261113 import single_pairs

METRICS=('labels_correct','change_correct','distances_correct','witnesses_correct','complete_answer_correct')


def main(scored,output):
    report=load(scored/'summary.json');audit=load(scored/'training_audit.json')
    assert report['complete'] and set(report['complete_arms'])==set(ARMS)
    assert report['actual_optimizer_updates']==768 and report['actual_generations']==2912
    rows=read_jsonl(scored/'per_request.jsonl');runs=defaultdict(list)
    for row in rows:runs[row['run']].append(row)
    for name,rr in runs.items():
        assert len(rr)==224 and not any(r['missing'] for r in rr)
        runs[name]=rr+single_pairs(rr)
    budget={}
    for arm in ARMS:
        seeds={}
        for seed in ('7','17','27'):
            record=audit[arm]['seeds'][seed];assert record['complete']
            updates=record['training']['updates']
            examples=[e for u in updates for e in u['examples']]
            seeds[seed]=dict(updates=len(updates),independent_questions=len({e['question_id'] for e in examples}),
                actual_forward_examples=len(examples),input_tokens_processed=sum(e['tokens'] for e in examples),
                supervised_token_positions=sum(e['supervised'] for e in examples),
                optimizer_wall_seconds=sum(u['seconds'] for u in updates),
                initial_adapter_sha256=record['trained']['initial_adapter_sha256'],
                final_adapter_sha256=record['trained']['final_adapter_sha256'])
        budget[arm]=seeds
    tables=[]
    conditions=sorted({r['condition'] for r in runs['base']})
    for condition in conditions:
        base={r['question_id']:r for r in runs['base'] if r['condition']==condition}
        for arm in ARMS:
            seed_rows={seed:{r['question_id']:r for r in runs[arm+'/seed_'+seed] if r['condition']==condition} for seed in ('7','17','27')}
            assert all(rr.keys()==base.keys() for rr in seed_rows.values())
            for metric in METRICS:
                eligible=[qid for qid,b in base.items() if b.get(metric) is not None]
                if not eligible:continue
                base_groups=defaultdict(list);seed_groups={s:defaultdict(list) for s in seed_rows}
                for qid in eligible:
                    group=base[qid]['group'];base_groups[group].append(float(base[qid][metric]))
                    for seed,rr in seed_rows.items():
                        assert rr[qid]['group']==group
                        seed_groups[seed][group].append(float(rr[qid][metric]))
                groups=sorted(base_groups)
                base_values=np.array([np.mean(base_groups[g]) for g in groups])
                seed_values={s:np.array([np.mean(v[g]) for g in groups]) for s,v in seed_groups.items()}
                means={s:float(v.mean()) for s,v in seed_values.items()}
                averaged=np.mean(list(seed_values.values()),axis=0);delta=averaged-base_values
                ci=None
                if len(groups)>=8:
                    rng=np.random.default_rng(20261113)
                    boots=delta[rng.integers(0,len(groups),(5000,len(groups)))].mean(1)
                    ci=np.quantile(boots,[.025,.975]).tolist()
                tables.append(dict(arm=arm,condition=condition,metric=metric,questions=len(eligible),groups=len(groups),
                    base_group_macro=float(base_values.mean()),seed_group_macros=means,
                    three_seed_mean=float(averaged.mean()),between_seed_sample_sd=statistics.stdev(means.values()),
                    mean_adapted_minus_base=float(delta.mean()),paired_group_bootstrap_ci95=ci))
    result=dict(complete=True,source_summary_sha256=sha256(scored/'summary.json'),script_sha256=sha256(__file__),
        tables=tables,training_budget=budget,discarded_interrupted_updates=report.get('discarded_interrupted_updates',0),
        interval_scope='Bootstrap resamples original conservative groups, with the three predeclared training seeds fixed and averaged within each group. It is not a confidence interval over an unlimited population of training seeds. Between-seed sample SD is descriptive only.',
        budget_scope='Optimizer steps, question schedules and initializations are matched. Forward counts, supervised tokens and measured training time differ. Sum of update wall times excludes model loading and generation; it is not GPU-hours or total allocated CPU-hours.')
    dump(output/'summary.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scored',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.scored,a.output)
