"""Paired control consistency is separate from correctness; constant wrong answers can agree."""
import argparse
import copy
import re
from pathlib import Path
from collections import defaultdict
from conformation_grounding.io import ROOT,dump,read_jsonl,write_jsonl,sha256
from evaluation.supplementary_metrics_20261113 import describe,near

FIELDS=('both_schema_valid','labels_consistent','distances_consistent','joint_labels_correct_and_consistent',
        'both_complete_answers_correct')


def align_answer(row):
    answer=copy.deepcopy(row['parsed'])
    if row['condition']=='swapped':
        for field in ('answer','distance','witness','atoms'):
            a,b=field+'_A',field+'_B'
            if a in answer and b in answer:answer[a],answer[b]=answer[b],answer[a]
        invert={'gained':'lost','lost':'gained','increased':'decreased','decreased':'increased'}
        answer['change']=invert.get(answer.get('change'),answer.get('change'))
    return answer


def compare(base,control):
    assert base['question_id']==control['question_id'] and base['group']==control['group']
    a,b=base['parsed'],align_answer(control)
    task=base.get('task','ca_contact');valid=base['schema_valid'] and control['schema_valid']
    keys=['change'] if task=='gate' else ['answer_A','answer_B','change']
    labels=bool(valid and all(k in a and k in b and a[k]==b[k] for k in keys))
    tolerance=.1 if task=='heavyatom' else .5
    numbers=bool(valid and all(near(a.get('distance_'+s),b.get('distance_'+s),tolerance)
                               for s in ('A','B')))
    correct_fields=['change_correct'] if task=='gate' else ['labels_correct','change_correct']
    return dict(question_id=base['question_id'],group=base['group'],task=task,control=control['condition'],
        run=base.get('run','base'),both_schema_valid=bool(valid),labels_consistent=labels,
        distances_consistent=numbers,joint_labels_correct_and_consistent=bool(labels and all(base[k] and control[k] for k in correct_fields)),
        both_complete_answers_correct=bool(base['complete_answer_correct'] and control['complete_answer_correct']))


def main(source,output):
    rows=read_jsonl(source);by_run=defaultdict(list)
    for row in rows:by_run[row.get('run','base')].append(row)
    observations=[]
    for run,rr in by_run.items():
        base={r['question_id']:r for r in rr if r['condition']=='paired'}
        for row in rr:
            if row['condition'] in ('se3','renumber','swapped'):
                assert row['question_id'] in base
                observations.append(compare(base[row['question_id']],row))
    groups=defaultdict(list)
    for row in observations:groups[(row['run'],row['task'],row['control'])].append(row)
    summary=[dict(run=run,task=task,control=control,metrics={k:describe(rr,k) for k in FIELDS})
             for (run,task,control),rr in sorted(groups.items())]
    write_jsonl(output/'per_control.jsonl',observations)
    dump(output/'summary.json',dict(source_sha256=sha256(source),script_sha256=sha256(__file__),results=summary,
        interpretation='Strict schema-valid pair required for consistency. Swapped outputs mapped back to original state order. Wrong constant answers can be consistent; joint correctness is reported separately. Numeric consistency uses the original task tolerances. Missing or malformed responses remain failures. Renumbered atom-witness correctness remains in the original scorer; this analysis compares label and distance consistency, not exact textual identity of non-unique witnesses.'))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.source,a.output)
