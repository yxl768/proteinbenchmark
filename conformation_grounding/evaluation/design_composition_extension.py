"""Recompute family-level pilot precision for the angle and count extension."""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json

from design_family_extension import wilson,required_n
from frozen.composition import assess
from frozen.metrics import strict_object

BASE=Path(__file__).resolve().parents[1]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=BASE/'configs/independent_families_20261209/composition_sample_size.json')
    args=cli.parse_args()
    paths=[BASE/'labels_private/composition.jsonl',BASE/'results/responses/composition.jsonl']
    rows=lambda p:[json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    gold={r['label_key']:r for r in rows(paths[0])}
    by=defaultdict(list)
    for r in rows(paths[1]):
        t=gold[r['label_key']];q=t['request']
        if q['task'] not in ('interface_angle','interface_count') or q['condition']!='coordinates':continue
        try:pred=strict_object(r['response'].get('raw_response'))
        except (ValueError,TypeError):pred=None
        scored=assess(pred,t['target']['expected'],q['task'])
        by[q['task'],q['group']].append(dict(task=q['task'],family=q['group'],question_id=q['question_id'],correct=scored['complete_correct']))
    anchors=[min(part,key=lambda r:hashlib.sha256(r['question_id'].encode()).hexdigest()) for part in by.values()]
    panels=[]
    for task in ('interface_angle','interface_count'):
        part=[r for r in anchors if r['task']==task];n=len(part);k=sum(r['correct'] for r in part)
        panels.append(dict(task=task,pilot_families=n,pilot_correct=k,pilot_ci95=wilson(k,n),
            planning_rate_envelope=[0,1],primary_full_width=.20,required_families=required_n(.20),
            class_specific_full_width=.30,required_families_per_class=required_n(.30)))
    result=dict(date='2026-12-09',confidence=.95,primary_unit='One hash-selected coordinate question per independent family.',
        model='Qwen3.5-9B CPU FP32',pilot_primary_rows=anchors,panel_design=panels,
        pilot_exclusion='Original hemoglobin and ATCase families excluded from the new endpoint confirmation cohort.',
        family_definition='Connected components of all partner sequences, Pfam, CATH superfamily, official ECOD H and the frozen MMseqs rule.',
        planning='Both pilot panels have fewer than12 families; maximize the Wilson width over [0,1].',
        source_files={p.relative_to(BASE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    raw=(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():assert args.output.read_bytes()==raw
    else:args.output.write_bytes(raw)
    print(json.dumps(panels,ensure_ascii=False))


if __name__=='__main__':main()
