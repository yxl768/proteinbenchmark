"""Freeze a primary question for each admitted functional family."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

BASE=Path(__file__).resolve().parents[1]


def main():
    source=json.loads((BASE/'data_manifest/family_extension_20261209.json').read_text())
    groups=defaultdict(list)
    for q in source['functional_joint']['selected']:groups[q['group']].append(q)
    result=[]
    for family,part in sorted(groups.items()):
        available=[c for c in ('increased','decreased','stable') if any(q['change']==c for q in part)]
        index=int(hashlib.sha256(('primary|'+family).encode()).hexdigest(),16)%len(available)
        direction=available[index]
        q=min((q for q in part if q['change']==direction),key=lambda q:hashlib.sha256(q['question_id'].encode()).hexdigest())
        result.append(dict(family=family,primary_question=q['question_id'],primary_change=direction,available_changes=available))
    data=dict(date='2026-12-09',method='SHA256(primary|family) selects one available direction; question SHA breaks within-direction ties.',
        functional=result,graph_sha256=source['functional_joint']['graph_sha256'],required_families=93,
        admitted_families=len(groups),remaining_families=93-len(groups))
    raw=(json.dumps(data,indent=2)+'\n').encode()
    out=BASE/'configs/independent_families_20261209/confirmation_register.json'
    if out.exists():assert out.read_bytes()==raw
    else:out.write_bytes(raw)
    print(json.dumps(result))


if __name__=='__main__':main()
