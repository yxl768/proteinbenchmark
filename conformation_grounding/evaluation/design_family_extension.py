"""Freeze precision targets and size a new family-disjoint confirmation cohort."""
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
import argparse
import hashlib
import json
import math

BASE=Path(__file__).resolve().parents[1]
Z=NormalDist().inv_cdf(.975)


def wilson(k,n):
    p=k/n; d=1+Z*Z/n
    center=(p+Z*Z/(2*n))/d
    half=Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/d
    return [center-half,center+half]


def required_n(width,p_interval=(0.,1.)):
    """Maximum planned Wilson width over every rate in the pilot envelope."""
    p=min(max(.5,p_interval[0]),p_interval[1])
    for n in range(2,10001):
        half=Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/(1+Z*Z/n)
        if 2*half<=width:return n
    raise ValueError('Precision requires more than 10000 families')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=BASE/'configs/independent_families_20261209')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    pre=out/'precision_targets.json'
    targets=dict(date='2026-12-09',confidence=.95,primary_full_width=.20,
        class_specific_full_width=.30,paired_difference_full_width=.30,
        pilot='Existing published independent families, excluded from confirmation.',
        independent_unit='Conservative family component; all pairs, directions, models and seeds remain inside the component.',
        primary='One preselected question per family, strict complete correctness on coordinates.',
        secondary='Family mean over available increased/decreased/stable pairs, facts, fixed tools, agent, transformations and E6 adapters.',
        selection='Freeze nominated sources and reporter residues before geometry. For each family and direction use the lowest SHA256-ranked eligible unordered pair. Select the primary direction by a fixed family hash; never by model output.',
        stopping='Freeze sample size before confirmation responses; report shortfall against the fixed target. No outcome-based stopping.',
        rate_planning='Wilson pilot interval; retain a [0,1] envelope for fewer than 12 independent pilot families or boundary outcomes. Maximize Wilson width over the envelope.',
        contrast_planning='Paired family score differences in [-1,1]. Variance bounded by the upper Wilson limit of pilot nonzero-difference probability; use worst-case 1 with fewer than 12 pilot families. Normal approximation for planning; report family bootstrap intervals and observed widths.',
        sources=['https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm',
                 'https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf'])
    def frozen(path,value):
        raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
        if path.exists():assert path.read_bytes()==raw,'Frozen design differs: '+str(path)
        else:path.write_bytes(raw)
    frozen(pre,targets)
    def lines(path):return [json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    from frozen.distance import score as distance_score
    from frozen.pocket import score as pocket_score
    from frozen.bsa import grade
    pilots=[];source_files={}
    for dataset,condition in [('functional','paired'),('pocket_ppt','full_atoms'),('pocket_prpp','full_atoms'),('bsa_six_groups','full_atoms')]:
        paths=[BASE/f'labels_private/{dataset}.jsonl',BASE/f'results/responses/{dataset}.jsonl']
        for path in paths:source_files[path.relative_to(BASE).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        labels={r['label_key']:r for r in lines(paths[0])}
        rows=[]
        for answer in lines(paths[1]):
            target=labels[answer['label_key']];q=target['request']
            if q['condition']!=condition:continue
            if dataset=='functional':
                if q['cohort']!='external_functional_diagnostic':continue
                s=distance_score(q['target'],answer['response']);good=s['complete_correct']
            elif dataset.startswith('pocket_'):
                if answer['model']!='base':continue
                s=pocket_score(q,target['target'],answer['response']);good=s['complete_answer_correct']
            else:
                s=grade(answer['response']['raw_response'],q['target']);good=s['complete_correct']
            rows.append(dict(dataset=dataset,model=answer['model'],question=q.get('question_id',q['request_id']),
                family=q.get('group',q.get('source_case')),correct=bool(good)))
        pilots.extend(rows)
    # The confirmation primary question is fixed before inference, not family-all-success.
    grouped=defaultdict(list)
    for r in pilots:grouped[r['dataset'],r['model'],r['family']].append(r)
    anchors=[]
    for key,part in grouped.items():
        anchors.append(min(part,key=lambda r:hashlib.sha256(r['question'].encode()).hexdigest()))
    panels=defaultdict(list)
    for r in anchors:panels['strict_pocket' if r['dataset'].startswith('pocket_') else r['dataset'],r['model']].append(r)
    results=[]
    for (panel,model),part in sorted(panels.items()):
        n=len(part);k=sum(r['correct'] for r in part);ci=wilson(k,n)
        envelope=[0.,1.] if n<12 or k in (0,n) else ci
        results.append(dict(panel=panel,model=model,pilot_families=n,pilot_correct=k,pilot_ci95=ci,
            planning_rate_envelope=envelope,required_families=required_n(targets['primary_full_width'],envelope)))
    report=dict(precision_targets_sha256=hashlib.sha256(pre.read_bytes()).hexdigest(),source_files=source_files,
        pilot_primary_rows=anchors,pilot_all_rows=pilots,panel_design=results,
        confirmation_families=max(r['required_families'] for r in results),
        per_class_families=required_n(targets['class_specific_full_width']),
        paired_difference_planning_families=math.ceil(4*Z*Z/targets['paired_difference_full_width']**2),
        paired_difference_variance_bound=1.,
        split_rule='Merge all historical and new PDB, sequence, Pfam, CATH, ECOD-H and MMseqs2 edges before assigning new confirmation families. Any component touching pilot or E6 train/validation is ineligible for confirmation.')
    frozen(out/'sample_size.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('pilot_primary_rows','pilot_all_rows','source_files')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
