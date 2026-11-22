"""Audit every heldout agent evidence failure from the visible XYZ values and compare matched CPU/GPU runs."""
import argparse
from collections import Counter
from decimal import Decimal, localcontext
import json
from pathlib import Path
from zipfile import ZipFile

from conformation_grounding.io import dump, load, read_jsonl, sha256, write_jsonl
from evaluation.score_contact_tools_20261109 import BASE, DEFAULT, MODES, sources


def archive_runs(folder,track):
    receipt=load(folder/track/'import_receipt.json')
    file=folder/'received'/receipt['source_archive']
    if sha256(file)!=receipt['archive_sha256']:
        raise ValueError('Model response export differs')
    with ZipFile(file) as z:
        return {m:{r['request_id']:r for r in map(json.loads,z.read('runs/'+m+'/responses.jsonl').splitlines())}
                for m in MODES if track!='gpu' or m!='hf'}


def run(folder,out):
    _,inputs,questions,direct=sources()
    inputs={r['request_id']:r for r in inputs}
    gpu={**archive_runs(folder,'gpu'),'hf':direct}
    cpu=archive_runs(folder,'cpu_prefix')
    old={q['question_id']:q for q in read_jsonl(folder/'gpu/questions.jsonl')}
    reviews=[]
    single=Counter()
    for q in questions:
        unit={'question_id':q['question_id'],'pair_id':q['pair_id'],'change':q['change'],'states':{}}
        for side,t in q['states'].items():
            rid=t['request_id']
            row=gpu['hf_agent'][rid]
            p=json.loads(inputs[rid]['prompt'].split('\nInput:\n',1)[1],parse_float=Decimal)
            atoms=p['query_atoms']
            with localcontext() as ctx:
                ctx.prec=50
                left,right=(p['coordinates'][a] for a in atoms)
                d=sum((x-y)**2 for x,y in zip(left,right)).sqrt()
            cutoff=Decimal(p['contact_cutoff_angstrom'])
            expected='contact' if d<cutoff else 'no_contact'
            if abs(float(d)-t['distance_Angstrom'])>1e-10 or expected!=t['target']:
                raise ValueError('Independent visible geometry disagrees with the frozen label')
            pred=row['prediction']
            ev=pred['evidence']
            reported=Decimal(str(ev['distance_angstrom']))
            reasons=[]
            if pred['answer']!=expected:
                reasons.append('wrong_contact_label')
            if pred['answer']!=('contact' if reported<cutoff else 'no_contact'):
                reasons.append('reported_label_distance_conflict')
            if abs(reported-d)>Decimal('.5'):
                reasons.append('distance_outside_0.5_A')
            if sorted(ev['atom_pair'])!=sorted(atoms):
                reasons.append('atom_identifiers_differ')
            score=old[unit['question_id']]['modes']['hf_agent']['states'][side]
            if (not reasons)!=score['evidence_correct'] or ('wrong_contact_label' not in reasons)!=score['correct']:
                raise ValueError('Frozen scoring and independent reasons differ')
            single.update(reasons)
            unit['states'][side]=dict(request_id=rid,query_atoms=atoms,coordinates=[list(map(float,c)) for c in (left,right)],
                 distance_A=float(d),truth=expected,model_answer=pred['answer'],model_distance_A=float(reported),
                 calls=row['usage']['tool_calls'],reasons=reasons,raw_response=row['raw_response'])
        if any(s['reasons'] for s in unit['states'].values()):
            unit['assessment']='pair_classification_error' if any('wrong_contact_label' in s['reasons'] for s in unit['states'].values()) else 'both_labels_correct_evidence_failure'
            reviews.append(unit)
    write_jsonl(out/'agent_evidence_review.jsonl',reviews)
    matched={}
    prefix=read_jsonl(folder/'cpu_prefix/questions.jsonl')
    for m in MODES:
        g,c=gpu[m],cpu[m]
        qids=[q['question_id'] for q in prefix]
        matched[m]=dict(requests=len(c),complete_questions=len(prefix),identical_raw=sum(c[k]['raw_response']==g[k]['raw_response'] for k in c),
              identical_labels=sum(c[k]['prediction']['answer']==g[k]['prediction']['answer'] for k in c),
              gpu_correct=sum(old[k]['modes'][m]['correct'] for k in qids),gpu_evidence=sum(old[k]['modes'][m]['evidence_correct'] for k in qids),
              cpu_correct=sum(q['modes'][m]['correct'] for q in prefix),cpu_evidence=sum(q['modes'][m]['evidence_correct'] for q in prefix))
    dump(out/'summary.json',dict(reviewer='Codex (AI), used raw model replies, unblinded to aggregate results',human_signatures=0,
         population=64,checked_states=sum(len(q['states']) for q in questions),evidence_failures=len(reviews),
         assessments=dict(Counter(r['assessment'] for r in reviews)),single_state_flags_overlapping=dict(single),
         matched_prefix=matched,received_accounting_sha256=sha256(folder/'received/accounting.txt'),
         raw_review_sha256=sha256(out/'agent_evidence_review.jsonl')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT/'tool_review')
    run(DEFAULT,p.parse_args().output)
